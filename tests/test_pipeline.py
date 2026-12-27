"""Unit tests verifying bug fixes, zero leakage, intervention math, and statistical tests."""

from __future__ import annotations

import numpy as np
import pytest
import torch

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.evaluation.metrics_stats import (
    compute_auroc,
    compute_calibration_slope_intercept,
    compute_decision_curve,
    delong_paired_test,
    holm_bonferroni,
    spearman_with_ci,
)
from src.interventions.engine import (
    apply_empirical_policy_match,
    apply_lab_delay,
    apply_named_intervention,
    apply_panel_removal,
    apply_thin_channels,
    compute_deltas,
)
from src.models.architectures import (
    build_torch_model,
    compute_future_next_obs_targets,
    extract_tabular_features,
)
from src.models.trainer import FoldScaler


def test_compute_deltas_exact():
    masks = np.array([[[1, 0], [0, 1], [0, 0], [1, 0], [0, 0]]], dtype=np.float32)
    lengths = np.array([5], dtype=np.int32)
    d = compute_deltas(masks, lengths)
    # var 0: t0=0, t1=1(prev obs), t2=2, t3=3, t4=1(prev obs)
    np.testing.assert_allclose(d[0, :, 0], [0, 1, 2, 3, 1])
    # var 1: t0=0, t1=1(prev miss), t2=1(prev obs), t3=2, t4=3
    np.testing.assert_allclose(d[0, :, 1], [0, 1, 1, 2, 3])


def test_deep_joint_targets_no_current_mask_leakage():
    masks = torch.tensor([[[1.0], [0.0], [0.0], [1.0], [0.0]]])
    lengths = torch.tensor([5])
    tgt, valid = compute_future_next_obs_targets(masks, lengths)
    # At t=0 (observed!), future next obs is t'=3 -> distance MUST be 3, NOT 0!
    assert tgt[0, 0, 0].item() == pytest.approx(3.0)
    assert valid[0, 0, 0].item() == 1.0
    assert tgt[0, 1, 0].item() == pytest.approx(2.0)
    assert tgt[0, 2, 0].item() == pytest.approx(1.0)
    # At t=3 and t=4, NO future obs exists -> valid must be 0
    assert valid[0, 3, 0].item() == 0.0
    assert valid[0, 4, 0].item() == 0.0


def test_lab_delay_is_strictly_causal():
    v = np.zeros((1, 6, 2), dtype=np.float32)
    m = np.zeros((1, 6, 2), dtype=np.float32)
    v[0, 1, 1] = 7.5
    m[0, 1, 1] = 1.0
    v[0, 4, 1] = 9.0
    m[0, 4, 1] = 1.0
    lengths = np.array([6], dtype=np.int32)
    out = apply_lab_delay(v, m, lengths, lab_indices=[1], delay_hours=2, name="delay_labs", severity="mild")
    # t=1 -> t=3; t=4 -> t=6 (truncated!)
    assert out.masks[0, 1, 1] == 0.0
    assert out.masks[0, 3, 1] == 1.0
    assert out.values[0, 3, 1] == pytest.approx(7.5)
    assert out.masks[0, 4:, 1].sum() == 0.0


def test_empirical_policy_match_matches_target_rate():
    rng = np.random.default_rng(0)
    masks = (rng.random((200, 24, 3)) < np.array([0.9, 0.5, 0.2])).astype(np.float32)
    values = masks * 1.0
    lengths = np.full(200, 24, dtype=np.int32)
    src_rates = masks.mean(axis=(0, 1))
    tgt_rates = np.array([0.45, 0.25, 0.40], dtype=np.float32)
    out = apply_empirical_policy_match(values, masks, lengths, src_rates, tgt_rates, seed=123)
    post = out.masks.mean(axis=(0, 1))
    assert abs(post[0] - 0.45) < 0.04
    assert abs(post[1] - 0.25) < 0.04
    # Channel 2 was sparser than target -> untouched
    assert post[2] == pytest.approx(src_rates[2], abs=1e-6)


def test_fold_scaler_zero_leakage():
    v = np.array([[[10.0], [20.0]], [[999.0], [999.0]]], dtype=np.float32)
    m = np.array([[[1.0], [1.0]], [[1.0], [0.0]]], dtype=np.float32)
    s = np.array([[50.0], [500.0]], dtype=np.float32)
    scaler = FoldScaler.fit(v[:1], m[:1], s[:1])
    assert scaler.v_mean[0] == pytest.approx(15.0)
    assert scaler.v_std[0] == pytest.approx(5.0)
    assert scaler.s_mean[0] == pytest.approx(50.0)
    vn, _ = scaler.transform(v[1:], m[1:], s[1:])
    # Unobserved position MUST remain 0
    assert vn[0, 1, 0] == 0.0


def test_all_torch_models_forward_and_grl():
    b, t, d, s = 8, 12, 6, 3
    v = torch.randn(b, t, d)
    m = (torch.rand(b, t, d) > 0.4).float()
    dl = torch.ones(b, t, d)
    st = torch.randn(b, s)
    ln = torch.full((b,), t, dtype=torch.long)
    for name in ["gru", "lstm", "gru_d", "transformer", "deep_joint"]:
        for mit in ["standard", "policy_invariant"]:
            mod = build_torch_model(name, d, s, mitigation=mit, hidden_size=16)
            out = mod(v, m, dl, st, ln)
            assert out["logits"].shape == (b,)
            assert torch.all((out["probs"] >= 0) & (out["probs"] <= 1))
            if mit == "policy_invariant" or name == "deep_joint":
                assert "aux_loss" in out and torch.isfinite(out["aux_loss"])


def test_delong_and_calibration_and_holm():
    rng = np.random.default_rng(7)
    y = rng.integers(0, 2, size=500)
    pa = np.clip(0.2 + 0.6 * y + rng.normal(0, 0.2, 500), 1e-3, 1 - 1e-3)
    pb = np.clip(0.4 + 0.2 * y + rng.normal(0, 0.2, 500), 1e-3, 1 - 1e-3)
    res = delong_paired_test(y, pa, pb)
    assert res["diff"] > 0.15 and res["p"] < 1e-6
    slope, citl = compute_calibration_slope_intercept(y, pa)
    assert np.isfinite(slope) and np.isfinite(citl)
    adj = holm_bonferroni([0.001, 0.02, 0.04])
    assert adj[0] == pytest.approx(0.003) and adj[1] == pytest.approx(0.04) and adj[2] == pytest.approx(0.04)
    dca = compute_decision_curve(y, pa)
    assert len(dca["nb_model"]) == len(dca["thresholds"])
    sp = spearman_with_ci([1, 2, 3, 4, 5], [1, 2, 3, 4, 5])
    assert sp["rho"] == pytest.approx(1.0)
