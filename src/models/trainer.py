"""Leak-free standardization, training, mitigation hooks, and inference helpers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import xgboost as xgb

from src.evaluation.metrics_stats import compute_auroc
from src.interventions.engine import compute_deltas
from src.models.architectures import build_torch_model, extract_tabular_features
from src.utils.reproducibility import set_seed


@dataclass
class FoldScaler:
    """Observed-only mean/std fit strictly on training fold."""
    v_mean: np.ndarray  # [D]
    v_std: np.ndarray   # [D]
    s_mean: np.ndarray  # [S]
    s_std: np.ndarray   # [S]

    @classmethod
    def fit(cls, values: np.ndarray, masks: np.ndarray, static: np.ndarray) -> "FoldScaler":
        d = values.shape[2]
        v_mean = np.zeros(d, dtype=np.float32)
        v_std = np.ones(d, dtype=np.float32)
        for j in range(d):
            m = masks[:, :, j] > 0.5
            vals = values[:, :, j][m]
            vals = vals[np.isfinite(vals)]
            if len(vals) >= 2:
                v_mean[j] = float(np.mean(vals))
                sd = float(np.std(vals))
                v_std[j] = sd if sd > 1e-6 else 1.0
            elif len(vals) == 1:
                v_mean[j] = float(vals[0])

        s_dim = static.shape[1]
        s_mean = np.zeros(s_dim, dtype=np.float32)
        s_std = np.ones(s_dim, dtype=np.float32)
        for j in range(s_dim):
            vals = static[:, j]
            vals = vals[np.isfinite(vals)]
            if len(vals) >= 2:
                s_mean[j] = float(vals.mean())
                sd = float(np.std(vals))
                s_std[j] = sd if sd > 1e-6 else 1.0
            elif len(vals) == 1:
                s_mean[j] = float(vals[0])
        return cls(v_mean=v_mean, v_std=v_std, s_mean=s_mean, s_std=s_std)

    def transform(self, values: np.ndarray, masks: np.ndarray, static: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        v_norm = (values - self.v_mean[None, None, :]) / self.v_std[None, None, :]
        v_norm = np.where((masks > 0.5) & np.isfinite(v_norm), v_norm, 0.0)
        # Clip extreme lab outliers at 8 sigma to prevent gradient explosions
        v_norm = np.clip(v_norm, -8.0, 8.0).astype(np.float32)

        s_imp = np.where(np.isfinite(static), static, self.s_mean[None, :])
        s_norm = np.clip((s_imp - self.s_mean[None, :]) / self.s_std[None, :], -8.0, 8.0).astype(np.float32)
        return v_norm, s_norm


def _torch_compute_deltas(masks: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
    b, t_max, d = masks.shape
    deltas = torch.zeros_like(masks)
    for t in range(1, t_max):
        prev_obs = masks[:, t - 1, :] > 0.5
        deltas[:, t, :] = torch.where(prev_obs, torch.ones_like(deltas[:, t, :]), deltas[:, t - 1, :] + 1.0)
    t_idx = torch.arange(t_max, device=masks.device)[None, :, None]
    valid = (t_idx < lengths[:, None, None]).to(masks.dtype)
    return deltas * valid


def _apply_batch_rma(values: torch.Tensor, masks: torch.Tensor, lengths: torch.Tensor, max_drop: float = 0.5) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Random Mask Augmentation (RMA): drop random observed points per sample."""
    b = masks.size(0)
    p_drop = torch.rand((b, 1, 1), device=masks.device) * max_drop
    drop = (masks > 0.5) & (torch.rand_like(masks) < p_drop)
    m_new = torch.where(drop, torch.zeros_like(masks), masks)
    v_new = torch.where(m_new > 0.5, values, torch.zeros_like(values))
    d_new = _torch_compute_deltas(m_new, lengths)
    return v_new, m_new, d_new


def _apply_batch_obs_dropout(masks: torch.Tensor, deltas: torch.Tensor, p_zero: float = 0.4) -> Tuple[torch.Tensor, torch.Tensor]:
    """Observation-channel dropout: hide mask/delta timing indicators on random samples."""
    b = masks.size(0)
    keep = (torch.rand((b, 1, 1), device=masks.device) >= p_zero).to(masks.dtype)
    return masks * keep, deltas * keep


def _apply_numpy_rma(values: np.ndarray, masks: np.ndarray, lengths: np.ndarray, seed: int, max_drop: float = 0.5) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    p_drop = rng.uniform(0.0, max_drop, size=(masks.shape[0], 1, 1)).astype(np.float32)
    drop = (masks > 0.5) & (rng.random(masks.shape, dtype=np.float32) < p_drop)
    m_new = np.where(drop, 0.0, masks).astype(np.float32)
    v_new = np.where(m_new > 0.5, values, 0.0).astype(np.float32)
    d_new = compute_deltas(m_new, lengths)
    return v_new, m_new, d_new


@dataclass
class TrainedPredictor:
    model_name: str
    scaler: FoldScaler
    layer_mode: str
    mitigation: str
    model: Any
    device: str = "cpu"
    best_val_auroc: float = float("nan")
    epochs_trained: int = 0

    def predict(self, values_raw: np.ndarray, masks: np.ndarray, deltas: np.ndarray, static: np.ndarray, lengths: np.ndarray) -> np.ndarray:
        v_norm, s_norm = self.scaler.transform(values_raw, masks, static)
        if self.model_name == "xgboost":
            x = extract_tabular_features(v_norm, masks, deltas, s_norm, lengths, layer_mode=self.layer_mode)
            return self.model.predict_proba(x)[:, 1].astype(np.float64)

        self.model.eval()
        dev = torch.device(self.device)
        bs = 512
        probs = []
        with torch.no_grad():
            for i in range(0, len(values_raw), bs):
                vb = torch.from_numpy(v_norm[i : i + bs]).to(dev)
                mb = torch.from_numpy(masks[i : i + bs].astype(np.float32)).to(dev)
                db = torch.from_numpy(deltas[i : i + bs].astype(np.float32)).to(dev)
                sb = torch.from_numpy(s_norm[i : i + bs]).to(dev)
                lb = torch.from_numpy(lengths[i : i + bs].astype(np.int64)).to(dev)
                out = self.model(vb, mb, db, sb, lb)
                probs.append(out["probs"].detach().cpu().numpy())
        return np.concatenate(probs).astype(np.float64)


def train_model(
    model_name: str,
    train_data: Dict[str, np.ndarray],
    val_data: Dict[str, np.ndarray],
    seed: int = 42,
    layer_mode: str = "R1+R2+R3",
    mitigation: str = "standard",
    epochs: int = 25,
    batch_size: int = 256,
    lr: float = 1.5e-3,
    hidden_size: int = 64,
    patience: int = 6,
    device: str = "cpu",
) -> TrainedPredictor:
    set_seed(seed)
    scaler = FoldScaler.fit(train_data["values"], train_data["masks"], train_data["static"])
    v_tr, s_tr = scaler.transform(train_data["values"], train_data["masks"], train_data["static"])
    m_tr = train_data["masks"].astype(np.float32)
    l_tr = train_data["lengths"].astype(np.int32)
    y_tr = train_data["labels"].astype(np.int32)
    d_tr = compute_deltas(m_tr, l_tr)

    v_va, s_va = scaler.transform(val_data["values"], val_data["masks"], val_data["static"])
    m_va = val_data["masks"].astype(np.float32)
    l_va = val_data["lengths"].astype(np.int32)
    y_va = val_data["labels"].astype(np.int32)
    d_va = compute_deltas(m_va, l_va)

    if model_name == "xgboost":
        if mitigation == "rma":
            # Augment training data 2x with stochastic thinning
            v_aug, m_aug, d_aug = _apply_numpy_rma(v_tr, m_tr, l_tr, seed=seed + 999, max_drop=0.6)
            x_tr = np.vstack([
                extract_tabular_features(v_tr, m_tr, d_tr, s_tr, l_tr, layer_mode=layer_mode),
                extract_tabular_features(v_aug, m_aug, d_aug, s_tr, l_tr, layer_mode=layer_mode),
            ])
            y_fit = np.concatenate([y_tr, y_tr])
        elif mitigation == "obs_dropout":
            # Strip R3 timing/count features entirely as tabular analog of obs-channel dropout
            eff_mode = "R1+R2" if layer_mode == "R1+R2+R3" else layer_mode
            x_tr = extract_tabular_features(v_tr, m_tr, d_tr, s_tr, l_tr, layer_mode=eff_mode)
            y_fit = y_tr
            layer_mode = eff_mode
        else:
            x_tr = extract_tabular_features(v_tr, m_tr, d_tr, s_tr, l_tr, layer_mode=layer_mode)
            y_fit = y_tr

        x_va = extract_tabular_features(v_va, m_va, d_va, s_va, l_va, layer_mode=layer_mode)
        clf = xgb.XGBClassifier(
            n_estimators=400,
            max_depth=5,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_lambda=2.0,
            eval_metric="logloss",
            early_stopping_rounds=25,
            random_state=seed,
            n_jobs=4,
            tree_method="hist",
        )
        clf.fit(x_tr, y_fit, eval_set=[(x_va, y_va)], verbose=False)
        val_prob = clf.predict_proba(x_va)[:, 1]
        return TrainedPredictor(
            model_name=model_name,
            scaler=scaler,
            layer_mode=layer_mode,
            mitigation=mitigation,
            model=clf,
            device="cpu",
            best_val_auroc=compute_auroc(y_va, val_prob),
            epochs_trained=int(getattr(clf, "best_iteration", 0) + 1),
        )

    # PyTorch path
    dev = torch.device(device)
    model = build_torch_model(
        model_name,
        input_dim=v_tr.shape[2],
        static_dim=s_tr.shape[1],
        layer_mode=layer_mode,
        mitigation=mitigation,
        hidden_size=hidden_size,
        x_mean=np.zeros(v_tr.shape[2], dtype=np.float32),  # already z-scored
    ).to(dev)

    ds_tr = TensorDataset(
        torch.from_numpy(v_tr),
        torch.from_numpy(m_tr),
        torch.from_numpy(d_tr),
        torch.from_numpy(s_tr),
        torch.from_numpy(l_tr.astype(np.int64)),
        torch.from_numpy(y_tr.astype(np.float32)),
    )
    dl_tr = DataLoader(ds_tr, batch_size=batch_size, shuffle=True, drop_last=False)

    # Note: do NOT use heavy pos_weight to preserve raw probability calibration!
    criterion = nn.BCEWithLogitsLoss()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    best_auc = -1.0
    best_state = None
    no_imp = 0
    epochs_run = 0

    for ep in range(1, epochs + 1):
        epochs_run = ep
        model.train()
        for vb, mb, db, sb, lb, yb in dl_tr:
            vb, mb, db, sb, lb, yb = vb.to(dev), mb.to(dev), db.to(dev), sb.to(dev), lb.to(dev), yb.to(dev)
            if mitigation == "rma":
                vb, mb, db = _apply_batch_rma(vb, mb, lb, max_drop=0.6)
            elif mitigation == "obs_dropout":
                mb_in, db_in = _apply_batch_obs_dropout(mb, db, p_zero=0.45)
                opt.zero_grad(set_to_none=True)
                out = model(vb, mb_in, db_in, sb, lb)
                loss = criterion(out["logits"], yb)
                if "aux_loss" in out:
                    loss = loss + out["aux_loss"]
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                continue

            opt.zero_grad(set_to_none=True)
            out = model(vb, mb, db, sb, lb)
            loss = criterion(out["logits"], yb)
            if "aux_loss" in out:
                loss = loss + out["aux_loss"]
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()

        # Validate
        model.eval()
        vp = []
        with torch.no_grad():
            for i in range(0, len(v_va), 512):
                vb = torch.from_numpy(v_va[i : i + 512]).to(dev)
                mb = torch.from_numpy(m_va[i : i + 512]).to(dev)
                db = torch.from_numpy(d_va[i : i + 512]).to(dev)
                sb = torch.from_numpy(s_va[i : i + 512]).to(dev)
                lb = torch.from_numpy(l_va[i : i + 512].astype(np.int64)).to(dev)
                vp.append(model(vb, mb, db, sb, lb)["probs"].detach().cpu().numpy())
        val_prob = np.concatenate(vp)
        val_auc = compute_auroc(y_va, val_prob)
        if np.isfinite(val_auc) and val_auc > best_auc + 1e-4:
            best_auc = val_auc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_imp = 0
        else:
            no_imp += 1
            if no_imp >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return TrainedPredictor(
        model_name=model_name,
        scaler=scaler,
        layer_mode=layer_mode,
        mitigation=mitigation,
        model=model,
        device=device,
        best_val_auroc=float(best_auc),
        epochs_trained=epochs_run,
    )
