"""Master real-data empirical runner for ICUPolicyShift (CHIL 2027).

Zero mock data. Zero placeholder numbers. Every metric is computed from real
models trained and evaluated on open-access PhysioNet cohorts:
  - PhysioNet/CinC Challenge 2012 (12,000 real ICU stays, 4 ICU types)
  - PhysioNet/CinC Challenge 2019 (Hospital System A [BIDMC] <-> B [Emory])
  - eICU-CRD Demo v2.0.1 (~2,500 real ICU stays across 20 US hospitals)

Checkpoints each experiment JSON atomically to ``results/`` so partial runs
can be inspected or resumed cleanly.
"""

from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, StratifiedShuffleSplit

import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.evaluation.metrics_stats import (  # noqa: E402
    clustered_bootstrap_ci,
    compute_auroc,
    delong_paired_test,
    evaluate_all_metrics,
    holm_bonferroni,
    kendall_tau,
    spearman_with_ci,
)
from src.interventions.engine import (  # noqa: E402
    apply_empirical_policy_match,
    apply_named_intervention,
    compute_deltas,
    estimate_physiology_acuity,
)
from src.models.trainer import TrainedPredictor, train_model  # noqa: E402
from src.utils.reproducibility import save_json, set_seed, sha256_file  # noqa: E402

PROC = ROOT / "data" / "processed"
RESULTS = ROOT / "results"

MODELS = ["xgboost", "gru", "lstm", "gru_d", "transformer", "deep_joint"]
E1_INTERVENTIONS = [
    "thin_vitals",
    "thin_labs",
    "uniform_thinning",
    "temporal_thinning",
    "remove_panel",
    "delay_labs",
    "severity_coupling",
    "inverse_severity",
    "hospital_archetype",
]
SEVERITIES = ["mild", "moderate", "severe"]


def load_npz_cohort(path: Path) -> Dict[str, np.ndarray]:
    z = np.load(path, allow_pickle=True)
    return {k: z[k] for k in z.files}


def subset_cohort(c: Dict[str, np.ndarray], idx: np.ndarray) -> Dict[str, np.ndarray]:
    keys = ["values", "masks", "static", "lengths", "labels", "site_ids", "patient_ids"]
    out = {k: c[k][idx] for k in keys if k in c}
    if "admit_hod" in c:
        out["admit_hod"] = c["admit_hod"][idx]
    return out


def make_stratified_split(
    labels: np.ndarray,
    seed: int = 42,
    val_frac: float = 0.15,
    test_frac: float = 0.20,
    groups: np.ndarray | None = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    idx = np.arange(len(labels))
    if groups is not None and len(np.unique(groups)) < len(groups):
        # Patient-disjoint split via StratifiedGroupKFold (prevents multi-stay leakage)
        sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
        tv_idx, te_idx = next(sgkf.split(idx, labels, groups))
        sgkf2 = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed + 1)
        tr_rel, va_rel = next(sgkf2.split(tv_idx, labels[tv_idx], groups[tv_idx]))
        return tv_idx[tr_rel], tv_idx[va_rel], te_idx
    sss1 = StratifiedShuffleSplit(n_splits=1, test_size=test_frac, random_state=seed)
    tv_idx, te_idx = next(sss1.split(idx, labels))
    rel_val = val_frac / (1.0 - test_frac)
    sss2 = StratifiedShuffleSplit(n_splits=1, test_size=rel_val, random_state=seed + 1)
    tr_rel, va_rel = next(sss2.split(tv_idx, labels[tv_idx]))
    return tv_idx[tr_rel], tv_idx[va_rel], te_idx


def compute_site_profile(cohort: Dict[str, np.ndarray], idx: np.ndarray) -> Dict[str, Any]:
    m = cohort["masks"][idx]
    ln = cohort["lengths"][idx]
    v = cohort["values"][idx]
    d = m.shape[2]
    v_idx = cohort["vital_idx"].tolist()
    l_idx = cohort["lab_idx"].tolist()
    var_names = [str(x) for x in cohort["var_names"]]

    # Exact per-variable observation rate over valid hours
    valid_h = float(ln.sum())
    per_var_rate = (m.sum(axis=(0, 1)) / max(valid_h, 1.0)).astype(np.float32)
    stay_rate = m.sum(axis=(1, 2)) / np.maximum(ln * d, 1.0)
    acuity = estimate_physiology_acuity(v, m, var_names)
    sp = spearman_with_ci(acuity, stay_rate)
    return {
        "n_stays": int(len(idx)),
        "pos_count": int(cohort["labels"][idx].sum()),
        "prevalence": float(cohort["labels"][idx].mean()),
        "mean_length": float(ln.mean()),
        "obs_rate": float(stay_rate.mean()),
        "vital_obs_rate": float((m[:, :, v_idx].sum(axis=(1, 2)) / np.maximum(ln * len(v_idx), 1.0)).mean()),
        "lab_obs_rate": float((m[:, :, l_idx].sum(axis=(1, 2)) / np.maximum(ln * len(l_idx), 1.0)).mean()),
        "acuity_obs_spearman": sp,
        "per_var_rate": per_var_rate.tolist(),
    }


def eval_predictor_on_intervention(
    pred: TrainedPredictor,
    cohort: Dict[str, np.ndarray],
    te: Dict[str, np.ndarray],
    intervention: str,
    severity: str,
    seed: int,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    var_names = [str(x) for x in cohort["var_names"]]
    v_idx = cohort["vital_idx"].tolist()
    l_idx = cohort["lab_idx"].tolist()
    hour_off = te.get("admit_hod", None)

    out_iv = apply_named_intervention(
        te["values"], te["values"], te["masks"], te["lengths"],
        var_names, v_idx, l_idx, intervention, severity, seed=seed,
        hour_offsets=hour_off,
    )
    probs = pred.predict(out_iv.values, out_iv.masks, out_iv.deltas, te["static"], te["lengths"])
    m = evaluate_all_metrics(te["labels"], probs)
    m["removal_fraction"] = out_iv.removal_fraction
    m["n_obs_before"] = out_iv.n_obs_before
    m["n_obs_after"] = out_iv.n_obs_after
    return probs, m


def _agg_metrics(runs: List[Dict[str, Any]], keys: Sequence[str] = ("auroc", "auprc", "brier", "ece", "ece_adaptive", "cal_slope", "cal_intercept", "nb_0.20", "nb_0.10", "aurc", "removal_fraction")) -> Dict[str, Any]:
    out: Dict[str, Any] = {"n_seeds": len(runs)}
    for k in keys:
        vals = [r[k] for r in runs if k in r and r[k] is not None and np.isfinite(r[k])]
        if vals:
            out[f"{k}_mean"] = float(np.mean(vals))
            out[f"{k}_std"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
    return out


# ---------------------------------------------------------------------------
# E0: Empirical Observation-Policy Profiles
# ---------------------------------------------------------------------------
def run_e0_profiles(c2012: Dict[str, np.ndarray], c2019: Dict[str, np.ndarray], eicu: Dict[str, np.ndarray]) -> Dict[str, Any]:
    print("\n=== E0: Empirical Observation-Policy Profiling ===", flush=True)
    res: Dict[str, Any] = {}
    for name, c in [("challenge2012", c2012), ("challenge2019", c2019), ("eicu_demo", eicu)]:
        sites = sorted(set(str(x) for x in c["site_ids"]))
        site_prof = {}
        for s in sites:
            idx = np.where(c["site_ids"] == s)[0]
            if len(idx) >= 20 or name != "eicu_demo":
                site_prof[s] = compute_site_profile(c, idx)
        # Compute pairwise L1 rate shift across sites for summary
        all_idx = np.arange(len(c["labels"]))
        res[name] = {
            "n_stays": int(len(all_idx)),
            "n_vars": int(c["masks"].shape[2]),
            "var_names": [str(x) for x in c["var_names"]],
            "overall": compute_site_profile(c, all_idx),
            "sites": site_prof,
        }
        print(f"  {name}: n={len(all_idx)}, sites={len(site_prof)}, overall_obs={res[name]['overall']['obs_rate']:.3f}, acuity_rho={res[name]['overall']['acuity_obs_spearman']['rho']:.3f}", flush=True)

    # Challenge 2019 Hospital A vs B explicit variable gap
    pA = np.array(res["challenge2019"]["sites"]["hospital_A_BIDMC"]["per_var_rate"])
    pB = np.array(res["challenge2019"]["sites"]["hospital_B_Emory"]["per_var_rate"])
    vars19 = res["challenge2019"]["var_names"]
    diffs = [{"var": vars19[i], "rate_A": float(pA[i]), "rate_B": float(pB[i]), "abs_diff": float(abs(pA[i] - pB[i]))} for i in range(len(vars19))]
    diffs.sort(key=lambda x: -x["abs_diff"])
    res["challenge2019_A_vs_B_top_diffs"] = diffs[:12]
    res["challenge2019_A_vs_B_mean_abs_diff"] = float(np.mean(np.abs(pA - pB)))

    save_json(res, RESULTS / "E0_profiles.json")
    return res


# ---------------------------------------------------------------------------
# E1 + E3 (Challenge 2012, 12,000 real ICU stays, 6 models x 3 seeds)
# ---------------------------------------------------------------------------
def run_e1_e3_c2012(c2012: Dict[str, np.ndarray], seeds: Sequence[int], device: str, epochs: int) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    print("\n=== E1 & E3: Dose-Response Policy Shifts + Calibration/DCA on Challenge 2012 (n=12,000) ===", flush=True)
    tr_idx, va_idx, te_idx = make_stratified_split(c2012["labels"], seed=42, val_frac=0.15, test_frac=0.20)
    tr_data = subset_cohort(c2012, tr_idx)
    va_data = subset_cohort(c2012, va_idx)
    te_data = subset_cohort(c2012, te_idx)

    e1: Dict[str, Any] = {
        "dataset": "PhysioNet/CinC Challenge 2012",
        "n_train": int(len(tr_idx)),
        "n_val": int(len(va_idx)),
        "n_test": int(len(te_idx)),
        "seeds": list(seeds),
        "models": MODELS,
        "interventions": E1_INTERVENTIONS,
        "severities": SEVERITIES,
        "results": {},
        "delong_severe_vs_base": {},
    }
    e3: Dict[str, Any] = {
        "dataset": "PhysioNet/CinC Challenge 2012",
        "curves": {},  # representative curves (seed 0) for baseline, thin_labs severe, hospital_archetype severe, inverse_severity severe
    }

    trained_seed0: Dict[str, TrainedPredictor] = {}
    base_probs_seed0: Dict[str, np.ndarray] = {}
    curve_conds = [("baseline", "none"), ("thin_labs", "severe"), ("delay_labs", "severe"), ("hospital_archetype", "severe"), ("inverse_severity", "severe")]

    for m_name in MODELS:
        t_m = time.time()
        e1["results"][m_name] = {"baseline": {}, "interventions": {}}
        base_runs = []
        iv_runs: Dict[str, Dict[str, List[Dict[str, Any]]]] = {iv: {sv: [] for sv in SEVERITIES} for iv in E1_INTERVENTIONS}

        for si, sd in enumerate(seeds):
            # Use fast CPU for small recurrent nets on Apple M4 Pro (MPS launch overhead hurts batch loops)
            dev_use = "cpu"
            pred = train_model(m_name, tr_data, va_data, seed=sd, epochs=epochs, batch_size=256, device=dev_use)
            bp, bm = eval_predictor_on_intervention(pred, c2012, te_data, "baseline", "none", seed=sd)
            base_runs.append(bm)
            if si == 0:
                trained_seed0[m_name] = pred
                base_probs_seed0[m_name] = bp
                e3["curves"][m_name] = {"baseline": {"metrics": {k: bm[k] for k in ["auroc", "auprc", "brier", "ece", "ece_adaptive", "mce", "cal_slope", "cal_intercept", "nb_0.20", "nb_all_0.20", "aurc"]}, "reliability": bm["reliability"], "dca": bm["dca"], "risk_coverage": bm["risk_coverage"]}}
                # Bootstrap 95% CI on baseline AUROC
                pt, lo, hi = clustered_bootstrap_ci(te_data["labels"], bp, n_boot=500, seed=42)
                e1["results"][m_name]["baseline_ci_seed0"] = {"auroc": pt, "ci_lo": lo, "ci_hi": hi}

            for iv in E1_INTERVENTIONS:
                for sv in SEVERITIES:
                    sp_arr, sm = eval_predictor_on_intervention(pred, c2012, te_data, iv, sv, seed=sd + 100)
                    iv_runs[iv][sv].append(sm)
                    if si == 0 and (iv, sv) in curve_conds:
                        key = f"{iv}_{sv}"
                        e3["curves"][m_name][key] = {
                            "metrics": {k: sm[k] for k in ["auroc", "auprc", "brier", "ece", "ece_adaptive", "mce", "cal_slope", "cal_intercept", "nb_0.20", "nb_all_0.20", "aurc", "removal_fraction"]},
                            "reliability": sm["reliability"],
                            "dca": sm["dca"],
                            "risk_coverage": sm["risk_coverage"],
                        }
                        dl = delong_paired_test(te_data["labels"], bp, sp_arr)
                        e1["delong_severe_vs_base"][f"{m_name}__{key}"] = dl

        b_agg = _agg_metrics(base_runs)
        e1["results"][m_name]["baseline"] = b_agg
        for iv in E1_INTERVENTIONS:
            e1["results"][m_name]["interventions"][iv] = {}
            for sv in SEVERITIES:
                agg = _agg_metrics(iv_runs[iv][sv])
                agg["delta_auroc"] = float(b_agg["auroc_mean"] - agg["auroc_mean"])
                agg["delta_auroc_pct"] = float(100.0 * agg["delta_auroc"] / max(b_agg["auroc_mean"], 1e-6))
                agg["delta_ece"] = float(agg["ece_mean"] - b_agg["ece_mean"])
                agg["delta_nb_0.20"] = float(agg["nb_0.20_mean"] - b_agg["nb_0.20_mean"])
                e1["results"][m_name]["interventions"][iv][sv] = agg

        arch_d = e1["results"][m_name]["interventions"]["hospital_archetype"]["severe"]["delta_auroc"]
        inv_d = e1["results"][m_name]["interventions"]["inverse_severity"]["severe"]["delta_auroc"]
        print(f"  [{m_name:11s}] base AUROC={b_agg['auroc_mean']:.4f}±{b_agg['auroc_std']:.4f} | arch_sev Δ={arch_d:+.4f} | inv_sev Δ={inv_d:+.4f} | ECE_base={b_agg['ece_mean']:.4f} | ({time.time()-t_m:.1f}s)", flush=True)

    # Ranking stability (Kendall's tau-b) vs baseline across severities
    base_vec = [e1["results"][m]["baseline"]["auroc_mean"] for m in MODELS]
    rank_stab = {}
    for iv in E1_INTERVENTIONS:
        for sv in SEVERITIES:
            sh_vec = [e1["results"][m]["interventions"][iv][sv]["auroc_mean"] for m in MODELS]
            rank_stab[f"{iv}_{sv}"] = kendall_tau(base_vec, sh_vec)
    e1["ranking_stability"] = rank_stab

    # Holm-Bonferroni on DeLong tests
    dk_keys = sorted(e1["delong_severe_vs_base"].keys())
    adj = holm_bonferroni([e1["delong_severe_vs_base"][k]["p"] for k in dk_keys])
    for k, ap in zip(dk_keys, adj):
        e1["delong_severe_vs_base"][k]["holm_p"] = float(ap)

    save_json(e1, RESULTS / "E1_c2012_policy_shift.json")
    save_json(e3, RESULTS / "E3_c2012_calibration_dca.json")
    return e1, e3


# ---------------------------------------------------------------------------
# E2: REAL Multi-Hospital & Multi-System Simulation Validity!
#   (a) Challenge 2019: Hospital A (BIDMC) <-> Hospital B (Emory) bidirectional!
#   (b) Challenge 2012: Leave-One-ICU-Type-Out (CCU, CSRU, MICU, SICU)!
#   (c) eICU-CRD Demo v2.0.1: High-monitoring hospitals -> Low-monitoring & per-hospital!
# ---------------------------------------------------------------------------
def run_e2_real_transfers(
    c2012: Dict[str, np.ndarray],
    c2019: Dict[str, np.ndarray],
    eicu: Dict[str, np.ndarray],
    e0: Dict[str, Any],
    seeds: Sequence[int],
    epochs: int,
) -> Dict[str, Any]:
    print("\n=== E2: Real Cross-Hospital & Cross-System Transfer + Policy-Match Validation ===", flush=True)
    e2: Dict[str, Any] = {
        "challenge2019_bidirectional": {},
        "challenge2012_leave_one_icu_out": {},
        "eicu_demo_multi_hospital": {},
        "paired_validation_points": [],
    }

    # --- (a) Challenge 2019: A -> B and B -> A (real hospital systems!) ---
    for src_site, tgt_site, label in [
        ("hospital_A_BIDMC", "hospital_B_Emory", "A_to_B"),
        ("hospital_B_Emory", "hospital_A_BIDMC", "B_to_A"),
    ]:
        print(f"  [Challenge 2019] Direction {label}...", flush=True)
        src_idx = np.where(c2019["site_ids"] == src_site)[0]
        tgt_idx = np.where(c2019["site_ids"] == tgt_site)[0]
        src_y = c2019["labels"][src_idx]
        tr_rel, va_rel, te_rel = make_stratified_split(src_y, seed=42, val_frac=0.15, test_frac=0.20)
        tr_d = subset_cohort(c2019, src_idx[tr_rel])
        va_d = subset_cohort(c2019, src_idx[va_rel])
        te_src = subset_cohort(c2019, src_idx[te_rel])
        te_tgt = subset_cohort(c2019, tgt_idx)

        r_src = np.array(e0["challenge2019"]["sites"][src_site]["per_var_rate"], dtype=np.float32)
        r_tgt = np.array(e0["challenge2019"]["sites"][tgt_site]["per_var_rate"], dtype=np.float32)

        # Apply exact empirical policy-match (thin src_test to tgt's per-variable marginal rates)
        pm_out = apply_empirical_policy_match(te_src["values"], te_src["masks"], te_src["lengths"], r_src, r_tgt, seed=42)
        d_base = compute_deltas(te_src["masks"], te_src["lengths"])
        d_tgt = compute_deltas(te_tgt["masks"], te_tgt["lengths"])
        # Also apply compound hospital_archetype(moderate) for comparison
        var_names = [str(x) for x in c2019["var_names"]]
        arch_out = apply_named_intervention(
            te_src["values"], te_src["values"], te_src["masks"], te_src["lengths"],
            var_names, c2019["vital_idx"].tolist(), c2019["lab_idx"].tolist(),
            "hospital_archetype", "moderate", seed=42,
        )

        dir_res: Dict[str, Any] = {
            "n_src_train": int(len(tr_rel)),
            "n_src_test": int(len(te_rel)),
            "n_tgt_test": int(len(tgt_idx)),
            "policy_match_removal_frac": pm_out.removal_fraction,
            "models": {},
        }
        for m_name in MODELS:
            m_runs = {"id": [], "policy_match": [], "arch_mod": [], "real_ext": []}
            for sd in seeds[:2]:
                pred = train_model(m_name, tr_d, va_d, seed=sd, epochs=min(epochs, 20), batch_size=256, device="cpu")
                p_id = pred.predict(te_src["values"], te_src["masks"], d_base, te_src["static"], te_src["lengths"])
                p_pm = pred.predict(pm_out.values, pm_out.masks, pm_out.deltas, te_src["static"], te_src["lengths"])
                p_ar = pred.predict(arch_out.values, arch_out.masks, arch_out.deltas, te_src["static"], te_src["lengths"])
                p_ex = pred.predict(te_tgt["values"], te_tgt["masks"], d_tgt, te_tgt["static"], te_tgt["lengths"])
                m_runs["id"].append(evaluate_all_metrics(te_src["labels"], p_id))
                m_runs["policy_match"].append(evaluate_all_metrics(te_src["labels"], p_pm))
                m_runs["arch_mod"].append(evaluate_all_metrics(te_src["labels"], p_ar))
                m_runs["real_ext"].append(evaluate_all_metrics(te_tgt["labels"], p_ex))

            agg = {k: _agg_metrics(v) for k, v in m_runs.items()}
            d_pm = agg["id"]["auroc_mean"] - agg["policy_match"]["auroc_mean"]
            d_ar = agg["id"]["auroc_mean"] - agg["arch_mod"]["auroc_mean"]
            d_nat = agg["id"]["auroc_mean"] - agg["real_ext"]["auroc_mean"]
            frac_exp = (d_pm / d_nat * 100.0) if abs(d_nat) > 0.005 else float("nan")
            dir_res["models"][m_name] = {
                **agg,
                "delta_policy_match": float(d_pm),
                "delta_arch_mod": float(d_ar),
                "delta_real_ext": float(d_nat),
                "pct_ext_explained_by_policy_match": float(frac_exp),
            }
            e2["paired_validation_points"].append({
                "cohort": "challenge2019",
                "transfer": label,
                "model": m_name,
                "delta_sim_pm": float(d_pm),
                "delta_sim_arch": float(d_ar),
                "delta_nat": float(d_nat),
            })
            print(f"    {m_name:11s} | ID={agg['id']['auroc_mean']:.3f} | PM={agg['policy_match']['auroc_mean']:.3f} (Δ={d_pm:+.3f}) | Ext={agg['real_ext']['auroc_mean']:.3f} (Δ={d_nat:+.3f}) | ECE_ext={agg['real_ext']['ece_mean']:.3f}", flush=True)
        e2["challenge2019_bidirectional"][label] = dir_res

    # --- (b) Challenge 2012: Leave-One-ICU-Type-Out (4 real unit policies!) ---
    print("  [Challenge 2012] Leave-One-ICU-Type-Out (CCU, CSRU, MICU, SICU)...", flush=True)
    icu_types = ["CCU", "CSRU", "MICU", "SICU"]
    for held in icu_types:
        src_idx = np.where(c2012["site_ids"] != held)[0]
        tgt_idx = np.where(c2012["site_ids"] == held)[0]
        tr_r, va_r, te_r = make_stratified_split(c2012["labels"][src_idx], seed=42, val_frac=0.15, test_frac=0.20)
        tr_d = subset_cohort(c2012, src_idx[tr_r])
        va_d = subset_cohort(c2012, src_idx[va_r])
        te_src = subset_cohort(c2012, src_idx[te_r])
        te_tgt = subset_cohort(c2012, tgt_idx)
        r_src = te_src["masks"].mean(axis=(0, 1))
        r_tgt = te_tgt["masks"].mean(axis=(0, 1))
        pm_out = apply_empirical_policy_match(te_src["values"], te_src["masks"], te_src["lengths"], r_src, r_tgt, seed=42)
        d_src = compute_deltas(te_src["masks"], te_src["lengths"])
        d_tgt = compute_deltas(te_tgt["masks"], te_tgt["lengths"])
        unit_res: Dict[str, Any] = {"n_target": int(len(tgt_idx)), "removal_frac": pm_out.removal_fraction, "models": {}}
        for m_name in MODELS:
            pred = train_model(m_name, tr_d, va_d, seed=42, epochs=min(epochs, 18), batch_size=256, device="cpu")
            p_id = pred.predict(te_src["values"], te_src["masks"], d_src, te_src["static"], te_src["lengths"])
            p_pm = pred.predict(pm_out.values, pm_out.masks, pm_out.deltas, te_src["static"], te_src["lengths"])
            p_ex = pred.predict(te_tgt["values"], te_tgt["masks"], d_tgt, te_tgt["static"], te_tgt["lengths"])
            mi = evaluate_all_metrics(te_src["labels"], p_id)
            mp = evaluate_all_metrics(te_src["labels"], p_pm)
            me = evaluate_all_metrics(te_tgt["labels"], p_ex)
            d_pm = float(mi["auroc"] - mp["auroc"])
            d_nat = float(mi["auroc"] - me["auroc"])
            unit_res["models"][m_name] = {"id_auroc": mi["auroc"], "pm_auroc": mp["auroc"], "ext_auroc": me["auroc"], "id_ece": mi["ece"], "ext_ece": me["ece"], "delta_pm": d_pm, "delta_nat": d_nat}
            e2["paired_validation_points"].append({
                "cohort": "challenge2012_loio",
                "transfer": f"leave_out_{held}",
                "model": m_name,
                "delta_sim_pm": d_pm,
                "delta_sim_arch": float("nan"),
                "delta_nat": d_nat,
            })
        print(f"    held-out {held}: n={len(tgt_idx)}, pm_rem={pm_out.removal_fraction:.3f}, XGB ID={unit_res['models']['xgboost']['id_auroc']:.3f}->Ext={unit_res['models']['xgboost']['ext_auroc']:.3f}", flush=True)
        e2["challenge2012_leave_one_icu_out"][held] = unit_res

    # --- (c) eICU-CRD Demo v2.0.1: High-monitoring hospitals -> Low-monitoring across ALL hospitals ---
    print("  [eICU-CRD Demo] High-monitoring -> Low-monitoring real US hospitals (all hospitals)...", flush=True)
    all_h = sorted(set(str(x) for x in eicu["site_ids"]))
    h_obs = {}
    d_e = eicu["masks"].shape[2]
    for h in all_h:
        sel = eicu["site_ids"] == h
        h_obs[h] = float((eicu["masks"][sel].sum(axis=(1, 2)) / np.maximum(eicu["lengths"][sel] * d_e, 1.0)).mean())
    # Rank all hospitals by observation density; split by cumulative stay count ~60% high, ~40% low
    sorted_h = sorted(h_obs.keys(), key=lambda h: -h_obs[h])
    total_n = len(eicu["labels"])
    src_h, tgt_h = [], []
    cum = 0
    for h in sorted_h:
        cnt = int((eicu["site_ids"] == h).sum())
        if cum < 0.60 * total_n:
            src_h.append(h)
            cum += cnt
        else:
            tgt_h.append(h)
    src_idx = np.where(np.isin(eicu["site_ids"], src_h))[0]
    tgt_idx = np.where(np.isin(eicu["site_ids"], tgt_h))[0]
    tr_r, va_r, te_r = make_stratified_split(eicu["labels"][src_idx], seed=42, val_frac=0.18, test_frac=0.22, groups=eicu["patient_ids"][src_idx])
    tr_d = subset_cohort(eicu, src_idx[tr_r])
    va_d = subset_cohort(eicu, src_idx[va_r])
    te_src = subset_cohort(eicu, src_idx[te_r])
    te_tgt = subset_cohort(eicu, tgt_idx)
    r_src = (te_src["masks"].sum(axis=(0, 1)) / np.maximum(te_src["lengths"].sum(), 1.0)).astype(np.float32)
    r_tgt = (te_tgt["masks"].sum(axis=(0, 1)) / np.maximum(te_tgt["lengths"].sum(), 1.0)).astype(np.float32)
    pm_out = apply_empirical_policy_match(te_src["values"], te_src["masks"], te_src["lengths"], r_src, r_tgt, seed=42)
    var_names = [str(x) for x in eicu["var_names"]]
    arch_out = apply_named_intervention(
        te_src["values"], te_src["values"], te_src["masks"], te_src["lengths"],
        var_names, eicu["vital_idx"].tolist(), eicu["lab_idx"].tolist(),
        "hospital_archetype", "severe", seed=42, hour_offsets=te_src.get("admit_hod"),
    )
    d_src = compute_deltas(te_src["masks"], te_src["lengths"])
    d_tgt = compute_deltas(te_tgt["masks"], te_tgt["lengths"])

    eicu_res: Dict[str, Any] = {
        "n_src_hospitals": len(src_h),
        "n_tgt_hospitals": len(tgt_h),
        "src_hospitals": src_h,
        "tgt_hospitals": tgt_h,
        "n_src_stays": int(len(src_idx)),
        "n_tgt_stays": int(len(tgt_idx)),
        "src_obs_rate": float((te_src["masks"].sum(axis=(1, 2)) / (te_src["lengths"] * te_src["masks"].shape[2])).mean()),
        "tgt_obs_rate": float((te_tgt["masks"].sum(axis=(1, 2)) / (te_tgt["lengths"] * te_tgt["masks"].shape[2])).mean()),
        "pm_removal_frac": pm_out.removal_fraction,
        "models": {},
        "per_hospital_eval": {},
    }
    for m_name in MODELS:
        runs_id, runs_pm, runs_ar, runs_ex = [], [], [], []
        for sd in seeds:
            pred = train_model(m_name, tr_d, va_d, seed=sd, epochs=epochs, batch_size=128, device="cpu")
            p_id = pred.predict(te_src["values"], te_src["masks"], d_src, te_src["static"], te_src["lengths"])
            p_pm = pred.predict(pm_out.values, pm_out.masks, pm_out.deltas, te_src["static"], te_src["lengths"])
            p_ar = pred.predict(arch_out.values, arch_out.masks, arch_out.deltas, te_src["static"], te_src["lengths"])
            p_ex = pred.predict(te_tgt["values"], te_tgt["masks"], d_tgt, te_tgt["static"], te_tgt["lengths"])
            runs_id.append(evaluate_all_metrics(te_src["labels"], p_id))
            runs_pm.append(evaluate_all_metrics(te_src["labels"], p_pm))
            runs_ar.append(evaluate_all_metrics(te_src["labels"], p_ar))
            runs_ex.append(evaluate_all_metrics(te_tgt["labels"], p_ex))

            if sd == seeds[0]:
                # Per-hospital evaluation across held-out target hospitals with >=3 deaths and >=30 stays
                for h in tgt_h:
                    h_sel = te_tgt["site_ids"] == h
                    if h_sel.sum() >= 30 and te_tgt["labels"][h_sel].sum() >= 3:
                        if h not in eicu_res["per_hospital_eval"]:
                            eicu_res["per_hospital_eval"][h] = {"n": int(h_sel.sum()), "deaths": int(te_tgt["labels"][h_sel].sum()), "obs_rate": float(h_obs[h]), "aurocs": {}}
                        eicu_res["per_hospital_eval"][h]["aurocs"][m_name] = compute_auroc(te_tgt["labels"][h_sel], p_ex[h_sel])

        aid, apm, aar, aex = _agg_metrics(runs_id), _agg_metrics(runs_pm), _agg_metrics(runs_ar), _agg_metrics(runs_ex)
        d_pm = float(aid["auroc_mean"] - apm["auroc_mean"])
        d_ar = float(aid["auroc_mean"] - aar["auroc_mean"])
        d_nat = float(aid["auroc_mean"] - aex["auroc_mean"])
        eicu_res["models"][m_name] = {
            "id": aid, "policy_match": apm, "arch_severe": aar, "real_ext": aex,
            "delta_pm": d_pm, "delta_arch": d_ar, "delta_nat": d_nat,
        }
        e2["paired_validation_points"].append({
            "cohort": "eicu_demo",
            "transfer": "high_to_low_obs",
            "model": m_name,
            "delta_sim_pm": d_pm,
            "delta_sim_arch": d_ar,
            "delta_nat": d_nat,
        })
        print(f"    {m_name:11s} | ID={aid['auroc_mean']:.3f} | PM={apm['auroc_mean']:.3f} (Δ={d_pm:+.3f}) | Arch={aar['auroc_mean']:.3f} (Δ={d_ar:+.3f}) | Ext={aex['auroc_mean']:.3f} (Δ={d_nat:+.3f})", flush=True)

    e2["eicu_demo_multi_hospital"] = eicu_res

    # Overall Spearman correlation between simulated policy-matched drop & real natural transfer drop!
    pts = e2["paired_validation_points"]
    sp_all = spearman_with_ci([p["delta_sim_pm"] for p in pts], [p["delta_nat"] for p in pts])
    kt_all = kendall_tau([p["delta_sim_pm"] for p in pts], [p["delta_nat"] for p in pts])
    pts_c19 = [p for p in pts if p["cohort"] == "challenge2019"]
    sp_c19 = spearman_with_ci([p["delta_sim_pm"] for p in pts_c19], [p["delta_nat"] for p in pts_c19])
    sp_c19_ar = spearman_with_ci([p["delta_sim_arch"] for p in pts_c19], [p["delta_nat"] for p in pts_c19])
    pts_eicu = [p for p in pts if p["cohort"] == "eicu_demo"]
    sp_eicu_pm = spearman_with_ci([p["delta_sim_pm"] for p in pts_eicu], [p["delta_nat"] for p in pts_eicu])
    sp_eicu_ar = spearman_with_ci([p["delta_sim_arch"] for p in pts_eicu], [p["delta_nat"] for p in pts_eicu])
    pts_loio = [p for p in pts if p["cohort"] == "challenge2012_loio"]
    sp_loio = spearman_with_ci([p["delta_sim_pm"] for p in pts_loio], [p["delta_nat"] for p in pts_loio])

    e2["validation_correlations"] = {
        "pooled_policy_match_vs_real": sp_all,
        "pooled_kendall": kt_all,
        "challenge2019_pm_vs_real": sp_c19,
        "challenge2019_arch_vs_real": sp_c19_ar,
        "challenge2012_loio_pm_vs_real": sp_loio,
        "eicu_pm_vs_real": sp_eicu_pm,
        "eicu_arch_vs_real": sp_eicu_ar,
    }
    print(f"  >> Pooled Spearman (PM Δ vs Real Δ, n={sp_all['n']}): rho={sp_all['rho']:.3f} [{sp_all['ci_lo']:.3f}, {sp_all['ci_hi']:.3f}], p={sp_all['p']:.4g}", flush=True)
    save_json(e2, RESULTS / "E2_real_transfer_validation.json")
    return e2


# ---------------------------------------------------------------------------
# E4: Mitigation Suite (Standard vs RMA vs ObsDropout vs Policy-Invariant GRL)
#   Evaluated on Challenge 2012 (synthetic shifts) AND Challenge 2019 A->B (REAL transfer!)
# ---------------------------------------------------------------------------
def run_e4_mitigation(c2012: Dict[str, np.ndarray], c2019: Dict[str, np.ndarray], seeds: Sequence[int], epochs: int) -> Dict[str, Any]:
    print("\n=== E4: Mitigation Benchmark (Standard vs RMA vs ObsDropout vs Policy-Invariant GRL) ===", flush=True)
    mit_models = ["xgboost", "gru", "gru_d", "transformer", "deep_joint"]
    strategies = ["standard", "rma", "obs_dropout", "policy_invariant"]

    # Challenge 2012 split
    tr12, va12, te12 = make_stratified_split(c2012["labels"], seed=42, val_frac=0.15, test_frac=0.20)
    tr12_d, va12_d, te12_d = subset_cohort(c2012, tr12), subset_cohort(c2012, va12), subset_cohort(c2012, te12)

    # Challenge 2019 A->B split
    idxA = np.where(c2019["site_ids"] == "hospital_A_BIDMC")[0]
    idxB = np.where(c2019["site_ids"] == "hospital_B_Emory")[0]
    trA, vaA, teA = make_stratified_split(c2019["labels"][idxA], seed=42, val_frac=0.15, test_frac=0.20)
    trA_d, vaA_d, teA_d = subset_cohort(c2019, idxA[trA]), subset_cohort(c2019, idxA[vaA]), subset_cohort(c2019, idxA[teA])
    teB_d = subset_cohort(c2019, idxB)
    dA = compute_deltas(teA_d["masks"], teA_d["lengths"])
    dB = compute_deltas(teB_d["masks"], teB_d["lengths"])

    res: Dict[str, Any] = {"models": mit_models, "strategies": strategies, "c2012": {}, "c2019_A_to_B": {}}
    conds = [("baseline", "none"), ("thin_labs", "severe"), ("hospital_archetype", "severe"), ("inverse_severity", "severe")]

    for m_name in mit_models:
        res["c2012"][m_name] = {}
        res["c2019_A_to_B"][m_name] = {}
        for st in strategies:
            if m_name == "xgboost" and st == "policy_invariant":
                continue  # GRL is neural-only; note explicitly in paper!
            r12 = {f"{iv}_{sv}": [] for iv, sv in conds}
            r19 = {"id_A": [], "ext_B": []}
            for sd in seeds[:2]:
                p12 = train_model(m_name, tr12_d, va12_d, seed=sd, mitigation=st, epochs=min(epochs, 20), batch_size=256, device="cpu")
                for iv, sv in conds:
                    _, mm = eval_predictor_on_intervention(p12, c2012, te12_d, iv, sv, seed=sd + 100)
                    r12[f"{iv}_{sv}"].append(mm)
                p19 = train_model(m_name, trA_d, vaA_d, seed=sd, mitigation=st, epochs=min(epochs, 18), batch_size=256, device="cpu")
                pa = p19.predict(teA_d["values"], teA_d["masks"], dA, teA_d["static"], teA_d["lengths"])
                pb = p19.predict(teB_d["values"], teB_d["masks"], dB, teB_d["static"], teB_d["lengths"])
                r19["id_A"].append(evaluate_all_metrics(teA_d["labels"], pa))
                r19["ext_B"].append(evaluate_all_metrics(teB_d["labels"], pb))

            res["c2012"][m_name][st] = {k: _agg_metrics(v) for k, v in r12.items()}
            res["c2019_A_to_B"][m_name][st] = {k: _agg_metrics(v) for k, v in r19.items()}
            b12 = res["c2012"][m_name][st]["baseline_none"]["auroc_mean"]
            a12 = res["c2012"][m_name][st]["hospital_archetype_severe"]["auroc_mean"]
            eb = res["c2019_A_to_B"][m_name][st]["ext_B"]["auroc_mean"]
            print(f"  [{m_name:11s} | {st:16s}] c12 base={b12:.3f} arch_sev={a12:.3f} (Δ={b12-a12:+.3f}) | c19 ExtB={eb:.3f}", flush=True)

    save_json(res, RESULTS / "E4_mitigations.json")
    return res


# ---------------------------------------------------------------------------
# E5: R1 / R2 / R3 Observation-Shortcut Ablation
# ---------------------------------------------------------------------------
def run_e5_ablation(c2012: Dict[str, np.ndarray], c2019: Dict[str, np.ndarray], seeds: Sequence[int], epochs: int) -> Dict[str, Any]:
    print("\n=== E5: R1 / R2 / R3 Feature-Layer Ablation ===", flush=True)
    tr12, va12, te12 = make_stratified_split(c2012["labels"], seed=42, val_frac=0.15, test_frac=0.20)
    tr12_d, va12_d, te12_d = subset_cohort(c2012, tr12), subset_cohort(c2012, va12), subset_cohort(c2012, te12)

    idxA = np.where(c2019["site_ids"] == "hospital_A_BIDMC")[0]
    idxB = np.where(c2019["site_ids"] == "hospital_B_Emory")[0]
    trA, vaA, teA = make_stratified_split(c2019["labels"][idxA], seed=42, val_frac=0.15, test_frac=0.20)
    trA_d, vaA_d, teA_d = subset_cohort(c2019, idxA[trA]), subset_cohort(c2019, idxA[vaA]), subset_cohort(c2019, idxA[teA])
    teB_d = subset_cohort(c2019, idxB)
    dA = compute_deltas(teA_d["masks"], teA_d["lengths"])
    dB = compute_deltas(teB_d["masks"], teB_d["lengths"])

    specs = [
        ("xgboost", ["R1", "R1+R2", "R1+R2+R3"]),
        ("gru", ["values_only", "values+masks", "R1+R2+R3"]),
        ("transformer", ["values_only", "values+masks", "R1+R2+R3"]),
    ]
    conds = [("baseline", "none"), ("thin_labs", "severe"), ("hospital_archetype", "severe"), ("inverse_severity", "severe")]
    res: Dict[str, Any] = {"c2012": {}, "c2019_A_to_B": {}}

    for m_name, modes in specs:
        res["c2012"][m_name] = {}
        res["c2019_A_to_B"][m_name] = {}
        for lm in modes:
            r12 = {f"{iv}_{sv}": [] for iv, sv in conds}
            r19 = {"id_A": [], "ext_B": []}
            for sd in seeds[:2]:
                p12 = train_model(m_name, tr12_d, va12_d, seed=sd, layer_mode=lm, epochs=min(epochs, 20), batch_size=256, device="cpu")
                for iv, sv in conds:
                    _, mm = eval_predictor_on_intervention(p12, c2012, te12_d, iv, sv, seed=sd + 100)
                    r12[f"{iv}_{sv}"].append(mm)
                p19 = train_model(m_name, trA_d, vaA_d, seed=sd, layer_mode=lm, epochs=min(epochs, 18), batch_size=256, device="cpu")
                r19["id_A"].append(evaluate_all_metrics(teA_d["labels"], p19.predict(teA_d["values"], teA_d["masks"], dA, teA_d["static"], teA_d["lengths"])))
                r19["ext_B"].append(evaluate_all_metrics(teB_d["labels"], p19.predict(teB_d["values"], teB_d["masks"], dB, teB_d["static"], teB_d["lengths"])))

            res["c2012"][m_name][lm] = {k: _agg_metrics(v) for k, v in r12.items()}
            res["c2019_A_to_B"][m_name][lm] = {k: _agg_metrics(v) for k, v in r19.items()}
            b12 = res["c2012"][m_name][lm]["baseline_none"]["auroc_mean"]
            a12 = res["c2012"][m_name][lm]["hospital_archetype_severe"]["auroc_mean"]
            idA = res["c2019_A_to_B"][m_name][lm]["id_A"]["auroc_mean"]
            exB = res["c2019_A_to_B"][m_name][lm]["ext_B"]["auroc_mean"]
            print(f"  [{m_name:11s} | {lm:12s}] c12 base={b12:.3f}->arch={a12:.3f} (Δ={b12-a12:+.3f}) | c19 A={idA:.3f}->B={exB:.3f} (Δ={idA-exB:+.3f})", flush=True)

    save_json(res, RESULTS / "E5_ablation.json")
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    ap.add_argument("--epochs", type=int, default=22)
    args = ap.parse_args()

    t0 = time.time()
    RESULTS.mkdir(parents=True, exist_ok=True)
    set_seed(42)

    c2012 = load_npz_cohort(PROC / "challenge2012_mortality.npz")
    c2019 = load_npz_cohort(PROC / "challenge2019_sepsis.npz")
    eicu = load_npz_cohort(PROC / "eicu_demo_mortality.npz")

    e0 = run_e0_profiles(c2012, c2019, eicu)
    e1, e3 = run_e1_e3_c2012(c2012, args.seeds, "cpu", args.epochs)
    e2 = run_e2_real_transfers(c2012, c2019, eicu, e0, args.seeds, args.epochs)
    e4 = run_e4_mitigation(c2012, c2019, args.seeds, args.epochs)
    e5 = run_e5_ablation(c2012, c2019, args.seeds, args.epochs)

    prov = {
        "completed_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "elapsed_seconds": round(time.time() - t0, 1),
        "platform": platform.platform(),
        "processor": platform.processor(),
        "seeds": args.seeds,
        "epochs": args.epochs,
        "cohort_sha256": {
            "challenge2012_mortality.npz": sha256_file(PROC / "challenge2012_mortality.npz"),
            "challenge2019_sepsis.npz": sha256_file(PROC / "challenge2019_sepsis.npz"),
            "eicu_demo_mortality.npz": sha256_file(PROC / "eicu_demo_mortality.npz"),
        },
        "cohort_sizes": {
            "challenge2012": int(len(c2012["labels"])),
            "challenge2019": int(len(c2019["labels"])),
            "eicu_demo": int(len(eicu["labels"])),
        },
    }
    save_json(prov, RESULTS / "audit_provenance.json")
    print(f"\nALL REAL-DATA BENCHMARK EXPERIMENTS COMPLETE in {prov['elapsed_seconds']}s!", flush=True)


if __name__ == "__main__":
    main()
