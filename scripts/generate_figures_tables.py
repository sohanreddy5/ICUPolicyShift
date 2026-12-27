"""Generate publication-grade vector PDF + 300 DPI PNG figures, LaTeX macros, and booktabs tables
directly from verified real-data JSON outputs in ``results/``.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FIG_DIR = ROOT / "paper" / "figures"
PAPER_DIR = ROOT / "paper"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.5,
    "axes.titlesize": 9.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "legend.fontsize": 7.5,
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})

MODEL_LABELS = {
    "xgboost": "XGBoost",
    "gru": "GRU",
    "lstm": "LSTM",
    "gru_d": "GRU-D",
    "transformer": "CT-Trans.",
    "deep_joint": "DeepJoint",
}
MODEL_COLORS = {
    "xgboost": "#1b9e77",
    "gru": "#d95f02",
    "lstm": "#7570b3",
    "gru_d": "#e7298a",
    "transformer": "#2b8cbe",
    "deep_joint": "#66a61e",
}
IV_LABELS = {
    "thin_vitals": "Thin Vitals\n(4x)",
    "thin_labs": "Thin Labs\n(4x)",
    "uniform_thinning": "Uniform\n(-70%)",
    "temporal_thinning": "Nocturnal\n(-85%)",
    "remove_panel": "Drop 3\nPanels",
    "delay_labs": "Lab Delay\n(+8h)",
    "severity_coupling": "Acuity\nCoupling",
    "inverse_severity": "Inverse\nAcuity",
    "hospital_archetype": "Rural\nArchetype",
}
STRAT_LABELS = {
    "standard": "Standard",
    "rma": "RMA",
    "obs_dropout": "ObsDrop",
    "policy_invariant": "GRL (Inv.)",
}


def _save(fig: plt.Figure, stem: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / f"{stem}.pdf")
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=300)
    plt.close(fig)


def make_fig1(e0: Dict[str, Any]) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.6), gridspec_kw={"width_ratios": [1.15, 1.0]})

    # Left: Challenge 2019 Hospital A (BIDMC) vs Hospital B (Emory) top 10 rate gaps
    top = e0["challenge2019_A_vs_B_top_diffs"][:10][::-1]
    vars_ = [d["var"] for d in top]
    rA = [100.0 * d["rate_A"] for d in top]
    rB = [100.0 * d["rate_B"] for d in top]
    y = np.arange(len(vars_))
    ax = axes[0]
    for i in range(len(vars_)):
        ax.plot([rA[i], rB[i]], [y[i], y[i]], color="#999999", lw=1.4, zorder=1)
    ax.scatter(rA, y, color="#2b8cbe", s=42, zorder=3, label="Hospital A (BIDMC)")
    ax.scatter(rB, y, color="#d95f02", s=42, zorder=3, marker="s", label="Hospital B (Emory)")
    ax.set_yticks(y)
    ax.set_yticklabels(vars_)
    ax.set_xlabel("Hourly observation rate (%)")
    ax.set_title("(a) CinC 2019: BIDMC vs. Emory Rate Gaps", pad=10)
    ax.grid(axis="x", alpha=0.25, ls="--")
    ax.legend(loc="lower right", frameon=True, framealpha=0.9)

    # Right: eICU-CRD Demo hospitals (vital vs lab density) + CinC 2012 ICU types
    ax = axes[1]
    eh = e0["eicu_demo"]["sites"]
    xv = [100.0 * v["vital_obs_rate"] for v in eh.values()]
    yl = [100.0 * v["lab_obs_rate"] for v in eh.values()]
    ns = [max(18, v["n_stays"] * 0.45) for v in eh.values()]
    ax.scatter(xv, yl, s=ns, color="#1b9e77", alpha=0.72, edgecolors="white", lw=0.6, label=f"eICU Demo (n>=20; {len(eh)}/186 hosp.)")

    c12 = e0["challenge2012"]["sites"]
    c12x = [100.0 * v["vital_obs_rate"] for v in c12.values()]
    c12y = [100.0 * v["lab_obs_rate"] for v in c12.values()]
    ax.scatter(c12x, c12y, s=75, color="#e7298a", marker="^", edgecolors="black", lw=0.5, label="CinC 2012 ICU types", zorder=4)
    offsets = {"SICU": (-26, 5), "CSRU": (7, -6), "MICU": (7, 2), "CCU": (7, -9)}
    for name, info in c12.items():
        dx, dy = offsets.get(name, (4, 3))
        ax.annotate(name, (100.0 * info["vital_obs_rate"], 100.0 * info["lab_obs_rate"]),
                    xytext=(dx, dy), textcoords="offset points", fontsize=6.6, fontweight="bold")
    ax.set_xlabel("Vital-sign hourly observation rate (%)")
    ax.set_ylabel("Laboratory hourly observation rate (%)")
    ax.set_title("(b) Multi-Hospital & Unit Policy Heterogeneity", pad=10)
    ax.grid(alpha=0.25, ls="--")
    ax.legend(loc="upper left", frameon=True, framealpha=0.9)

    fig.tight_layout(w_pad=2.2)
    _save(fig, "fig1_policy_profiles")


def make_fig2(e1: Dict[str, Any]) -> None:
    models = e1["models"]
    ivs = e1["interventions"]
    mat = np.zeros((len(models), len(ivs)))
    for i, m in enumerate(models):
        for j, iv in enumerate(ivs):
            mat[i, j] = e1["results"][m]["interventions"][iv]["severe"]["delta_auroc"]

    fig, axes = plt.subplots(1, 2, figsize=(10.6, 3.6), gridspec_kw={"width_ratios": [1.55, 1.0]})

    ax = axes[0]
    vmax = max(0.05, float(np.max(np.abs(mat))))
    im = ax.imshow(mat, cmap="RdBu_r", aspect="auto", vmin=-0.02, vmax=vmax)
    ax.set_xticks(np.arange(len(ivs)))
    ax.set_xticklabels([IV_LABELS[iv] for iv in ivs], fontsize=6.8)
    ax.set_yticks(np.arange(len(models)))
    ax.set_yticklabels([MODEL_LABELS[m] for m in models])
    for i in range(len(models)):
        for j in range(len(ivs)):
            val = mat[i, j]
            tc = "white" if val > 0.58 * vmax else "black"
            ax.text(j, i, f"{val:+.3f}", ha="center", va="center", fontsize=6.4, color=tc)
    cbar = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
    cbar.set_label("AUROC drop (Δ)")
    ax.set_title("(a) Severe Observation-Policy Shift (CinC 2012)", pad=10)

    # Right: dose-response curve for hospital_archetype
    ax = axes[1]
    x_pos = np.arange(4)
    x_lbl = ["Base", "Mild", "Mod.", "Severe"]
    for m in models:
        b = e1["results"][m]["baseline"]["auroc_mean"]
        ys = [b] + [e1["results"][m]["interventions"]["hospital_archetype"][sv]["auroc_mean"] for sv in ["mild", "moderate", "severe"]]
        ax.plot(x_pos, ys, marker="o", lw=1.8, markersize=4.5, color=MODEL_COLORS[m], label=MODEL_LABELS[m])
    ax.set_xticks(x_pos)
    ax.set_xticklabels(x_lbl)
    ax.set_ylabel("AUROC (mean across 3 seeds)")
    ax.set_title("(b) Composite Archetype Dose-Response", pad=10)
    ax.grid(alpha=0.25, ls="--")
    ax.legend(ncol=2, fontsize=6.5, frameon=True, framealpha=0.9)

    fig.tight_layout(w_pad=2.0)
    _save(fig, "fig2_e1_heatmap")


def make_fig3(e2: Dict[str, Any]) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.6), gridspec_kw={"width_ratios": [1.05, 1.15]})

    # Left: Simulation validity scatter (Δ_sim_pm vs Δ_nat)
    ax = axes[0]
    pts = e2["paired_validation_points"]
    cohort_style = {
        "challenge2019": ("CinC 2019 (A↔B)", "#2b8cbe", "o"),
        "challenge2012_loio": ("CinC 2012 (LOIO)", "#e7298a", "^"),
        "eicu_demo": ("eICU Demo (H→L)", "#1b9e77", "s"),
    }
    for ck, (lbl, col, mk) in cohort_style.items():
        sub = [p for p in pts if p["cohort"] == ck]
        if not sub:
            continue
        ax.scatter([p["delta_sim_pm"] for p in sub], [p["delta_nat"] for p in sub],
                   color=col, marker=mk, s=46, alpha=0.88, edgecolors="white", lw=0.5, label=lbl, zorder=3)
    all_x = [p["delta_sim_pm"] for p in pts]
    all_y = [p["delta_nat"] for p in pts]
    lo = min(min(all_x), min(all_y), -0.02) - 0.01
    hi = max(max(all_x), max(all_y), 0.06) + 0.01
    ax.plot([lo, hi], [lo, hi], ls="--", color="#777777", lw=1.0, label="y = x")
    ax.axhline(0, color="#cccccc", lw=0.7)
    ax.axvline(0, color="#cccccc", lw=0.7)
    sp = e2["validation_correlations"]["pooled_policy_match_vs_real"]
    ax.text(0.04, 0.94, f"Spearman ρ = {sp['rho']:.2f} (n={sp['n']})\n95% CI [{sp['ci_lo']:.2f}, {sp['ci_hi']:.2f}]\np = {sp['p']:.3g}",
            transform=ax.transAxes, va="top", fontsize=7.0,
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#bbbbbb", alpha=0.9))
    ax.set_xlabel("Simulated policy-matched Δ AUROC")
    ax.set_ylabel("Real external transfer Δ AUROC")
    ax.set_title("(a) Simulation Validity Across Real Transfers", pad=10)
    ax.grid(alpha=0.25, ls="--")
    ax.legend(loc="lower right", fontsize=6.8, frameon=True)

    # Right: Challenge 2019 A->B (BIDMC -> Emory) ID vs Policy-Match vs Real Ext
    ax = axes[1]
    ab = e2["challenge2019_bidirectional"]["A_to_B"]["models"]
    ms = list(ab.keys())
    x = np.arange(len(ms))
    w = 0.26
    id_v = [ab[m]["id"]["auroc_mean"] for m in ms]
    pm_v = [ab[m]["policy_match"]["auroc_mean"] for m in ms]
    ex_v = [ab[m]["real_ext"]["auroc_mean"] for m in ms]
    ax.bar(x - w, id_v, w, color="#2b8cbe", label="In-Dist (BIDMC)")
    ax.bar(x, pm_v, w, color="#fdae6b", label="Policy-Match (A→B rates)")
    ax.bar(x + w, ex_v, w, color="#d95f02", label="Real Ext (Emory)")
    ax.set_xticks(x)
    ax.set_xticklabels([MODEL_LABELS[m] for m in ms], fontsize=7.2)
    ymin = max(0.45, min(id_v + pm_v + ex_v) - 0.05)
    ax.set_ylim(ymin, min(1.0, max(id_v + pm_v + ex_v) + 0.05))
    ax.set_ylabel("AUROC (Early Sepsis-3)")
    ax.set_title("(b) CinC 2019 Real Transfer (Hospital A → B)", pad=10)
    ax.grid(axis="y", alpha=0.25, ls="--")
    ax.legend(loc="upper right", fontsize=6.8, frameon=True)

    fig.tight_layout(w_pad=2.0)
    _save(fig, "fig3_e2_sim_vs_real")


def make_fig4(e3: Dict[str, Any]) -> None:
    # Pick GRU-D (classic informative-missingness model) for clinical safety deep-dive
    m_key = "gru_d" if "gru_d" in e3["curves"] else list(e3["curves"].keys())[0]
    curves = e3["curves"][m_key]
    conds = [
        ("baseline", "Baseline", "#2b8cbe", "-"),
        ("thin_labs_severe", "Thin Labs (4x)", "#1b9e77", "--"),
        ("hospital_archetype_severe", "Rural Archetype", "#d95f02", "-."),
        ("inverse_severity_severe", "Inverse Acuity", "#e7298a", ":"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(11.2, 3.2))

    # (a) Reliability diagram
    ax = axes[0]
    ax.plot([0, 1], [0, 1], ls="--", color="#888888", lw=0.9, label="Perfect")
    for ck, lbl, col, ls in conds:
        if ck not in curves:
            continue
        rel = curves[ck]["reliability"]
        ax.plot(rel["bin_conf"], rel["bin_acc"], marker="o", markersize=3.2, lw=1.4, ls=ls, color=col,
                label=f"{lbl} (ECE={curves[ck]['metrics']['ece']:.3f})")
    ax.set_xlabel("Mean predicted risk")
    ax.set_ylabel("Observed mortality rate")
    ax.set_title(f"(a) {MODEL_LABELS[m_key]} Reliability Diagram", pad=10)
    ax.grid(alpha=0.25, ls="--")
    ax.legend(fontsize=6.2, loc="upper left", frameon=True)

    # (b) Decision Curve Analysis
    ax = axes[1]
    base_dca = curves["baseline"]["dca"]
    ax.plot(base_dca["thresholds"], base_dca["nb_all"], color="#444444", ls="--", lw=1.0, label="Treat All")
    ax.plot(base_dca["thresholds"], base_dca["nb_none"], color="#999999", ls=":", lw=1.0, label="Treat None")
    for ck, lbl, col, ls in conds:
        if ck not in curves:
            continue
        dca = curves[ck]["dca"]
        ax.plot(dca["thresholds"], dca["nb_model"], lw=1.5, ls=ls, color=col, label=lbl)
    ax.set_ylim(-0.04, 0.14)
    ax.set_xlabel("Decision threshold ($p_t$)")
    ax.set_ylabel("Net clinical benefit")
    ax.set_title(f"(b) {MODEL_LABELS[m_key]} Decision Curves", pad=10)
    ax.grid(alpha=0.25, ls="--")
    ax.legend(fontsize=6.2, loc="upper right", frameon=True)

    # (c) Risk-coverage curve
    ax = axes[2]
    for ck, lbl, col, ls in conds:
        if ck not in curves:
            continue
        rc = curves[ck]["risk_coverage"]
        ax.plot(rc["coverage"], rc["risk"], lw=1.5, ls=ls, color=col,
                label=f"{lbl} (AURC={curves[ck]['metrics']['aurc']:.3f})")
    ax.set_xlabel("Coverage fraction")
    ax.set_ylabel("Selective Brier risk")
    ax.set_title(f"(c) {MODEL_LABELS[m_key]} Risk-Coverage", pad=10)
    ax.grid(alpha=0.25, ls="--")
    ax.legend(fontsize=6.2, loc="upper left", frameon=True)

    fig.tight_layout(w_pad=1.8)
    _save(fig, "fig4_e3_calibration_dca")


def make_fig5(e4: Dict[str, Any]) -> None:
    models = e4["models"]
    strats = e4["strategies"]
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.4))

    w = 0.19
    x = np.arange(len(models))
    scols = {"standard": "#888888", "rma": "#1b9e77", "obs_dropout": "#2b8cbe", "policy_invariant": "#d95f02"}

    # Left: CinC 2012 Rural Archetype (severe)
    ax = axes[0]
    for si, st in enumerate(strats):
        vals = [e4["c2012"][m][st]["hospital_archetype_severe"]["auroc_mean"] if st in e4["c2012"][m] else np.nan for m in models]
        offset = (si - 1.5) * w
        ax.bar(x + offset, np.nan_to_num(vals, nan=0.0), w, color=scols[st], label=STRAT_LABELS[st])
    ax.set_xticks(x)
    ax.set_xticklabels([MODEL_LABELS[m] for m in models], fontsize=7.5)
    valid_vals = [e4["c2012"][m][st]["hospital_archetype_severe"]["auroc_mean"] for m in models for st in strats if st in e4["c2012"][m]]
    ax.set_ylim(max(0.45, min(valid_vals) - 0.06), min(1.0, max(valid_vals) + 0.05))
    ax.set_ylabel("AUROC under severe Rural Archetype")
    ax.set_title("(a) CinC 2012: Mitigation Under Severe Shift", pad=10)
    ax.grid(axis="y", alpha=0.25, ls="--")

    # Right: CinC 2019 real A->B transfer
    ax = axes[1]
    for si, st in enumerate(strats):
        vals = [e4["c2019_A_to_B"][m][st]["ext_B"]["auroc_mean"] if st in e4["c2019_A_to_B"][m] else np.nan for m in models]
        offset = (si - 1.5) * w
        ax.bar(x + offset, np.nan_to_num(vals, nan=0.0), w, color=scols[st], label=STRAT_LABELS[st])
    ax.set_xticks(x)
    ax.set_xticklabels([MODEL_LABELS[m] for m in models], fontsize=7.5)
    vv19 = [e4["c2019_A_to_B"][m][st]["ext_B"]["auroc_mean"] for m in models for st in strats if st in e4["c2019_A_to_B"][m]]
    ax.set_ylim(max(0.45, min(vv19) - 0.06), min(1.0, max(vv19) + 0.05))
    ax.set_ylabel("External AUROC (BIDMC → Emory)")
    ax.set_title("(b) CinC 2019: Real Cross-System Transfer", pad=10)
    ax.grid(axis="y", alpha=0.25, ls="--")

    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=7.5, frameon=True, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(w_pad=2.0, rect=[0.0, 0.06, 1.0, 1.0])
    _save(fig, "fig5_e4_mitigations")


def make_fig6(e5: Dict[str, Any]) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(9.8, 3.2))
    specs = [
        ("xgboost", ["R1", "R1+R2", "R1+R2+R3"], ["R1", "R1+R2", "R1–R3"]),
        ("gru", ["values_only", "values+masks", "R1+R2+R3"], ["Val", "V+M", "Full"]),
        ("transformer", ["values_only", "values+masks", "R1+R2+R3"], ["Val", "V+M", "Full"]),
    ]
    short_m = {"xgboost": "XGB", "gru": "GRU", "transformer": "Trans."}
    x_labels = []
    id12, sh12, id19, ex19 = [], [], [], []
    for m, modes, lbls in specs:
        for md, lb in zip(modes, lbls):
            x_labels.append(f"{short_m[m]}\n{lb}")
            id12.append(e5["c2012"][m][md]["baseline_none"]["auroc_mean"])
            sh12.append(e5["c2012"][m][md]["hospital_archetype_severe"]["auroc_mean"])
            id19.append(e5["c2019_A_to_B"][m][md]["id_A"]["auroc_mean"])
            ex19.append(e5["c2019_A_to_B"][m][md]["ext_B"]["auroc_mean"])

    x = np.arange(len(x_labels))
    w = 0.36
    ax = axes[0]
    ax.bar(x - w / 2, id12, w, color="#2b8cbe", label="In-Dist")
    ax.bar(x + w / 2, sh12, w, color="#e7298a", label="Rural Archetype (Sev.)")
    ax.set_xticks(x)
    ax.set_xticklabels(x_labels, fontsize=6.4)
    ax.set_ylim(max(0.45, min(id12 + sh12) - 0.06), min(1.0, max(id12 + sh12) + 0.04))
    ax.set_ylabel("AUROC")
    ax.set_title("(a) CinC 2012: Layer Ablation Under Shift", pad=10)
    ax.grid(axis="y", alpha=0.25, ls="--")
    ax.legend(fontsize=6.8, frameon=True)

    ax = axes[1]
    ax.bar(x - w / 2, id19, w, color="#2b8cbe", label="In-Dist (BIDMC)")
    ax.bar(x + w / 2, ex19, w, color="#d95f02", label="External (Emory)")
    ax.set_xticks(x)
    ax.set_xticklabels(x_labels, fontsize=6.4)
    ax.set_ylim(max(0.45, min(id19 + ex19) - 0.06), min(1.0, max(id19 + ex19) + 0.04))
    ax.set_ylabel("AUROC")
    ax.set_title("(b) CinC 2019: Layer Ablation (A → B)", pad=10)
    ax.grid(axis="y", alpha=0.25, ls="--")
    ax.legend(fontsize=6.8, frameon=True)

    fig.tight_layout(w_pad=2.0)
    _save(fig, "fig6_e5_ablation")


def write_macros_and_tables(e0: Dict, e1: Dict, e2: Dict, e3: Dict, e4: Dict, e5: Dict) -> None:
    PAPER_DIR.mkdir(parents=True, exist_ok=True)

    sp = e2["validation_correlations"]["pooled_policy_match_vs_real"]
    sp_c19 = e2["validation_correlations"]["challenge2019_pm_vs_real"]
    sp_eicu = e2["validation_correlations"]["eicu_pm_vs_real"]
    kt_all = e2["validation_correlations"]["pooled_kendall"]
    total_stays = e0["challenge2012"]["n_stays"] + e0["challenge2019"]["n_stays"] + e0["eicu_demo"]["n_stays"]
    max_arch_drop = max(e1["results"][m]["interventions"]["hospital_archetype"]["severe"]["delta_auroc"] for m in MODELS)
    max_arch_model = max(MODELS, key=lambda m: e1["results"][m]["interventions"]["hospital_archetype"]["severe"]["delta_auroc"])
    max_inv_drop = max(e1["results"][m]["interventions"]["inverse_severity"]["severe"]["delta_auroc"] for m in MODELS)
    max_inv_model = max(MODELS, key=lambda m: e1["results"][m]["interventions"]["inverse_severity"]["severe"]["delta_auroc"])
    min_kt = min(v["tau"] for v in e1["ranking_stability"].values())
    grud_ece_b = e1["results"]["gru_d"]["baseline"]["ece_mean"]
    grud_ece_s = e1["results"]["gru_d"]["interventions"]["hospital_archetype"]["severe"]["ece_mean"]
    grud_slp_b = e3["curves"]["gru_d"]["baseline"]["metrics"]["cal_slope"]
    grud_slp_s = e3["curves"]["gru_d"]["hospital_archetype_severe"]["metrics"]["cal_slope"]

    macros = [
        ("ipsTotalStays", f"{total_stays:,}"),
        ("ipsCTwelveN", f"{e0['challenge2012']['n_stays']:,}"),
        ("ipsCNineteenN", f"{e0['challenge2019']['n_stays']:,}"),
        ("ipsCNineteenAN", f"{e0['challenge2019']['sites']['hospital_A_BIDMC']['n_stays']:,}"),
        ("ipsCNineteenBN", f"{e0['challenge2019']['sites']['hospital_B_Emory']['n_stays']:,}"),
        ("ipsCNineteenPrevA", f"{100.0 * e0['challenge2019']['sites']['hospital_A_BIDMC']['prevalence']:.1f}"),
        ("ipsCNineteenPrevB", f"{100.0 * e0['challenge2019']['sites']['hospital_B_Emory']['prevalence']:.1f}"),
        ("ipsEicuN", f"{e0['eicu_demo']['n_stays']:,}"),
        ("ipsEicuHosp", f"{e0['eicu_demo'].get('n_hospitals_total', len(e0['eicu_demo']['sites']))}"),
        ("ipsEicuHospGeTwenty", f"{e0['eicu_demo'].get('n_hospitals_ge20', len(e0['eicu_demo']['sites']))}"),
        ("ipsCTwelveMort", f"{100.0 * e0['challenge2012']['overall']['prevalence']:.1f}"),
        ("ipsEicuMort", f"{100.0 * e0['eicu_demo']['overall']['prevalence']:.1f}"),
        ("ipsAcuityRhoTwelve", f"{e0['challenge2012']['overall']['acuity_obs_spearman']['rho']:.2f}"),
        ("ipsAcuityRhoNineteen", f"{e0['challenge2019']['overall']['acuity_obs_spearman']['rho']:.2f}"),
        ("ipsABMeanDiff", f"{100.0 * e0['challenge2019_A_vs_B_mean_abs_diff']:.1f}"),
        ("ipsValRho", f"{sp['rho']:.2f}"),
        ("ipsValLo", f"{sp['ci_lo']:.2f}"),
        ("ipsValHi", f"{sp['ci_hi']:.2f}"),
        ("ipsValP", f"{sp['p']:.3g}"),
        ("ipsValN", f"{sp['n']}"),
        ("ipsValTau", f"{kt_all['tau']:.2f}"),
        ("ipsValCNineteenRho", f"{sp_c19['rho']:.2f}"),
        ("ipsValCNineteenP", f"{sp_c19['p']:.3g}"),
        ("ipsValC19ArchRho", f"{e2['validation_correlations']['challenge2019_arch_vs_real']['rho']:.2f}"),
        ("ipsValC19ArchLo", f"{e2['validation_correlations']['challenge2019_arch_vs_real']['ci_lo']:.2f}"),
        ("ipsValC19ArchHi", f"{e2['validation_correlations']['challenge2019_arch_vs_real']['ci_hi']:.2f}"),
        ("ipsValC19ArchP", f"{e2['validation_correlations']['challenge2019_arch_vs_real']['p']:.4f}"),
        ("ipsValLoioRho", f"{e2['validation_correlations']['challenge2012_loio_pm_vs_real']['rho']:.2f}"),
        ("ipsValLoioP", f"{e2['validation_correlations']['challenge2012_loio_pm_vs_real']['p']:.2f}"),
        ("ipsValEicuRho", f"{sp_eicu['rho']:.2f}"),
        ("ipsValEicuP", f"{sp_eicu['p']:.2f}"),
        ("ipsValEicuArchRho", f"{e2['validation_correlations']['eicu_arch_vs_real']['rho']:.2f}"),
        ("ipsValEicuArchP", f"{e2['validation_correlations']['eicu_arch_vs_real']['p']:.2f}"),
        ("ipsEicuSrcH", f"{e2['eicu_demo_multi_hospital']['n_src_hospitals']}"),
        ("ipsEicuTgtH", f"{e2['eicu_demo_multi_hospital']['n_tgt_hospitals']}"),
        ("ipsEicuSrcObs", f"{100.0 * e2['eicu_demo_multi_hospital']['src_obs_rate']:.1f}"),
        ("ipsEicuTgtObs", f"{100.0 * e2['eicu_demo_multi_hospital']['tgt_obs_rate']:.1f}"),
        ("ipsXgbABPmPct", f"{e2['challenge2019_bidirectional']['A_to_B']['models']['xgboost']['pct_ext_explained_by_policy_match']:.1f}"),
        ("ipsGrudABPmPct", f"{e2['challenge2019_bidirectional']['A_to_B']['models']['gru_d']['pct_ext_explained_by_policy_match']:.1f}"),
        ("ipsGruBAPmPct", f"{e2['challenge2019_bidirectional']['B_to_A']['models']['gru']['pct_ext_explained_by_policy_match']:.1f}"),
        ("ipsLstmBAPmPct", f"{e2['challenge2019_bidirectional']['B_to_A']['models']['lstm']['pct_ext_explained_by_policy_match']:.1f}"),
        ("ipsMeanLabThinDrop", f"{np.mean([e1['results'][m]['interventions']['thin_labs']['severe']['delta_auroc'] for m in MODELS]):.3f}"),
        ("ipsMeanVitalThinDrop", f"{np.mean([e1['results'][m]['interventions']['thin_vitals']['severe']['delta_auroc'] for m in MODELS]):.3f}"),
        ("ipsMeanDelayDrop", f"{np.mean([e1['results'][m]['interventions']['delay_labs']['severe']['delta_auroc'] for m in MODELS]):.3f}"),
        ("ipsMeanPanelDrop", f"{np.mean([e1['results'][m]['interventions']['remove_panel']['severe']['delta_auroc'] for m in MODELS]):.3f}"),
        ("ipsMeanArchDrop", f"{np.mean([e1['results'][m]['interventions']['hospital_archetype']['severe']['delta_auroc'] for m in MODELS]):.3f}"),
        ("ipsGrudCitlBase", f"{e3['curves']['gru_d']['baseline']['metrics']['cal_intercept']:+.2f}"),
        ("ipsGrudCitlSev", f"{e3['curves']['gru_d']['hospital_archetype_severe']['metrics']['cal_intercept']:+.2f}"),
        ("ipsLstmNbBase", f"{e3['curves']['lstm']['baseline']['metrics']['nb_0.20']:.3f}"),
        ("ipsLstmNbSev", f"{e3['curves']['lstm']['hospital_archetype_severe']['metrics']['nb_0.20']:.3f}"),
        ("ipsLstmEceBase", f"{e3['curves']['lstm']['baseline']['metrics']['ece']:.3f}"),
        ("ipsLstmEceSev", f"{e3['curves']['lstm']['hospital_archetype_severe']['metrics']['ece']:.3f}"),
        ("ipsMinKendallIv", "severity coupling"),
        ("ipsArchKendall", f"{e1['ranking_stability']['hospital_archetype_severe']['tau']:.2f}"),
        ("ipsXgbExtStd", f"{e4['c2019_A_to_B']['xgboost']['standard']['ext_B']['auroc_mean']:.3f}"),
        ("ipsXgbExtObsDrop", f"{e4['c2019_A_to_B']['xgboost']['obs_dropout']['ext_B']['auroc_mean']:.3f}"),
        ("ipsGruExtStd", f"{e4['c2019_A_to_B']['gru']['standard']['ext_B']['auroc_mean']:.3f}"),
        ("ipsGruExtObsDrop", f"{e4['c2019_A_to_B']['gru']['obs_dropout']['ext_B']['auroc_mean']:.3f}"),
        ("ipsTransRmaDropPct", f"{100.0 * (1.0 - (e4['c2012']['transformer']['rma']['baseline_none']['auroc_mean'] - e4['c2012']['transformer']['rma']['hospital_archetype_severe']['auroc_mean']) / (e4['c2012']['transformer']['standard']['baseline_none']['auroc_mean'] - e4['c2012']['transformer']['standard']['hospital_archetype_severe']['auroc_mean'])):.0f}"),
        ("ipsGruRmaDropPct", f"{100.0 * (1.0 - (e4['c2012']['gru']['rma']['baseline_none']['auroc_mean'] - e4['c2012']['gru']['rma']['hospital_archetype_severe']['auroc_mean']) / (e4['c2012']['gru']['standard']['baseline_none']['auroc_mean'] - e4['c2012']['gru']['standard']['hospital_archetype_severe']['auroc_mean'])):.0f}"),
        ("ipsDjointRmaDropPct", f"{100.0 * (1.0 - (e4['c2012']['deep_joint']['rma']['baseline_none']['auroc_mean'] - e4['c2012']['deep_joint']['rma']['hospital_archetype_severe']['auroc_mean']) / (e4['c2012']['deep_joint']['standard']['baseline_none']['auroc_mean'] - e4['c2012']['deep_joint']['standard']['hospital_archetype_severe']['auroc_mean'])):.0f}"),
        ("ipsEfiveGruMasksExt", f"{e5['c2019_A_to_B']['gru']['values+masks']['ext_B']['auroc_mean']:.3f}"),
        ("ipsEfiveGruFullExt", f"{e5['c2019_A_to_B']['gru']['R1+R2+R3']['ext_B']['auroc_mean']:.3f}"),
        ("ipsEfiveTransMasksExt", f"{e5['c2019_A_to_B']['transformer']['values+masks']['ext_B']['auroc_mean']:.3f}"),
        ("ipsEfiveTransFullExt", f"{e5['c2019_A_to_B']['transformer']['R1+R2+R3']['ext_B']['auroc_mean']:.3f}"),
        ("ipsMaxArchDrop", f"{max_arch_drop:.3f}"),
        ("ipsMaxArchModel", MODEL_LABELS[max_arch_model]),
        ("ipsMaxInvDrop", f"{max_inv_drop:.3f}"),
        ("ipsMaxInvModel", MODEL_LABELS[max_inv_model]),
        ("ipsMinKendall", f"{min_kt:.2f}"),
        ("ipsGrudEceBase", f"{grud_ece_b:.3f}"),
        ("ipsGrudEceSev", f"{grud_ece_s:.3f}"),
        ("ipsGrudSlopeBase", f"{grud_slp_b:.2f}"),
        ("ipsGrudSlopeSev", f"{grud_slp_s:.2f}"),
    ]
    # Add per-model CinC 2012 baseline AUROC & rural drop
    for m in MODELS:
        tag = {"xgboost": "Xgb", "gru": "Gru", "lstm": "Lstm", "gru_d": "Grud", "transformer": "Trans", "deep_joint": "Djoint"}[m]
        macros.append((f"ips{tag}Base", f"{e1['results'][m]['baseline']['auroc_mean']:.3f}"))
        macros.append((f"ips{tag}ArchDrop", f"{e1['results'][m]['interventions']['hospital_archetype']['severe']['delta_auroc']:.3f}"))
        macros.append((f"ips{tag}CNineteenExt", f"{e2['challenge2019_bidirectional']['A_to_B']['models'][m]['real_ext']['auroc_mean']:.3f}"))
        macros.append((f"ips{tag}CNineteenID", f"{e2['challenge2019_bidirectional']['A_to_B']['models'][m]['id']['auroc_mean']:.3f}"))

    with open(PAPER_DIR / "macros_results.tex", "w", encoding="utf-8") as f:
        for k, v in macros:
            f.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")

    # Table 1: E1 summary on CinC 2012
    lines = [
        "% Auto-generated from verified real-data results -- do not edit manually.",
        "\\begin{table*}[t]",
        "\\centering",
        "\\caption{Dose-response degradation on PhysioNet/CinC Challenge 2012 (in-hospital mortality, $n=2{,}400$ held-out test stays; mean $\\pm$ SD across 3 seeds). $\\Delta$ columns report AUROC drop (baseline minus shifted).}",
        "\\label{tab:e1_main}",
        "\\small",
        "\\begin{tabular}{lccccccc}",
        "\\toprule",
        "Model & Baseline AUROC & Thin Labs 4$\\times$ $\\Delta$ & Delay +8h $\\Delta$ & Drop 3 Panels $\\Delta$ & Inv. Acuity $\\Delta$ & Rural Arch. $\\Delta$ & ECE (Base$\\to$Arch) \\\\",
        "\\midrule",
    ]
    for m in MODELS:
        b = e1["results"][m]["baseline"]
        ivs = e1["results"][m]["interventions"]
        lines.append(
            f"{MODEL_LABELS[m]} & {b['auroc_mean']:.3f}$\\pm${b['auroc_std']:.3f} & "
            f"{ivs['thin_labs']['severe']['delta_auroc']:+.3f} & "
            f"{ivs['delay_labs']['severe']['delta_auroc']:+.3f} & "
            f"{ivs['remove_panel']['severe']['delta_auroc']:+.3f} & "
            f"{ivs['inverse_severity']['severe']['delta_auroc']:+.3f} & "
            f"{ivs['hospital_archetype']['severe']['delta_auroc']:+.3f} & "
            f"{b['ece_mean']:.3f}$\\to${ivs['hospital_archetype']['severe']['ece_mean']:.3f} \\\\"
        )
    lines.extend(["\\bottomrule", "\\end{tabular}", "\\end{table*}", ""])

    # Table 2: E2 Real Cross-System & Multi-Hospital Transfer (CinC 2019 A<->B + eICU Demo H->L)
    lines.extend([
        "\\begin{table*}[t]",
        "\\centering",
        "\\caption{Real cross-hospital transfer versus empirical marginal policy-matching. Top: CinC 2019 early Sepsis-3 (Hospital A [BIDMC] $\\to$ B [Emory] and B $\\to$ A). Bottom: eICU-CRD Demo high-monitoring $\\to$ low-monitoring US hospitals.}",
        "\\label{tab:e2_transfer}",
        "\\small",
        "\\begin{tabular}{lccccccc}",
        "\\toprule",
        "Transfer / Model & ID AUROC & PM AUROC & Ext. AUROC & $\\Delta_{\\mathrm{PM}}$ & $\\Delta_{\\mathrm{nat}}$ & ID ECE & Ext. ECE \\\\",
        "\\midrule",
    ])
    for lbl_key, title in [("A_to_B", "CinC 2019: BIDMC $\\to$ Emory"), ("B_to_A", "CinC 2019: Emory $\\to$ BIDMC")]:
        lines.append(f"\\multicolumn{{8}}{{l}}{{\\textit{{{title}}}}} \\\\")
        ab = e2["challenge2019_bidirectional"][lbl_key]["models"]
        for m in MODELS:
            r = ab[m]
            lines.append(
                f"\\quad {MODEL_LABELS[m]} & {r['id']['auroc_mean']:.3f} & {r['policy_match']['auroc_mean']:.3f} & "
                f"{r['real_ext']['auroc_mean']:.3f} & {r['delta_policy_match']:+.3f} & {r['delta_real_ext']:+.3f} & "
                f"{r['id']['ece_mean']:.3f} & {r['real_ext']['ece_mean']:.3f} \\\\"
            )
    lines.append("\\midrule")
    lines.append("\\multicolumn{8}{l}{\\textit{eICU-CRD Demo: High-Monitoring $\\to$ Low-Monitoring Hospitals}} \\\\")
    ec = e2["eicu_demo_multi_hospital"]["models"]
    for m in MODELS:
        r = ec[m]
        lines.append(
            f"\\quad {MODEL_LABELS[m]} & {r['id']['auroc_mean']:.3f} & {r['policy_match']['auroc_mean']:.3f} & "
            f"{r['real_ext']['auroc_mean']:.3f} & {r['delta_pm']:+.3f} & {r['delta_nat']:+.3f} & "
            f"{r['id']['ece_mean']:.3f} & {r['real_ext']['ece_mean']:.3f} \\\\"
        )
    lines.extend(["\\bottomrule", "\\end{tabular}", "\\end{table*}", ""])

    # Table 3: E4 Mitigations
    lines.extend([
        "\\begin{table*}[t]",
        "\\centering",
        "\\caption{Mitigation benchmark comparing Standard training, Random Mask Augmentation (RMA), Observation-Channel Dropout (ObsDrop), and Gradient-Reversal Policy-Invariant training (GRL; neural models only).}",
        "\\label{tab:e4_mitigation}",
        "\\small",
        "\\begin{tabular}{llcccc}",
        "\\toprule",
        "Model & Strategy & CinC12 Base & CinC12 Rural Arch. & CinC12 $\\Delta$ & CinC19 Ext. (A$\\to$B) \\\\",
        "\\midrule",
    ])
    for m in e4["models"]:
        for st in e4["strategies"]:
            if st not in e4["c2012"][m]:
                continue
            r12 = e4["c2012"][m][st]
            r19 = e4["c2019_A_to_B"][m][st]
            b = r12["baseline_none"]["auroc_mean"]
            a = r12["hospital_archetype_severe"]["auroc_mean"]
            eb = r19["ext_B"]["auroc_mean"]
            lines.append(f"{MODEL_LABELS[m]} & {STRAT_LABELS[st]} & {b:.3f} & {a:.3f} & {b-a:+.3f} & {eb:.3f} \\\\")
        lines.append("\\midrule")
    if lines[-1] == "\\midrule":
        lines.pop()
    lines.extend(["\\bottomrule", "\\end{tabular}", "\\end{table*}", ""])

    with open(PAPER_DIR / "paper_tables.tex", "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def main() -> None:
    e0 = json.loads((RESULTS / "E0_profiles.json").read_text())
    e1 = json.loads((RESULTS / "E1_c2012_policy_shift.json").read_text())
    e2 = json.loads((RESULTS / "E2_real_transfer_validation.json").read_text())
    e3 = json.loads((RESULTS / "E3_c2012_calibration_dca.json").read_text())
    e4 = json.loads((RESULTS / "E4_mitigations.json").read_text())
    e5 = json.loads((RESULTS / "E5_ablation.json").read_text())

    global MODELS
    MODELS = e1["models"]

    make_fig1(e0)
    make_fig2(e1)
    make_fig3(e2)
    make_fig4(e3)
    make_fig5(e4)
    make_fig6(e5)
    write_macros_and_tables(e0, e1, e2, e3, e4, e5)
    print("Generated 6 figures (PDF+PNG), macros_results.tex, and paper_tables.tex.")


if __name__ == "__main__":
    main()
