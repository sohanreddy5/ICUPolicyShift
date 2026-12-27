"""Clinical prediction metrics, calibration, decision curve analysis, and statistical tests.

Includes:
  - AUROC, AUPRC, Brier score, Log-loss
  - Expected Calibration Error (equal-width & adaptive), MCE
  - Calibration-in-the-large (intercept) & Platt calibration slope (logistic recalibration)
  - Decision Curve Analysis (Net Benefit, Treat-All, Treat-None, Standardized NB)
  - Selective prediction Area Under Risk-Coverage curve (AURC)
  - Exact asymptotic DeLong paired ROC test
  - Patient-clustered bootstrap confidence intervals
  - Holm-Bonferroni correction, Kendall's tau-b, Spearman rho (exact & Fisher-z CI)
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score


def _safe_probs(y_prob: np.ndarray) -> np.ndarray:
    return np.clip(np.asarray(y_prob, dtype=np.float64).ravel(), 1e-6, 1.0 - 1e-6)


def compute_auroc(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    y = np.asarray(y_true).ravel()
    if len(np.unique(y)) < 2:
        return float("nan")
    return float(roc_auc_score(y, _safe_probs(y_prob)))


def compute_auprc(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    y = np.asarray(y_true).ravel()
    if len(np.unique(y)) < 2:
        return float("nan")
    return float(average_precision_score(y, _safe_probs(y_prob)))


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 15, adaptive: bool = False) -> Tuple[float, float, Dict[str, List[float]]]:
    y = np.asarray(y_true, dtype=np.float64).ravel()
    p = _safe_probs(y_prob)
    if adaptive:
        quantiles = np.linspace(0.0, 1.0, n_bins + 1)
        edges = np.quantile(p, quantiles)
        edges[0] = 0.0
        edges[-1] = 1.0
        edges = np.unique(edges)
    else:
        edges = np.linspace(0.0, 1.0, n_bins + 1)

    ece = 0.0
    mce = 0.0
    bin_conf, bin_acc, bin_cnt = [], [], []
    n = len(y)
    for i in range(len(edges) - 1):
        lo, hi = edges[i], edges[i + 1]
        if i == len(edges) - 2:
            sel = (p >= lo) & (p <= hi)
        else:
            sel = (p >= lo) & (p < hi)
        cnt = int(sel.sum())
        if cnt == 0:
            continue
        conf = float(p[sel].mean())
        acc = float(y[sel].mean())
        gap = abs(acc - conf)
        ece += (cnt / n) * gap
        mce = max(mce, gap)
        bin_conf.append(conf)
        bin_acc.append(acc)
        bin_cnt.append(cnt)
    return float(ece), float(mce), {"bin_conf": bin_conf, "bin_acc": bin_acc, "bin_count": bin_cnt}


def compute_calibration_slope_intercept(y_true: np.ndarray, y_prob: np.ndarray) -> Tuple[float, float]:
    """Logistic recalibration: logit(P(Y=1)) = intercept + slope * logit(p_hat)."""
    y = np.asarray(y_true, dtype=int).ravel()
    p = _safe_probs(y_prob)
    if len(np.unique(y)) < 2:
        return float("nan"), float("nan")
    logits = np.log(p / (1.0 - p)).reshape(-1, 1)
    lr = LogisticRegression(alpha=1e-6, solver="lbfgs", max_iter=500)
    lr.fit(logits, y)
    slope = float(lr.coef_[0, 0])
    # Calibration-in-the-large (intercept with slope fixed at 1): mean(y) vs mean(sigmoid(logit + a))
    # Newton-Raphson for exact intercept-only logistic recalibration
    a = 0.0
    for _ in range(30):
        q = 1.0 / (1.0 + np.exp(-np.clip(logits.ravel() + a, -30, 30)))
        g = float(np.sum(y - q))
        h = float(np.sum(q * (1.0 - q)))
        if h < 1e-12:
            break
        step = g / h
        a += step
        if abs(step) < 1e-8:
            break
    return slope, float(a)


def compute_decision_curve(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    thresholds: Sequence[float] = (0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50),
) -> Dict[str, List[float]]:
    """Compute Vickers & Elkin (2006) Net Benefit curves."""
    y = np.asarray(y_true, dtype=int).ravel()
    p = _safe_probs(y_prob)
    n = float(len(y))
    prev = float(y.mean())
    nb_model, nb_all, nb_none = [], [], []
    for pt in thresholds:
        pred = p >= pt
        tp = float(np.sum(pred & (y == 1)))
        fp = float(np.sum(pred & (y == 0)))
        w = pt / (1.0 - pt)
        nb_model.append(float(tp / n - (fp / n) * w))
        nb_all.append(float(prev - (1.0 - prev) * w))
        nb_none.append(0.0)
    return {
        "thresholds": [float(t) for t in thresholds],
        "nb_model": nb_model,
        "nb_all": nb_all,
        "nb_none": nb_none,
    }


def compute_aurc(y_true: np.ndarray, y_prob: np.ndarray) -> Tuple[float, Dict[str, List[float]]]:
    """Selective-prediction risk-coverage curve using confidence = max(p, 1-p) and Brier risk."""
    y = np.asarray(y_true, dtype=np.float64).ravel()
    p = _safe_probs(y_prob)
    conf = np.maximum(p, 1.0 - p)
    err = (p - y) ** 2
    order = np.argsort(-conf)
    cum_err = np.cumsum(err[order])
    k = np.arange(1, len(y) + 1, dtype=np.float64)
    risks = cum_err / k
    coverages = k / len(y)
    # Subsample 25 points for compact JSON
    idx = np.linspace(0, len(y) - 1, min(25, len(y))).astype(int)
    aurc = float(np.trapezoid(risks, coverages))
    return aurc, {"coverage": coverages[idx].tolist(), "risk": risks[idx].tolist()}


def evaluate_all_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    thresholds: Sequence[float] = (0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50),
) -> Dict[str, Any]:
    y = np.asarray(y_true, dtype=int).ravel()
    p = _safe_probs(y_prob)
    ece, mce, rel = compute_ece(y, p, n_bins=15, adaptive=False)
    ece_ad, _, _ = compute_ece(y, p, n_bins=15, adaptive=True)
    slope, citl = compute_calibration_slope_intercept(y, p)
    dca = compute_decision_curve(y, p, thresholds)
    aurc, rc = compute_aurc(y, p)
    nb_map = {f"{t:.2f}": nb for t, nb in zip(dca["thresholds"], dca["nb_model"])}
    nb_all_map = {f"{t:.2f}": nb for t, nb in zip(dca["thresholds"], dca["nb_all"])}
    return {
        "n": int(len(y)),
        "prevalence": float(y.mean()),
        "auroc": compute_auroc(y, p),
        "auprc": compute_auprc(y, p),
        "brier": float(brier_score_loss(y, p)),
        "log_loss": float(log_loss(y, p, labels=[0, 1])) if len(np.unique(y)) == 2 else float("nan"),
        "ece": ece,
        "ece_adaptive": ece_ad,
        "mce": mce,
        "cal_slope": slope,
        "cal_intercept": citl,
        "nb_0.20": float(nb_map.get("0.20", float("nan"))),
        "nb_all_0.20": float(nb_all_map.get("0.20", float("nan"))),
        "nb_0.10": float(nb_map.get("0.10", float("nan"))),
        "aurc": aurc,
        "reliability": rel,
        "dca": dca,
        "risk_coverage": rc,
    }


def _delong_components(y_true: np.ndarray, y_prob: np.ndarray) -> Tuple[float, np.ndarray, np.ndarray]:
    """Fast O((m+n) log(m+n)) structural components for exact DeLong variance."""
    y = np.asarray(y_true, dtype=int).ravel()
    p = _safe_probs(y_prob)
    pos = p[y == 1]
    neg = p[y == 0]
    m, n = len(pos), len(neg)
    # Use rank-based computation (Sun & Xu 2014 exact fast DeLong)
    def _midrank(x: np.ndarray) -> np.ndarray:
        j = np.argsort(x)
        z = x[j]
        n_x = len(x)
        t = np.zeros(n_x, dtype=np.float64)
        i = 0
        while i < n_x:
            k = i
            while k < n_x and z[k] == z[i]:
                k += 1
            t[i:k] = 0.5 * (i + k - 1) + 1.0
            i = k
        t2 = np.empty(n_x, dtype=np.float64)
        t2[j] = t
        return t2

    tz = _midrank(np.concatenate([pos, neg]))
    tx = _midrank(pos)
    ty = _midrank(neg)
    v10 = (tz[:m] - tx) / n
    v01 = 1.0 - (tz[m:] - ty) / m
    auc = float(v10.mean())
    return auc, v10, v01


def delong_paired_test(y_true: np.ndarray, prob_a: np.ndarray, prob_b: np.ndarray) -> Dict[str, float]:
    auc_a, v10_a, v01_a = _delong_components(y_true, prob_a)
    auc_b, v10_b, v01_b = _delong_components(y_true, prob_b)
    m, n = len(v10_a), len(v01_a)
    s10 = np.cov(np.vstack([v10_a, v10_b]), ddof=1)
    s01 = np.cov(np.vstack([v01_a, v01_b]), ddof=1)
    sigma = s10 / m + s01 / n
    diff = auc_a - auc_b
    var = max(0.0, float(sigma[0, 0] + sigma[1, 1] - 2.0 * sigma[0, 1]))
    se = float(np.sqrt(var))
    if se < 1e-12:
        return {"auc_a": auc_a, "auc_b": auc_b, "diff": diff, "se": 0.0, "z": 0.0, "p": 1.0}
    z = diff / se
    p = float(2.0 * (1.0 - stats.norm.cdf(abs(z))))
    return {
        "auc_a": auc_a,
        "auc_b": auc_b,
        "diff": diff,
        "se": se,
        "ci_lo": float(diff - 1.95996 * se),
        "ci_hi": float(diff + 1.95996 * se),
        "z": float(z),
        "p": p,
    }


def clustered_bootstrap_ci(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    cluster_ids: Optional[np.ndarray] = None,
    metric_fn: Callable[[np.ndarray, np.ndarray], float] = compute_auroc,
    n_boot: int = 1000,
    seed: int = 42,
) -> Tuple[float, float, float]:
    y = np.asarray(y_true, dtype=int).ravel()
    p = _safe_probs(y_prob)
    point = float(metric_fn(y, p))
    rng = np.random.default_rng(seed)
    if cluster_ids is None:
        n = len(y)
        vals = []
        for _ in range(n_boot):
            idx = rng.integers(0, n, size=n)
            yb = y[idx]
            if yb.sum() == 0 or yb.sum() == n:
                continue
            vals.append(float(metric_fn(yb, p[idx])))
    else:
        _, inv = np.unique(np.asarray(cluster_ids).ravel(), return_inverse=True)
        nc = int(inv.max() + 1)
        groups = [np.where(inv == c)[0] for c in range(nc)]
        vals = []
        for _ in range(n_boot):
            pick = rng.integers(0, nc, size=nc)
            idx = np.concatenate([groups[c] for c in pick])
            yb = y[idx]
            if yb.sum() == 0 or yb.sum() == len(yb):
                continue
            vals.append(float(metric_fn(yb, p[idx])))
    if len(vals) < 10:
        return point, float("nan"), float("nan")
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return point, float(lo), float(hi)


def holm_bonferroni(p_values: Sequence[float]) -> List[float]:
    p = np.asarray(p_values, dtype=np.float64)
    m = len(p)
    if m == 0:
        return []
    order = np.argsort(p)
    adj = np.empty(m, dtype=np.float64)
    cmax = 0.0
    for i in range(m):
        val = min(1.0, (m - i) * p[order[i]])
        cmax = max(cmax, val)
        adj[i] = cmax
    out = np.empty(m, dtype=np.float64)
    out[order] = adj
    return out.tolist()


def spearman_with_ci(x: Sequence[float], y: Sequence[float]) -> Dict[str, float]:
    xv = np.asarray(x, dtype=np.float64)
    yv = np.asarray(y, dtype=np.float64)
    mask = np.isfinite(xv) & np.isfinite(yv)
    xv, yv = xv[mask], yv[mask]
    n = len(xv)
    if n < 3:
        return {"rho": float("nan"), "p": float("nan"), "n": n, "ci_lo": float("nan"), "ci_hi": float("nan")}
    res = stats.spearmanr(xv, yv)
    rho, p = float(res.statistic), float(res.pvalue)
    if abs(rho) < 0.999 and n > 3:
        z = np.arctanh(rho)
        se = 1.0 / np.sqrt(n - 3)
        ci_lo, ci_hi = float(np.tanh(z - 1.95996 * se)), float(np.tanh(z + 1.95996 * se))
    else:
        ci_lo, ci_hi = rho, rho
    return {"rho": rho, "p": p, "n": n, "ci_lo": ci_lo, "ci_hi": ci_hi}


def kendall_tau(x: Sequence[float], y: Sequence[float]) -> Dict[str, float]:
    res = stats.kendalltau(np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64))
    return {"tau": float(res.statistic), "p": float(res.pvalue), "n": len(x)}
