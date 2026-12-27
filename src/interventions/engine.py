"""Vectorized observation-policy intervention engine for 3D ICU tensors.

Every cohort tensor has aligned arrays:
    values  : float32 [N, T, D]  (standardized or raw; NaN/0 where mask==0)
    masks   : float32 [N, T, D]  (1.0 = observed, 0.0 = missing)
    lengths : int32   [N]        (valid timesteps 1..T per stay)

All interventions preserve patient labels, static covariates, and stay lengths,
modify ``(values, masks)`` cleanly within ``0 <= t < lengths[i]``, and recompute
``deltas`` deterministically so every model receives self-consistent timing features.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np


def compute_deltas(masks: np.ndarray, lengths: Optional[np.ndarray] = None) -> np.ndarray:
    """Compute exact hours since last observation per (stay, timestep, variable).

    Convention (Che et al. 2018, hourly grid):
      - t = 0: delta = 0.0
      - t > 0: delta[t] = 1.0 if mask[t-1] == 1 else delta[t-1] + 1.0
    Wait — note the two common GRU-D conventions; here we use the standard
    elapsed-gap convention where if a variable was observed at t-1, delta[t]=1.0,
    and unobserved padding steps beyond ``lengths[i]`` receive 0.0.
    """
    n, t_max, d = masks.shape
    deltas = np.zeros((n, t_max, d), dtype=np.float32)
    for t in range(1, t_max):
        prev_obs = masks[:, t - 1, :] > 0.5
        deltas[:, t, :] = np.where(prev_obs, 1.0, deltas[:, t - 1, :] + 1.0)
    if lengths is not None:
        t_idx = np.arange(t_max)[None, :, None]
        valid = t_idx < lengths[:, None, None]
        deltas = np.where(valid, deltas, 0.0).astype(np.float32)
    return deltas


def valid_mask_3d(shape: Tuple[int, int, int], lengths: np.ndarray) -> np.ndarray:
    n, t_max, _ = shape
    t_idx = np.arange(t_max)[None, :, None]
    return t_idx < lengths[:, None, None]


@dataclass
class InterventionOutput:
    values: np.ndarray
    masks: np.ndarray
    deltas: np.ndarray
    name: str
    severity: str
    n_obs_before: int
    n_obs_after: int
    metadata: Dict[str, object]

    @property
    def removal_fraction(self) -> float:
        if self.n_obs_before == 0:
            return 0.0
        return float((self.n_obs_before - self.n_obs_after) / self.n_obs_before)


def _protect_first_observed(
    masks: np.ndarray,
    drop_mask: np.ndarray,
) -> np.ndarray:
    """Ensure we do not drop the very first observed point of a variable if present."""
    # First timestep where mask==1 along axis=1
    has_any = masks.sum(axis=1) > 0  # [N, D]
    first_idx = np.argmax(masks > 0.5, axis=1)  # [N, D]
    protected = drop_mask.copy()
    n_idx, d_idx = np.where(has_any)
    protected[n_idx, first_idx[n_idx, d_idx], d_idx] = False
    return protected


def _finalize(
    values: np.ndarray,
    masks_before: np.ndarray,
    masks_after: np.ndarray,
    lengths: np.ndarray,
    name: str,
    severity: str,
    metadata: Optional[Dict[str, object]] = None,
) -> InterventionOutput:
    m_after = masks_after.astype(np.float32)
    v_after = np.where(m_after > 0.5, values, 0.0).astype(np.float32)
    deltas = compute_deltas(m_after, lengths)
    return InterventionOutput(
        values=v_after,
        masks=m_after,
        deltas=deltas,
        name=name,
        severity=severity,
        n_obs_before=int(masks_before.sum()),
        n_obs_after=int(m_after.sum()),
        metadata=metadata or {},
    )


def estimate_physiology_acuity(
    values_raw: np.ndarray,
    masks: np.ndarray,
    var_names: Sequence[str],
) -> np.ndarray:
    """Compute a label-free physiologic abnormality score in [0, 1] per stay.

    Uses only observed abnormal vital/lab excursions (zero outcome leakage).
    """
    n = values_raw.shape[0]
    name_to_idx = {v.lower(): i for i, v in enumerate(var_names)}
    score = np.zeros(n, dtype=np.float32)

    def _add_rule(aliases: Sequence[str], op: str, thresh: float, weight: float) -> None:
        nonlocal score
        for a in aliases:
            if a.lower() in name_to_idx:
                idx = name_to_idx[a.lower()]
                v = values_raw[:, :, idx]
                m = masks[:, :, idx] > 0.5
                if op == ">":
                    hit = ((v > thresh) & m).any(axis=1)
                else:
                    hit = ((v < thresh) & m).any(axis=1)
                score += hit.astype(np.float32) * weight
                return

    _add_rule(["HR", "heartrate"], ">", 110.0, 1.0)
    _add_rule(["SBP", "SysABP", "NISysABP", "systemicsystolic"], "<", 90.0, 1.5)
    _add_rule(["MAP", "MBP", "MAP_ap", "systemicmean"], "<", 65.0, 1.5)
    _add_rule(["Resp", "RR", "respiration"], ">", 24.0, 1.0)
    _add_rule(["O2Sat", "SpO2", "SaO2", "sao2"], "<", 92.0, 1.5)
    _add_rule(["Temp", "temperature"], ">", 38.3, 0.75)
    _add_rule(["Lactate", "lactate"], ">", 2.0, 2.0)
    _add_rule(["Creatinine", "creatinine"], ">", 1.5, 1.0)
    _add_rule(["WBC", "wbc"], ">", 12.0, 0.75)

    s_min, s_max = float(score.min()), float(score.max())
    if s_max > s_min:
        return (score - s_min) / (s_max - s_min)
    return np.full(n, 0.5, dtype=np.float32)


def _match_indices(var_names: Sequence[str], target_set: Sequence[str]) -> List[int]:
    t_low = {t.lower() for t in target_set}
    return [i for i, v in enumerate(var_names) if v.lower() in t_low]


# Standard panel aliases covering PhysioNet 2019, PhysioNet 2012, eICU, and MIMIC
PANEL_ALIASES: Dict[str, List[str]] = {
    "coagulation": ["INR", "PT", "PTT", "Fibrinogen"],
    "blood_gas": ["pH", "PaO2", "PaCO2", "BaseExcess", "HCO3", "SaO2", "EtCO2"],
    "liver": ["Bilirubin_total", "Bilirubin_direct", "Bilirubin", "AST", "ALT", "ALP", "Alkalinephos", "Albumin"],
    "renal_elec": ["Creatinine", "BUN", "Potassium", "Sodium", "Chloride", "HCO3", "Bicarbonate", "Calcium", "Magnesium", "Phosphate"],
    "cbc": ["WBC", "Hgb", "Hemoglobin", "Hct", "Hematocrit", "Platelets"],
    "perfusion": ["Lactate", "TroponinI", "Troponin"],
}


def apply_thin_channels(
    values: np.ndarray,
    masks: np.ndarray,
    lengths: np.ndarray,
    channel_indices: Sequence[int],
    factor: float,
    name: str,
    severity: str,
    seed: int = 42,
    keep_first: bool = True,
) -> InterventionOutput:
    """Randomly thin selected variable channels by factor k (keep prob = 1/k)."""
    rng = np.random.default_rng(seed)
    drop_prob = max(0.0, min(1.0, 1.0 - 1.0 / float(factor)))
    drop_mask = np.zeros_like(masks, dtype=bool)
    if len(channel_indices) > 0 and drop_prob > 0.0:
        idx = list(channel_indices)
        u = rng.random((masks.shape[0], masks.shape[1], len(idx)))
        drop_mask[:, :, idx] = (masks[:, :, idx] > 0.5) & (u < drop_prob)
    if keep_first:
        drop_mask = _protect_first_observed(masks, drop_mask)
    m_after = np.where(drop_mask, 0.0, masks)
    return _finalize(
        values, masks, m_after, lengths, name, severity,
        {"factor": factor, "drop_prob": drop_prob, "n_channels": len(channel_indices)},
    )


def apply_panel_removal(
    values: np.ndarray,
    masks: np.ndarray,
    lengths: np.ndarray,
    var_names: Sequence[str],
    panels: Sequence[str],
    name: str,
    severity: str,
) -> InterventionOutput:
    """Remove all measurements in one or more diagnostic panels."""
    drop_idxs: List[int] = []
    for p in panels:
        drop_idxs.extend(_match_indices(var_names, PANEL_ALIASES.get(p, [p])))
    drop_idxs = sorted(set(drop_idxs))
    m_after = masks.copy()
    if drop_idxs:
        m_after[:, :, drop_idxs] = 0.0
    return _finalize(
        values, masks, m_after, lengths, name, severity,
        {"panels": list(panels), "dropped_vars": [var_names[i] for i in drop_idxs]},
    )


def apply_lab_delay(
    values: np.ndarray,
    masks: np.ndarray,
    lengths: np.ndarray,
    lab_indices: Sequence[int],
    delay_hours: int,
    name: str,
    severity: str,
) -> InterventionOutput:
    """Shift lab observations forward by delay_hours (strictly causal).

    Measurements delayed beyond lengths[i] are truncated as unavailable
    within the prediction window.
    """
    v_after = values.copy()
    m_after = masks.copy()
    d_h = int(delay_hours)
    if d_h > 0 and len(lab_indices) > 0:
        idx = list(lab_indices)
        t_max = masks.shape[1]
        if d_h >= t_max:
            v_after[:, :, idx] = 0.0
            m_after[:, :, idx] = 0.0
        else:
            v_shifted = np.zeros_like(values[:, :, idx])
            m_shifted = np.zeros_like(masks[:, :, idx])
            v_shifted[:, d_h:, :] = values[:, :-d_h, idx]
            m_shifted[:, d_h:, :] = masks[:, :-d_h, idx]
            v_after[:, :, idx] = v_shifted
            m_after[:, :, idx] = m_shifted
        valid = valid_mask_3d(masks.shape, lengths)
        m_after = np.where(valid, m_after, 0.0)
        v_after = np.where(m_after > 0.5, v_after, 0.0)
    return _finalize(
        values if d_h == 0 else v_after, masks, m_after, lengths, name, severity,
        {"delay_hours": d_h, "n_lab_channels": len(lab_indices)},
    )


def apply_temporal_thinning(
    values: np.ndarray,
    masks: np.ndarray,
    lengths: np.ndarray,
    drop_rate: float,
    name: str,
    severity: str,
    seed: int = 42,
    off_hours_start: int = 0,
    off_hours_end: int = 6,
    hour_offsets: Optional[np.ndarray] = None,
) -> InterventionOutput:
    """Drop observations during off-peak/night hours (t + offset) mod 24 in [start, end)."""
    rng = np.random.default_rng(seed)
    n, t_max, d = masks.shape
    t_grid = np.arange(t_max, dtype=np.float32)[None, :]
    if hour_offsets is not None:
        t_grid = t_grid + hour_offsets[:, None].astype(np.float32)
    hod = np.mod(t_grid, 24.0)
    is_night = (hod >= off_hours_start) & (hod < off_hours_end)  # [N or 1, T]
    if is_night.shape[0] == 1:
        is_night = np.broadcast_to(is_night, (n, t_max))
    u = rng.random((n, t_max, d))
    drop_mask = (masks > 0.5) & is_night[:, :, None] & (u < drop_rate)
    m_after = np.where(drop_mask, 0.0, masks)
    return _finalize(
        values, masks, m_after, lengths, name, severity,
        {"night_drop_rate": drop_rate, "window": [off_hours_start, off_hours_end]},
    )


def apply_severity_coupling(
    values: np.ndarray,
    values_raw: np.ndarray,
    masks: np.ndarray,
    lengths: np.ndarray,
    var_names: Sequence[str],
    lab_indices: Sequence[int],
    strength: float,
    inverse: bool = False,
    name: str = "severity_coupling",
    severity: str = "moderate",
    seed: int = 42,
) -> InterventionOutput:
    """Thin labs inversely (or directly, if inverse=True) with label-free physiologic acuity."""
    rng = np.random.default_rng(seed)
    acuity = estimate_physiology_acuity(values_raw, masks, var_names)  # [N] in [0, 1]
    drop_prob = (acuity if inverse else (1.0 - acuity)) * float(strength)
    drop_mask = np.zeros_like(masks, dtype=bool)
    if len(lab_indices) > 0:
        idx = list(lab_indices)
        u = rng.random((masks.shape[0], masks.shape[1], len(idx)))
        drop_mask[:, :, idx] = (masks[:, :, idx] > 0.5) & (u < drop_prob[:, None, None])
    m_after = np.where(drop_mask, 0.0, masks)
    return _finalize(
        values, masks, m_after, lengths, name, severity,
        {"strength": strength, "inverse": inverse, "mean_drop_prob": float(drop_prob.mean())},
    )


def apply_empirical_policy_match(
    values: np.ndarray,
    masks: np.ndarray,
    lengths: np.ndarray,
    source_rates: np.ndarray,
    target_rates: np.ndarray,
    name: str = "policy_match",
    severity: str = "matched",
    seed: int = 42,
) -> InterventionOutput:
    """Thin source channels to match a target hospital's empirical per-variable observation rate.

    For each variable d where source_rates[d] > target_rates[d], retain each observed
    measurement independently with probability target_rates[d] / source_rates[d].
    (Variables sparser in source than target cannot be fabricated and are left unchanged.)
    """
    rng = np.random.default_rng(seed)
    n, t_max, d = masks.shape
    keep_prob = np.ones(d, dtype=np.float32)
    for j in range(d):
        if source_rates[j] > 1e-6 and target_rates[j] < source_rates[j]:
            keep_prob[j] = float(np.clip(target_rates[j] / source_rates[j], 0.0, 1.0))
    u = rng.random((n, t_max, d))
    drop_mask = (masks > 0.5) & (u >= keep_prob[None, None, :])
    m_after = np.where(drop_mask, 0.0, masks)
    return _finalize(
        values, masks, m_after, lengths, name, severity,
        {"mean_keep_prob": float(keep_prob.mean()), "keep_prob": keep_prob.tolist()},
    )


def apply_named_intervention(
    values: np.ndarray,
    values_raw: np.ndarray,
    masks: np.ndarray,
    lengths: np.ndarray,
    var_names: Sequence[str],
    vital_indices: Sequence[int],
    lab_indices: Sequence[int],
    intervention: str,
    severity: str,
    seed: int = 42,
    hour_offsets: Optional[np.ndarray] = None,
) -> InterventionOutput:
    """Dispatch standardized E1 benchmark interventions across severities."""
    if intervention == "baseline":
        return _finalize(values, masks, masks, lengths, "baseline", "none", {})

    if intervention == "thin_vitals":
        factors = {"mild": 1.5, "moderate": 2.5, "severe": 4.0}
        return apply_thin_channels(
            values, masks, lengths, vital_indices, factors[severity], intervention, severity, seed
        )

    if intervention == "thin_labs":
        factors = {"mild": 1.5, "moderate": 2.5, "severe": 4.0}
        return apply_thin_channels(
            values, masks, lengths, lab_indices, factors[severity], intervention, severity, seed
        )

    if intervention == "uniform_thinning":
        rates = {"mild": 0.20, "moderate": 0.45, "severe": 0.70}
        all_idx = list(range(masks.shape[2]))
        factor = 1.0 / (1.0 - rates[severity])
        return apply_thin_channels(
            values, masks, lengths, all_idx, factor, intervention, severity, seed
        )

    if intervention == "temporal_thinning":
        rates = {"mild": 0.30, "moderate": 0.60, "severe": 0.85}
        return apply_temporal_thinning(
            values, masks, lengths, rates[severity], intervention, severity, seed,
            hour_offsets=hour_offsets,
        )

    if intervention == "remove_panel":
        panel_map = {
            "mild": ["coagulation"],
            "moderate": ["blood_gas", "coagulation"],
            "severe": ["blood_gas", "coagulation", "liver"],
        }
        return apply_panel_removal(
            values, masks, lengths, var_names, panel_map[severity], intervention, severity
        )

    if intervention == "delay_labs":
        delays = {"mild": 2, "moderate": 4, "severe": 8}
        return apply_lab_delay(
            values, masks, lengths, lab_indices, delays[severity], intervention, severity
        )

    if intervention == "severity_coupling":
        strengths = {"mild": 0.30, "moderate": 0.60, "severe": 0.90}
        return apply_severity_coupling(
            values, values_raw, masks, lengths, var_names, lab_indices,
            strengths[severity], inverse=False, name=intervention, severity=severity, seed=seed,
        )

    if intervention == "inverse_severity":
        strengths = {"mild": 0.30, "moderate": 0.60, "severe": 0.90}
        return apply_severity_coupling(
            values, values_raw, masks, lengths, var_names, lab_indices,
            strengths[severity], inverse=True, name=intervention, severity=severity, seed=seed,
        )

    if intervention == "hospital_archetype":
        # Composite realistic institutional workflow shifts
        if severity == "mild":
            # Community step-down: 1.5x labs, +2h lab delay
            o1 = apply_thin_channels(values, masks, lengths, lab_indices, 1.5, intervention, severity, seed)
            o2 = apply_lab_delay(o1.values, o1.masks, lengths, lab_indices, 2, intervention, severity)
            return InterventionOutput(
                o2.values, o2.masks, o2.deltas, intervention, severity,
                int(masks.sum()), o2.n_obs_after, {"archetype": "community_hospital"},
            )
        if severity == "moderate":
            # Regional low-staffing: 2.0x vitals, 2.5x labs, drop coagulation, +4h delay
            o1 = apply_thin_channels(values, masks, lengths, vital_indices, 2.0, intervention, severity, seed)
            o2 = apply_thin_channels(o1.values, o1.masks, lengths, lab_indices, 2.5, intervention, severity, seed + 1)
            o3 = apply_panel_removal(o2.values, o2.masks, lengths, var_names, ["coagulation"], intervention, severity)
            o4 = apply_lab_delay(o3.values, o3.masks, lengths, lab_indices, 4, intervention, severity)
            return InterventionOutput(
                o4.values, o4.masks, o4.deltas, intervention, severity,
                int(masks.sum()), o4.n_obs_after, {"archetype": "regional_low_staffing"},
            )
        # severe: Resource-constrained rural
        o1 = apply_thin_channels(values, masks, lengths, vital_indices, 3.0, intervention, severity, seed)
        o2 = apply_thin_channels(o1.values, o1.masks, lengths, lab_indices, 4.0, intervention, severity, seed + 1)
        o3 = apply_panel_removal(
            o2.values, o2.masks, lengths, var_names, ["coagulation", "blood_gas"], intervention, severity
        )
        o4 = apply_lab_delay(o3.values, o3.masks, lengths, lab_indices, 6, intervention, severity)
        return InterventionOutput(
            o4.values, o4.masks, o4.deltas, intervention, severity,
            int(masks.sum()), o4.n_obs_after, {"archetype": "rural_resource_constrained"},
        )

    raise ValueError(f"Unknown intervention: {intervention}")
