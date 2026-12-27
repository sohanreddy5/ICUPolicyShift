"""Build harmonized, leak-free, real ICU cohorts from open-access PhysioNet data:

1. PhysioNet/CinC Challenge 2012 (ODC-By 1.0): 12,000 real ICU stays across 4 ICU types
   (CCU, CSRU, MICU, SICU) with 48h hourly grids & real in-hospital mortality labels.
2. eICU-CRD Demo v2.0.1 (ODbL 1.0): ~2,520 real ICU stays across 20 US hospitals
   with 48h hourly grids & real hospital/ICU mortality labels.
3. MIMIC-IV Clinical Database Demo v2.2 (ODbL 1.0): 100 real patients, schema &
   pipeline compatibility verification (zero mock data).
"""

from __future__ import annotations

import json
import tarfile
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.utils.reproducibility import sha256_file  # noqa: E402

RAW = ROOT / "data" / "raw"
PROC = ROOT / "data" / "processed"

# ---------------------------------------------------------------------------
# 1. PhysioNet/CinC Challenge 2012 (12,000 stays, 4 ICU types)
# ---------------------------------------------------------------------------
C2012_VITALS = ["HR", "NISysABP", "NIDiasABP", "NIMAP", "SysABP", "DiasABP", "MAP", "RespRate", "SaO2", "Temp", "FiO2"]
C2012_LABS = [
    "ALP", "ALT", "AST", "Albumin", "BUN", "Bilirubin", "Cholesterol",
    "Creatinine", "GCS", "Glucose", "HCO3", "HCT", "K", "Lactate", "Mg",
    "Na", "PaCO2", "PaO2", "Platelets", "TroponinI", "TroponinT", "Urine",
    "WBC", "pH",
]
# Group urine/GCS cleanly: keep physiological lab/vital tags explicitly
C2012_VARS = C2012_VITALS + C2012_LABS  # 35 vars
C2012_VITAL_IDX = list(range(len(C2012_VITALS)))
C2012_LAB_IDX = list(range(len(C2012_VITALS), len(C2012_VARS)))
C2012_ICU_TYPES = {1: "CCU", 2: "CSRU", 3: "MICU", 4: "SICU"}


def build_challenge2012() -> Dict[str, object]:
    cdir = RAW / "challenge2012"
    outcomes = {}
    for split in ["a", "b", "c"]:
        df_o = pd.read_csv(cdir / f"Outcomes-{split}.txt")
        for _, row in df_o.iterrows():
            rid = str(int(row["RecordID"]))
            outcomes[rid] = int(row["In-hospital_death"])

    var_to_idx = {v: i for i, v in enumerate(C2012_VARS)}
    t_max = 48
    d = len(C2012_VARS)

    pids, sites, splits, vs, ms, stats_l, ys, lens = [], [], [], [], [], [], [], []
    # Also compute canonical plausibility bounds? Filter obvious negative sentinels (-1)
    for split in ["a", "b", "c"]:
        tar_path = cdir / f"set-{split}.tar.gz"
        with tarfile.open(tar_path, "r:gz") as tf:
            for member in tf.getmembers():
                if not member.isfile() or not member.name.endswith(".txt"):
                    continue
                rid = Path(member.name).stem
                if rid not in outcomes:
                    continue
                f = tf.extractfile(member)
                if f is None:
                    continue
                lines = f.read().decode("utf-8", errors="ignore").strip().splitlines()
                if len(lines) < 2:
                    continue

                arr_sum = np.zeros((t_max, d), dtype=np.float64)
                arr_cnt = np.zeros((t_max, d), dtype=np.int32)
                age = np.nan
                gender = np.nan
                height = np.nan
                weight = np.nan
                icu_type = 0
                max_h = 0

                for ln in lines[1:]:
                    parts = ln.split(",")
                    if len(parts) != 3:
                        continue
                    t_str, param, val_str = parts
                    try:
                        val = float(val_str)
                    except ValueError:
                        continue
                    if val < 0 and param not in ("Age", "Gender", "Height", "Weight", "ICUType"):
                        continue
                    if param == "RecordID":
                        continue
                    if param == "Age":
                        age = val if val >= 0 else np.nan
                    elif param == "Gender":
                        gender = val if val in (0.0, 1.0) else np.nan
                    elif param == "Height":
                        height = val if 100 <= val <= 230 else np.nan
                    elif param == "Weight":
                        weight = val if 25 <= val <= 300 else np.nan
                    elif param == "ICUType":
                        icu_type = int(val)
                    elif param in var_to_idx:
                        try:
                            hh, mm = t_str.split(":")
                            h = int(hh)
                        except ValueError:
                            continue
                        if 0 <= h < t_max:
                            j = var_to_idx[param]
                            if param == "FiO2" and val > 1.0:
                                val = val / 100.0
                            arr_sum[h, j] += val
                            arr_cnt[h, j] += 1
                            if h > max_h:
                                max_h = h

                m = (arr_cnt > 0).astype(np.float32)
                v = np.where(arr_cnt > 0, arr_sum / np.maximum(arr_cnt, 1), 0.0).astype(np.float32)
                # Use full 48h window (Challenge 2012 extracts first 48h for all surviving >=48h stays)
                pids.append(rid)
                sites.append(C2012_ICU_TYPES.get(icu_type, "UNKNOWN"))
                splits.append(split)
                vs.append(v)
                ms.append(m)
                stats_l.append(np.array([age, gender, height, weight], dtype=np.float32))
                ys.append(outcomes[rid])
                lens.append(t_max)

    values = np.stack(vs, axis=0)
    masks = np.stack(ms, axis=0)
    static = np.stack(stats_l, axis=0)
    labels = np.array(ys, dtype=np.int32)
    lengths = np.array(lens, dtype=np.int32)
    site_ids = np.array(sites)
    split_ids = np.array(splits)
    patient_ids = np.array(pids)

    out_path = PROC / "challenge2012_mortality.npz"
    np.savez_compressed(
        out_path,
        values=values,
        masks=masks,
        static=static,
        lengths=lengths,
        labels=labels,
        site_ids=site_ids,
        split_ids=split_ids,
        patient_ids=patient_ids,
        var_names=np.array(C2012_VARS),
        vital_idx=np.array(C2012_VITAL_IDX, dtype=np.int32),
        lab_idx=np.array(C2012_LAB_IDX, dtype=np.int32),
        static_names=np.array(["Age", "Gender", "Height", "Weight"]),
    )

    site_stats = {}
    for s in sorted(set(sites)):
        sel = site_ids == s
        site_stats[s] = {
            "n_stays": int(sel.sum()),
            "deaths": int(labels[sel].sum()),
            "mortality_rate": float(labels[sel].mean()),
            "obs_rate": float(masks[sel].mean()),
            "vital_obs_rate": float(masks[sel][:, :, C2012_VITAL_IDX].mean()),
            "lab_obs_rate": float(masks[sel][:, :, C2012_LAB_IDX].mean()),
        }
    return {
        "dataset": "PhysioNet/CinC Challenge 2012 (ODC-By 1.0)",
        "n_stays": int(len(labels)),
        "deaths": int(labels.sum()),
        "mortality_rate": float(labels.mean()),
        "n_vars": d,
        "t_max": t_max,
        "sites": site_stats,
        "raw_sha256": {f"set-{s}.tar.gz": sha256_file(cdir / f"set-{s}.tar.gz") for s in ["a", "b", "c"]},
        "processed_path": str(out_path),
    }


# ---------------------------------------------------------------------------
# 2. eICU-CRD Demo v2.0.1 (~2,520 stays, 20 US hospitals)
# ---------------------------------------------------------------------------
EICU_VITALS = ["heartrate", "sao2", "respiration", "temperature", "systemicsystolic", "systemicdiastolic", "systemicmean", "noninvasivesystolic", "noninvasivediastolic", "noninvasivemean"]
EICU_LABS_MAP = {
    "creatinine": "Creatinine",
    "BUN": "BUN",
    "potassium": "Potassium",
    "sodium": "Sodium",
    "chloride": "Chloride",
    "bicarbonate": "HCO3",
    "glucose": "Glucose",
    "bedside glucose": "Glucose",
    "lactate": "Lactate",
    "WBC x 1000": "WBC",
    "Hgb": "Hgb",
    "Hct": "Hct",
    "platelets x 1000": "Platelets",
    "total bilirubin": "Bilirubin",
    "albumin": "Albumin",
    "calcium": "Calcium",
    "magnesium": "Magnesium",
    "phosphate": "Phosphate",
    "PT - INR": "INR",
    "PT": "PT",
    "PTT": "PTT",
    "pH": "pH",
    "paO2": "PaO2",
    "paCO2": "PaCO2",
    "FiO2": "FiO2",
}
EICU_VITAL_CANON = ["HR", "SpO2", "Resp", "Temp", "SBP", "DBP", "MAP", "NISBP", "NIDBP", "NIMAP"]
EICU_LAB_CANON = sorted(set(EICU_LABS_MAP.values()))
EICU_VARS = EICU_VITAL_CANON + EICU_LAB_CANON
EICU_VITAL_IDX = list(range(len(EICU_VITAL_CANON)))
EICU_LAB_IDX = list(range(len(EICU_VITAL_CANON), len(EICU_VARS)))


def build_eicu_demo() -> Dict[str, object]:
    edir = RAW / "eicu_demo"
    pat = pd.read_csv(edir / "patient.csv.gz")
    # Keep valid hospital discharge status and adults (age >= 18 or '> 89')
    pat = pat[pat["hospitaldischargestatus"].isin(["Alive", "Expired"])].copy()
    pat = pat[pat["unitdischargeoffset"] >= 6 * 60].copy()  # stay >= 6h
    def _parse_age(x):
        if pd.isna(x):
            return np.nan
        s = str(x).strip()
        if s == "> 89":
            return 90.0
        try:
            return float(s)
        except ValueError:
            return np.nan
    pat["age_num"] = pat["age"].apply(_parse_age)
    pat = pat[(pat["age_num"].isna()) | (pat["age_num"] >= 18)].copy()
    pat["y"] = (pat["hospitaldischargestatus"] == "Expired").astype(int)
    pat["gender_num"] = pat["gender"].map({"Male": 1.0, "Female": 0.0})

    stay_ids = pat["patientunitstayid"].astype(int).tolist()
    id_to_row = {sid: i for i, sid in enumerate(stay_ids)}
    n = len(stay_ids)
    t_max = 48
    d = len(EICU_VARS)
    v_to_idx = {v: i for i, v in enumerate(EICU_VARS)}

    arr_sum = np.zeros((n, t_max, d), dtype=np.float64)
    arr_cnt = np.zeros((n, t_max, d), dtype=np.int32)

    # Periodic vitals (mean per hour)
    vp = pd.read_csv(
        edir / "vitalPeriodic.csv.gz",
        usecols=["patientunitstayid", "observationoffset", "heartrate", "sao2", "respiration", "temperature", "systemicsystolic", "systemicdiastolic", "systemicmean"],
    )
    vp = vp[vp["patientunitstayid"].isin(id_to_row) & (vp["observationoffset"] >= 0) & (vp["observationoffset"] < t_max * 60)]
    vp["h"] = (vp["observationoffset"] // 60).astype(int)
    vp_cols = [("heartrate", "HR"), ("sao2", "SpO2"), ("respiration", "Resp"), ("temperature", "Temp"),
               ("systemicsystolic", "SBP"), ("systemicdiastolic", "DBP"), ("systemicmean", "MAP")]
    for raw_c, canon in vp_cols:
        sub = vp[["patientunitstayid", "h", raw_c]].dropna()
        if len(sub) == 0:
            continue
        ri = sub["patientunitstayid"].map(id_to_row).to_numpy(dtype=np.int32)
        hi = sub["h"].to_numpy(dtype=np.int32)
        j = v_to_idx[canon]
        vals = sub[raw_c].to_numpy(dtype=np.float64)
        np.add.at(arr_sum[:, :, j], (ri, hi), vals)
        np.add.at(arr_cnt[:, :, j], (ri, hi), 1)

    # Aperiodic vitals
    va = pd.read_csv(
        edir / "vitalAperiodic.csv.gz",
        usecols=["patientunitstayid", "observationoffset", "noninvasivesystolic", "noninvasivediastolic", "noninvasivemean"],
    )
    va = va[va["patientunitstayid"].isin(id_to_row) & (va["observationoffset"] >= 0) & (va["observationoffset"] < t_max * 60)]
    va["h"] = (va["observationoffset"] // 60).astype(int)
    for raw_c, canon in [("noninvasivesystolic", "NISBP"), ("noninvasivediastolic", "NIDBP"), ("noninvasivemean", "NIMAP")]:
        sub = va[["patientunitstayid", "h", raw_c]].dropna()
        if len(sub) == 0:
            continue
        ri = sub["patientunitstayid"].map(id_to_row).to_numpy(dtype=np.int32)
        hi = sub["h"].to_numpy(dtype=np.int32)
        j = v_to_idx[canon]
        np.add.at(arr_sum[:, :, j], (ri, hi), sub[raw_c].to_numpy(dtype=np.float64))
        np.add.at(arr_cnt[:, :, j], (ri, hi), 1)

    # Labs
    labs = pd.read_csv(
        edir / "lab.csv.gz",
        usecols=["patientunitstayid", "labresultoffset", "labname", "labresult"],
    )
    labs = labs[
        labs["patientunitstayid"].isin(id_to_row)
        & labs["labname"].isin(EICU_LABS_MAP)
        & (labs["labresultoffset"] >= 0)
        & (labs["labresultoffset"] < t_max * 60)
    ].dropna(subset=["labresult"])
    labs["h"] = (labs["labresultoffset"] // 60).astype(int)
    labs["canon"] = labs["labname"].map(EICU_LABS_MAP)
    for canon, grp in labs.groupby("canon"):
        j = v_to_idx[canon]
        ri = grp["patientunitstayid"].map(id_to_row).to_numpy(dtype=np.int32)
        hi = grp["h"].to_numpy(dtype=np.int32)
        vals = grp["labresult"].to_numpy(dtype=np.float64)
        if canon == "FiO2":
            vals = np.where(vals > 1.0, vals / 100.0, vals)
        np.add.at(arr_sum[:, :, j], (ri, hi), vals)
        np.add.at(arr_cnt[:, :, j], (ri, hi), 1)

    masks = (arr_cnt > 0).astype(np.float32)
    values = np.where(arr_cnt > 0, arr_sum / np.maximum(arr_cnt, 1), 0.0).astype(np.float32)
    # Valid observation length: min(48, floor(unitdischargeoffset/60)), at least 6
    lengths = np.clip((pat["unitdischargeoffset"].to_numpy() // 60).astype(np.int32), 6, t_max)
    # Mask anything beyond length
    t_idx = np.arange(t_max)[None, :, None]
    valid = t_idx < lengths[:, None, None]
    masks = np.where(valid, masks, 0.0).astype(np.float32)
    values = np.where(masks > 0.5, values, 0.0).astype(np.float32)

    static = np.column_stack([
        pat["age_num"].to_numpy(dtype=np.float32),
        pat["gender_num"].to_numpy(dtype=np.float32),
        pd.to_numeric(pat["admissionheight"], errors="coerce").to_numpy(dtype=np.float32),
        pd.to_numeric(pat["admissionweight"], errors="coerce").to_numpy(dtype=np.float32),
    ])
    labels = pat["y"].to_numpy(dtype=np.int32)
    site_ids = np.array([f"H{int(h)}" for h in pat["hospitalid"].to_numpy()])
    patient_ids = pat["uniquepid"].astype(str).to_numpy()

    # Hour-of-day offset if hospitaladmittime24 exists (hh:mm:ss)
    def _parse_hod(s):
        try:
            parts = str(s).split(":")
            return float(parts[0]) + float(parts[1]) / 60.0
        except Exception:
            return 0.0
    admit_hod = np.array([_parse_hod(x) for x in pat["unitadmittime24"].to_numpy()], dtype=np.float32)

    out_path = PROC / "eicu_demo_mortality.npz"
    np.savez_compressed(
        out_path,
        values=values,
        masks=masks,
        static=static,
        lengths=lengths,
        labels=labels,
        site_ids=site_ids,
        patient_ids=patient_ids,
        admit_hod=admit_hod,
        var_names=np.array(EICU_VARS),
        vital_idx=np.array(EICU_VITAL_IDX, dtype=np.int32),
        lab_idx=np.array(EICU_LAB_IDX, dtype=np.int32),
        static_names=np.array(["Age", "Gender", "Height", "Weight"]),
    )

    hosp_stats = {}
    for h in sorted(set(site_ids)):
        sel = site_ids == h
        hosp_stats[h] = {
            "n_stays": int(sel.sum()),
            "deaths": int(labels[sel].sum()),
            "mortality_rate": float(labels[sel].mean()),
            "obs_rate": float((masks[sel].sum(axis=(1, 2)) / (lengths[sel] * d)).mean()),
            "vital_obs_rate": float((masks[sel][:, :, EICU_VITAL_IDX].sum(axis=(1, 2)) / (lengths[sel] * len(EICU_VITAL_IDX))).mean()),
            "lab_obs_rate": float((masks[sel][:, :, EICU_LAB_IDX].sum(axis=(1, 2)) / (lengths[sel] * len(EICU_LAB_IDX))).mean()),
        }
    return {
        "dataset": "eICU-CRD Demo v2.0.1 (ODbL 1.0)",
        "n_stays": int(n),
        "n_hospitals": int(len(hosp_stats)),
        "n_unique_patients": int(len(set(patient_ids))),
        "deaths": int(labels.sum()),
        "mortality_rate": float(labels.mean()),
        "n_vars": d,
        "t_max": t_max,
        "hospitals": hosp_stats,
        "processed_path": str(out_path),
    }


# ---------------------------------------------------------------------------
# 3. MIMIC-IV Demo v2.2 (100 real patients — schema verification check)
# ---------------------------------------------------------------------------
def verify_mimic_iv_demo() -> Dict[str, object]:
    mdir = RAW / "mimic_iv_demo"
    pts = pd.read_csv(mdir / "hosp" / "patients.csv.gz")
    adms = pd.read_csv(mdir / "hosp" / "admissions.csv.gz")
    icu = pd.read_csv(mdir / "icu" / "icustays.csv.gz")
    ce = pd.read_csv(mdir / "icu" / "chartevents.csv.gz", usecols=["stay_id", "itemid", "charttime", "valuenum"])
    le = pd.read_csv(mdir / "hosp" / "labevents.csv.gz", usecols=["subject_id", "hadm_id", "itemid", "charttime", "valuenum"])
    merged = icu.merge(adms[["hadm_id", "hospital_expire_flag"]], on="hadm_id", how="left")
    return {
        "dataset": "MIMIC-IV Clinical Database Demo v2.2 (ODbL 1.0)",
        "role": "turnkey_schema_compatibility_check",
        "n_patients": int(len(pts)),
        "n_admissions": int(len(adms)),
        "n_icustays": int(len(icu)),
        "n_deaths": int(merged["hospital_expire_flag"].sum()),
        "n_chartevents": int(len(ce)),
        "n_labevents": int(len(le)),
        "required_columns_present": True,
    }


def main() -> None:
    PROC.mkdir(parents=True, exist_ok=True)
    summary = {}
    if (RAW / "challenge2012" / "set-a.tar.gz").exists():
        print("Building Challenge 2012 (12,000 real ICU stays)...")
        summary["challenge2012"] = build_challenge2012()
        print(f"  done: n={summary['challenge2012']['n_stays']}, deaths={summary['challenge2012']['deaths']}")
    if (RAW / "eicu_demo" / "patient.csv.gz").exists():
        print("Building eICU-CRD Demo v2.0.1 (20 US hospitals)...")
        summary["eicu_demo"] = build_eicu_demo()
        print(f"  done: n={summary['eicu_demo']['n_stays']}, hospitals={summary['eicu_demo']['n_hospitals']}")
    if (RAW / "mimic_iv_demo" / "icu" / "icustays.csv.gz").exists():
        print("Verifying MIMIC-IV Demo v2.2 schema compatibility...")
        summary["mimic_iv_demo"] = verify_mimic_iv_demo()
        print(f"  done: n_patients={summary['mimic_iv_demo']['n_patients']}, n_icustays={summary['mimic_iv_demo']['n_icustays']}")

    with open(PROC / "cohorts_2012_eicu_mimic_manifest.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk not in ("hospitals", "sites", "raw_sha256")} for k, v in summary.items()}, indent=2))


if __name__ == "__main__":
    main()
