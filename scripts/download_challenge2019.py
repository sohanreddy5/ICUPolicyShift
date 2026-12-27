"""Fast keep-alive S3 downloader for PhysioNet/CinC Challenge 2019 (CC BY 4.0).

Uses per-thread persistent ``http.client.HTTPSConnection`` keep-alive sockets
to ``physionet-open.s3.amazonaws.com`` (eliminating per-file TLS handshakes)
to stream ``training_setA`` (BIDMC, 20,336 stays) and ``training_setB``
(Emory, 20,000 stays) directly into a leak-free fixed-horizon (T=24h) cohort.
"""

from __future__ import annotations

import concurrent.futures
import http.client
import json
import sys
import threading
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
import zlib
from pathlib import Path
from typing import List, Tuple

import numpy as np

HOST = "physionet-open.s3.amazonaws.com"
PREFIX_ROOT = "challenge-2019/1.0.0"

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw" / "challenge2019"
PROC_DIR = ROOT / "data" / "processed"

VITALS_2019 = ["HR", "O2Sat", "Temp", "SBP", "MAP", "DBP", "Resp", "EtCO2"]
LABS_2019 = [
    "BaseExcess", "HCO3", "FiO2", "pH", "PaCO2", "SaO2", "AST", "BUN",
    "Alkalinephos", "Calcium", "Chloride", "Creatinine", "Bilirubin_direct",
    "Glucose", "Lactate", "Magnesium", "Phosphate", "Potassium",
    "Bilirubin_total", "TroponinI", "Hct", "Hgb", "PTT", "WBC",
    "Fibrinogen", "Platelets",
]
VARS_2019 = VITALS_2019 + LABS_2019
STATIC_2019 = ["Age", "Gender", "Unit1", "Unit2", "HospAdmTime"]

_tls = threading.local()


def _get_conn() -> http.client.HTTPSConnection:
    conn = getattr(_tls, "conn", None)
    if conn is None:
        conn = http.client.HTTPSConnection(HOST, timeout=20)
        _tls.conn = conn
    return conn


def _reset_conn() -> None:
    conn = getattr(_tls, "conn", None)
    if conn is not None:
        try:
            conn.close()
        except Exception:
            pass
    _tls.conn = None


def list_s3_keys(prefix: str) -> List[str]:
    keys: List[str] = []
    token = None
    while True:
        url = f"https://{HOST}/?list-type=2&prefix={prefix}&max-keys=1000"
        if token:
            url += f"&continuation-token={urllib.parse.quote(token, safe='')}"
        with urllib.request.urlopen(url, timeout=30) as resp:
            xml_bytes = resp.read()
        root = ET.fromstring(xml_bytes)
        ns = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}
        for item in root.findall("s3:Contents", ns):
            k = item.find("s3:Key", ns)
            if k is not None and k.text and k.text.endswith(".psv"):
                keys.append(k.text)
        trunc = root.find("s3:IsTruncated", ns)
        if trunc is not None and trunc.text == "true":
            nt = root.find("s3:NextContinuationToken", ns)
            token = nt.text if nt is not None else None
            if not token:
                break
        else:
            break
    return keys


def fetch_and_parse(args: Tuple[str, str, int]) -> Tuple[str, ...]:
    key, site, t_max = args
    data = None
    for attempt in range(4):
        try:
            conn = _get_conn()
            conn.request("GET", f"/{key}", headers={"Connection": "keep-alive"})
            resp = conn.getresponse()
            body = resp.read()
            if resp.status == 200:
                data = body.decode("utf-8", errors="ignore")
                break
            _reset_conn()
        except Exception:
            _reset_conn()
            time.sleep(0.15 * (attempt + 1))
    if not data:
        return ("err_http",)

    lines = data.strip().splitlines()
    if len(lines) < 2:
        return ("err_empty",)
    header = lines[0].split("|")
    col_idx = {c: i for i, c in enumerate(header)}
    n_rows = len(lines) - 1
    d = len(VARS_2019)
    vals = np.full((n_rows, d), np.nan, dtype=np.float32)
    sepsis = np.zeros(n_rows, dtype=np.int8)
    stat_row = np.full(len(STATIC_2019), np.nan, dtype=np.float32)
    v_cols = [col_idx[v] for v in VARS_2019]
    s_cols = [col_idx[s] for s in STATIC_2019]
    sep_col = col_idx["SepsisLabel"]

    for r_i, line in enumerate(lines[1:]):
        parts = line.split("|")
        if len(parts) < len(header):
            continue
        if r_i == 0:
            for si, sc in enumerate(s_cols):
                txt = parts[sc]
                if txt != "NaN" and txt != "":
                    stat_row[si] = float(txt)
        for j, vc in enumerate(v_cols):
            txt = parts[vc]
            if txt != "NaN" and txt != "":
                vals[r_i, j] = float(txt)
        if parts[sep_col] == "1":
            sepsis[r_i] = 1

    pid = Path(key).stem
    pos_hits = np.where(sepsis == 1)[0]
    if len(pos_hits) > 0:
        onset = int(pos_hits[0])
        if onset < t_max:
            return ("skip_short_pos",)
        label = 1
        win = vals[onset - t_max : onset]
    else:
        onset = -1
        if n_rows < t_max:
            return ("skip_short_neg",)
        label = 0
        hi = min(n_rows, 72)
        h_off = zlib.crc32(pid.encode("utf-8")) % max(1, hi - t_max + 1)
        end = t_max + h_off
        win = vals[end - t_max : end]

    finite = np.isfinite(win)
    out_v = np.where(finite, win, 0.0).astype(np.float32)
    out_m = finite.astype(np.float32)
    return ("ok", pid, site, out_v, out_m, stat_row, t_max, label, onset)


def main() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    PROC_DIR.mkdir(parents=True, exist_ok=True)
    for meta in ["LICENSE.txt", "SHA256SUMS.txt"]:
        dst = RAW_DIR / meta
        if not dst.exists():
            urllib.request.urlretrieve(f"https://{HOST}/{PREFIX_ROOT}/{meta}", dst)

    max_per_site = int(sys.argv[1]) if len(sys.argv) > 1 else 20500
    workers = int(sys.argv[2]) if len(sys.argv) > 2 else 64
    t_max = 24
    t0 = time.time()

    all_tasks: List[Tuple[str, str, int]] = []
    manifest = {}
    for folder, site in [("training_setA", "hospital_A_BIDMC"), ("training_setB", "hospital_B_Emory")]:
        keys = sorted(list_s3_keys(f"{PREFIX_ROOT}/training/{folder}/"))
        print(f"Found {len(keys)} PSV files in {folder} ({site})", flush=True)
        manifest[site] = {"total_available": len(keys)}
        if 0 < max_per_site < len(keys):
            idx = np.linspace(0, len(keys) - 1, max_per_site, dtype=int)
            keys = [keys[i] for i in idx]
        manifest[site]["requested"] = len(keys)
        all_tasks.extend((k, site, t_max) for k in keys)

    print(f"Keep-alive streaming {len(all_tasks)} real ICU stays ({workers} threads)...", flush=True)
    pids, sites, vs, ms, stats_l, lens, labels, onsets = [], [], [], [], [], [], [], []
    counts = {"ok": 0, "skip_short_pos": 0, "skip_short_neg": 0, "err_http": 0, "err_empty": 0}
    done = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        for res in ex.map(fetch_and_parse, all_tasks, chunksize=32):
            done += 1
            tag = res[0]
            counts[tag] = counts.get(tag, 0) + 1
            if tag == "ok":
                _, pid, site, v, m, st, L, lab, ons = res
                pids.append(pid)
                sites.append(site)
                vs.append(v)
                ms.append(m)
                stats_l.append(st)
                lens.append(L)
                labels.append(lab)
                onsets.append(ons)
            if done % 4000 == 0 or done == len(all_tasks):
                rate = done / max(time.time() - t0, 1e-3)
                print(f"  {done}/{len(all_tasks)} ({rate:.1f}/s) | ok={counts['ok']} short_pos={counts['skip_short_pos']} short_neg={counts['skip_short_neg']} err={counts['err_http']} | {time.time()-t0:.1f}s", flush=True)

    values = np.stack(vs, axis=0)
    masks = np.stack(ms, axis=0)
    static = np.stack(stats_l, axis=0)
    lengths = np.array(lens, dtype=np.int32)
    y = np.array(labels, dtype=np.int32)
    onset_hours = np.array(onsets, dtype=np.int32)
    site_ids = np.array(sites)
    patient_ids = np.array(pids)
    vital_idx = np.arange(len(VITALS_2019), dtype=np.int32)
    lab_idx = np.arange(len(VITALS_2019), len(VARS_2019), dtype=np.int32)

    out_path = PROC_DIR / "challenge2019_sepsis.npz"
    np.savez_compressed(
        out_path,
        values=values, masks=masks, static=static, lengths=lengths,
        labels=y, onset_hours=onset_hours, site_ids=site_ids, patient_ids=patient_ids,
        var_names=np.array(VARS_2019), vital_idx=vital_idx, lab_idx=lab_idx,
        static_names=np.array(STATIC_2019),
    )

    summary = {
        "dataset": "PhysioNet/CinC Challenge 2019 (CC BY 4.0)",
        "total_kept": int(len(y)),
        "sepsis_positive": int(y.sum()),
        "sepsis_prevalence": float(y.mean()),
        "t_max": t_max,
        "n_vars": len(VARS_2019),
        "elapsed_sec": round(time.time() - t0, 1),
        "counts": counts,
        "sites": {},
        "manifest": manifest,
    }
    for s in sorted(set(sites)):
        sel = site_ids == s
        summary["sites"][s] = {
            "n_stays": int(sel.sum()),
            "sepsis_pos": int(y[sel].sum()),
            "prevalence": float(y[sel].mean()),
            "mean_obs_rate": float(masks[sel].mean()),
        }
    with open(PROC_DIR / "challenge2019_manifest.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
