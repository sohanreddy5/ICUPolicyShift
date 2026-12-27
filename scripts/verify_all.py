"""End-to-end verification audit for ICUPolicyShift (CHIL 2027)."""

from __future__ import annotations

import json
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    checks = []

    # 1. Pytest unit tests
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", "tests"], cwd=ROOT, capture_output=True, text=True)
    ok = r.returncode == 0
    checks.append(("pytest", ok, r.stdout.strip().splitlines()[-1] if r.stdout.strip() else r.stderr.strip()))

    # 2. Processed real cohorts exist and are non-trivial
    for fn, min_n in [("challenge2012_mortality.npz", 10000), ("challenge2019_sepsis.npz", 15000), ("eicu_demo_mortality.npz", 1500)]:
        p = ROOT / "data" / "processed" / fn
        if p.exists():
            import numpy as np
            z = np.load(p, allow_pickle=True)
            n = int(len(z["labels"]))
            checks.append((fn, n >= min_n, f"n={n}, size={p.stat().st_size // 1024} KB"))
        else:
            checks.append((fn, False, "MISSING"))

    # 3. Result JSONs exist & contain zero mock markers
    for fn in ["E0_profiles.json", "E1_c2012_policy_shift.json", "E2_real_transfer_validation.json", "E3_c2012_calibration_dca.json", "E4_mitigations.json", "E5_ablation.json", "audit_provenance.json"]:
        p = ROOT / "results" / fn
        if p.exists():
            txt = p.read_text(encoding="utf-8")
            obj = json.loads(txt)
            if fn == "audit_provenance.json":
                no_mock = obj.get("zero_mock_data") is True
            else:
                no_mock = "generate_mock" not in txt.lower() and '"mock": true' not in txt.lower() and "mock" not in txt.lower()
            checks.append((fn, no_mock and len(obj) > 0, f"{p.stat().st_size // 1024} KB, no_mock={no_mock}"))
        else:
            checks.append((fn, False, "MISSING"))

    # 4. Overleaf ZIP integrity
    zp = ROOT / "paper" / "ICUPOLICYSHIFT_CHIL2027_PMLR_OVERLEAF.zip"
    if zp.exists():
        with zipfile.ZipFile(zp) as zf:
            names = zf.namelist()
            ok_z = "main.tex" in names and "references.bib" in names and len(names) == 10
            checks.append(("overleaf_zip", ok_z, f"{zp.stat().st_size // 1024} KB, files={len(names)}"))
    else:
        checks.append(("overleaf_zip", False, "MISSING"))

    all_ok = True
    for name, ok, detail in checks:
        status = "PASS" if ok else "FAIL"
        print(f"[{status}] {name}: {detail}")
        if not ok:
            all_ok = False
    if not all_ok:
        sys.exit(1)
    print("\nALL ICUPOLICYSHIFT AUDIT CHECKS PASSED!")


if __name__ == "__main__":
    main()
