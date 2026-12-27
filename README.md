# When Hospitals Measure Differently: An Intervention-Based Benchmark of Observation-Policy Shift in ICU Prediction Models

**Author:** Sohan Reddy Mandala — Independent Researcher, Hyderabad, Telangana, India  
**Contact:** msohanreddy@gmail.com | +91 9392926026 | ORCID: [0009-0009-6296-7536](https://orcid.org/0009-0009-6296-7536)

Zero mock data. Zero placeholder numbers. Every result in this repository is computed from real models trained and evaluated on **44,666 real, de-identified, open-access PhysioNet ICU stays** (+ MIMIC-IV Demo v2.2 schema verification).

## Cohorts & Provenance
| Cohort | License | Task | Real Stays Analyzed | Sites |
|---|---|---|---:|---|
| **PhysioNet/CinC Challenge 2012** | ODC-By 1.0 | In-hospital mortality (48h, 35 vars) | 12,000 (1,707 deaths) | 4 ICU types (CCU, CSRU, MICU, SICU) |
| **PhysioNet/CinC Challenge 2019** | CC BY 4.0 | Early Sepsis-3 (fixed 24h pre-onset, 34 vars) | 30,380 (1,563 pos; 40,336 scanned) | 2 US hospital systems (BIDMC & Emory) |
| **eICU-CRD Demo v2.0.1** | ODbL 1.0 (6/6 SHA-256) | In-hospital mortality (48h, 34 vars) | 2,286 (1,748 pts, 188 deaths) | 186 real US hospitals |
| **MIMIC-IV Demo v2.2** | ODbL 1.0 (7/7 SHA-256) | Schema compatibility check | 100 pts / 140 ICU stays | Turnkey full-scale readiness |

## Verified Headline Findings
- **Labs dominate vitals (E1, CinC 2012):** 4x lab thinning drops AUROC by `+0.049` mean across 6 models vs. `+0.009` for 4x vital thinning. Composite rural archetype drops reach `+0.048` (`XGBoost`) to `+0.085` (`GRU`/`LSTM`), Holm-adjusted DeLong `p ≤ 2.9e-8`.
- **Rank inversion & silent calibration collapse (E1/E3):** Kendall's `τ = 0.20` (`hospital_archetype_severe`) and `0.07` (`severity_coupling_severe`). `GRU-D` ECE triples (`0.027 → 0.089`, slope `0.76 → 0.54`, CITL `+0.10 → -0.81`) and net benefit drops below zero for `p_t ≥ 0.35`. `LSTM` loses 68% of net benefit at `p_t = 0.20` (`0.066 → 0.021`).
- **Simulation validity (E2):** Across `n = 42` real transfer pairs, marginal policy-matching correlates with real drops at `Spearman ρ = 0.58 [0.34, 0.75], p = 5.63e-5`. Within CinC 2019 (`A↔B`), multi-axis composite `hospital_archetype` predicts model fragility at **`ρ = 0.87 [0.58, 0.96], p = 0.0003`** (vs. `ρ = 0.13` for marginal rate matching alone).
- **Mitigations (E4):** `RMA` wins across 5/5 architectures on synthetic thinning (cutting drops `39–53%` for `DeepJoint`, `GRU`, and `CT-Transformer`), while `ObsDrop` yields the cleanest real `BIDMC → Emory` transfer gains (`XGBoost`: `0.740 → 0.749`, `GRU`: `0.702 → 0.711`).
- **Δt overfitting trap (E5):** Dropping explicit inter-observation gap (`Δt`) channels boosts real `BIDMC → Emory` transfer across all 3 families (`XGBoost`: `0.740 → 0.749`, `GRU`: `0.702 → 0.734`, `CT-Transformer`: `0.662 → 0.687`).

## Reproduce
```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python numpy pandas scipy scikit-learn matplotlib seaborn pyyaml tqdm pytest pyarrow torch xgboost
.venv/bin/pytest -v tests
.venv/bin/python scripts/build_cohorts_2012_eicu_mimic.py
.venv/bin/python scripts/download_challenge2019.py 20500 64
.venv/bin/python scripts/run_benchmark.py --seeds 42 43 44 --epochs 18
.venv/bin/python scripts/generate_figures_tables.py
.venv/bin/python scripts/build_overleaf_bundle.py
.venv/bin/python scripts/verify_all.py
```

## Build the Paper PDF (Overleaf)
1. Upload `paper/ICUPOLICYSHIFT_CHIL2027_PMLR_OVERLEAF.zip` to [Overleaf](https://www.overleaf.com/) (**New Project** → **Upload Project**).
2. Compile with `pdfLaTeX` (`main.tex` → `main.pdf`).
3. PMLR/venue fields in `paper/main.tex` are intentionally blank; fill them in (and re-anonymize if submitting to double-blind review) prior to submission.

## Citation
```bibtex
@misc{mandala2026icupolicyshift,
  title  = {When Hospitals Measure Differently: An Intervention-Based Benchmark of Observation-Policy Shift in ICU Prediction Models},
  author = {Mandala, Sohan Reddy},
  year   = {2026},
  url    = {https://github.com/sohanreddy5/ICUPolicyShift},
  note   = {ORCID: 0009-0009-6296-7536}
}
```

## License
[MIT License](LICENSE) (code, benchmark harness, scripts, tests). Copyright (c) 2026 Sohan Reddy Mandala. Raw PhysioNet datasets are governed by their respective open-access licenses (`ODC-By 1.0`, `CC BY 4.0`, `ODbL 1.0`) and are excluded from this repository via `.gitignore`; download them directly using the scripts above.
