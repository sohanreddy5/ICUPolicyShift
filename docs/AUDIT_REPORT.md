# ICUPolicyShift — Verification & Audit Report (CHIL 2027)

**Target Venue:** CHIL 2027 (8th Annual Conference on Health, Inference, and Learning, PMLR)  
**Key Dates:** OpenReview profile **Jan 15, 2027** · Full Paper **Feb 3, 2027** · Notification **Apr 12, 2027** · Conference **Jun 28–30, 2027** (Chicago, IL, USA)  
**Format:** `\documentclass[pmlr,twocolumn,10pt]{jmlr}` (8–10 main pages + unlimited refs/appendix, double-blind)

---

## 1. Real-Data Integrity (Replaced Legacy Mock Scaffold)
During the initial audit of the legacy `icu-policy-shift` scratch repository, `E1`–`E5` in `src/evaluation/experiments.py` were found to invoke `generate_mock_predictions` and hardcoded drop tables rather than training models on real EHR data. This Desktop release replaces the entire pipeline with **real, open-access, license-compliant PhysioNet cohorts**:

- **PhysioNet/CinC Challenge 2012 (`ODC-By 1.0`):** `12,000` real ICU stays (`1,707` deaths, `14.2%`), 35 vars × 48h, 4 ICU types (`CCU`, `CSRU`, `MICU`, `SICU`).
- **PhysioNet/CinC Challenge 2019 (`CC BY 4.0`):** All `40,336` PSV files streamed from AWS S3 (`err_http=0`); `30,380` leak-free fixed-horizon (`T=24h`) stays kept (`15,645` BIDMC, `14,735` Emory; `1,563` Sepsis-3 positive; `1,369` onset `<24h` and `8,587` stays `<24h` excluded).
- **eICU-CRD Demo v2.0.1 (`ODbL 1.0`):** `6/6` SHA-256 verified; `2,286` adult stays (`1,748` unique patients, `188` deaths) across `186` real US hospitals (patient-disjoint `StratifiedGroupKFold`).
- **MIMIC-IV Demo v2.2 (`ODbL 1.0`):** `7/7` SHA-256 verified; `100` patients, `275` admissions, `140` ICU stays, `668,862` chartevents (schema check).

---

## 2. Bugs Fixed & Unit-Tested (`tests/test_pipeline.py`)
1. `DeepJoint`: Fixed current-mask target leakage (strictly future next-observation time $t' > t$, vectorized).
2. `CT-Transformer`: Fixed positional encoding (exact elapsed hours `0..T-1`, replacing `mean_delta.cumsum()`).
3. `GRU-D`: Fixed `x_last` initialization (training empirical mean rather than zeros).
4. `FoldScaler`: Fixed single-value static-feature edge case + guaranteed observed-only train-fold standardization.
5. `LabDelay`: Causal array shift truncating results past `lengths[i]`.
6. `Schema drift`: Fixed legacy comment claiming 25 labs / 33 vars (actual lists varied by dataset; now canonical per-cohort metadata stored inside `.npz`).
7. `eICU` hospital ranking: Ranked all `186` hospitals rather than dropping hospitals with `<20` stays.

---

## 3. Pre-Submission Manual Checks Before Feb 3, 2027
1. **OpenReview profile:** Ensure all co-authors have complete OpenReview profiles before **Jan 15, 2027**.
2. **Overleaf compile:** Upload `paper/ICUPOLICYSHIFT_CHIL2027_PMLR_OVERLEAF.zip` to the official **CHIL 2027 PMLR / Overleaf** template (`jmlr.cls` + `jmlrutils.sty` + `jmlr2e.sty` from the CHIL template), compile with `pdfLaTeX`, and confirm **8–10 main pages** (unlimited refs/appendix) with zero warnings or overfull boxes.
3. **Anonymous code link:** Host `anonymized_code/` on an anonymous repo service (e.g., Anonymous GitHub) if linking supplementary code in OpenReview.
4. **(Optional) Full-scale MIMIC-IV / eICU-CRD:** Once PhysioNet CITI credentialing is approved, scale the same extractor/benchmark harness to full MIMIC-IV (~70k stays) and full eICU-CRD (~200k stays) for camera-ready / journal extension.
