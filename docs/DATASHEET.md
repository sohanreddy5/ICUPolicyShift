# Datasheet — ICUPolicyShift Benchmark (CHIL 2027)

## Motivation
Clinical prediction models deployed across ICUs degrade not only from patient case-mix shifts, but from **observation-policy shift**: differences in monitoring cadence, laboratory ordering protocols, off-peak staffing, panel availability, and reporting turnaround times. `ICUPolicyShift` provides a fully reproducible, open-access, zero-credentialing empirical benchmark evaluating robustness, simulation validity, calibration/decision-curve safety, mitigations, and representation shortcuts across real multi-hospital and multi-system ICU cohorts.

## Data Sources & Licenses (No Restricted Data Redistributed)
1. **PhysioNet/CinC Challenge 2012** (*ODC-By 1.0*, open access): 12,000 real adult ICU stays (Sets A, B, C) from MIMIC-II with 48-hour irregular vital/lab time series, 4 ICU types (`CCU`, `CSRU`, `MICU`, `SICU`), and real in-hospital mortality outcomes (`Outcomes-{a,b,c}.txt`).
2. **PhysioNet/CinC Challenge 2019** (*CC BY 4.0*, open access): Hourly ICU time series (34 vitals/labs + 5 static covariates) across two distinct US hospital systems: **Hospital System A (Beth Israel Deaconess Medical Center)** and **Hospital System B (Emory University Hospital)**, labeled for early Sepsis-3 onset (`SepsisLabel` flips to 1 six hours prior to clinical Sepsis-3 onset). Fixed-horizon 24h pre-onset/matched-landmark windows ensure zero length leakage and zero post-onset leakage.
3. **eICU-CRD Demo v2.0.1** (*ODbL 1.0*, open access): Real multi-center ICU stays across 20 US hospitals with periodic/aperiodic vitals, labs, hospital identifiers, and hospital discharge mortality.
4. **MIMIC-IV Clinical Database Demo v2.2** (*ODbL 1.0*, open access): Used strictly for turnkey schema-compatibility verification (100 real patients) so users with approved PhysioNet CITI credentialing can scale seamlessly to full MIMIC-IV and eICU-CRD.

## Compliance & Privacy
All cohorts are de-identified, open-access PhysioNet releases accessed through documented public endpoints (`physionet.org` / `physionet-open.s3.amazonaws.com`) with official `SHA256SUMS.txt` integrity checks where provided. No credentialed or restricted raw EHR data is downloaded, bypassed, or redistributed.
