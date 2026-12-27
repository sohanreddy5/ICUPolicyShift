# Literature Comparison Matrix (Verified Dec 25, 2026)

Every arXiv ID and DOI below was verified live against `export.arxiv.org` and CrossRef on December 25, 2026.

| Work | Venue / ID | Task & Data | Observation-Policy Interventions | Real Multi-Site Simulation Validity | Calibration + DCA Net Benefit | Mitigation Benchmark | Feature Ablation (R1/R2/R3) |
|---|---|---|---|---|---|---|---|
| **Che et al. (2018) GRU-D** | *Sci. Rep.* `10.1038/s41598-018-24271-9` | MIMIC-III, CinC 2012 | No | No | No | Architecture only | Mask/decay only |
| **Agniel et al. (2018)** | *BMJ* `10.1136/bmj.k1479` | Observational EHR | No (descriptive) | No | No | No | Timing vs. value association |
| **Goldstein et al. (2017)** | *JAMIA* `10.1093/jamia/ocw042` | Systematic review | No | No | Calibration reviewed | No | No |
| **Cao et al. (2018) BRITS** | `arXiv:1805.10572` | Imputation (CinC 2012) | No | No | No | Imputation only | No |
| **Du et al. (2023) SAITS** | *ESWA* `10.1016/j.eswa.2023.119619` | Imputation (CinC 2012) | No | No | No | Imputation only | No |
| **van de Water et al. (2023) YAIB** | `arXiv:2306.05109` | Multi-center ICU benchmark | No | Static cross-DB | Partial | No | No |
| **Jeanselme et al. (2025)** | `arXiv:2508.05472` | Survival under clinical presence shift | No systematic multi-axis suite | Single joint architecture focus | Partial | Joint neural architecture | Presence modeling |
| **King et al. (2026)** | `arXiv:2605.03832` | Continual ICU transportability | No | Domain-incremental | No | Continual learning | No |
| **Pike (2026)** | `arXiv:2610.42126` | MIMIC-III → IV / eICU mortality | Restriction experiments (counts/availability) | Cross-DB transfer | No | No | **Yes (R1/R2/R3)** |
| **Ours (`ICUPolicyShift`)** | Target: **CHIL 2027 (PMLR)** | **Open-access CinC 2012 (`n=12,000`), CinC 2019 (`A↔B`), eICU Demo (`20` US hospitals), MIMIC-IV Demo schema check** | **Yes: 9 parameterized axes × 3 severities + empirical `policy_match`** | **Yes: A↔B systems, 4 ICU types, high→low eICU hospitals** | **Yes: ECE, adapt-ECE, Platt slope/CITL, DCA, AURC** | **Yes: Standard, RMA, ObsDropout, GRL across 5–6 models** | **Yes: R1/R2/R3 across 3 families & real A→B** |

## Honest Positioning Notes
- **Pike (2026)** is our closest concurrent preprint (`arXiv:2610.42126`, Oct/Nov 2026). We explicitly credit Pike's R1/R2/R3 nested representation taxonomy and differentiate by adding: (a) a 9-axis causal/parameterized intervention engine including diurnal shift, panel elimination, causal lab delay, acuity coupling/inversion, and composite archetypes; (b) **empirical marginal policy-matching** (`match_empirical_policy`) across **two distinct clinical tasks** (mortality & early sepsis) and **three open-access multi-site cohorts**; (c) **calibration, Platt slope/CITL, Decision Curve Analysis, and selective prediction**; and (d) a head-to-head **mitigation suite** (RMA, ObsDropout, GRL policy-invariant training).
- **Jeanselme et al. (2025)** (`arXiv:2508.05472`) introduced clinical presence shift with a joint neural survival network. We benchmark a fixed strictly-future next-observation-time `DeepJoint` architecture alongside XGBoost, GRU, LSTM, GRU-D, and CT-Transformer under controlled shifts and real external transfers.
