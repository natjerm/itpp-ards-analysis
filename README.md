# BREATH2 analysis code

Preprocessing, statistical analysis, figures and tables for the BREATH2
randomized trial of myo-inositol trispyrophosphate (ITPP).

## Run

    pip install --upgrade -r requirements.txt
    python run_all.py --input ../data/BREATH2_source_data.csv \
                      --consort ../data/BREATH2_screening_counts.csv --output output

`--skip-mcmc` runs everything except the PyMC models (for a quick check).

## Input

- `--input`: participant-level source data, one row per recorded value
  (`record_type` = clinical, biomarker or adverse_event) with the allocated
  arm in `treatment`. Participants and arms are taken from this file.
- `--consort`: screening counts for Figure 1 (`item,label,n`: assessed,
  passed_screening, screen_failures, not_randomized with reason, received
  per arm). Figure 1 is skipped if this file is not given.

The data are not part of the code.

## Analysis

- ICU length of stay is read from the same input file: `record_type` = clinical,
  `parameter` = `icu_days_total` (CRF end-of-study section; days from ICU admission to discharge or death).
- Participant-level slopes (ordinary least squares on study day) for
  Days 0–4 and Days 0–14; at least two measurements are required.
  Biomarker concentrations (multiplex and ELISA analytes, CRP, procalcitonin,
  ferritin, fibrinogen) are right-skewed and are analysed as ln(1 + x). One assay is used per
  analyte: IL-6 by ELISA and CXCL8 by LEGENDplex.
- ITPP–placebo difference in mean slopes: exact randomization test over all
  allocations of the participants with an available slope (252 for 5 vs 5).
  Primary, secondary and inflammatory endpoints are tested one-sided in the
  favourable direction; CXCL8 two-sided.
- Hedges' g with 90% and 95% confidence intervals obtained by inverting the
  exact test for the mean difference (constant shift) and scaling by J / pooled SD.
- Westfall–Young step-down minP adjustment within each endpoint across the
  two assessment windows, using the participants with slopes in both windows.
- Sensitivity to single participants: for every reported endpoint, the exact
  test (same sidedness) and Hedges' g with each participant removed in turn,
  in both windows (`derived_data/leave_one_out.csv`).
- Sensitivity to the start of the trajectory: Day 1 samples and blood gases
  were taken before the first infusion, so all reported endpoints are
  re-analysed with windows starting at Day 1
  (Days 1–4 and 1–14), same tests and adjustment
  (`derived_data/endpoint_tests_from_D1.csv`).
- Baseline: median [interquartile range]; standardized mean difference
  (ITPP − placebo; pooled SD √((s₁² + s₂²)/2), for proportions
  √((p₁(1−p₁) + p₂(1−p₂))/2)); exact permutation Mann–Whitney test (mid-ranks)
  and Fisher's exact test.
- ICU length of stay and durations of ventilation and catecholamine support:
  median [IQR] without a test (ICU stay began before randomization and ended in
  death in nine of ten participants; organ-support durations are truncated by
  death) (`derived_data/secondary_descriptive.csv`).
- Correlations (exploratory, Days 0–14): Kendall's τb within each arm between
  each protocol endpoint that can be expressed per participant (PaO₂/FiO₂, CRP,
  procalcitonin, ferritin, fibrinogen, IL-6, SOFA, APACHE II, SAPS II,
  norepinephrine dose, time to death) plus CXCL8 and the slopes of the other
  biomarkers; two-sided exact permutation P; Benjamini–Hochberg q across all
  pairs. RRT, VV ECMO, ICU stay, adrenaline and variables received by every
  participant are not used. Reported in the text, not in a figure.
- Bayesian analyses (Days 0–14, standardized slopes): conjugate
  normal–inverse-gamma model (coefficients N(0, 2.5²σ²), σ² ~ Inverse-Gamma(2, 1))
  for the ITPP–placebo difference of every outcome; biomarker × arm
  interaction models for the outcomes whose 95% CrI excludes 0; interactions
  with 95% CrI excluding 0 and Pr(direction) ≥ 0.95 refitted with PyMC/NUTS
  (Normal(0, 1.5) coefficients, HalfNormal(1) residual SD, 4 chains,
  1000 tuning + 1000 draws, target acceptance 0.95). Convergence: rank-normalized
  split R-hat and bulk effective sample size (Vehtari et al. 2021), computed from the
  draws, and the number of divergent transitions.
- Death: Bayesian Weibull proportional-hazards model, log HR ~ Normal(0, 1.5),
  log λ ~ Normal(log(1/14), 2), log k ~ Normal(0, 0.5); survivors censored at
  their last study day. The day of death is the date of death minus the Day 0
  date (see "Day of death and Day 0 date").
- Renal replacement therapy is described relative to Day 0 and the first
  infusion; no hazard ratio is estimated.
- Adverse events: daily records of the same event (same MedDRA term) in the
  same participant are consolidated into one episode, keeping the highest
  grade, severity and relationship code; participant incidence with
  Clopper–Pearson 95% CIs.

## Output

- `output/figures/Figure_1–3` (PNG 600 dpi, PDF; Figure 1 also SVG).
  In Figure 2, colour marks a Westfall–Young adjusted P < 0.05. Figure 3 shows
  the Bayesian analyses (treatment effects, interaction screen, MCMC refits).
- `output/BREATH2_tables.xlsx` and `output/tables/*.csv`: Table 1 and
  Supplementary Tables S1–S3 as numbered in the manuscript, plus result sheets
- `output/derived_data/*.csv` (patient-level and full analysis results)
- `output/software_versions.txt`

### Day of death and Day 0 date

The day of death is the date of death (end date of the fatal adverse event) minus the Day 0
(randomization) date. The Day 0 date is derived from adverse-event records with a single-day
visit label (D0, D+k): start date minus study day. Where no Day 0 date can be derived, the study
day of the fatal record's visit is used; `derived_data/death_days.csv` lists the source per participant.


