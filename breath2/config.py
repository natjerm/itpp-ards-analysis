"""Study constants and analysis settings for the BREATH2 analysis."""
from pathlib import Path

ARMS = ["ITPP", "PLACEBO"]

WINDOWS = {"D0-D4": (0, 4), "D0-D14": (0, 14)}
# Sensitivity analysis: trajectories starting at Day 1. Day 1 samples and blood
# gases were taken before the first infusion, so Days 0 and 1 are both
# pre-treatment observations.
WINDOWS_FROM_D1 = {"D1-D4": (1, 4), "D1-D14": (1, 14)}
CORRELATION_WINDOW = "D0-D14"
BAYES_WINDOW = "D0-D14"

# One assay per analyte. IL-6 is analysed from the ELISA measurements and
# CXCL8 from the LEGENDplex measurements; the other measurements of the same
# analytes are not used in any analysis.
EXCLUDED_ASSAYS = {"IL6_CBA", "IL6_Legendplex", "CXCL8_CBA"}
EXCLUDED_CLINICAL = {"il6_clinical"}

# Biomarker concentrations are analysed on the ln(1 + x) scale: the multiplex
# and ELISA analytes and the following laboratory inflammatory markers.
LOG_CLINICAL = ["crp_mg_dl", "pct_ng_ml", "ferritin_ng_ml", "fibrinogen_mg_dl"]

# Favourable direction of the participant-level slope (+1 increase, -1 decrease).
FAVOURABLE_DIRECTION = {
    "pao2_fio2": +1, "sofa": -1, "apache_ii": -1, "saps_ii": -1,
    "crp_mg_dl": -1, "pct_ng_ml": -1, "ferritin_ng_ml": -1, "fibrinogen_mg_dl": -1,
    "wbc_10e9_l": -1, "ddimer_ug_ml": -1, "ast_u_l": -1, "alt_u_l": -1, "ldh_u_l": -1,
    "ggtp_u_l": -1, "creatinine_mg_dl": -1, "urea_mg_dl": -1, "troponin_ng_l": -1,
    "ntprobnp_pg_ml": -1, "mechanical_ventilation": -1, "ventilation_hours": -1,
    "catecholamines": -1, "catecholamines_hours": -1, "noradrenaline_dose_mg": -1,
    "adrenaline_dose_mg": -1, "ecmo": -1, "IL6_ELISA": -1,
}

# Clinical variables for which participant-level slopes are derived
# (used for correlation and Bayesian screening).
CLINICAL_SLOPE_VARIABLES = [
    "pao2_fio2", "crp_mg_dl", "pct_ng_ml", "ferritin_ng_ml", "fibrinogen_mg_dl",
    "wbc_10e9_l", "ddimer_ug_ml", "ast_u_l", "alt_u_l", "ldh_u_l", "ggtp_u_l",
    "creatinine_mg_dl", "troponin_ng_l", "ntprobnp_pg_ml", "mechanical_ventilation",
    "ventilation_hours", "catecholamines", "catecholamines_hours",
    "noradrenaline_dose_mg", "adrenaline_dose_mg", "ecmo", "sofa", "apache_ii", "saps_ii",
]
# Cumulative or binary support variables: their slopes are not interpretable
# as trajectories and are not used as correlation or Bayesian outcomes.
DEGENERATE_SLOPES = {"ventilation_hours", "catecholamines_hours",
                     "mechanical_ventilation", "catecholamines", "ecmo"}

# Endpoints reported in the manuscript: (key, label, class, windows).
# IL6_ELISA is the inflammatory endpoint IL-6; CXCL8 is exploratory (two-sided).
REPORTED_ENDPOINTS = [
    ("pao2_fio2", "PaO₂/FiO₂", "Primary", ["D0-D4", "D0-D14"]),
    ("noradrenaline_dose_mg", "Norepinephrine dose", "Secondary", ["D0-D4", "D0-D14"]),
    ("sofa", "SOFA", "Secondary", ["D0-D4", "D0-D14"]),
    ("apache_ii", "APACHE II", "Secondary", ["D0-D4", "D0-D14"]),
    ("saps_ii", "SAPS II", "Secondary", ["D0-D4", "D0-D14"]),
    ("IL6_ELISA", "IL-6", "Secondary inflammatory", ["D0-D4", "D0-D14"]),
    ("crp_mg_dl", "CRP", "Secondary inflammatory", ["D0-D4", "D0-D14"]),
    ("pct_ng_ml", "Procalcitonin", "Secondary inflammatory", ["D0-D4", "D0-D14"]),
    ("ferritin_ng_ml", "Ferritin", "Secondary inflammatory", ["D0-D4", "D0-D14"]),
    ("fibrinogen_mg_dl", "Fibrinogen", "Secondary inflammatory", ["D0-D4", "D0-D14"]),
    ("CXCL8_Legendplex", "CXCL8", "Exploratory biomarker", ["D0-D4", "D0-D14"]),
]
# All reported endpoints re-analysed from Day 1 (sensitivity analysis).
FROM_D1_ENDPOINTS = None   # None = every endpoint in REPORTED_ENDPOINTS
BIOMARKER_ENDPOINTS = {"IL6_ELISA", "CXCL8_Legendplex"}
TWO_SIDED_ENDPOINTS = {"CXCL8_Legendplex"}

UNITS = {
    "pao2_fio2": "mmHg/day", "noradrenaline_dose_mg": "mg/day per day",
    "sofa": "points/day", "apache_ii": "points/day", "saps_ii": "points/day",
    "IL6_ELISA": "ln(1+pg/mL)/day", "crp_mg_dl": "ln(1+mg/dL)/day", "pct_ng_ml": "ln(1+ng/mL)/day",
    "ferritin_ng_ml": "ln(1+ng/mL)/day", "fibrinogen_mg_dl": "ln(1+mg/dL)/day",
    "CXCL8_Legendplex": "ln(1+pg/mL)/day",
}
# Patient-level outcomes added to the correlation screen.
# Exploratory correlation screen (Days 0-14, within each arm): each protocol
# endpoint that can be expressed per participant, plus CXCL8, against the slopes
# of the other biomarkers. Endpoints that cannot be analysed this way (RRT, VV
# ECMO, ICU stay, adrenaline, variables received by every participant) are not
# used. Time to death uses the last study day for the participant who survived.
CORRELATION_ENDPOINTS = ["pao2_fio2", "crp_mg_dl", "pct_ng_ml", "ferritin_ng_ml",
                         "fibrinogen_mg_dl", "IL6_ELISA", "CXCL8_Legendplex", "sofa",
                         "apache_ii", "saps_ii", "noradrenaline_dose_mg"]
CORRELATION_TIME_TO_DEATH = "time_in_study_days"

# Bayesian settings.
CONJ_PRIOR_SD = 2.5
CONJ_A0, CONJ_B0 = 2.0, 1.0
MCMC_PRIOR_SD = 1.5
MCMC_DRAWS, MCMC_TUNE, MCMC_CHAINS, MCMC_TARGET_ACCEPT = 1000, 1000, 4, 0.95
SURV_LOGHR_PRIOR_SD = 1.5
SEED = 20261210

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "output"


# Secondary endpoints summarized as median [IQR] per arm.
SECONDARY_DESCRIPTIVE = [
    ("ICU length of stay (from ICU admission), days", "icu_days_total"),
    ("Mechanical ventilation from Day 0 to the last recorded visit, h", "ventilation_hours_total"),
    ("Catecholamine support from Day 0 to the last recorded visit, h", "catecholamines_hours_total"),
]
# None of these is compared inferentially: ICU stay began before randomization
# and ended in death in nine of ten participants, and the durations of organ
# support are truncated by death. Add a column name here to test it.
SECONDARY_TESTED = set()
