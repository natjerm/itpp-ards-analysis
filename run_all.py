"""BREATH2: preprocessing, analysis, figures and tables.

Usage:
    python run_all.py --input BREATH2_source_data.csv --consort BREATH2_screening_counts.csv
                      [--output output] [--skip-mcmc]
"""
import argparse
import platform
from pathlib import Path

import numpy as np
import pandas as pd

from breath2 import config as C
from breath2 import preprocessing as P
from breath2 import analysis as A
from breath2 import bayes as B
from breath2 import figures as F
from breath2 import tables as T


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="participant-level source data (CSV)")
    ap.add_argument("--consort", help="screening counts for Figure 1 (CSV: item,label,n); "
                                      "Figure 1 is skipped if not given")
    ap.add_argument("--output", default=str(C.DEFAULT_OUTPUT))
    ap.add_argument("--skip-mcmc", action="store_true", help="run everything except the PyMC models")
    args = ap.parse_args()
    out = Path(args.output)
    for sub in ("figures", "tables", "derived_data"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    D, TB, FG = out / "derived_data", out / "tables", out / "figures"

    # ---------------- preprocessing
    src = P.load_source(args.input)
    cw = P.clinical_wide(src)
    bw = P.biomarker_wide(src)
    slopes = A.all_slopes(cw, bw)                       # main analysis: biomarkers on ln(1+x)
    slopes_raw = A.all_slopes(cw, bw, log_scale=False)  # sensitivity: original scale
    outcomes = P.patient_outcomes(cw, P.adverse_events(src))
    rrt = P.rrt_status(src)
    base = P.baseline_data(src, bw)
    ae = P.adverse_events(src)
    cw.to_csv(D / "clinical_wide.csv", index=False)
    bw.to_csv(D / "biomarker_wide.csv", index=False)
    for w, s in slopes.items():
        s.to_csv(D / f"slopes_{w}.csv", index=False)
    outcomes.to_csv(D / "patient_outcomes.csv", index=False)
    base.to_csv(D / "baseline_patient_level.csv", index=False)

    # ---------------- frequentist analyses
    res = A.endpoint_tests(slopes)
    res.to_csv(D / "endpoint_tests.csv", index=False)
    loo = A.leave_one_out(slopes, res)
    loo.to_csv(D / "leave_one_out.csv", index=False)
    res_raw = A.endpoint_tests(slopes_raw, units=C.UNITS_RAW)
    res_raw = res_raw[res_raw.endpoint.isin(C.UNITS_RAW)]
    res_raw.to_csv(D / "endpoint_tests_original_scale.csv", index=False)
    slopes_d1 = A.all_slopes(cw, bw, windows=C.WINDOWS_FROM_D1)   # sensitivity: from Day 1
    res_d1 = A.endpoint_tests(slopes_d1, endpoints=C.FROM_D1_ENDPOINTS, windows=C.WINDOWS_FROM_D1)
    res_d1.to_csv(D / "endpoint_tests_from_D1.csv", index=False)
    table1 = A.baseline_table(base)
    corr = A.correlation_screen(slopes[C.CORRELATION_WINDOW], outcomes)
    corr.to_csv(D / "correlation_screen_D0-D14.csv", index=False)
    s_tab, s_rel, s_cnt, s_ep = A.safety(ae)
    s_ep.to_csv(D / "safety_episodes.csv", index=False)
    tte, rrt_tab = A.events_summary(outcomes, rrt, cw)

    # ---------------- Bayesian analyses
    sb = slopes[C.BAYES_WINDOW]
    g_conj = B.group_screen(sb)
    selected = g_conj.loc[g_conj.cri_excludes_0, "outcome"].tolist()
    biomarkers = [c for c in sb.columns if c not in C.CLINICAL_SLOPE_VARIABLES
                  and c not in ("patient_id", "treatment")]
    i_conj = B.interaction_screen(sb, selected, biomarkers)
    g_conj.to_csv(D / "bayes_group_screen.csv", index=False)
    i_conj.to_csv(D / "bayes_interaction_screen.csv", index=False)
    if args.skip_mcmc:
        i_mcmc = pd.DataFrame(columns=["outcome", "biomarker", "median", "cri_low", "cri_high"])
        hr = None
    else:
        signal = i_conj[i_conj.cri_excludes_0 & (i_conj.pr_direction >= 0.95)]
        i_mcmc = B.interaction_mcmc(sb, list(zip(signal.biomarker, signal.outcome)))
        hr = B.death_hr_mcmc(outcomes)
        i_mcmc.to_csv(D / "bayes_interaction_mcmc.csv", index=False)
        pd.DataFrame([hr]).to_csv(D / "bayes_death_hr.csv", index=False)

    # ---------------- figures
    if args.consort:
        consort = pd.read_csv(args.consort, encoding="utf-8-sig")
        arms = {}
        for arm in C.ARMS:
            o = outcomes[outcomes.treatment == arm]
            prim = slopes["D0-D4"]
            arms[arm] = {"allocated": len(o),
                         "completed": int(((o.death_event == 0) & (o.time_in_study_days >= 14)).sum()),
                         "died": int((o.death_event == 1).sum()),
                         "analysed": int(prim.loc[prim.treatment == arm, "pao2_fio2"].notna().sum())}
        F.make_figure_1(consort, arms, FG / "Figure_1")

    def forest_rows(classes):
        r = res[res["class"].isin(classes)]
        return pd.DataFrame({"endpoint": r["label"], "window": r["window"].str.replace("-", "–"),
                             "effect": r["g"], "low": r["g_ci95_low"], "high": r["g_ci95_high"],
                             "low90": r["g_ci90_low"], "high90": r["g_ci90_high"],
                             "p_WY": r["p_westfall_young"]}).reset_index(drop=True)

    a_df = forest_rows(["Primary", "Secondary"])
    b_df = forest_rows(["Secondary inflammatory", "Exploratory biomarker"])
    order = ["IL-6", "CXCL8", "Procalcitonin", "Ferritin", "CRP", "Fibrinogen"]
    b_df = b_df.assign(_o=b_df.endpoint.map(order.index)).sort_values(["_o", "window"]).drop(columns="_o")
    rdays = P.rrt_days(src)
    pts = outcomes.merge(rrt, on=["patient_id", "treatment"])
    pts = pd.DataFrame({
        "arm": pts.treatment.map({"ITPP": "ITPP", "PLACEBO": "Placebo"}),
        "end_day": np.where(pts.death_event == 1, pts.death_day, pts.time_in_study_days),
        "died": pts.death_event == 1,
        "rrt_days": pts.patient_id.map(rdays),
        "rrt_before_day1": pts.rrt_status.isin(["Ongoing before Day 0",
                                                "Initiated on Day 0, before the first infusion"]),
        "rrt_start_day": pts.rrt_start_day,
    })
    # Main version: colour when the 90% CI excludes zero.
    F.make_figure_2(a_df, b_df, pts, hr, FG / "Figure_2", colour_rule="ci90")
    # Alternative version: colour when the Westfall-Young adjusted P < 0.05.
    F.make_figure_2(a_df, b_df, pts, hr, FG / "Figure_2_alt_WY", colour_rule="wy")
    F.make_figure_3(corr, g_conj[g_conj.cri_excludes_0], i_conj[i_conj.cri_excludes_0],
                    i_mcmc[i_mcmc.cri_excludes_0] if "cri_excludes_0" in i_mcmc else i_mcmc,
                    FG / "Figure_3")

    # ---------------- tables
    sheets = {
        "Table 1": table1,
        "Table S1 safety": s_tab,
        "S1 related events": s_rel,
        "S1 record counts": s_cnt,
        "Table S2 clinical": T.endpoints_table(res, ["Primary", "Secondary"]),
        "Table S3 inflammatory": T.endpoints_table(res, ["Secondary inflammatory", "Exploratory biomarker"]),
        "Table S4 events": T.events_table(tte, hr),
        "S4 RRT": rrt_tab,
        "Table S5 Bayes group": T.bayes_group_table(g_conj),
        "Table S6 interaction screen": T.interaction_table(i_conj),
        "Table S7 interaction MCMC": T.interaction_table(i_mcmc, mcmc=True) if len(i_mcmc) else pd.DataFrame(),
        "Table S8 correlations": T.correlation_table(corr),
        "Table S9 original scale": T.endpoints_table(res_raw, ["Secondary inflammatory", "Exploratory biomarker"]),
        "Table S10 leave-one-out": T.leave_one_out_table(loo),
    }
    with pd.ExcelWriter(out / "BREATH2_tables.xlsx", engine="openpyxl") as xw:
        for name, df in sheets.items():
            df.to_excel(xw, sheet_name=name[:31], index=False)
            df.to_csv(TB / (name.replace(" ", "_") + ".csv"), index=False, encoding="utf-8-sig")

    versions = {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__}
    try:
        import pymc, arviz
        versions.update(pymc=pymc.__version__, arviz=arviz.__version__)
    except ImportError:
        pass
    (out / "software_versions.txt").write_text("\n".join(f"{k} {v}" for k, v in versions.items()) + "\n")
    print(f"Done. Results in {out.resolve()}")


if __name__ == "__main__":
    main()
