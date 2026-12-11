"""Publication tables."""
import numpy as np
import pandas as pd

from .figures import table_label


def _ci(g, lo, hi, d=2):
    return f"{g:.{d}f} [{lo:.{d}f} to {hi:.{d}f}]"


def _p(p):
    return "–" if pd.isna(p) else f"{p:.4f}"


def endpoints_table(res, classes):
    r = res[res["class"].isin(classes)]
    return pd.DataFrame({
        "Endpoint": r["label"], "Window": r["window"].str.replace("-", "–"),
        "Test": r["test"], "n (ITPP/placebo)": r["n_ITPP"].astype(str) + "/" + r["n_placebo"].astype(str),
        "Unit": r["unit"],
        "Mean slope ITPP": r["mean_slope_ITPP"].map(lambda v: f"{v:.3g}"),
        "Mean slope placebo": r["mean_slope_placebo"].map(lambda v: f"{v:.3g}"),
        "Difference [95% CI]": [_ci(a, b, c, 3) if abs(a) < 10 else _ci(a, b, c, 1)
                                for a, b, c in zip(r["difference"], r["diff_ci95_low"], r["diff_ci95_high"])],
        "Hedges’ g [90% CI]": [_ci(*x) for x in zip(r["g"], r["g_ci90_low"], r["g_ci90_high"])],
        "Hedges’ g [95% CI]": [_ci(*x) for x in zip(r["g"], r["g_ci95_low"], r["g_ci95_high"])],
        "Exact P": r["p_exact"].map(_p), "Westfall–Young P": r["p_westfall_young"].map(_p),
    }).reset_index(drop=True)


def bayes_group_table(conj):
    t = conj[conj.cri_excludes_0].copy()
    return pd.DataFrame({
        "Outcome (D0–D14 slope)": t["outcome"].map(table_label),
        "n": t["n"],
        "Posterior median [95% CrI]": [_ci(*x) for x in zip(t["median"], t["cri_low"], t["cri_high"])],
        "Pr(direction)": t["pr_direction"].map(lambda v: f"{v:.3f}"),
    }).reset_index(drop=True)


def interaction_table(df, mcmc=False):
    t = df[df.cri_excludes_0] if "cri_excludes_0" in df else df
    out = pd.DataFrame({"Interaction": [f"{table_label(b)} × {table_label(o)}"
                                        for b, o in zip(t["biomarker"], t["outcome"])]})
    if mcmc:
        out["ITPP slope [95% CrI]"] = [_ci(*x) for x in zip(t["itpp_slope_median"], t["itpp_slope_cri_low"], t["itpp_slope_cri_high"])]
        out["Placebo slope [95% CrI]"] = [_ci(*x) for x in zip(t["placebo_slope_median"], t["placebo_slope_cri_low"], t["placebo_slope_cri_high"])]
    out["Interaction (placebo − ITPP) [95% CrI]"] = [_ci(*x) for x in zip(t["median"], t["cri_low"], t["cri_high"])]
    out["Pr(direction)"] = t["pr_direction"].map(lambda v: f"{v:.3f}").values
    if mcmc:
        out["R-hat"] = t["rhat"].map(lambda v: f"{v:.3f}").values
        out["Bulk ESS"] = t["ess_bulk"].map(lambda v: f"{v:.0f}").values
        out["Divergences"] = t["divergences"].values
    return out.reset_index(drop=True)


def correlation_table(corr, p_max=0.10):
    t = corr[corr.p_exact < p_max].sort_values(["treatment", "p_exact"])
    return pd.DataFrame({
        "Group": t["treatment"].str.title().str.replace("Itpp", "ITPP"),
        "Biomarker (D0–D14 slope)": t["biomarker"].map(table_label),
        "Clinical variable": [table_label(o) + (" (slope)" if k == "slope" else "")
                              for o, k in zip(t["outcome"], t["outcome_type"])],
        "n": t["n"], "Kendall τb": t["kendall_tau_b"].map(lambda v: f"{v:.3f}"),
        "Exact P": t["p_exact"].map(_p), "BH-FDR q": t["q_bh"].map(_p),
    }).reset_index(drop=True)


def events_table(tte, hr):
    t = tte.copy()
    t["Bayesian HR [95% CrI]"] = ""
    t["Pr(HR<1)"] = ""
    if hr is not None:
        m = (t.Endpoint == "Death") & (t.Group == "ITPP")
        t.loc[m, "Bayesian HR [95% CrI]"] = f"{hr['hr_median']:.2f} [{hr['cri_low']:.2f} to {hr['cri_high']:.2f}]"
        t.loc[m, "Pr(HR<1)"] = f"{hr['pr_hr_below_1']:.3f}"
    return t


def leave_one_out_table(loo):
    return pd.DataFrame({
        "Endpoint": loo["label"], "Window": loo["window"].str.replace("-", "–"),
        "Test": loo["test"],
        "Participant removed": loo["removed"] + " (" + loo["removed_arm"].str.title().str.replace("Itpp", "ITPP") + ")",
        "n (ITPP/placebo)": loo["n_ITPP"].astype(str) + "/" + loo["n_placebo"].astype(str),
        "Unit": loo["unit"],
        "Difference": loo["difference"].map(lambda v: f"{v:.3g}"),
        "Hedges’ g [90% CI]": [_ci(*x) for x in zip(loo["g"], loo["g_ci90_low"], loo["g_ci90_high"])],
        "Exact P": loo["p_exact"].map(_p),
    }).reset_index(drop=True)
