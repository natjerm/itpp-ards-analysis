"""Bayesian analyses (D0-D14 slopes; death hazard ratio)."""
import math
import numpy as np
import pandas as pd
from scipy import stats

from . import config as C


def _z(x):
    x = np.asarray(x, float)
    sd = np.nanstd(x)
    return (x - np.nanmean(x)) / sd if np.isfinite(sd) and sd > 0 else np.full_like(x, np.nan)


def _conjugate(X, y, j):
    """Normal-inverse-gamma conjugate linear model; Student-t marginal of beta_j."""
    p = X.shape[1]
    V0i = np.eye(p) / C.CONJ_PRIOR_SD ** 2
    Vn = np.linalg.inv(V0i + X.T @ X)
    bn = Vn @ (X.T @ y)
    an = C.CONJ_A0 + len(y) / 2
    bnn = C.CONJ_B0 + 0.5 * (y @ y - bn @ np.linalg.inv(Vn) @ bn)
    df = 2 * an
    med = float(bn[j])
    scale = math.sqrt(max(bnn / an * Vn[j, j], 0.0))
    q = stats.t.ppf(0.975, df)
    pr = 1 - stats.t.cdf(-med / scale, df) if med >= 0 else stats.t.cdf(-med / scale, df)
    return {"median": med, "cri_low": med - q * scale, "cri_high": med + q * scale, "pr_direction": float(pr)}


def _group_data(s, outcome):
    d = s[["treatment", outcome]].dropna()
    y = _z(d[outcome])
    g = (d.treatment == "ITPP").to_numpy(float)
    ok = np.isfinite(y)
    return y[ok], g[ok]


def _interaction_data(s, x_col, y_col):
    d = s[["treatment", x_col, y_col]].dropna()
    x, y = _z(d[x_col]), _z(d[y_col])
    g = (d.treatment == "PLACEBO").to_numpy(float)
    ok = np.isfinite(x) & np.isfinite(y)
    return x[ok], y[ok], g[ok]


def outcome_candidates(s):
    excluded = set(C.DEGENERATE_SLOPES) | {"patient_id", "treatment"}
    return [c for c in s.columns if c not in excluded]


def group_screen(s):
    """Stage 1: y ~ arm (ITPP - placebo) for every standardized slope."""
    rows = []
    for v in outcome_candidates(s):
        y, g = _group_data(s, v)
        if len(y) < 6 or len(np.unique(g)) < 2:
            continue
        r = _conjugate(np.column_stack([np.ones(len(y)), g]), y, 1)
        rows.append({"outcome": v, "n": len(y), **r})
    out = pd.DataFrame(rows)
    out["cri_excludes_0"] = (out.cri_low > 0) | (out.cri_high < 0)
    return out.sort_values(["cri_excludes_0", "pr_direction"], ascending=False).reset_index(drop=True)


def interaction_screen(s, outcomes, biomarkers):
    """Stage 2: y ~ x + arm + x*arm for the stage-1 outcomes and every biomarker."""
    rows = []
    for ov in outcomes:
        for bv in biomarkers:
            if bv == ov:
                continue
            x, y, g = _interaction_data(s, bv, ov)
            if len(y) < 6 or len(np.unique(g)) < 2:
                continue
            X = np.column_stack([np.ones(len(y)), x, g, x * g])
            rows.append({"biomarker": bv, "outcome": ov, "n": len(y), **_conjugate(X, y, 3)})
    out = pd.DataFrame(rows)
    out["cri_excludes_0"] = (out.cri_low > 0) | (out.cri_high < 0)
    return out.sort_values(["cri_excludes_0", "pr_direction"], ascending=False).reset_index(drop=True)


# ---------------------------------------------------------------- MCMC
def _summ(draws):
    med = float(np.median(draws))
    pr = float(np.mean(draws > 0)) if med >= 0 else float(np.mean(draws < 0))
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return {"median": med, "cri_low": float(lo), "cri_high": float(hi), "pr_direction": pr}


def _sample(model, seed):
    import pymc as pm
    with model:
        return pm.sample(draws=C.MCMC_DRAWS, tune=C.MCMC_TUNE, chains=C.MCMC_CHAINS,
                         target_accept=C.MCMC_TARGET_ACCEPT, random_seed=seed,
                         progressbar=False, return_inferencedata=True)


def _diag(idata, var):
    import arviz as az
    sm = az.summary(idata, var_names=[var], round_to=None)
    return {"rhat": float(sm["r_hat"].iloc[0]), "ess_bulk": float(sm["ess_bulk"].iloc[0]),
            "divergences": int(idata.sample_stats["diverging"].sum().values)}


def interaction_mcmc(s, pairs):
    import pymc as pm
    rows = []
    for i, (bv, ov) in enumerate(pairs):
        x, y, g = _interaction_data(s, bv, ov)
        with pm.Model() as m:
            b0 = pm.Normal("b0", 0, 2)
            bx = pm.Normal("beta_x", 0, C.MCMC_PRIOR_SD)
            bg = pm.Normal("beta_group", 0, C.MCMC_PRIOR_SD)
            bi = pm.Normal("beta_interaction", 0, C.MCMC_PRIOR_SD)
            sigma = pm.HalfNormal("sigma", 1)
            pm.Normal("y", b0 + bx * x + bg * g + bi * x * g, sigma, observed=y)
        idata = _sample(m, C.SEED + 200 + i)
        post = idata.posterior
        bxd = post["beta_x"].values.ravel()
        bid = post["beta_interaction"].values.ravel()
        r = {"biomarker": bv, "outcome": ov, "n": len(y)}
        r.update({f"itpp_slope_{k}": v for k, v in _summ(bxd).items()})
        r.update({f"placebo_slope_{k}": v for k, v in _summ(bxd + bid).items()})
        r.update(_summ(bid))
        r.update(_diag(idata, "beta_interaction"))
        rows.append(r)
    out = pd.DataFrame(rows)
    if not out.empty:
        out["cri_excludes_0"] = (out.cri_low > 0) | (out.cri_high < 0)
    return out


# ---------------------------------------------------------------- survival
def weibull_ph_loglik(lib, log_lambda, log_k, log_hr, t, event, itpp):
    """Weibull proportional-hazards log-likelihood with right censoring.
    Hazard h(t) = k * lambda * t^(k-1) * exp(log_hr * itpp).
    lib is numpy or pytensor.tensor, so the same expression is used everywhere."""
    k = lib.exp(log_k)
    lin = log_lambda + log_hr * itpp
    log_h = lib.log(k) + lin + (k - 1) * lib.log(t)
    cum_h = lib.exp(lin) * t ** k
    return lib.sum(event * log_h - cum_h)


def survival_data(outcomes):
    """Time to death in days from Day 0; survivors censored at their last
    study day. Day 0 deaths are placed at 0.5 days."""
    t = np.where(outcomes.death_event == 1, outcomes.death_day, outcomes.time_in_study_days).astype(float)
    t = np.maximum(t, 0.5)
    return t, outcomes.death_event.to_numpy(float), (outcomes.treatment == "ITPP").to_numpy(float)


def death_hr_mcmc(outcomes):
    import pymc as pm
    import pytensor.tensor as pt
    t, ev, itpp = survival_data(outcomes)
    with pm.Model() as m:
        log_lambda = pm.Normal("log_lambda", np.log(1 / 14), 2.0)
        log_k = pm.Normal("log_k", 0, 0.5)
        log_hr = pm.Normal("log_hr", 0, C.SURV_LOGHR_PRIOR_SD)
        pm.Potential("loglik", weibull_ph_loglik(pt, log_lambda, log_k, log_hr, t, ev, itpp))
    idata = _sample(m, C.SEED + 300)
    d = np.exp(idata.posterior["log_hr"].values.ravel())
    lo, hi = np.percentile(d, [2.5, 97.5])
    return {"endpoint": "Death", "hr_median": float(np.median(d)), "cri_low": float(lo),
            "cri_high": float(hi), "pr_hr_below_1": float(np.mean(d < 1)),
            "model": "Bayesian Weibull proportional hazards", **_diag(idata, "log_hr")}
