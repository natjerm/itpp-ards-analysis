"""Exact randomization tests, effect sizes and multiplicity adjustment."""
from itertools import combinations, permutations
import numpy as np
import pandas as pd
from scipy import special, stats

TOL = 1e-12


def _split(values, groups):
    d = pd.DataFrame({"v": pd.to_numeric(pd.Series(values).reset_index(drop=True), errors="coerce"),
                      "g": pd.Series(groups).reset_index(drop=True)}).dropna()
    d = d[d.g.isin(["ITPP", "PLACEBO"])]
    return d.v.to_numpy(float), d.g.to_numpy(str)


def permutation_distribution(values, groups):
    """Observed ITPP-minus-placebo mean difference and its exact distribution
    over all allocations of the participants with available values."""
    x, g = _split(values, groups)
    n1 = int((g == "ITPP").sum())
    if n1 < 2 or len(x) - n1 < 2:
        return np.nan, np.array([]), n1, len(x) - n1
    obs = x[g == "ITPP"].mean() - x[g == "PLACEBO"].mean()
    dist = []
    for idx in combinations(range(len(x)), n1):
        m = np.zeros(len(x), bool)
        m[list(idx)] = True
        dist.append(x[m].mean() - x[~m].mean())
    return float(obs), np.asarray(dist), n1, len(x) - n1


def exact_p(obs, dist, alternative, direction=1):
    if dist.size == 0 or not np.isfinite(obs):
        return np.nan
    if alternative == "two-sided":
        return float(np.mean(np.abs(dist) >= abs(obs) - TOL))
    if direction >= 0:
        return float(np.mean(dist >= obs - TOL))
    return float(np.mean(dist <= obs + TOL))


def mean_diff_ci(a, b, confidence=0.95, alternative="two-sided", direction=1):
    """Confidence interval for the mean difference by inversion of the exact
    randomization test under a constant additive shift."""
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    n1, n2 = len(a), len(b)
    if n1 < 2 or n2 < 2:
        return np.nan, np.nan
    n = n1 + n2
    observed = a.mean() - b.mean()
    x0 = np.r_[a, b]
    base, coef = [], []
    for idx in combinations(range(n), n1):
        m = np.zeros(n, bool)
        m[list(idx)] = True
        base.append(x0[m].mean() - x0[~m].mean())
        k = int(m[:n1].sum())
        coef.append(-k / n1 + (n1 - k) / n2)
    base, coef = np.asarray(base), np.asarray(coef)
    alpha = 1 - confidence

    def pval(delta, alt):
        o = observed - delta
        ps = base + coef * delta
        if alt == "two-sided":
            return np.mean(np.abs(ps) >= abs(o) - TOL)
        if alt == "greater":
            return np.mean(ps >= o - TOL)
        return np.mean(ps <= o + TOL)

    def roots(alt):
        r = [observed]
        for bs, c in zip(base, coef):
            if abs(c + 1) > 1e-14:
                r.append((observed - bs) / (c + 1))
            if alt == "two-sided" and abs(c - 1) > 1e-14:
                r.append((-observed - bs) / (c - 1))
        r = np.unique(np.asarray(r, float))
        return np.sort(r[np.isfinite(r)])

    def accepted(alt):
        r = roots(alt)
        scale = max(float(np.std(x0, ddof=1)), 1.0)
        bounds = np.r_[r[0] - 100 * scale - 1, r, r[-1] + 100 * scale + 1]
        acc = [(lo, hi) for lo, hi in zip(bounds[:-1], bounds[1:])
               if pval((lo + hi) / 2, alt) + TOL >= alpha]
        acc += [(x, x) for x in r if pval(x, alt) + TOL >= alpha]
        if not acc:
            return np.nan, np.nan
        return float(min(x[0] for x in acc)), float(max(x[1] for x in acc))

    if alternative == "two-sided":
        return accepted("two-sided")
    # One-sided interval in the hypothesized direction (not the observed one).
    if direction >= 0:
        return accepted("greater")[0], np.inf
    return -np.inf, accepted("less")[1]


def hedges_g(a, b, direction=1):
    """Hedges' g (ITPP minus placebo) with exact randomization-based CIs.
    CIs are those of the mean difference scaled by J / pooled SD."""
    a = np.asarray(pd.Series(a).dropna(), float)
    b = np.asarray(pd.Series(b).dropna(), float)
    out = dict(g=np.nan, g_ci90_low=np.nan, g_ci90_high=np.nan,
               g_ci95_low=np.nan, g_ci95_high=np.nan,
               g_one_sided95_low=np.nan, g_one_sided95_high=np.nan,
               diff_ci95_low=np.nan, diff_ci95_high=np.nan)
    n1, n2 = len(a), len(b)
    if n1 < 2 or n2 < 2:
        return out
    df = n1 + n2 - 2
    sd = np.sqrt(((n1 - 1) * a.var(ddof=1) + (n2 - 1) * b.var(ddof=1)) / df)
    if not np.isfinite(sd) or sd <= 0:
        return out
    J = float(np.exp(special.gammaln(df / 2) - 0.5 * np.log(df / 2) - special.gammaln((df - 1) / 2)))
    s = J / sd
    l95, h95 = mean_diff_ci(a, b, 0.95, "two-sided")
    l90, h90 = mean_diff_ci(a, b, 0.90, "two-sided")
    l1, h1 = mean_diff_ci(a, b, 0.95, "one-sided", direction)
    out.update(g=J * (a.mean() - b.mean()) / sd,
               g_ci90_low=l90 * s, g_ci90_high=h90 * s,
               g_ci95_low=l95 * s, g_ci95_high=h95 * s,
               g_one_sided95_low=l1 * s, g_one_sided95_high=h1 * s,
               diff_ci95_low=l95, diff_ci95_high=h95)
    return out


def westfall_young(hypotheses, alternative):
    """Westfall-Young step-down minP adjustment for a family of hypotheses.
    hypotheses: list of (values Series indexed by patient, groups Series, direction).
    The joint randomization distribution uses the participants with values
    for every hypothesis in the family."""
    common = None
    for v, g, _ in hypotheses:
        idx = v.dropna().index
        common = idx if common is None else common.intersection(idx)
    usable = []
    for j, (v, g, direction) in enumerate(hypotheses):
        obs, dist, _, _ = permutation_distribution(v.loc[common], g.loc[common])
        if dist.size == 0:
            continue
        sign = 1.0 if (alternative == "two-sided" or direction >= 0) else -1.0
        z = np.abs(dist) if alternative == "two-sided" else sign * dist
        zo = abs(obs) if alternative == "two-sided" else sign * obs
        pvec = np.array([np.mean(z >= zz - TOL) for zz in z])
        usable.append((j, float(np.mean(z >= zo - TOL)), pvec))
    order = sorted(usable, key=lambda t: t[1])
    adj, running = {}, 0.0
    for pos, (j, p, _) in enumerate(order):
        minp = np.min(np.column_stack([t[2] for t in order[pos:]]), axis=1)
        running = max(running, float(np.mean(minp <= p + TOL)))
        adj[j] = min(running, 1.0)
    return adj, len(common)


def bh(p):
    p = np.asarray(p, float)
    q = np.full_like(p, np.nan)
    ok = np.isfinite(p)
    if ok.sum():
        pv = p[ok]
        o = np.argsort(pv)
        r = pv[o] * len(pv) / np.arange(1, len(pv) + 1)
        r = np.minimum.accumulate(r[::-1])[::-1]
        out = np.empty_like(pv)
        out[o] = np.minimum(r, 1)
        q[ok] = out
    return q


def mann_whitney_exact(a, b):
    """Two-sided exact permutation test of the rank sum (mid-ranks for ties)."""
    a = pd.to_numeric(pd.Series(a), errors="coerce").dropna().to_numpy(float)
    b = pd.to_numeric(pd.Series(b), errors="coerce").dropna().to_numpy(float)
    if len(a) == 0 or len(b) == 0:
        return np.nan
    r = stats.rankdata(np.r_[a, b])
    n1 = len(a)
    expected = n1 * (len(r) + 1) / 2
    obs = abs(r[:n1].sum() - expected)
    dist = [abs(r[list(i)].sum() - expected) for i in combinations(range(len(r)), n1)]
    return float(np.mean(np.asarray(dist) >= obs - 1e-9))


def fisher_exact(k1, n1, k2, n2):
    return float(stats.fisher_exact([[k1, n1 - k1], [k2, n2 - k2]])[1])


def kendall_exact(x, y):
    """Kendall's tau-b with a two-sided exact permutation P (all n! orderings)."""
    d = pd.DataFrame({"x": pd.to_numeric(pd.Series(x), errors="coerce"),
                      "y": pd.to_numeric(pd.Series(y), errors="coerce")}).dropna()
    n = len(d)
    if n < 3 or d.x.nunique() < 2 or d.y.nunique() < 2:
        return np.nan, np.nan, n
    xv, yv = d.x.to_numpy(), d.y.to_numpy()
    tau = stats.kendalltau(xv, yv, variant="b").statistic
    dist = [stats.kendalltau(xv, yv[list(p)], variant="b").statistic for p in permutations(range(n))]
    p = float(np.mean(np.abs(np.asarray(dist)) >= abs(tau) - 1e-9))
    return float(tau), p, n


def clopper_pearson(k, n, alpha=0.05):
    lo = 0.0 if k == 0 else stats.beta.ppf(alpha / 2, k, n - k + 1)
    hi = 1.0 if k == n else stats.beta.ppf(1 - alpha / 2, k + 1, n - k)
    return float(lo), float(hi)
