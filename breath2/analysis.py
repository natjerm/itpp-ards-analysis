"""Frequentist analyses: baseline, endpoints, correlations, safety, events."""
import re
import numpy as np
import pandas as pd

from . import config as C
from . import preprocessing as P
from . import stats_exact as S


# ---------------------------------------------------------------- slopes
def all_slopes(cw, bw, log_scale=True, windows=None):
    """Participant-level slopes for both windows.
    Returns {window: DataFrame}. With log_scale=True (main analysis) biomarker
    concentrations (multiplex/ELISA analytes and C.LOG_CLINICAL) are on the
    ln(1+x) scale; with log_scale=False all variables are on the original
    scale (sensitivity analysis). Columns keep the variable names."""
    clin = [v for v in C.CLINICAL_SLOPE_VARIABLES if v in cw.columns]
    cw = cw.copy()
    if log_scale:
        for v in C.LOG_CLINICAL:
            if v in cw.columns:
                cw[v] = np.log1p(cw[v])
        bio = [c for c in bw.columns if c.startswith("ln_")]
    else:
        bio = [c for c in bw.columns if c not in ("patient_id", "treatment", "day") and not c.startswith("ln_")]
    windows = C.WINDOWS if windows is None else windows
    out = {}
    for w in windows:
        s1 = P.patient_slopes(cw, clin, w, windows)
        s2 = P.patient_slopes(bw, bio, w, windows).rename(columns=lambda c: c[3:] if c.startswith("ln_") else c)
        out[w] = s1.merge(s2, on=["patient_id", "treatment"])
    return out


# ---------------------------------------------------------------- endpoints
def endpoint_tests(slopes, units=None, endpoints=None, windows=None):
    """Exact tests for the reported endpoints. `endpoints` restricts the set
    (keys), `windows` replaces the two windows (e.g. C.WINDOWS_FROM_D1)."""
    units = C.UNITS if units is None else units
    rows = []
    spec = [e for e in C.REPORTED_ENDPOINTS if endpoints is None or e[0] in endpoints]
    if windows is not None:
        spec = [(k, l, c, list(windows)) for k, l, c, _ in spec]
    for key, label, cls, windows in spec:
        two = key in C.TWO_SIDED_ENDPOINTS
        direction = C.FAVOURABLE_DIRECTION.get(key, 1)
        series = {w: slopes[w].set_index("patient_id")[key] for w in windows}
        groups = slopes[windows[0]].set_index("patient_id")["treatment"]
        wy, n_common = S.westfall_young(
            [(series[w], groups, direction) for w in windows],
            "two-sided" if two else "one-sided")
        for j, w in enumerate(windows):
            v = series[w]
            a, b = v[groups == "ITPP"].dropna(), v[groups == "PLACEBO"].dropna()
            obs, dist, n1, n2 = S.permutation_distribution(v, groups)
            p_one = S.exact_p(obs, dist, "one-sided", direction)
            p_two = S.exact_p(obs, dist, "two-sided")
            rows.append({
                "endpoint": key, "label": label, "class": cls, "window": w,
                "unit": units.get(key, ""), "test": "two-sided" if two else "one-sided",
                "n_ITPP": n1, "n_placebo": n2, "allocations": dist.size,
                "mean_slope_ITPP": a.mean(), "mean_slope_placebo": b.mean(),
                "difference": obs, **S.hedges_g(a, b, direction),
                "p_exact": p_two if two else p_one,
                "p_exact_one_sided": p_one, "p_exact_two_sided": p_two,
                "p_westfall_young": wy.get(j, np.nan), "wy_family": "both windows of this endpoint",
                "wy_n_participants": n_common,
            })
    return pd.DataFrame(rows)


def leave_one_out(slopes, res):
    """Sensitivity to single participants for every reported endpoint: the
    exact test (same sidedness as the main analysis) and Hedges' g recomputed
    with each participant removed in turn, in both windows."""
    sig = res["endpoint"].unique()
    labels = {k: lab for k, lab, _, _ in C.REPORTED_ENDPOINTS}
    rows = []
    for key in [k for k, *_ in C.REPORTED_ENDPOINTS if k in sig]:
        direction = C.FAVOURABLE_DIRECTION.get(key, 1)
        two = key in C.TWO_SIDED_ENDPOINTS
        for w in C.WINDOWS:
            s = slopes[w].set_index("patient_id")
            for pid in s.index:
                if pd.isna(s.loc[pid, key]):
                    continue
                d = s.drop(index=pid)
                v, g = d[key], d["treatment"]
                obs, dist, n1, n2 = S.permutation_distribution(v, g)
                h = S.hedges_g(v[g == "ITPP"].dropna(), v[g == "PLACEBO"].dropna(), direction)
                p = S.exact_p(obs, dist, "two-sided") if two else S.exact_p(obs, dist, "one-sided", direction)
                rows.append({"endpoint": key, "label": labels[key], "unit": C.UNITS.get(key, ""),
                             "test": "two-sided" if two else "one-sided",
                             "window": w, "removed": pid, "removed_arm": P.arm_of(pid),
                             "n_ITPP": n1, "n_placebo": n2, "allocations": dist.size,
                             "difference": obs, "g": h["g"],
                             "g_ci90_low": h["g_ci90_low"], "g_ci90_high": h["g_ci90_high"],
                             "p_exact": p})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- baseline
def baseline_table(base):
    it, pl = base[base.treatment == "ITPP"], base[base.treatment == "PLACEBO"]

    def fmt(v, dg):
        if dg is not None:
            return f"{v:.{dg}f}"
        if v == 0:
            return "0"
        if abs(v) >= 100:
            return f"{v:.0f}"
        return f"{v:.{max(0, 2 - int(np.floor(np.log10(abs(v)))))}f}"

    def mr(x, dg):
        # median [interquartile range]; quartiles by linear interpolation
        x = pd.to_numeric(x, errors="coerce").dropna()
        q1, q3 = x.quantile([0.25, 0.75])
        return f"{fmt(x.median(), dg)} [{fmt(q1, dg)}–{fmt(q3, dg)}]"

    def smd_cont(a, b):
        # standardized mean difference (ITPP − placebo), pooled SD = sqrt((s1² + s2²) / 2)
        a = pd.to_numeric(a, errors="coerce").dropna()
        b = pd.to_numeric(b, errors="coerce").dropna()
        sd = np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2)
        return (a.mean() - b.mean()) / sd if len(a) > 1 and len(b) > 1 and sd > 0 else np.nan

    def smd_bin(k1, n1, k2, n2):
        if not (n1 and n2):
            return np.nan
        p1, p2 = k1 / n1, k2 / n2
        sd = np.sqrt((p1 * (1 - p1) + p2 * (1 - p2)) / 2)
        return (p1 - p2) / sd if sd > 0 else np.nan

    def cnt(x, pos):
        x = x.dropna()
        k, n = int((x == pos).sum()), len(x)
        return k, n, f"{k}/{n} ({100 * k / n:.0f}%)" if n else "–"

    rows = []
    for lab, col, dg in [("Height, cm", "height_cm", None), ("Weight, kg", "weight_kg", None),
                         ("BMI, kg/m²", "bmi", 1)]:
        rows.append((lab, mr(it[col], dg), mr(pl[col], dg), smd_cont(it[col], pl[col]),
                     S.mann_whitney_exact(it[col], pl[col]), "Exact Mann–Whitney"))
    for lab, col, pos in [("Female sex", "sex", "K"),
                          ("SARS-CoV-2 positive", "sars_cov_2", 1.0), ("Influenza A/B positive", "grypaab", 1.0),
                          ("RSV positive", "rsv", 1.0), ("Bacterial infection", "zaka_enie_bakteryjne", 1.0),
                          ("Renal replacement therapy at Day 0", "renal_replacement_therapy_d0", 1.0)]:
        k1, n1, s1 = cnt(it[col], pos)
        k2, n2, s2 = cnt(pl[col], pos)
        p = S.fisher_exact(k1, n1, k2, n2) if n1 and n2 else np.nan
        rows.append((lab, s1, s2, smd_bin(k1, n1, k2, n2), p, "Fisher exact"))
    for lab, col, dg in [("PaO₂/FiO₂, mmHg", "pao2_fio2_d0", 0), ("CRP, mg/dL", "crp_mg_dl_d0", None),
                         ("Procalcitonin, ng/mL", "pct_ng_ml_d0", None), ("IL-6 (ELISA), pg/mL", "il6_elisa_d0", 1),
                         ("Ferritin, ng/mL", "ferritin_ng_ml_d0", 0), ("Fibrinogen, mg/dL", "fibrinogen_mg_dl_d0", 0),
                         ("WBC, 10⁹/L", "wbc_10e9_l_d0", 2), ("Creatinine, mg/dL", "creatinine_mg_dl_d0", 2),
                         ("Troponin, ng/L", "troponin_ng_l_d0", None), ("NT-proBNP, pg/mL", "ntprobnp_pg_ml_d0", 0),
                         ("SOFA, points", "sofa_d0", 0), ("APACHE II, points", "apache_ii_d0", 0),
                         ("SAPS II, points", "saps_ii_d0", 0)]:
        rows.append((lab, mr(it[col], dg), mr(pl[col], dg), smd_cont(it[col], pl[col]),
                     S.mann_whitney_exact(it[col], pl[col]), "Exact Mann–Whitney"))
    t = pd.DataFrame(rows, columns=["Characteristic", f"ITPP (n={len(it)})", f"Placebo (n={len(pl)})", "SMD", "P", "Test"])
    t["SMD"] = t["SMD"].map(lambda v: "–" if pd.isna(v) else f"{v:.2f}".replace("-", "−"))
    return t


# ---------------------------------------------------------------- correlations
def correlation_screen(slopes_w, outcomes):
    """Kendall tau-b within each arm between each endpoint in
    C.CORRELATION_ENDPOINTS (plus time to death) and the slopes of the other
    biomarkers; exact P and Benjamini-Hochberg q across all pairs."""
    s = slopes_w.merge(outcomes[["patient_id", "treatment", C.CORRELATION_TIME_TO_DEATH]],
                       on=["patient_id", "treatment"])
    biomarkers = [c for c in slopes_w.columns if c not in C.CLINICAL_SLOPE_VARIABLES
                  and c not in ("patient_id", "treatment")]
    endpoints = [c for c in C.CORRELATION_ENDPOINTS if c in s.columns] + [C.CORRELATION_TIME_TO_DEATH]
    rows = []
    for arm in C.ARMS:
        d = s[s.treatment == arm]
        for ov in endpoints:
            for bv in biomarkers:
                if bv == ov:
                    continue
                tau, p, n = S.kendall_exact(d[bv], d[ov])
                rows.append({"treatment": arm, "biomarker": bv, "outcome": ov,
                             "outcome_type": "patient-level" if ov == C.CORRELATION_TIME_TO_DEATH else "slope",
                             "n": n, "kendall_tau_b": tau, "p_exact": p})
    r = pd.DataFrame(rows)
    r["q_bh"] = S.bh(r["p_exact"])
    return r


# ---------------------------------------------------------------- safety
def _norm(x):
    return re.sub(r"\s+", " ", str(x).strip().lower()) if pd.notna(x) else ""


def _maxcode(series):
    v = [int(n) for x in series.dropna() for n in re.findall(r"\d+", str(x))]
    return max(v) if v else np.nan


def _anyyes(series):
    return bool((pd.to_numeric(series, errors="coerce") == 1).any())


def safety(ae):
    """Adverse events. Repeated daily records of the same event in the same
    participant (same MedDRA term) are consolidated into one episode; the
    highest grade, severity and relationship code and any positive
    seriousness/outcome flag across its records are retained."""
    a = ae.copy()
    a["episode_key"] = a["meddra_soc"].map(_norm)
    a.loc[a.episode_key == "", "episode_key"] = a["event_name"].map(_norm)
    raw = a.groupby("treatment").size()
    ep = a.groupby(["treatment", "patient_id", "episode_key"]).agg(
        event_name=("event_name", lambda s: next((x for x in s if _norm(x)), "")),
        meddra_term=("meddra_soc", "first"),
        records=("record_id", "size"), first_day=("day", "min"), last_day=("day", "max"),
        ctcae_grade=("ctcae_grade", _maxcode), severity=("severity", _maxcode),
        relationship=("product_relationship", _maxcode),
        sae=("sae", _anyyes), death=("death", _anyyes),
        life_threatening=("life_threatening", _anyyes), hospitalization=("hospitalization", _anyyes),
        disability=("disability", _anyyes), congenital=("congenital", _anyyes),
        medically_important=("medically_important", _anyyes),
        sae_outcome=("sae_outcome", _maxcode),
    ).reset_index()
    ep["death"] = ep["death"] | ep["severity"].eq(5) | ep["sae_outcome"].eq(6)

    cats = [("Any adverse event", lambda e: pd.Series(True, index=e.index))]
    cats += [(f"Severity {k} ({n})", (lambda k: lambda e: e.severity.eq(k))(k))
             for k, n in [(1, "mild"), (2, "moderate"), (3, "severe"), (4, "life-threatening"), (5, "death")]]
    cats += [(f"CTCAE grade {k}", (lambda k: lambda e: e.ctcae_grade.eq(k))(k)) for k in range(1, 6)]
    cats += [("CTCAE grade not reported", lambda e: e.ctcae_grade.isna()),
             ("Serious adverse event", lambda e: e.sae),
             ("Life-threatening", lambda e: e.life_threatening),
             ("Hospitalization or prolongation", lambda e: e.hospitalization),
             ("Medically important", lambda e: e.medically_important),
             ("Permanent or significant disability", lambda e: e.disability),
             ("Congenital anomaly", lambda e: e.congenital),
             ("Death", lambda e: e.death),
             ("Related to study infusion (possibly, probably or definitely)", lambda e: e.relationship.ge(3)),
             ("Possibly related", lambda e: e.relationship.eq(3)),
             ("Probably related", lambda e: e.relationship.eq(4)),
             ("Definitely related", lambda e: e.relationship.eq(5)),
             ("Unlikely related", lambda e: e.relationship.eq(2)),
             ("Not related", lambda e: e.relationship.eq(1))]
    rows = []
    for lab, f in cats:
        row = {"Category": lab}
        for arm, name in [("ITPP", "ITPP"), ("PLACEBO", "Placebo")]:
            e = ep[ep.treatment == arm]
            sel = e[f(e)]
            k, n = sel.patient_id.nunique(), P.arm_size(arm)
            lo, hi = S.clopper_pearson(k, n)
            row[f"{name} participants, n/N (%; 95% CI)"] = f"{k}/{n} ({100 * k / n:.0f}%; {100 * lo:.1f}–{100 * hi:.1f})"
            row[f"{name} episodes"] = len(sel)
        rows.append(row)
    table = pd.DataFrame(rows)
    related = ep[ep.relationship.ge(3)][["treatment", "patient_id", "event_name", "meddra_term",
                                         "ctcae_grade", "severity", "relationship", "first_day", "last_day", "records"]]
    rel_map = {3: "Possibly", 4: "Probably", 5: "Definitely"}
    related = related.assign(relationship=related.relationship.map(rel_map)).sort_values(["treatment", "patient_id"])
    counts = pd.DataFrame({"Measure": ["Source AE records", "Consolidated AE episodes"],
                           "ITPP": [int(raw.get("ITPP", 0)), int((ep.treatment == "ITPP").sum())],
                           "Placebo": [int(raw.get("PLACEBO", 0)), int((ep.treatment == "PLACEBO").sum())]})
    return table, related, counts, ep


# ---------------------------------------------------------------- events
def secondary_descriptive(outcomes, cw):
    """Median [IQR] per arm for the secondary duration endpoints; for those in
    C.SECONDARY_TESTED, the exact two-sided randomization test of the mean
    difference (as in the main analysis, on participant-level values) with
    Hedges' g and its 90% CI; mechanical ventilation accumulated before Day 0;
    adrenaline use."""
    def mr(x):
        x = pd.to_numeric(x, errors="coerce").dropna()
        if x.empty:
            return "–"
        q1, q3 = x.quantile([0.25, 0.75])
        return f"{x.median():g} [{q1:g}–{q3:g}] (n={len(x)})"
    itpp, plac = outcomes.treatment == "ITPP", outcomes.treatment == "PLACEBO"
    rows = []
    if "ventilation_hours" in cw.columns:
        d0 = cw[cw.day == 0].set_index("patient_id")["ventilation_hours"]
        rows.append({"Endpoint": "Mechanical ventilation before Day 0, h",
                     "ITPP": mr(d0[d0.index.map(P.arm_of) == "ITPP"]),
                     "Placebo": mr(d0[d0.index.map(P.arm_of) == "PLACEBO"]),
                     "Hedges’ g [90% CI]": "", "Exact two-sided P": np.nan})
    for lab, col in C.SECONDARY_DESCRIPTIVE:
        if col in outcomes.columns:
            a, b = outcomes.loc[itpp, col], outcomes.loc[plac, col]
            g_txt, p_val = "", np.nan
            if col in C.SECONDARY_TESTED and a.notna().sum() >= 2 and b.notna().sum() >= 2:
                v = pd.to_numeric(outcomes[col], errors="coerce")
                obs, dist, _, _ = S.permutation_distribution(v, outcomes.treatment)
                p_val = S.exact_p(obs, dist, "two-sided")
                g = S.hedges_g(a.dropna(), b.dropna(), 1)
                g_txt = f"{g['g']:.2f} [{g['g_ci90_low']:.2f} to {g['g_ci90_high']:.2f}]"
            rows.append({"Endpoint": lab, "ITPP": mr(a), "Placebo": mr(b),
                         "Hedges’ g [90% CI]": g_txt, "Exact two-sided P": p_val})
    if "adrenaline" in cw.columns:
        got = cw[cw["adrenaline"] == 1].groupby("treatment")
        ids = got.patient_id.unique()
        days = got.apply(lambda g: {p: sorted(g[g.patient_id == p].day.astype(int)) for p in g.patient_id.unique()})
        def fmt(arm):
            pids = list(ids.get(arm, []))
            det = "; ".join(f"{p}: Day {', '.join(map(str, days[arm][p]))}" for p in pids) if pids else ""
            return f"{len(pids)}/{P.arm_size(arm)}" + (f" ({det})" if det else "")
        rows.append({"Endpoint": "Adrenaline added to norepinephrine",
                     "ITPP": fmt("ITPP"), "Placebo": fmt("PLACEBO"),
                     "Hedges’ g [90% CI]": "", "Exact two-sided P": np.nan})
    return pd.DataFrame(rows)


def events_summary(outcomes, rrt, cw):
    rows = []
    for arm, name in [("ITPP", "ITPP"), ("PLACEBO", "Placebo")]:
        o = outcomes[outcomes.treatment == arm]
        ev = o[o.death_event == 1]
        rows.append({"Endpoint": "Death", "Group": name, "Events": f"{len(ev)}/{len(o)}",
                     "Median day among events": ev.death_day.median() if len(ev) else np.nan,
                     "Days of death": ", ".join(f"{d:g}" for d in sorted(ev.death_day)) if len(ev) else ""})
    ecmo_any = cw[(cw.get("ecmo") == 1)] if "ecmo" in cw.columns else cw.iloc[0:0]
    for arm, name in [("ITPP", "ITPP"), ("PLACEBO", "Placebo")]:
        k = ecmo_any[ecmo_any.treatment == arm].patient_id.nunique()
        rows.append({"Endpoint": "VV ECMO", "Group": name, "Events": f"{k}/{P.arm_size(arm)}",
                     "Median day among events": np.nan})
    tte = pd.DataFrame(rows)
    rrt_tab = (rrt.groupby(["rrt_status", "treatment"]).patient_id
               .apply(lambda s: f"{len(s)} ({', '.join(s)})").unstack("treatment").fillna("0"))
    return tte, rrt_tab.reset_index()
