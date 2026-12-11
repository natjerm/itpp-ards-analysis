"""Preprocessing: from the long source file to analysis-ready tables."""
import re
import numpy as np
import pandas as pd

from . import config as C


_ARM = {}


def load_source(path):
    """Read the input file. Arm allocation is taken from its treatment column;
    every participant in the file is analysed."""
    d = pd.read_csv(path, encoding="utf-8-sig", low_memory=False)
    d["day"] = pd.to_numeric(d["day"], errors="coerce")
    d["value"] = pd.to_numeric(d["value"], errors="coerce")
    d["treatment"] = d["treatment"].astype(str).str.strip().str.upper()
    alloc = d[["patient_id", "treatment"]].drop_duplicates()
    if alloc.patient_id.duplicated().any():
        raise ValueError("A participant has more than one treatment value in the input file")
    if not set(alloc.treatment) <= set(C.ARMS):
        raise ValueError(f"Unexpected treatment values: {set(alloc.treatment) - set(C.ARMS)}")
    _ARM.clear()
    _ARM.update(dict(zip(alloc.patient_id, alloc.treatment)))
    return d


def participants():
    return sorted(_ARM, key=lambda p: (C.ARMS.index(_ARM[p]), p))


def arm_of(pid):
    return _ARM[pid]


def arm_size(arm):
    return sum(1 for a in _ARM.values() if a == arm)


def clinical_wide(src):
    c = src[(src.record_type == "clinical") & (src.day >= 0)]
    w = c.pivot_table(index=["patient_id", "day"], columns="parameter",
                      values="value", aggfunc="mean").reset_index()
    w = w.drop(columns=[v for v in C.EXCLUDED_CLINICAL if v in w.columns])
    w.insert(1, "treatment", w["patient_id"].map(arm_of))
    return w.sort_values(["patient_id", "day"]).reset_index(drop=True)


def biomarker_wide(src):
    b = src[(src.record_type == "biomarker") & ~src.parameter.isin(C.EXCLUDED_ASSAYS)]
    w = b.pivot_table(index=["patient_id", "day"], columns="parameter",
                      values="value", aggfunc="mean").reset_index()
    markers = [m for m in w.columns if m not in ("patient_id", "day")]
    for m in markers:
        w[f"ln_{m}"] = np.log1p(w[m])
    w.insert(1, "treatment", w["patient_id"].map(arm_of))
    return w.sort_values(["patient_id", "day"]).reset_index(drop=True)


def _slope(days, values):
    ok = np.isfinite(days) & np.isfinite(values)
    x, y = days[ok], values[ok]
    if len(x) < 2 or len(np.unique(x)) < 2:
        return np.nan
    return float(np.polyfit(x, y, 1)[0])


def patient_slopes(wide, variables, window, windows=None):
    lo, hi = (C.WINDOWS if windows is None else windows)[window]
    d = wide[(wide.day >= lo) & (wide.day <= hi)]
    rows = []
    for pid in participants():
        g = d[d.patient_id == pid]
        row = {"patient_id": pid, "treatment": arm_of(pid)}
        for v in variables:
            if v in g.columns:
                row[v] = _slope(g["day"].to_numpy(float), g[v].to_numpy(float))
        rows.append(row)
    return pd.DataFrame(rows)


def adverse_events(src):
    a = src[src.record_type == "adverse_event"]
    w = a.pivot_table(index=["record_id", "patient_id", "visit", "day"],
                      columns="parameter", values="value_raw", aggfunc="first").reset_index()
    w["treatment"] = w["patient_id"].map(arm_of)
    return w


def _codes(v):
    if pd.isna(v):
        return []
    return [int(x) for x in re.findall(r"\d+", str(v))]


_DAILY_VISIT = re.compile(r"^D(0|\+\d+)$")


def _is_fatal(r):
    return (pd.to_numeric(r.get("death"), errors="coerce") == 1) \
        or (pd.to_numeric(r.get("sae_outcome"), errors="coerce") == 6) \
        or (max(_codes(r.get("severity")), default=0) == 5)


def day0_dates(ae):
    """Calendar date of Day 0 (randomization) per participant: start date minus
    study day of adverse-event records whose visit is a single study day (D0, D+k);
    the most frequent value is taken."""
    a = ae[ae["visit"].astype(str).str.strip().str.match(_DAILY_VISIT) & ae["day"].notna()].copy()
    a["start"] = pd.to_datetime(a.get("start_date"), errors="coerce").dt.normalize()
    a = a[a["start"].notna()]
    a["d0"] = a["start"] - pd.to_timedelta(a["day"], unit="D")
    return a.groupby("patient_id")["d0"].agg(lambda x: x.mode().sort_values().iloc[0])


def death_records(ae):
    """Day of death counted from Day 0: date of death (end date of the fatal adverse
    event, else its start date) minus the Day 0 date. When no Day 0 date can be
    derived, the study day of the visit of the fatal record is used (flagged)."""
    d0 = day0_dates(ae)
    rows = []
    for pid, g in ae.groupby("patient_id"):
        fatal = g[g.apply(_is_fatal, axis=1)]
        if fatal.empty:
            continue
        end = pd.to_datetime(fatal.get("end_date"), errors="coerce")
        start = pd.to_datetime(fatal.get("start_date"), errors="coerce")
        date = end.fillna(start).dt.normalize().min()
        if pid in d0.index and pd.notna(date):
            day, source = float((date - d0[pid]).days), "date of death minus Day 0 date"
        else:
            day, source = float(fatal["day"].min()), "visit of the fatal adverse event (no Day 0 date)"
        rows.append({"patient_id": pid, "treatment": arm_of(pid), "day0_date": d0.get(pid, pd.NaT),
                     "death_date": date, "death_day": day, "source": source})
    return pd.DataFrame(rows, columns=["patient_id", "treatment", "day0_date", "death_date",
                                       "death_day", "source"])


def death_day(ae):
    r = death_records(ae)
    return dict(zip(r.patient_id, r.death_day))


def icu_length_of_stay(src):
    """Total ICU length of stay (days from ICU admission to discharge or death),
    recorded in the CRF end-of-study section (parameter icu_days_total)."""
    r = src[(src.record_type == "clinical") & (src.parameter == "icu_days_total")]
    return r.groupby("patient_id")["value"].first()


def patient_outcomes(cw, ae, icu=None):
    dd = death_day(ae)
    rows = []
    for pid in participants():
        g = cw[cw.patient_id == pid].sort_values("day")
        last = float(g["day"].max())
        dday = dd.get(pid, np.nan)

        def hours(var):
            if var not in g.columns:
                return np.nan
            x = g[["day", var]].dropna()
            if x.empty:
                return np.nan
            start = x.loc[x.day == 0, var]
            start = float(start.iloc[0]) if len(start) else float(x[var].iloc[0])
            return float(x[var].iloc[-1]) - start

        pf0 = g.loc[g.day == 0, "pao2_fio2"].dropna()
        pf_follow = g.loc[(g.day > 0) & (g.day <= 4), "pao2_fio2"].dropna()
        alive_d4 = not (np.isfinite(dday) and dday <= 4)
        pf20 = pf_imp = np.nan
        if len(pf0) and len(pf_follow):
            pf20 = float(alive_d4 and pf_follow.iloc[-1] >= 1.2 * pf0.iloc[0])
            pf_imp = float(alive_d4 and pf_follow.iloc[-1] > pf0.iloc[0])
        rows.append({
            "patient_id": pid, "treatment": arm_of(pid),
            "death_event": int(np.isfinite(dday)), "death_day": dday,
            "time_in_study_days": dday if np.isfinite(dday) else last,
            "ventilation_hours_total": hours("ventilation_hours"),
            "catecholamines_hours_total": hours("catecholamines_hours"),
            "PF20_alive_D4": pf20, "PF_alive_improved_D4": pf_imp,
            "icu_days_total": icu.get(pid, np.nan) if icu is not None else np.nan,
        })
    return pd.DataFrame(rows)


def rrt_status(src):
    """Renal replacement therapy relative to Day 0 and the first infusion (Day 1)."""
    r = src[(src.record_type == "clinical") & (src.parameter == "renal_replacement_therapy")]
    rows = []
    for pid in participants():
        g = r[r.patient_id == pid].set_index("day")["value"]
        scr = g.get(-14.0, np.nan)
        d0 = g.get(0.0, np.nan)
        later = g[(g.index > 0) & (g == 1)]
        if d0 == 1 and scr == 1:
            status, day = "Ongoing before Day 0", np.nan
        elif d0 == 1:
            status, day = "Initiated on Day 0, before the first infusion", 0.0
        elif len(later):
            status, day = "Initiated during treatment", float(later.index.min())
        else:
            status, day = "No RRT from Day 0", np.nan
        rows.append({"patient_id": pid, "treatment": arm_of(pid),
                     "rrt_status": status, "rrt_start_day": day})
    return pd.DataFrame(rows)


def baseline_data(src, bw):
    """One row per participant: screening characteristics and Day 0 values."""
    c = src[src.record_type == "clinical"]
    scr = c[c.day == -14].drop_duplicates(["patient_id", "parameter"])
    d0 = c[c.day == 0].drop_duplicates(["patient_id", "parameter"])
    num14 = scr.pivot(index="patient_id", columns="parameter", values="value")
    raw14 = scr.pivot(index="patient_id", columns="parameter", values="value_raw")
    num0 = d0.pivot(index="patient_id", columns="parameter", values="value")
    base = pd.DataFrame({"patient_id": participants()}).set_index("patient_id")
    base["treatment"] = [arm_of(p) for p in base.index]
    for v in ["height_cm", "weight_kg", "bmi", "hypertension", "sars_cov_2",
              "grypaab", "rsv", "zaka_enie_bakteryjne"]:
        base[v] = num14[v] if v in num14 else np.nan
    base["sex"] = raw14["sex"].astype(str).str.strip() if "sex" in raw14 else np.nan
    for v in ["pao2_fio2", "crp_mg_dl", "pct_ng_ml", "ferritin_ng_ml", "fibrinogen_mg_dl",
              "wbc_10e9_l", "creatinine_mg_dl", "troponin_ng_l", "ntprobnp_pg_ml",
              "sofa", "apache_ii", "saps_ii", "renal_replacement_therapy"]:
        base[f"{v}_d0"] = num0[v] if v in num0 else np.nan
    il6 = bw[bw.day == 0].set_index("patient_id")["IL6_ELISA"]
    base["il6_elisa_d0"] = il6
    return base.reset_index()


def rrt_days(src):
    """Study days (from Day 0) on which renal replacement therapy was recorded."""
    r = src[(src.record_type == "clinical") & (src.parameter == "renal_replacement_therapy")
            & (src.day >= 0) & (src.value == 1)]
    return {pid: sorted(r.loc[r.patient_id == pid, "day"].tolist()) for pid in participants()}
