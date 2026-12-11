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


def death_day(ae):
    """Study day of death from the adverse-event records (death field = 1,
    SAE outcome = 6 or severity 5), taken from the visit of the record."""
    out = {}
    for _, r in ae.iterrows():
        dead = (pd.to_numeric(r.get("death"), errors="coerce") == 1) \
            or (pd.to_numeric(r.get("sae_outcome"), errors="coerce") == 6) \
            or (max(_codes(r.get("severity")), default=0) == 5)
        if dead and pd.notna(r["day"]):
            out[r.patient_id] = min(out.get(r.patient_id, np.inf), float(r["day"]))
    return out


def patient_outcomes(cw, ae):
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
            "time_in_study_days": last,
            "ventilation_hours_total": hours("ventilation_hours"),
            "catecholamines_hours_total": hours("catecholamines_hours"),
            "PF20_alive_D4": pf20, "PF_alive_improved_D4": pf_imp,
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
