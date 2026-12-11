"""Figures 1-3 (183 mm wide, Nature Communications style)."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import seaborn as sns

from matplotlib.patches import FancyBboxPatch
# -----------------------------
# Publication style
# Nature Communications: double-column width = 183 mm, text 5-7 pt, sans-serif
# (Arial/Helvetica), TrueType fonts embedded in PDF/SVG.
# -----------------------------
from matplotlib import font_manager as _fm

_installed_fonts = {f.name for f in _fm.fontManager.ttflist}
FONT_FAMILY = next((f for f in ("Arial", "Helvetica", "Liberation Sans", "DejaVu Sans")
                    if f in _installed_fonts), "DejaVu Sans")

ITPP = "#1f77b4"
PLACEBO = "#d62728"
NAVY = "#17365D"
GREY = "#6B7280"
BLACK = "#111827"
GRID = "#D9DEE5"
POS = "#2166AC"
NEG = "#B2182B"
NULL = "#9AA0A6"
GROUP_LINE = "#222222"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": [FONT_FAMILY, "DejaVu Sans"],
    "mathtext.default": "regular",      # subscripts (PaO$_2$) use the same font as the text
    "font.size": 7,
    "axes.titlesize": 7,
    "axes.labelsize": 7,
    "xtick.labelsize": 6.5,
    "ytick.labelsize": 7,
    "legend.fontsize": 6.5,
    "axes.linewidth": 0.6,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.major.size": 2.5,
    "ytick.major.size": 2.5,
    "xtick.major.pad": 2.5,
    "ytick.major.pad": 2.5,
    "axes.labelpad": 2.0,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
    "savefig.dpi": 600,
})

SAVE_DPI = 600
FIG_W_IN = 183 / 25.4      # 183 mm = Nature Communications double column


NAMES = {
    "pao2_fio2": "PaO₂/FiO₂", "apache_ii": "APACHE II", "sofa": "SOFA", "saps_ii": "SAPS II",
    "crp_mg_dl": "CRP", "pct_ng_ml": "Procalcitonin", "ferritin_ng_ml": "Ferritin",
    "fibrinogen_mg_dl": "Fibrinogen", "noradrenaline_dose_mg": "Norepinephrine dose",
    "IL6_ELISA": "IL-6", "CXCL8_Legendplex": "CXCL8", "CCL2_MCP1": "CCL2", "CCL5_RANTES": "CCL5",
    "CXCL9_MIG": "CXCL9", "CXCL10_IP10": "CXCL10", "PDGF_BB": "PDGF-BB", "MMP2": "MMP-2",
    "MMP9": "MMP-9", "TIMP2": "TIMP-2", "TGFB1": "TGF-β1", "IL1B": "IL-1β", "TNFA": "TNF-α",
    "IFNG": "IFN-γ", "IL17A": "IL-17A", "IL2": "IL-2", "IL4": "IL-4", "IL10": "IL-10",
    "time_in_study_days": "ICU days during the study", "ventilation_hours_total": "Ventilation",
    "catecholamines_hours_total": "Catecholamine", "death_event": "Death",
    "wbc_10e9_l": "WBC", "ddimer_ug_ml": "D-dimer", "ast_u_l": "AST", "alt_u_l": "ALT",
    "ldh_u_l": "LDH", "ggtp_u_l": "GGTP", "creatinine_mg_dl": "Creatinine",
    "troponin_ng_l": "Troponin", "ntprobnp_pg_ml": "NT-proBNP", "adrenaline_dose_mg": "Epinephrine dose",
    "PF20_alive_D4": "Alive with PaO₂/FiO₂ ≥20% higher at D4",
    "PF_alive_improved_D4": "Alive with improved PaO₂/FiO₂ at D4",
}


def table_label(s):
    """Display name for tables (plain Unicode)."""
    return NAMES.get(str(s), str(s))


def plot_label(s):
    """Display name for figures, with real subscripts in PaO2/FiO2."""
    return table_label(s).replace("PaO₂/FiO₂", r"PaO$_2$/FiO$_2$")




# ============================================================
# FIGURE HELPERS
# Axes are placed in inches, so spacing/font proportions are identical
# on screen, in PNG and in PDF (final size = 183 mm wide).
# ============================================================
PAIR_GAP, GROUP_GAP = 0.28, 0.46


def _ax_in(fig, x, ytop, w, h):
    """Axes at x (in from left), ytop (in from top), size w x h (inches)."""
    W, H = fig.get_size_inches()
    return fig.add_axes([x / W, 1 - (ytop + h) / H, w / W, h / H])


def _panel_letter(fig, x, ytop, letter):
    W, H = fig.get_size_inches()
    fig.text(x / W, 1 - (ytop - 0.05) / H, letter, ha="left", va="bottom",
             fontsize=13, fontweight="bold", color=BLACK)


def _save_figure(fig, base, formats=("png", "pdf")):
    for ext in formats:
        fig.savefig(base.with_suffix("." + ext), dpi=SAVE_DPI, facecolor="white")


def _despine(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def effect_color(effect, significant=False):
    if not significant:
        return NULL
    return POS if effect > 0 else NEG


def _blank_handle():
    return Line2D([], [], linestyle="none", marker="none", label=" ")


# ============================================================
# FIGURE 1 — CONSORT flow diagram
# ============================================================
def make_figure_1(consort, arms, out_base):
    """consort: DataFrame (item, label, n) with the screening counts and the number
    who received the allocated intervention; arms: {"ITPP"/"PLACEBO": dict(allocated,
    completed, died, analysed)} derived from the participant data."""
    def get(item, label=None):
        r = consort[(consort["item"] == item) & ((consort["label"].fillna("") == (label or "")) if label is not None else True)]
        return int(r["n"].sum())
    nr = consort[consort["item"] == "not_randomized"]
    nr_text = "\n".join(f"{l} n = {int(n)}" for l, n in zip(nr["label"], nr["n"]))
    it, pl = arms["ITPP"], arms["PLACEBO"]
    EDGE_COLOR, TEXT_COLOR, WHITE = "#34495E", "#1F2937", "#FFFFFF"
    MAIN_FILL, SCREEN_FILL, EXCLUSION_FILL = "#F3F7FB", "#EEF5FB", "#F5F5F5"
    ITPP_FILL, ITPP_EDGE = "#EAF3FA", "#3C78A8"
    PLACEBO_FILL, PLACEBO_EDGE = "#F1F1F8", "#686C91"
    ITPP_FOLLOW_FILL, PLACEBO_FOLLOW_FILL = "#F3F8FC", "#F6F6FA"
    ITPP_COLOR, PLACEBO_COLOR = "#2F6F9F", "#5D617F"
    FS, FS_SMALL = 7.0, 6.6

    X0, X1, Y0, Y1 = -0.10, 10.85, 1.50, 9.85
    fig_w = FIG_W_IN
    fig = plt.figure(figsize=(fig_w, fig_w * (Y1 - Y0) / (X1 - X0)))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(X0, X1)
    ax.set_ylim(Y0, Y1)
    ax.axis("off")

    BOX_W, BOX_H = 3.25, 0.78

    def add_box(x, y, text, width=BOX_W, height=BOX_H, fontsize=FS, fill=WHITE,
                edgecolor=EDGE_COLOR, linewidth=0.8, weight="normal"):
        ax.add_patch(FancyBboxPatch(
            (x - width / 2, y - height / 2), width, height,
            boxstyle="round,pad=0.015,rounding_size=0.025",
            linewidth=linewidth, edgecolor=edgecolor, facecolor=fill))
        ax.text(x, y, text, ha="center", va="center", fontsize=fontsize,
                color=TEXT_COLOR, fontweight=weight, linespacing=1.3)

    def add_arrow(x1, y1, x2, y2, linewidth=0.8):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="-|>", color=EDGE_COLOR, lw=linewidth,
                                    shrinkA=0, shrinkB=0, mutation_scale=7))

    CENTER, LEFT, RIGHT = 5.5, 2.45, 8.55
    Y_ASSESSED, Y_SCREENED, Y_RANDOMIZED = 9.35, 8.05, 6.75
    Y_ALLOC, Y_FOLLOW, Y_ANALYSIS = 5.0, 3.5, 2.0

    add_box(CENTER, Y_ASSESSED, f"Assessed for eligibility\nn = {get('assessed')}", fill=MAIN_FILL)
    add_arrow(CENTER, Y_ASSESSED - BOX_H / 2, CENTER, Y_SCREENED + BOX_H / 2)
    add_box(CENTER, Y_SCREENED, f"Passed screening\nn = {get('passed_screening')}", fill=SCREEN_FILL)

    # Exclusions branch off the vertical flow between the two stages they lie
    # between (CONSORT layout): screen failures between assessment and passed
    # screening; eligible but not randomized between screening and randomization.
    Y_EXCL1 = (Y_ASSESSED + Y_SCREENED) / 2
    Y_EXCL2 = (Y_SCREENED + Y_RANDOMIZED) / 2
    add_box(1.75, Y_EXCL1, f"Screen failures\nn = {get('screen_failures')}",
            width=3.0, height=0.62, fill=EXCLUSION_FILL, edgecolor="#7A7A7A")
    add_arrow(CENTER, Y_EXCL1, 1.75 + 3.0 / 2, Y_EXCL1)

    add_arrow(CENTER, Y_SCREENED - BOX_H / 2, CENTER, Y_RANDOMIZED + BOX_H / 2)
    add_box(CENTER, Y_RANDOMIZED, f"Randomized\nn = {it['allocated'] + pl['allocated']}", fill=MAIN_FILL, weight="bold")

    add_box(9.05, Y_EXCL2,
            f"Eligible, not randomized\nn = {int(nr['n'].sum())}\n{nr_text}",
            width=3.35, height=0.95, fontsize=FS_SMALL, fill=EXCLUSION_FILL, edgecolor="#7A7A7A")
    add_arrow(CENTER, Y_EXCL2, 9.05 - 3.35 / 2, Y_EXCL2)

    ax.text(LEFT, 5.8, "ITPP", ha="center", va="center", fontsize=8,
            fontweight="bold", color=ITPP_COLOR)
    ax.text(RIGHT, 5.8, "Placebo", ha="center", va="center", fontsize=8,
            fontweight="bold", color=PLACEBO_COLOR)

    add_arrow(CENTER - 0.5, Y_RANDOMIZED - BOX_H / 2, LEFT, Y_ALLOC + BOX_H / 1.4)
    add_arrow(CENTER + 0.5, Y_RANDOMIZED - BOX_H / 2, RIGHT - 0.5, Y_ALLOC + BOX_H / 1.4)

    add_box(LEFT, Y_ALLOC, f"Allocated to ITPP\nn = {it['allocated']}\nReceived allocated intervention n = {get('received', 'ITPP')}",
            width=3.65, height=1.05, fontsize=FS_SMALL, fill=ITPP_FILL, edgecolor=ITPP_EDGE)
    add_box(RIGHT, Y_ALLOC, f"Allocated to placebo\nn = {pl['allocated']}\nReceived allocated intervention n = {get('received', 'PLACEBO')}",
            width=3.65, height=1.05, fontsize=FS_SMALL, fill=PLACEBO_FILL, edgecolor=PLACEBO_EDGE)

    add_arrow(LEFT, Y_ALLOC - 1.05 / 2, LEFT, Y_FOLLOW + BOX_H / 1.6)
    add_arrow(RIGHT, Y_ALLOC - 1.05 / 2, RIGHT, Y_FOLLOW + BOX_H / 1.6)

    def follow_text(a):
        lines = [f"Completed follow-up n = {a['completed']}", f"Died during the study n = {a['died']}"]
        other = a["allocated"] - a["completed"] - a["died"]
        if other > 0:
            lines.append(f"Other early end of follow-up n = {other}")
        return "\n".join(lines)

    add_box(LEFT, Y_FOLLOW, follow_text(it),
            width=3.65, height=0.95, fontsize=FS_SMALL, fill=ITPP_FOLLOW_FILL, edgecolor=ITPP_EDGE)
    add_box(RIGHT, Y_FOLLOW, follow_text(pl),
            width=3.65, height=0.95, fontsize=FS_SMALL, fill=PLACEBO_FOLLOW_FILL, edgecolor=PLACEBO_EDGE)

    add_arrow(LEFT, Y_FOLLOW - 0.95 / 2, LEFT, Y_ANALYSIS + BOX_H / 2)
    add_arrow(RIGHT, Y_FOLLOW - 0.95 / 2, RIGHT, Y_ANALYSIS + BOX_H / 2)

    add_box(LEFT, Y_ANALYSIS, f"Included in primary analysis\nn = {it['analysed']}", width=3.65, height=BOX_H,
            fill=ITPP_FILL, edgecolor=ITPP_EDGE, weight="bold")
    add_box(RIGHT, Y_ANALYSIS, f"Included in primary analysis\nn = {pl['analysed']}", width=3.65, height=BOX_H,
            fill=PLACEBO_FILL, edgecolor=PLACEBO_EDGE, weight="bold")

    _save_figure(fig, out_base, formats=("png", "pdf", "svg"))
    plt.close(fig)



# ============================================================
# FIGURE 2 - forest plots, time to death, Bayesian hazard ratio
# ============================================================
def _forest_positions(rows):
    endpoints = list(dict.fromkeys(rows["endpoint"].tolist()))
    ypos, cursor = {}, 0.0
    for endpoint in endpoints:
        available = rows.loc[rows["endpoint"].eq(endpoint), "window"].tolist()
        pos = {}
        for window in ["D0–D4", "D0–D14"]:
            if window in available:
                pos[window] = cursor
                cursor -= PAIR_GAP
        ypos[endpoint] = pos
        cursor -= GROUP_GAP
    return endpoints, ypos


def _draw_forest_panel(ax, rows, xlim, colour_rule="ci90"):
    endpoints, ypos = _forest_positions(rows)
    for _, r in rows.iterrows():
        yi = ypos[r["endpoint"]][r["window"]]
        # Colour = direction; shown when the 90% CI excludes zero ("ci90")
        # or when the Westfall-Young adjusted P < 0.05 ("wy").
        if colour_rule == "wy":
            significant = float(r["p_WY"]) < 0.05
        else:
            significant = (float(r["low90"]) > 0) or (float(r["high90"]) < 0)
        col = effect_color(r["effect"], significant)
        is_d4 = r["window"] == "D0–D4"
        ax.plot([r["low"], r["high"]], [yi, yi], color="#7B8794", lw=0.9,
                solid_capstyle="butt", zorder=1)
        ax.plot([r["low90"], r["high90"]], [yi, yi], color=col, lw=2.8,
                solid_capstyle="butt", zorder=2)
        ax.scatter(r["effect"], yi, marker="o" if is_d4 else "s", s=17 if is_d4 else 14,
                   color=col, edgecolor="white", linewidth=0.5, zorder=3)
    centers = [np.mean(list(ypos[e].values())) for e in endpoints]
    all_y = [y for e in endpoints for y in ypos[e].values()]
    ax.set_yticks(centers)
    ax.set_yticklabels([plot_label(e) for e in endpoints])
    ax.tick_params(axis="y", length=0, pad=4)
    ax.set_ylim(min(all_y) - 0.45, max(all_y) + 0.45)
    ax.axvline(0, color=BLACK, lw=0.6, ls="--", zorder=0)
    ax.set_xlim(-xlim, xlim)
    ax.set_xticks(np.arange(-int(xlim), int(xlim) + 1))
    ax.set_xlabel("Hedges’ g (ITPP − placebo)")
    ax.grid(axis="x", color=GRID, lw=0.4)
    ax.set_axisbelow(True)
    _despine(ax)


def _xlabel_under(ax, text, x_data, h_in, offset_in=0.27):
    lo, hi = ax.get_xlim()
    ax.set_xlabel(text)
    ax.xaxis.set_label_coords((x_data - lo) / (hi - lo), -offset_in / h_in)


RRT_COLOR = "#7A2E39"
BAR_COLOR = "#C9D1DB"


def make_figure_2(a_df, b_df, patients, death_hr, out_base, colour_rule="ci90"):
    """patients: DataFrame with arm ("ITPP"/"Placebo"), end_day, died (bool),
    rrt_days (list of days with RRT), rrt_before_day1 (bool), rrt_start_day (float or NaN).
    death_hr: dict or None; colour_rule: "ci90" or "wy"."""
    y_top, h_ab, h_c, h_d = 0.42, 2.55, 0.80, 0.80
    y_c = y_top + h_ab + 0.72
    y_d = y_c
    y_l = y_c + h_c + 0.55
    W, H = FIG_W_IN, y_l + 0.50 + 0.05
    fig = plt.figure(figsize=(W, H))

    vals = pd.concat([a_df, b_df])[["low", "high", "low90", "high90"]].astype(float).values
    xlim = max(3.5, float(np.ceil(np.nanmax(np.abs(vals)) * 2) / 2))

    x_a, x_b, w_ab = 1.25, 4.75, 2.35
    axA = _ax_in(fig, x_a, y_top, w_ab, h_ab)
    axB = _ax_in(fig, x_b, y_top, w_ab, h_ab)
    _draw_forest_panel(axA, a_df, xlim, colour_rule)
    _draw_forest_panel(axB, b_df, xlim, colour_rule)

    # ---- c: median time to death and number of deaths
    axC = _ax_in(fig, x_a, y_c, w_ab, h_c)
    offs = {"ITPP": 0.17, "Placebo": -0.17}
    markers = {"ITPP": "o", "Placebo": "D"}
    faces = {"ITPP": GROUP_LINE, "Placebo": "white"}
    SEP_X, COL_X, X_RIGHT = 14.65, 15.8, 17.0
    for g in ["ITPP", "Placebo"]:
        p = patients[patients.arm == g]
        yy = offs[g]
        dd = p.loc[p.died, "end_day"]
        if len(dd):
            axC.plot([0, dd.median()], [yy, yy], color=GROUP_LINE, lw=0.8, alpha=0.8, zorder=2)
            axC.scatter(dd.median(), yy, s=22, marker=markers[g], facecolor=faces[g],
                        edgecolor=GROUP_LINE, linewidth=0.7, zorder=3, clip_on=False)
        axC.text(COL_X, yy, f"{len(dd)}/{len(p)}", ha="center", va="center", fontsize=6.5, color=GROUP_LINE)
    axC.text(COL_X, 0.42, "Events\n(n/N)", ha="center", va="bottom", fontsize=6.5,
             color=GROUP_LINE, linespacing=1.1)
    axC.axvline(SEP_X, color=GRID, lw=0.6)
    axC.set_xlim(-0.35, X_RIGHT)
    axC.set_ylim(-0.45, 0.45)
    medians = [float(patients.loc[(patients.arm == g) & patients.died, "end_day"].median())
               for g in ["ITPP", "Placebo"]]
    axC.set_xticks(sorted({0, 1, 2, 3, 4, 5, 6, 7, 14} | {m for m in medians if np.isfinite(m)}))
    axC.spines["bottom"].set_bounds(0, 14)
    axC.set_yticks([0.0])
    axC.set_yticklabels(["Death"])
    axC.tick_params(axis="y", length=0, pad=4)
    axC.grid(axis="x", color=GRID, lw=0.4)
    axC.set_axisbelow(True)
    _xlabel_under(axC, "Median time to death (days)", 7.0, h_c)
    _despine(axC)

    # ---- d: Bayesian hazard ratio for death
    axD = _ax_in(fig, x_b, y_d, w_ab, h_d)
    if death_hr is not None:
        hr, low, high, pr = (death_hr["hr_median"], death_hr["cri_low"],
                             death_hr["cri_high"], death_hr["pr_hr_below_1"])
        col = POS if hr < 1 else NEG
        axD.plot([low, high], [0, 0], color="#7B8794", lw=1.0, ls="--", solid_capstyle="butt", zorder=1)
        axD.scatter(hr, 0, s=22, color=col, edgecolor="white", linewidth=0.5, zorder=3)
        axD.text(2.55, 0.12, f"HR {hr:.2f}; Pr(HR<1)={pr:.3f}", va="bottom", ha="right",
                 fontsize=6.3, color=BLACK)
    axD.axvline(1, color=BLACK, lw=0.6, ls="--", zorder=0)
    axD.set_xlim(0, 2.6)
    axD.set_ylim(-0.45, 0.6)
    axD.set_xticks([0, 0.5, 1, 1.5, 2, 2.5])
    axD.set_xticklabels(["0", "0.5", "1", "1.5", "2", "2.5"])
    axD.set_yticks([0.0])
    axD.set_yticklabels(["Death"])
    axD.tick_params(axis="y", length=0, pad=4)
    axD.grid(axis="x", color=GRID, lw=0.4)
    axD.set_axisbelow(True)
    _xlabel_under(axD, "Bayesian hazard ratio (ITPP vs placebo)", 1.3, h_d)
    _despine(axD)

    # ---- shared legend
    axL = _ax_in(fig, 0.3, y_l, W - 0.6, 0.50)
    axL.axis("off")
    handles = [
        Line2D([0], [0], color="#7B8794", lw=0.9, label="95% CI"),
        Line2D([0], [0], color=POS, lw=2.8, label="90% CI"),
        Line2D([0], [0], color="#7B8794", lw=1.0, ls="--", label="95% CrI (Bayesian)"),
        Line2D([0], [0], marker="o", color=BLACK, lw=0, markersize=4, label="D0–D4"),
        Line2D([0], [0], marker="s", color=BLACK, lw=0, markersize=4, label="D0–D14"),
        _blank_handle(),
        Line2D([0], [0], marker="o", color=POS, lw=0, markersize=4, label="Positive effect"),
        Line2D([0], [0], marker="o", color=NEG, lw=0, markersize=4, label="Negative effect"),
        Line2D([0], [0], marker="o", color=NULL, lw=0, markersize=4,
               label="90% CI includes 0" if colour_rule == "ci90" else "Westfall–Young P > 0.05"),
        Line2D([0], [0], marker="o", color=GROUP_LINE, markerfacecolor=GROUP_LINE,
               markeredgecolor=GROUP_LINE, lw=0, markersize=4, label="ITPP"),
        Line2D([0], [0], marker="D", color=GROUP_LINE, markerfacecolor="white",
               markeredgecolor=GROUP_LINE, lw=0, markersize=4, label="Placebo"),
        _blank_handle(),
    ]
    axL.legend(handles=handles, loc="center", ncol=4, frameon=False, handletextpad=0.5,
               columnspacing=1.3, labelspacing=0.35, borderaxespad=0)

    for letter, x, yt in [("a", 0.06, y_top), ("b", x_b - 0.95, y_top),
                          ("c", 0.06, y_c), ("d", x_b - 0.95, y_d)]:
        _panel_letter(fig, x, yt, letter)

    _save_figure(fig, out_base)
    plt.close(fig)


# ============================================================
# FIGURE 3 - correlations + Bayesian effects
# ============================================================
HEATMAP_A = ("PLACEBO", ["PAI-1", "CCL2_MCP1", "IL6_ELISA"],
             ["apache_ii", "time_in_study_days", "ventilation_hours_total", "catecholamines_hours_total"])
HEATMAP_B = ("ITPP", ["CD44", "CXCL8_Legendplex", "MMP2", "TGFB1"],
             ["pao2_fio2", "time_in_study_days", "ventilation_hours_total", "fibrinogen_mg_dl"])


def make_figure_3(corr, group_conj, inter_conj, inter_mcmc, out_base):
    """a, b: Kendall heatmaps; c: Bayesian group effects; d: interaction screen;
    e: interaction models refitted with MCMC."""
    lookup = corr.set_index(["treatment", "biomarker", "outcome"])

    def heatmap_panel(ax, arm, rows, cols):
        data = pd.DataFrame(index=rows, columns=cols, dtype=float)
        pvals = data.copy()
        for r in rows:
            for c in cols:
                if (arm, r, c) in lookup.index:
                    data.loc[r, c] = lookup.loc[(arm, r, c), "kendall_tau_b"]
                    pvals.loc[r, c] = lookup.loc[(arm, r, c), "p_exact"]
        sns.heatmap(data, ax=ax, cmap="RdBu_r", vmin=-1, vmax=1, center=0,
                    linewidths=0.6, linecolor="white", cbar=False, annot=False,
                    mask=data.isna(), xticklabels=False, yticklabels=False)
        for i, r in enumerate(rows):
            for j, c in enumerate(cols):
                if pd.notna(data.loc[r, c]):
                    tau, p = data.loc[r, c], pvals.loc[r, c]
                    label = f"{tau:.2f}".replace("-", "−")
                    if p < 0.05:
                        label += f"\np={p:.4f}"
                    ax.text(j + 0.5, i + 0.5, label, ha="center", va="center",
                            fontsize=6.3, linespacing=1.15,
                            color="white" if abs(tau) > 0.55 else BLACK,
                            fontweight="bold" if p < 0.05 else "normal")
        ax.set_xticks(np.arange(len(cols)) + 0.5)
        ax.set_xticklabels([plot_label(c).replace("ICU days during the study", "ICU days\nduring the study")
                            for c in cols], rotation=35, ha="right",
                           rotation_mode="anchor", fontsize=7)
        ax.set_yticks(np.arange(len(rows)) + 0.5)
        ax.set_yticklabels([plot_label(r) for r in rows], rotation=0, fontsize=7)
        ax.tick_params(length=0, pad=3)
        ax.set_xlabel("")
        ax.set_ylabel("")
        for s in ax.spines.values():
            s.set_visible(False)

    def forest(ax, df, xlim):
        n = len(df)
        y = np.arange(n)[::-1]
        for yi, (_, row) in zip(y, df.iterrows()):
            col = POS if row["median"] > 0 else NEG
            ax.plot([row["low"], row["high"]], [yi, yi], color=col, lw=1.6, solid_capstyle="butt")
            ax.scatter(row["median"], yi, s=18, color=col, edgecolor="white", linewidth=0.5, zorder=3)
        ax.axvline(0, color=BLACK, lw=0.6, ls="--")
        ax.set_yticks(y)
        ax.set_yticklabels([plot_label(v) for v in df["label"]])
        ax.tick_params(axis="y", length=0, pad=4)
        ax.set_ylim(-0.6, max(n, 1) - 0.4)
        ax.set_xlim(*xlim)
        ax.set_xticks(np.arange(-int(xlim[1]), int(xlim[1]) + 1))
        ax.set_xlabel("Posterior effect; median (95% CrI)")
        ax.grid(axis="x", color=GRID, lw=0.4)
        ax.set_axisbelow(True)
        _despine(ax)

    def as_plot(df, label_fn):
        return pd.DataFrame({"label": [label_fn(r) for _, r in df.iterrows()],
                             "median": df["median"].values, "low": df["cri_low"].values,
                             "high": df["cri_high"].values})

    grp = lambda r: r["outcome"]
    inter = lambda r: f"{plot_label(r['biomarker'])} × {plot_label(r['outcome'])}"
    c_df = as_plot(group_conj, grp)
    d_df = as_plot(inter_conj, inter)
    e_df = as_plot(inter_mcmc, inter)

    P_ = 0.28
    h_c = len(c_df) * P_ + 0.2
    h_d = max(len(d_df), 1) * P_ + 0.2
    h_e = max(len(e_df), 1) * P_ + 0.2
    y_h, CELL = 0.42, 0.40
    y_cb = y_h + CELL * 4 + 0.58
    y_1 = y_cb + 0.75
    y_e = y_1 + h_c + 0.62          # e sits under c in the left column
    y_l = max(y_e + h_e, y_1 + h_d) + 0.50
    W, H = FIG_W_IN, y_l + 0.22 + 0.08
    fig = plt.figure(figsize=(W, H))
    xL, wL = 0.95, 2.25
    xR, wR = 4.80, 2.30
    xLf, wLf = 1.45, 1.75           # forest panels in the left column (room for interaction labels)

    axHA = _ax_in(fig, xL, y_h, wL, CELL * len(HEATMAP_A[1]))
    axHB = _ax_in(fig, xR, y_h, wR, CELL * len(HEATMAP_B[1]))
    heatmap_panel(axHA, *HEATMAP_A)
    heatmap_panel(axHB, *HEATMAP_B)

    cax = _ax_in(fig, (W - 1.8) / 2, y_cb, 1.8, 0.09)
    sm = plt.cm.ScalarMappable(cmap="RdBu_r", norm=plt.Normalize(-1, 1))
    sm.set_array([])
    cb = fig.colorbar(sm, cax=cax, orientation="horizontal", ticks=[-1, -0.5, 0, 0.5, 1])
    cb.set_label("Kendall τ", fontsize=7, labelpad=2)
    cb.outline.set_linewidth(0.5)
    cb.ax.tick_params(labelsize=6.5, length=2, width=0.5, pad=2)

    forest(_ax_in(fig, xLf, y_1, wLf, h_c), c_df, (-3.1, 3.1))
    forest(_ax_in(fig, xR, y_1, wR, h_d), d_df, (-3.1, 3.1))
    forest(_ax_in(fig, xLf, y_e, wLf, h_e), e_df, (-3.1, 3.1))

    axLg = _ax_in(fig, (W - 2.4) / 2, y_l, 2.4, 0.22)
    axLg.axis("off")
    axLg.legend(handles=[
        Line2D([0], [0], marker="o", color=POS, lw=0, markersize=4, label="Positive effect"),
        Line2D([0], [0], marker="o", color=NEG, lw=0, markersize=4, label="Negative effect"),
    ], loc="center", ncol=2, frameon=False, handletextpad=0.4, columnspacing=1.4, borderaxespad=0)

    for letter, x, yt in [("a", 0.06, y_h), ("b", xR - 0.60, y_h),
                          ("c", 0.06, y_1), ("d", xR - 1.40, y_1),
                          ("e", 0.06, y_e)]:
        _panel_letter(fig, x, yt, letter)

    _save_figure(fig, out_base)
    plt.close(fig)
