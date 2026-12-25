"""Fig S4. Influence of reasoning traces on final predictions.

a  Trace swap (forced choice): percentage of answers equal to the answer argued by the inserted donor trace, among
   examples answered correctly with the model's own trace (Wilson 95% CI). Light markers: donor trace with every
   sentence that names an answer removed.
b  Trace truncation: accuracy when the model answers after the first 0 to 100% of its own trace (Wilson 95% bands);
   ClinVar on top, KEGG below. Dotted line: macro-F1 of the ClinVar 1.7B model (for the 4B model, macro-F1 is within
   0.1 pp of accuracy).
c  KEGG traces that state a genomic position: percentage in which the position is correct and percentage in which it
   occurs verbatim in the training traces (intact DNA; Wilson 95% CIs).

Data: figures/data/figS4_*.csv (written by export/export_figS4.py).
"""
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

import style as st
from style import COLORS, INK

PURPLE, LIGHT_PURPLE, DARK_PURPLE = COLORS["reasoning"], COLORS["reasoning_light"], COLORS["dark_purple"]
MARKER = {"1.7B": "o", "4B": "s", "held-out gene": "^"}   # marker = model, the same in a, b and c

trace_swap = st.data("figS4_a_trace_swap.csv")
clinvar_truncation = st.data("figS4_b_clinvar_truncation.csv")
kegg_truncation = st.data("figS4_b_kegg_truncation.csv")
kegg_claims = st.data("figS4_c_kegg_claims.csv")

# ---------------------------------------------------------------- layout (inches)
FIG_W, FIG_H = st.WIDTH_2COL, 3.90
fig = plt.figure(figsize=(FIG_W, FIG_H))
ROW_LABEL_X = 0.02                       # x of the row labels and group headers of a and c
FOREST_X0, FOREST_W = 1.24, 1.98         # a and c
CURVE_X0, CURVE_W = 3.92, 1.86           # b
SWAP_Y0, SWAP_H = 1.97, 1.78
CLAIMS_Y0, CLAIMS_H = 0.69, 0.74
CURVE_H = 1.40
KEGG_CURVE_Y0, CLINVAR_CURVE_Y0 = 0.69, 0.69 + CURVE_H + 0.26


def format_forest(ax, xlim, xticks, xlabel):
    ax.set_xlim(*xlim); ax.set_xticks(xticks)
    ax.set_xlabel(xlabel)
    st.clean_y(ax); st.xgrid(ax)
    ax.set_yticks([])


def add_row_label(ax, y, text, header=False):
    """Row label at a fixed x in inches from the figure's left edge (headers bold, items indented)."""
    fig_w = fig.get_size_inches()[0]
    position = ax.get_position()
    x_axes = ((ROW_LABEL_X + (0 if header else st.ROW_INDENT)) / fig_w - position.x0) / position.width
    ax.text(x_axes, y, text, transform=ax.get_yaxis_transform(), ha="left", va="center", fontsize=st.FS_TICK,
            fontweight="bold" if header else "normal", clip_on=False)


# ---------------------------------------------------------------- a: trace swap
ax_swap = st.axes_in(fig, FOREST_X0, SWAP_Y0, FOREST_W, SWAP_H)
SWAP_GROUPS = [("ClinVar", [("ClinVar, 1.7B", "1.7B", "1.7B"), ("ClinVar, 4B", "4B", "4B")]),
               ("KEGG", [("KEGG released split, 1.7B", "Released split, 1.7B", "1.7B"),
                         ("KEGG released split, 4B", "Released split, 4B", "4B"),
                         ("KEGG held-out-gene split, 1.7B", "Held-out-gene split, 1.7B", "held-out gene")])]
DONOR_OFFSET = 0.19     # full donor trace above the row center, stripped donor trace below
y = 0.0
for group, members in SWAP_GROUPS:
    add_row_label(ax_swap, y, group, header=True); y -= 1.0
    for data_label, row_label, model in members:
        for _, row in trace_swap[trace_swap.label == data_label].iterrows():
            is_full_trace = row.cond == "full"
            point_y = y + (DONOR_OFFSET if is_full_trace else -DONOR_OFFSET)
            lo, hi = st.wilson(row.k, row.n)
            st.errbar(ax_swap, lo, hi, point_y, DARK_PURPLE if is_full_trace else PURPLE)
            ax_swap.plot(row.pct, point_y, zorder=3, **st.mk(MARKER[model], DARK_PURPLE if is_full_trace else LIGHT_PURPLE))
        add_row_label(ax_swap, y, row_label); y -= 1.0
    y -= 0.1
ax_swap.set_ylim(y + 0.45, 0.55)
format_forest(ax_swap, (30, 102), [40, 60, 80, 100], "Trace follow rate (%)")

# ---------------------------------------------------------------- c: KEGG claim audit
CLAIM_MODELS = [("Released split, 1.7B", "1.7B"), ("Released split, 4B", "4B"), ("Held-out-gene split, 1.7B", "held-out gene")]
CLAIMS = [("pos_matches_true|claimed", "Stated position\nis correct"),
          ("pos_seen_in_train|claimed", "Stated position occurs\nin training traces")]
ax_claims = st.axes_in(fig, FOREST_X0, CLAIMS_Y0, FOREST_W, CLAIMS_H)
for claim_index, (claim, claim_label) in enumerate(CLAIMS):
    row_y = -claim_index
    for model_index, (model, marker_key) in enumerate(CLAIM_MODELS):
        row = kegg_claims[(kegg_claims.model == model) & (kegg_claims.claim == claim)].iloc[0]
        lo, hi = st.wilson(int(row.k), int(row.n))
        point_y = row_y + (1 - model_index) * 0.24
        st.errbar(ax_claims, lo, hi, point_y, PURPLE)
        ax_claims.plot(row.pct, point_y, zorder=3, **st.mk(MARKER[marker_key], PURPLE))
    add_row_label(ax_claims, row_y, claim_label, header=False)
ax_claims.set_ylim(-1.45, 0.45)
format_forest(ax_claims, (-2, 72), [0, 20, 40, 60], "KEGG traces (%)")

# ---------------------------------------------------------------- b: trace truncation (ClinVar over KEGG)
ax_clinvar = st.axes_in(fig, CURVE_X0, CLINVAR_CURVE_Y0, CURVE_W, CURVE_H)
ax_kegg = st.axes_in(fig, CURVE_X0, KEGG_CURVE_Y0, CURVE_W, CURVE_H, sharex=ax_clinvar, sharey=ax_clinvar)


def plot_curve(ax, xs, ys, lo, hi, marker_key):
    ax.fill_between(xs, lo, hi, color=PURPLE, alpha=0.15, lw=0, zorder=1)
    ax.plot(xs, ys, ls="-", color=PURPLE, lw=0.9, zorder=2)
    marker = MARKER[marker_key]
    ax.plot(xs, ys, zorder=3, **st.mk(marker, PURPLE, ms=st.MS[marker] - 0.4))


clinvar_end = {}
for model_name, size in (("1.7B reasoning model", "1.7B"), ("4B reasoning model", "4B")):
    curve = clinvar_truncation[clinvar_truncation.model == model_name].sort_values("trace_kept_pct")
    plot_curve(ax_clinvar, curve.trace_kept_pct, curve.accuracy, curve.acc_lo, curve.acc_hi, size)
    clinvar_end[size] = curve.accuracy.iloc[-1]
    if size == "1.7B":   # macro-F1 differs from accuracy only for the 1.7B model
        ax_clinvar.plot(curve.trace_kept_pct, curve.macro_f1, ls=(0, (1, 1.2)), color=PURPLE, lw=0.9, zorder=2)
        macro_f1_at_25 = curve.set_index("trace_kept_pct").macro_f1[25]
st.chance_line(ax_clinvar, 50, vertical=False)
st.direct_label(ax_clinvar, 106, clinvar_end["1.7B"] + 3.2, "1.7B", role="reasoning", color=DARK_PURPLE)
st.direct_label(ax_clinvar, 106, clinvar_end["4B"] - 3.2, "4B", role="reasoning", color=DARK_PURPLE)
st.direct_label(ax_clinvar, 29, macro_f1_at_25 - 6.5, "1.7B, macro-F1", color=DARK_PURPLE, ha="left", va="center")
st.direct_label(ax_clinvar, 100, 48.5, "Chance", color=st.CHANCE, ha="right", va="top")

kegg_end = {}
for model, marker_key in (("KEGG released split, 1.7B", "1.7B"), ("KEGG released split, 4B", "4B"),
                          ("KEGG held-out-gene split, 1.7B", "held-out gene")):
    curve = kegg_truncation[kegg_truncation.model == model].sort_values("trace_kept_pct")
    plot_curve(ax_kegg, curve.trace_kept_pct, curve.acc_forced, curve.acc_lo, curve.acc_hi, marker_key)
    kegg_end[marker_key] = curve.acc_forced.iloc[-1]
st.direct_label(ax_kegg, 106, kegg_end["4B"] + 2.5, "4B", color=DARK_PURPLE)
st.direct_label(ax_kegg, 106, kegg_end["1.7B"] - 3.5, "1.7B", color=DARK_PURPLE)
st.direct_label(ax_kegg, 106, kegg_end["held-out gene"], "Held-out-gene\nsplit, 1.7B", color=DARK_PURPLE, linespacing=1.0)

ax_clinvar.set_xticks([0, 25, 50, 75, 100]); ax_clinvar.set_xlim(-5, 104)
ax_clinvar.set_ylim(30, 100); ax_clinvar.set_yticks([40, 60, 80, 100])
ax_clinvar.tick_params(axis="x", labelbottom=False)
ax_kegg.set_xlabel("Own trace kept (%)")
for ax, task in ((ax_clinvar, "ClinVar"), (ax_kegg, "KEGG")):
    ax.set_ylabel("Accuracy (%)")
    ax.grid(axis="y", color=st.GRID, lw=st.GRID_LW); ax.set_axisbelow(True)
    ax.text(0.03, 0.97, task, transform=ax.transAxes, ha="left", va="top", fontsize=st.FS_LABEL)

st.panel_letter(fig, ax_swap, "a", x_in=0.0, dy_in=0.10)
st.panel_letter(fig, ax_claims, "c", x_in=0.0, dy_in=0.10)
st.panel_letter(fig, ax_clinvar, "b", x_in=CURVE_X0 - 0.42, dy_in=0.10)
fig.legend(handles=[Line2D([], [], label="1.7B", **st.mk("o", PURPLE)), Line2D([], [], label="4B", **st.mk("s", PURPLE)),
                    Line2D([], [], label="1.7B, KEGG held-out-gene split", **st.mk("^", PURPLE)),
                    Patch(fc=DARK_PURPLE, ec=INK, lw=0.5, label="Full donor trace"),
                    Patch(fc=LIGHT_PURPLE, ec=INK, lw=0.5, label="Donor trace, answer-naming sentences removed")],
           loc="upper center", bbox_to_anchor=(0.5, 0.22 / FIG_H), ncol=5, frameon=False, fontsize=st.FS_TICK,
           handlelength=1.3, handletextpad=0.4, columnspacing=1.2, borderaxespad=0)
st.save(fig, "figS4")
