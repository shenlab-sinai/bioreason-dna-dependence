"""Fig S3. Follow rates, log odds and prediction changes of the ClinVar DNA-LLMs.

DNA-only and DNA+evidence models: 1.7B, main training run of each, final checkpoint.

a  Follow rates on the 1,000-variant test subset, among variants answered correctly with intact inputs (Wilson 95% CI):
   DNA follow rate (DNA swap) and evidence follow rate (evidence swap).
b  Log odds log P(pathogenic) - log P(benign) of the first answer token per variant, by true class (full test set),
   capped at +-32 (an underflowed benign log probability gives +inf, drawn at the cap); white dot = median.
c  Predicted class of each variant under the two models: blocks = predicted class (filled by true class), ribbons =
   variants, colored by true class; dark ribbons are variants whose prediction changed between the models.

Data: figures/data/figS3_a_follow_rates.csv and figures/data/clinvar_per_variant.csv (written by export/export_figS3.py).
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, PathPatch, Rectangle
from matplotlib.path import Path

import style as st
from style import COLORS, INK

DNA_EVIDENCE_COLOR = COLORS["dna_real"]
DNA_ONLY_COLOR = COLORS["dna_only"]
BENIGN_COLOR, PATHOGENIC_COLOR = "#56B4E9", "#D55E00"
LOG_ODDS_CAP = 32.0


def is_pathogenic(labels):
    return (np.asarray(labels) == "pathogenic").astype(int)


# ---------------------------------------------------------------- data
per_variant = st.data("clinvar_per_variant.csv", dtype={"variation_id": str, "gene": str}, keep_default_na=False)
score_columns = [c for c in per_variant.columns if c.endswith(("_lp_pathogenic", "_lp_benign", "_log_odds"))]
per_variant[score_columns] = per_variant[score_columns].astype(float)
true_class = is_pathogenic(per_variant.true_label)
dna_only_pred = is_pathogenic(per_variant.dna_only_pred)
dna_evidence_pred = is_pathogenic(per_variant.dna_evidence_pred)

follow_rates = st.data("figS3_a_follow_rates.csv")
evidence_swap = follow_rates[follow_rates.test == "evidence swap"].iloc[0]
print("evidence follow rate", np.round((evidence_swap.follow_rate, evidence_swap.lo, evidence_swap.hi, evidence_swap.n), 2))

log_probs = {model: pd.DataFrame({"label": per_variant.true_label, "lp_pathogenic": per_variant[f"{prefix}_lp_pathogenic"],
                                  "lp_benign": per_variant[f"{prefix}_lp_benign"]})
             for model, prefix in (("DNA-only", "dna_only"), ("DNA+evidence", "dna_evidence"))}

# ---------------------------------------------------------------- figure
FIG_W, FIG_H = st.WIDTH_2COL, 2.55
fig = plt.figure(figsize=(FIG_W, FIG_H))
MODEL_ROWS = [(1.0, "DNA-only model"), (0.0, "DNA+evidence model")]
MODEL_ROWS_YLIM = (-0.6, 1.6)
TOP_Y, TOP_H = 0.68, 1.70

# a: follow rates
ax_a = st.axes_in(fig, 1.02, TOP_Y, 1.18, TOP_H)
for model, row_y, color in (("DNA-only", 1.0, DNA_ONLY_COLOR), ("DNA+evidence", 0.0, DNA_EVIDENCE_COLOR)):
    row = follow_rates[(follow_rates.model == model) & (follow_rates.test == "DNA swap")].iloc[0]
    lo, hi = st.wilson(int(row.k), int(row.n))
    st.errbar(ax_a, lo, hi, row_y + 0.12, color)
    ax_a.plot(row.follow_rate, row_y + 0.12, zorder=3, **st.mk("D", color))
    print("a DNA follow", model, round(row.follow_rate, 1), int(row.n))
st.errbar(ax_a, evidence_swap.lo, evidence_swap.hi, -0.12, DNA_EVIDENCE_COLOR)
ax_a.plot(evidence_swap.follow_rate, -0.12, zorder=3, **st.mk("o", "white", edge=DNA_EVIDENCE_COLOR))
ax_a.set_xlim(0, 100); ax_a.set_xticks([0, 25, 50, 75, 100]); ax_a.set_xlabel("Follow rate (%)")
ax_a.set_ylim(*MODEL_ROWS_YLIM); ax_a.set_yticks([y for y, _ in MODEL_ROWS], [label for _, label in MODEL_ROWS])
st.clean_y(ax_a); st.xgrid(ax_a)

# b: log odds of the pathogenic class, by true class
ax_b = st.axes_in(fig, 2.82, TOP_Y, 1.62, TOP_H)
VIOLIN_X = {("benign", "DNA-only"): 0.0, ("benign", "DNA+evidence"): 0.8,
            ("pathogenic", "DNA-only"): 2.0, ("pathogenic", "DNA+evidence"): 2.8}
for (true_label, model), x in VIOLIN_X.items():
    rows = log_probs[model][log_probs[model].label == true_label]
    log_odds = (rows.lp_pathogenic - rows.lp_benign).clip(-LOG_ODDS_CAP, LOG_ODDS_CAP).dropna().values
    violin = ax_b.violinplot([log_odds], positions=[x], widths=0.7, showextrema=False, bw_method=0.15)
    color = DNA_ONLY_COLOR if model == "DNA-only" else DNA_EVIDENCE_COLOR
    for body in violin["bodies"]:
        body.set_facecolor(color); body.set_edgecolor(INK); body.set_linewidth(0.4); body.set_alpha(0.85)
    median = float(np.median(log_odds))
    ax_b.plot([x], [median], marker="o", ms=3.6, mfc="white", mec=INK, mew=0.7, zorder=4, ls="none")
    print("b", true_label, model, "median log odds", round(median, 2), "n", len(log_odds),
          "at cap", int((np.abs(log_odds) >= LOG_ODDS_CAP).sum()))
ax_b.set_xticks([0.4, 2.4], ["Benign variants", "Pathogenic variants"]); ax_b.tick_params(axis="x", length=0)
ax_b.set_ylim(-LOG_ODDS_CAP - 1.5, LOG_ODDS_CAP + 1.5); ax_b.set_yticks([-30, -20, -10, 0, 10, 20, 30])
ax_b.set_ylabel("Log odds, pathogenic vs benign")
ax_b.axhline(0, color=st.CHANCE, lw=st.CHANCE_LW, ls=st.CHANCE_DASH, zorder=1)

# c: alluvial plot of predicted classes
ax_c = st.axes_in(fig, 4.80, TOP_Y, 1.56, TOP_H)
n_variants = len(true_class)
BLOCK_GAP = 0.04 * n_variants
LEFT_X, RIGHT_X, BLOCK_WIDTH = 0.0, 1.0, 0.30
PREDICTED_CLASSES = [(0, "Called\nbenign"), (1, "Called\npathogenic")]
block_bottom = {}
for side, predictions in (("L", dna_only_pred), ("R", dna_evidence_pred)):
    y = 0.0
    for predicted, _ in PREDICTED_CLASSES:
        block_bottom[(side, predicted)] = y
        y += int((predictions == predicted).sum()) + BLOCK_GAP


def n_with(left_pred, right_pred, true_label):
    return int(((dna_only_pred == left_pred) & (dna_evidence_pred == right_pred) & (true_class == true_label)).sum())


left_end, right_end = {}, {}
left_offset = {p: block_bottom[("L", p)] for p, _ in PREDICTED_CLASSES}
right_offset = {p: block_bottom[("R", p)] for p, _ in PREDICTED_CLASSES}
for left_pred, _ in PREDICTED_CLASSES:
    for true_label in (0, 1):
        for right_pred, _ in PREDICTED_CLASSES:
            height = n_with(left_pred, right_pred, true_label)
            left_end[(left_pred, true_label, right_pred)] = (left_offset[left_pred], height)
            left_offset[left_pred] += height
for right_pred, _ in PREDICTED_CLASSES:
    for true_label in (0, 1):
        for left_pred, _ in PREDICTED_CLASSES:
            height = n_with(left_pred, right_pred, true_label)
            right_end[(left_pred, true_label, right_pred)] = (right_offset[right_pred], height)
            right_offset[right_pred] += height
RIBBON_CODES = [Path.MOVETO, Path.CURVE4, Path.CURVE4, Path.CURVE4, Path.LINETO, Path.CURVE4, Path.CURVE4,
                Path.CURVE4, Path.CLOSEPOLY]
for ribbon, (left_y, height) in left_end.items():
    if height == 0:
        continue
    right_y = right_end[ribbon][0]
    left_pred, true_label, right_pred = ribbon
    x0, x1 = LEFT_X + BLOCK_WIDTH, RIGHT_X - BLOCK_WIDTH
    vertices = [(x0, left_y), (0.5, left_y), (0.5, right_y), (x1, right_y), (x1, right_y + height),
                (0.5, right_y + height), (0.5, left_y + height), (x0, left_y + height), (x0, left_y)]
    ax_c.add_patch(PathPatch(Path(vertices, RIBBON_CODES), fc=BENIGN_COLOR if true_label == 0 else PATHOGENIC_COLOR,
                             ec="none", alpha=0.25 if left_pred == right_pred else 0.85, zorder=1))
for side, block_x, predictions in (("L", LEFT_X, dna_only_pred), ("R", RIGHT_X - BLOCK_WIDTH, dna_evidence_pred)):
    for predicted, label in PREDICTED_CLASSES:
        y = block_bottom[(side, predicted)]
        for true_label in (0, 1):
            height = int(((predictions == predicted) & (true_class == true_label)).sum())
            ax_c.add_patch(Rectangle((block_x, y), BLOCK_WIDTH, height,
                                     fc=BENIGN_COLOR if true_label == 0 else PATHOGENIC_COLOR, ec="none", zorder=2))
            y += height
        block_size = int((predictions == predicted).sum())
        ax_c.add_patch(Rectangle((block_x, block_bottom[(side, predicted)]), BLOCK_WIDTH, block_size,
                                 fc="none", ec=INK, lw=0.6, zorder=3))
        ax_c.text(block_x + BLOCK_WIDTH / 2, block_bottom[(side, predicted)] + block_size / 2, f"{label}\n{block_size:,}",
                  ha="center", va="center", fontsize=st.FS_TICK, color=INK, zorder=4, linespacing=1.0,
                  bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85))
ax_c.set_xlim(-0.02, 1.02); ax_c.set_ylim(-0.01 * n_variants, n_variants + BLOCK_GAP + 0.01 * n_variants)
ax_c.set_xticks([LEFT_X + BLOCK_WIDTH / 2, RIGHT_X - BLOCK_WIDTH / 2], ["DNA-only", "DNA+evidence"])
ax_c.tick_params(axis="x", length=0)
ax_c.set_yticks([])
for spine in ("left", "bottom"):
    ax_c.spines[spine].set_visible(False)
ax_c.set_xlabel("Model")

for ax, letter, x_in in ((ax_a, "a", 0.0), (ax_b, "b", 2.36), (ax_c, "c", 4.62)):
    st.panel_letter(fig, ax, letter, x_in=x_in, dy_in=0.06)
LEGEND_GREY = "#8C8C8C"
fig.legend(handles=[Line2D([], [], label="DNA swap", **st.mk("D", LEGEND_GREY)),
                    Line2D([], [], label="Evidence swap", **st.mk("o", "white", edge=LEGEND_GREY)),
                    Patch(fc=DNA_ONLY_COLOR, ec="none", label="DNA only"),
                    Patch(fc=DNA_EVIDENCE_COLOR, ec="none", label="DNA and evidence"),
                    Patch(fc=BENIGN_COLOR, ec="none", label="True benign"),
                    Patch(fc=PATHOGENIC_COLOR, ec="none", label="True pathogenic")],
           loc="upper center", bbox_to_anchor=(0.5, 0.15 / FIG_H), ncol=6, frameon=False, fontsize=st.FS_TICK,
           handlelength=1.0, handletextpad=0.3, columnspacing=1.2, borderaxespad=0)
st.save(fig, "figS3")
