"""Fig 3. DNA dependence in ClinVar prediction under gene-disjoint evaluation.

DNA-only and DNA+evidence models: 1.7B, main training run of each, final checkpoint.

a  Follow rates on the 1,000-variant test subset, among variants answered correctly with intact inputs (Wilson 95% CI):
   DNA follow rate (DNA swap) and evidence follow rate (evidence swap).
b  DNA contribution (macro-F1 with intact DNA minus macro-F1 with perturbed DNA, 1,000-variant subset) under sequence
   shuffle and DNA swap, with gene-level bootstrap CIs.
c  Macro-F1 on the full test set: classical models and the two DNA-LLMs; gene-level bootstrap CIs.
d  Change in macro-F1 from adding the evidence record: XGBoost (NT + evidence) minus XGBoost (NT), and DNA+evidence
   model minus DNA-only model; gene-level bootstrap 95% CIs.
e  Log odds log P(pathogenic) - log P(benign) of the first answer token per variant, by true class (full test set),
   capped at +-32 (an underflowed benign log probability gives +inf, drawn at the cap); white dot = median.
f  Predicted class of each variant under the two models: blocks = predicted class (filled by true class), ribbons =
   variants, colored by true class; dark ribbons are variants whose prediction changed between the models.

Data: figures/data/fig3_*.csv (written by export/export_fig3.py). The LLM values of c and d, and all of e and f, are
computed here from the per-variant table fig3_per_variant.csv.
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
EVIDENCE_ONLY_COLOR = COLORS["text_only"]
BENIGN_COLOR, PATHOGENIC_COLOR = "#56B4E9", "#D55E00"
LOG_ODDS_CAP = 32.0   # largest finite |log odds| is 31.6; +inf (benign log probability underflow) is drawn at the cap


def macro_f1(y_true, y_pred):
    """Macro-F1 (%) over the two classes, coded 0 (benign) and 1 (pathogenic)."""
    per_class_f1 = []
    for label in (0, 1):
        true_pos = np.sum((y_pred == label) & (y_true == label))
        false_pos = np.sum((y_pred == label) & (y_true != label))
        false_neg = np.sum((y_pred != label) & (y_true == label))
        denominator = 2 * true_pos + false_pos + false_neg
        per_class_f1.append(2 * true_pos / denominator if denominator else 0.0)
    return 100 * np.mean(per_class_f1)


def is_pathogenic(labels):
    return (np.asarray(labels) == "pathogenic").astype(int)


# ---------------------------------------------------------------- data
per_variant = st.data("fig3_per_variant.csv", dtype={"variation_id": str, "gene": str}, keep_default_na=False)
score_columns = [c for c in per_variant.columns if c.endswith(("_lp_pathogenic", "_lp_benign", "_log_odds"))]
per_variant[score_columns] = per_variant[score_columns].astype(float)   # "-inf"/"inf" strings -> floats
true_class = is_pathogenic(per_variant.true_label)
dna_only_pred = is_pathogenic(per_variant.dna_only_pred)
dna_evidence_pred = is_pathogenic(per_variant.dna_evidence_pred)
genes = per_variant.gene.values

llm_macro_f1 = {}
for model, predictions in (("DNA-only", dna_only_pred), ("DNA+evidence", dna_evidence_pred)):
    lo, hi = st.gene_boot(lambda rows, p=predictions: macro_f1(true_class[rows], p[rows]), genes, B=10000, seed=0)
    llm_macro_f1[model] = (macro_f1(true_class, predictions), lo, hi)
llm_evidence_gain = macro_f1(true_class, dna_evidence_pred) - macro_f1(true_class, dna_only_pred)
llm_evidence_gain_ci = st.gene_boot(
    lambda rows: macro_f1(true_class[rows], dna_evidence_pred[rows]) - macro_f1(true_class[rows], dna_only_pred[rows]),
    genes, B=10000, seed=0)
print("LLM", {k: np.round(v, 2) for k, v in llm_macro_f1.items()}, "diff", round(llm_evidence_gain, 2),
      np.round(llm_evidence_gain_ci, 2))

classical_macro_f1 = [tuple(row) for row in st.data("fig3_c_classical_macro_f1.csv")[["model", "macro_f1", "lo", "hi"]]
                      .itertuples(index=False)]
xgboost_gain_row = st.data("fig3_d_classical_evidence_gain.csv").iloc[0]
xgboost_evidence_gain, xgboost_evidence_gain_ci = xgboost_gain_row["diff"], (xgboost_gain_row.lo, xgboost_gain_row.hi)
print("classical", [(row[0], round(row[1], 2)) for row in classical_macro_f1], "xgb gain", round(xgboost_evidence_gain, 2),
      np.round(xgboost_evidence_gain_ci, 2))

follow_rates = st.data("fig3_a_follow_rates.csv")
evidence_swap = follow_rates[follow_rates.test == "evidence swap"].iloc[0]
print("evidence follow rate", np.round((evidence_swap.follow_rate, evidence_swap.lo, evidence_swap.hi, evidence_swap.n), 2))
dna_contribution = st.data("fig3_b_dna_contribution.csv")
PERTURBATION = {"nucshuf": "sequence shuffle", "swap": "DNA swap"}

log_probs = {model: pd.DataFrame({"label": per_variant.true_label, "lp_pathogenic": per_variant[f"{prefix}_lp_pathogenic"],
                                  "lp_benign": per_variant[f"{prefix}_lp_benign"]})
             for model, prefix in (("DNA-only", "dna_only"), ("DNA+evidence", "dna_evidence"))}

# ---------------------------------------------------------------- figure
FIG_W, FIG_H = st.WIDTH_2COL, 4.90
fig = plt.figure(figsize=(FIG_W, FIG_H))


def add_axes(x0, y0, width, height):
    return st.axes_in(fig, x0, y0, width, height)


MODEL_ROWS = [(1.0, "DNA-only model"), (0.0, "DNA+evidence model")]
MODEL_ROWS_YLIM = (-0.6, 1.6)
TOP_Y, TOP_H = 3.45, 1.05

# a: follow rates
ax_a = add_axes(1.10, TOP_Y, 1.20, TOP_H)
for model, row_y, color in (("DNA-only", 1.0, DNA_ONLY_COLOR), ("DNA+evidence", 0.0, DNA_EVIDENCE_COLOR)):
    row = follow_rates[(follow_rates.model == model) & (follow_rates.test == "DNA swap")].iloc[0]
    lo, hi = st.wilson(int(row.k), int(row.n))
    st.errbar(ax_a, lo, hi, row_y + 0.12, color)
    ax_a.plot(row.follow_rate, row_y + 0.12, zorder=3, **st.mk("D", color))
    print("a DNA follow", model, round(row.follow_rate, 1), int(row.n))
st.errbar(ax_a, evidence_swap.lo, evidence_swap.hi, -0.12, DNA_EVIDENCE_COLOR)
ax_a.plot(evidence_swap.follow_rate, -0.12, zorder=3, **st.mk("o", "white", edge=DNA_EVIDENCE_COLOR))
ax_a.set_xlim(0, 100); ax_a.set_xticks([0, 25, 50, 75, 100]); ax_a.set_xlabel("Follow rate (%)")
ax_a.set_title("Swapped input", fontsize=st.FS_LABEL)

# b: DNA contribution
ax_b = add_axes(2.55, TOP_Y, 1.20, TOP_H)
for model, row_y, color in (("DNA-only", 1.0, DNA_ONLY_COLOR), ("DNA+evidence", 0.0, DNA_EVIDENCE_COLOR)):
    for condition, offset, marker in (("nucshuf", 0.12, "o"), ("swap", -0.12, "D")):
        row = dna_contribution[(dna_contribution.model == model) & (dna_contribution.perturbation == PERTURBATION[condition])].iloc[0]
        st.errbar(ax_b, row.ci_lo, row.ci_hi, row_y + offset, color)
        ax_b.plot(row.dna_contribution, row_y + offset, zorder=3, **st.mk(marker, color))
        print("b", model, condition, round(row.dna_contribution, 1), round(row.ci_lo, 1), round(row.ci_hi, 1))
ax_b.set_xlim(0, 85); ax_b.set_xticks([0, 20, 40, 60, 80]); ax_b.set_xlabel("DNA contribution (pp)")
ax_b.set_title("DNA perturbation", fontsize=st.FS_LABEL)

for ax in (ax_a, ax_b):
    ax.set_ylim(*MODEL_ROWS_YLIM)
    ax.set_yticks([y for y, _ in MODEL_ROWS], [label for _, label in MODEL_ROWS])
    st.clean_y(ax); st.xgrid(ax)
st.share_rows([ax_a, ax_b])

# c: macro-F1 on the full test set
ax_c = add_axes(5.15, TOP_Y - 0.25, 1.25, TOP_H + 0.25)
CLASSICAL_ROWS = [(6.0, DNA_ONLY_COLOR, classical_macro_f1[0]), (5.0, DNA_ONLY_COLOR, classical_macro_f1[1]),
                  (4.0, DNA_ONLY_COLOR, classical_macro_f1[2]), (3.0, EVIDENCE_ONLY_COLOR, classical_macro_f1[3]),
                  (2.0, DNA_EVIDENCE_COLOR, classical_macro_f1[4])]
for row_y, color, (_, value, lo, hi) in CLASSICAL_ROWS:
    st.errbar(ax_c, lo, hi, row_y, color)
    ax_c.plot(value, row_y, ls="none", zorder=3, **st.classical_kw(color))
for row_y, model, color in ((1.0, "DNA-only", DNA_ONLY_COLOR), (0.0, "DNA+evidence", DNA_EVIDENCE_COLOR)):
    value, lo, hi = llm_macro_f1[model]
    st.errbar(ax_c, lo, hi, row_y, color)
    ax_c.plot(value, row_y, zorder=3, **st.mk("o", color))
ax_c.set_ylim(-0.6, 6.6)
ax_c.set_yticks(range(7), ["DNA+evidence model", "DNA-only model", "XGBoost, NT + evidence", "XGBoost, evidence",
                           "RBF SVM, NT", "XGBoost, NT", "Logistic reg., NT"])
ax_c.set_xlim(62, 90); ax_c.set_xticks([65, 75, 85]); ax_c.set_xlabel("Macro-F1, full test set (%)")
st.clean_y(ax_c); st.xgrid(ax_c)

# d: change in macro-F1 from adding the evidence record
BOTTOM_Y, BOTTOM_H = 0.75, 1.75
ax_d = add_axes(0.62, BOTTOM_Y, 1.15, BOTTOM_H)
evidence_gain_bars = [("XGBoost\non NT", xgboost_evidence_gain, xgboost_evidence_gain_ci, True),
                      ("DNA-LLM", llm_evidence_gain, llm_evidence_gain_ci, False)]
for bar_index, (_, value, interval, is_classical) in enumerate(evidence_gain_bars):
    face = st.tint(DNA_EVIDENCE_COLOR, 0.55) if is_classical else DNA_EVIDENCE_COLOR
    ax_d.bar(bar_index, value, width=0.6, color=face, edgecolor=INK, lw=0.5, zorder=2)
    st.errbar(ax_d, interval[0], interval[1], bar_index, INK, horizontal=False, zorder=3)
st.ref_line(ax_d, 0, vertical=False)
ax_d.set_xticks([0, 1], [label for label, *_ in evidence_gain_bars]); ax_d.set_xlim(-0.6, 1.6)
ax_d.set_ylim(-2.5, 3.0); ax_d.set_yticks([-2, -1, 0, 1, 2, 3])
ax_d.set_ylabel("Change in macro-F1\nwith evidence (pp)")
ax_d.tick_params(axis="x", length=0)

# e: log odds of the pathogenic class, by true class
ax_e = add_axes(2.30, BOTTOM_Y, 1.85, BOTTOM_H)
VIOLIN_X = {("benign", "DNA-only"): 0.0, ("benign", "DNA+evidence"): 0.8,
            ("pathogenic", "DNA-only"): 2.0, ("pathogenic", "DNA+evidence"): 2.8}
for (true_label, model), x in VIOLIN_X.items():
    rows = log_probs[model][log_probs[model].label == true_label]
    log_odds = (rows.lp_pathogenic - rows.lp_benign).clip(-LOG_ODDS_CAP, LOG_ODDS_CAP).dropna().values
    violin = ax_e.violinplot([log_odds], positions=[x], widths=0.7, showextrema=False, bw_method=0.15)
    color = DNA_ONLY_COLOR if model == "DNA-only" else DNA_EVIDENCE_COLOR
    for body in violin["bodies"]:
        body.set_facecolor(color); body.set_edgecolor(INK); body.set_linewidth(0.4); body.set_alpha(0.85)
    median = float(np.median(log_odds))
    ax_e.plot([x], [median], marker="o", ms=3.6, mfc="white", mec=INK, mew=0.7, zorder=4, ls="none")
    print("e", true_label, model, "median log odds", round(median, 2), "n", len(log_odds),
          "at cap", int((np.abs(log_odds) >= LOG_ODDS_CAP).sum()))
ax_e.set_xticks([0.4, 2.4], ["Benign variants", "Pathogenic variants"]); ax_e.tick_params(axis="x", length=0)
ax_e.set_ylim(-LOG_ODDS_CAP - 1.5, LOG_ODDS_CAP + 1.5); ax_e.set_yticks([-30, -20, -10, 0, 10, 20, 30])
ax_e.set_ylabel("Log odds, pathogenic vs benign")
ax_e.axhline(0, color=st.CHANCE, lw=st.CHANCE_LW, ls=st.CHANCE_DASH, zorder=1)

# f: predicted class under each model. Blocks = predicted class (filled by true class); ribbons = variants.
ax_f = add_axes(4.62, BOTTOM_Y, 1.86, BOTTOM_H)
n_variants = len(true_class)
BLOCK_GAP = 0.04 * n_variants
LEFT_X, RIGHT_X, BLOCK_WIDTH = 0.0, 1.0, 0.30
PREDICTED_CLASSES = [(0, "Called\nbenign"), (1, "Called\npathogenic")]     # bottom to top
block_bottom = {}
for side, predictions in (("L", dna_only_pred), ("R", dna_evidence_pred)):
    y = 0.0
    for predicted, _ in PREDICTED_CLASSES:
        block_bottom[(side, predicted)] = y
        y += int((predictions == predicted).sum()) + BLOCK_GAP


def n_with(left_pred, right_pred, true_label):
    return int(((dna_only_pred == left_pred) & (dna_evidence_pred == right_pred) & (true_class == true_label)).sum())


# Stack ribbon ends inside each block: true benign first (bottom), then true pathogenic; within that, ribbons to
# (or from) the benign block first.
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
    ax_f.add_patch(PathPatch(Path(vertices, RIBBON_CODES), fc=BENIGN_COLOR if true_label == 0 else PATHOGENIC_COLOR,
                             ec="none", alpha=0.25 if left_pred == right_pred else 0.85, zorder=1))
for side, block_x, predictions in (("L", LEFT_X, dna_only_pred), ("R", RIGHT_X - BLOCK_WIDTH, dna_evidence_pred)):
    for predicted, label in PREDICTED_CLASSES:
        y = block_bottom[(side, predicted)]
        for true_label in (0, 1):   # fill each block by true class, so the errors are visible inside it
            height = int(((predictions == predicted) & (true_class == true_label)).sum())
            ax_f.add_patch(Rectangle((block_x, y), BLOCK_WIDTH, height,
                                     fc=BENIGN_COLOR if true_label == 0 else PATHOGENIC_COLOR, ec="none", zorder=2))
            y += height
        block_size = int((predictions == predicted).sum())
        ax_f.add_patch(Rectangle((block_x, block_bottom[(side, predicted)]), BLOCK_WIDTH, block_size,
                                 fc="none", ec=INK, lw=0.6, zorder=3))
        ax_f.text(block_x + BLOCK_WIDTH / 2, block_bottom[(side, predicted)] + block_size / 2, f"{label}\n{block_size:,}",
                  ha="center", va="center", fontsize=st.FS_TICK, color=INK, zorder=4, linespacing=1.0,
                  bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85))
        print("f", side, label.replace("\n", " "), block_size,
              "true benign", int(((predictions == predicted) & (true_class == 0)).sum()),
              "true pathogenic", int(((predictions == predicted) & (true_class == 1)).sum()))
for left_pred in (0, 1):
    for right_pred in (0, 1):
        if left_pred != right_pred:
            print("f move", left_pred, "->", right_pred, {t: n_with(left_pred, right_pred, t) for t in (0, 1)})
ax_f.set_xlim(-0.02, 1.02); ax_f.set_ylim(-0.01 * n_variants, n_variants + BLOCK_GAP + 0.01 * n_variants)
ax_f.set_xticks([LEFT_X + BLOCK_WIDTH / 2, RIGHT_X - BLOCK_WIDTH / 2], ["DNA-only", "DNA+evidence"])
ax_f.tick_params(axis="x", length=0)
ax_f.set_yticks([])
for spine in ("left", "bottom"):
    ax_f.spines[spine].set_visible(False)
ax_f.set_xlabel("Model")

for ax, letter in ((ax_a, "a"), (ax_b, "b"), (ax_c, "c"), (ax_d, "d"), (ax_e, "e"), (ax_f, "f")):
    st.panel_letter(fig, ax, letter, dy_in=0.04)
LEGEND_GREY = "#8C8C8C"
fig.legend(handles=[Line2D([], [], label="DNA swap", **st.mk("D", LEGEND_GREY)),
                    Line2D([], [], label="Evidence swap", **st.mk("o", "white", edge=LEGEND_GREY)),
                    Line2D([], [], label="Sequence shuffle", **st.mk("o", LEGEND_GREY)),
                    Line2D([], [], ls="none", label="Classical model", **st.classical_kw(LEGEND_GREY)),
                    Patch(fc=DNA_ONLY_COLOR, ec="none", label="DNA only"),
                    Patch(fc=DNA_EVIDENCE_COLOR, ec="none", label="DNA and evidence"),
                    Patch(fc=EVIDENCE_ONLY_COLOR, ec="none", label="Evidence only"),
                    Patch(fc=BENIGN_COLOR, ec="none", label="True benign"),
                    Patch(fc=PATHOGENIC_COLOR, ec="none", label="True pathogenic")],
           loc="upper center", bbox_to_anchor=(0.5, 0.36 / FIG_H), ncol=5, frameon=False, fontsize=st.FS_TICK,
           handlelength=1.0, handletextpad=0.3, columnspacing=0.8, borderaxespad=0)
st.save(fig, "fig3")
