"""Fig 2. When the prompt names the gene, KEGG models answer from the gene, not the DNA.

a  DNA contribution (accuracy with intact DNA minus accuracy with perturbed DNA) under sequence shuffle and DNA swap,
   with Wald 90% CIs (the TOST convention) and the +-5 pp equivalence band.
b  Accuracy with the gene name in the prompt and with it masked at test time (Wilson 95% CIs); the drop is printed
   on the connector.
c  Baselines on the released and held-out-gene splits (Wilson 95% CIs): gene-name lookup, text-only and NT XGBoost,
   text-only LLM and DNA-LLM. Dashed line: majority-class accuracy.
d  Models trained and tested with the gene name masked (released split). Left: DNA contribution under sequence shuffle
   and DNA swap (Wald 95% CIs), with the model trained with the gene name as the top row. Right: accuracy of the
   gene-masked DNA-LLMs against the gene-masked text-only LLM (orange line and band).

Data: figures/data/fig2_*.csv (written by export/export_fig2.py).
"""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

import style as st
from style import COLORS, INK

dna_contribution = st.data("fig2_a_dna_contribution.csv")
gene_masking = st.data("fig2_b_gene_masking.csv")
baselines = st.data("fig2_c_baselines.csv")
genemask_training = st.data("fig2_d_genemask_training.csv")
print("lookup", dict(baselines[baselines.model == "gene-name lookup"][["split", "accuracy"]].values),
      "majority", dict(baselines[baselines.model == "majority class"][["split", "accuracy"]].values))

SHUFFLE_COLOR = st.COND_COLOR["nucshuf"]
SWAP_COLOR = st.COND_COLOR["swap"]
DNA_TEXT_COLOR = COLORS["dna_real"]
TEXT_ONLY_COLOR = COLORS["text_only"]
DNA_ONLY_COLOR = COLORS["dna_only"]
GENE_MASK_COLOR = COLORS["genemask"]
FIG_W, FIG_H = st.WIDTH_2COL, 4.50
ROW_OFFSET = 0.17   # vertical offset of the two perturbations drawn on one row

fig = plt.figure(figsize=(FIG_W, FIG_H))


def add_axes(x0, y0, width, height):
    return st.axes_in(fig, x0, y0, width, height)


def add_legend(handles, x_in, y_in, ncol):
    """Frameless legend whose upper-left corner sits at (x_in, y_in) inches."""
    return fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(x_in / FIG_W, y_in / FIG_H), ncol=ncol,
                      frameon=False, fontsize=st.FS_TICK, handlelength=1.3, handletextpad=0.4, columnspacing=1.0,
                      labelspacing=0.3, borderaxespad=0, borderpad=0)


def plot_perturbation_pair(ax, row_y, get_interval):
    """Draw sequence shuffle (square, above) and DNA swap (diamond, below) on one row.

    get_interval(condition) returns (lo, estimate, hi). Returns those intervals keyed by condition."""
    intervals = {}
    for condition, offset, marker, color in (("nucshuf", ROW_OFFSET, "s", SHUFFLE_COLOR),
                                             ("swap", -ROW_OFFSET, "D", SWAP_COLOR)):
        lo, estimate, hi = get_interval(condition)
        st.errbar(ax, lo, hi, row_y + offset, color)
        ax.plot(estimate, row_y + offset, zorder=3, **st.mk(marker, color))
        intervals[condition] = (lo, estimate, hi)
    return intervals


def genemask_row(model, condition):
    return genemask_training[(genemask_training.model == model) & (genemask_training.condition == condition)].iloc[0]


# ================================================================ top row: a | b (shared row labels)
TOP_Y, TOP_H = 2.87, 1.22
TOP_ROWS = [("released", "1.7B", "Released split, 1.7B"), ("released", "4B", "Released split, 4B"),
            ("held-out gene", "1.7B", "Held-out-gene split, 1.7B")]
TOP_YLIM = (-2.45, 0.62)
row_labels_top = [label for _, _, label in TOP_ROWS]

# a: DNA contribution with the +-5 pp equivalence band
ax_a = add_axes(1.22, TOP_Y, 1.95, TOP_H)
ax_a.axvspan(-5, 5, color="#F2F2F2", lw=0, zorder=0)
st.ref_line(ax_a, 0)
first_row_intervals = None
PERTURBATION = {"nucshuf": "sequence shuffle", "swap": "DNA swap"}
for row_index, (split, size, _) in enumerate(TOP_ROWS):
    def tost_interval(condition, split=split, size=size):
        table = dna_contribution
        row = table[(table.split == split) & (table.model_size == size) & (table.perturbation == PERTURBATION[condition])].iloc[0]
        return row.ci90_lo, row.dna_contribution, row.ci90_hi
    intervals = plot_perturbation_pair(ax_a, -row_index, tost_interval)
    first_row_intervals = first_row_intervals or intervals
ax_a.set_yticks([0, -1, -2], row_labels_top)
ax_a.set_ylim(*TOP_YLIM)
ax_a.set_xlim(-8, 8); ax_a.set_xticks([-5, 0, 5], ["−5", "0", "5"])
ax_a.set_xlabel("DNA contribution (pp, 90% CI)")
st.clean_y(ax_a)
st.direct_label(ax_a, first_row_intervals["nucshuf"][2] + 0.4, ROW_OFFSET, "Sequence shuffle", "nucshuf")
st.direct_label(ax_a, first_row_intervals["swap"][2] + 0.4, -ROW_OFFSET, "DNA swap", "swap")
st.panel_letter(fig, ax_a, "a", x_in=0.0, dy_in=0.04)

# b: accuracy with the gene name in the prompt vs masked at test time
ax_b = add_axes(3.55, TOP_Y, 2.80, TOP_H)
for row_index, (split, size, _) in enumerate(TOP_ROWS):
    row_y = -row_index
    row = gene_masking[(gene_masking.split == split) & (gene_masking.model_size == size)].iloc[0]
    ax_b.plot([row.accuracy_gene_masked, row.accuracy_gene_in_prompt], [row_y, row_y], color="#D9D9D9", lw=3.2,
              solid_capstyle="butt", zorder=1)
    ax_b.text((row.accuracy_gene_masked + row.accuracy_gene_in_prompt) / 2, row_y, f"{row.accuracy_drop:.1f} pp",
              ha="center", va="center", fontsize=st.FS_TICK, color=INK, zorder=4,
              bbox=dict(boxstyle="square,pad=0.12", fc="#D9D9D9", ec="none"))
    for variant, color in (("gene_in_prompt", DNA_TEXT_COLOR), ("gene_masked", GENE_MASK_COLOR)):
        st.errbar(ax_b, row[f"lo_{variant}"], row[f"hi_{variant}"], row_y, color, zorder=2)
        ax_b.plot(row[f"accuracy_{variant}"], row_y, zorder=3, **st.mk("o", color))
ax_b.set_yticks([0, -1, -2], row_labels_top)
ax_b.set_ylim(*TOP_YLIM)
ax_b.set_xlim(0, 100); ax_b.set_xticks([0, 25, 50, 75, 100])
ax_b.set_xlabel("Accuracy (%)")
st.clean_y(ax_b)
st.share_rows([ax_a, ax_b])
ax_b.legend(handles=[Line2D([], [], label="Gene name in prompt", **st.mk("o", DNA_TEXT_COLOR)),
                     Line2D([], [], label="Gene name masked", **st.mk("o", GENE_MASK_COLOR))],
            loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False, fontsize=st.FS_TICK,
            handletextpad=0.3, columnspacing=1.2, borderaxespad=0.2)
st.panel_letter(fig, ax_b, "b", x_in=3.30, dy_in=0.04)

# ================================================================ bottom row: c (two splits) | d
BOTTOM_Y, BOTTOM_H = 0.83, 1.32
BASELINE_ROWS = [("gene-name lookup", "Gene-name lookup"), ("text-only XGBoost", "Text-only XGBoost"),
                 ("DNA-only XGBoost", "DNA-only XGBoost"), ("text-only LLM", "Text-only LLM"), ("DNA-LLM", "DNA-LLM")]
BASELINE_STYLE = {"gene-name lookup": dict(marker="x", color=INK, mfc=INK, mec=INK, ms=st.MS["x"], mew=0.9, ls="none"),
                  "text-only XGBoost": st.classical_kw(TEXT_ONLY_COLOR), "DNA-only XGBoost": st.classical_kw(DNA_ONLY_COLOR),
                  "text-only LLM": st.mk("o", TEXT_ONLY_COLOR), "DNA-LLM": st.mk("o", DNA_TEXT_COLOR)}
baseline_y = np.arange(len(BASELINE_ROWS))[::-1].astype(float)

# c: baselines per split
c_axes = []
printed_values = {}
for split_index, (split, title) in enumerate((("released", "Released split"), ("held-out gene", "Held-out-gene split"))):
    ax_c = add_axes(0.98 + split_index * 1.24, BOTTOM_Y, 1.04, BOTTOM_H)
    c_axes.append(ax_c)
    split_rows = baselines[baselines.split == split].set_index("model")
    printed_values[split] = {model: round(split_rows.loc[model].accuracy, 1) for model, _ in BASELINE_ROWS}
    st.chance_line(ax_c, split_rows.loc["majority class"].accuracy)
    for row_y, (model, _) in zip(baseline_y, BASELINE_ROWS):
        row = split_rows.loc[model]
        marker_style = BASELINE_STYLE[model]
        if not np.isnan(row.lo):
            st.errbar(ax_c, row.lo, row.hi, row_y, marker_style["color"])
        ax_c.plot(row.accuracy, row_y, zorder=3, **marker_style)
    ax_c.set_xlim(-6, 106); ax_c.set_xticks([0, 50, 100])
    ax_c.set_ylim(-0.6, len(BASELINE_ROWS) - 0.4)
    ax_c.set_title(title, fontsize=st.FS_LABEL)
    ax_c.set_yticks(baseline_y, [label for _, label in BASELINE_ROWS])
    st.clean_y(ax_c); st.xgrid(ax_c)
    ax_c.set_xlabel("Accuracy (%)")
st.share_rows(c_axes)
print("c values (moved to caption / stab textonly):", printed_values)
add_legend([Line2D([], [], ls="none", label="XGBoost", **st.classical_kw("#8C8C8C")),
            Line2D([], [], label="LLM (1.7B)", **st.mk("o", "#8C8C8C")),
            Line2D([], [], color=st.CHANCE, lw=st.CHANCE_LW, ls=st.CHANCE_DASH, label="Majority class"),
            Patch(fc=TEXT_ONLY_COLOR, ec="none", label="Text only"), Patch(fc=DNA_ONLY_COLOR, ec="none", label="DNA only"),
            Patch(fc=DNA_TEXT_COLOR, ec="none", label="DNA and text")], 0.98, 0.40, 3)
st.panel_letter(fig, c_axes[0], "c", x_in=0.0, dy_in=0.20)

# d: gene-masked training. The first row is the model trained with the gene name, for reference.
D_ROW_LABELS = ["Gene name in prompt", "Gene name masked,\ntwo-part DNA input", "Gene name masked,\nthree-part DNA input"]
D_MODELS = ["gene name in prompt", "gene name masked, two-part DNA input", "gene name masked, three-part DNA input"]
TEXT_ONLY_MODEL = "gene name masked, text-only LLM"
d_row_y = [0, -1, -2]

ax_d = add_axes(4.86, BOTTOM_Y, 0.86, BOTTOM_H)
st.ref_line(ax_d, 0)
for row_index, model in enumerate(D_MODELS):
    def paired_interval(condition, model=model):
        row = genemask_row(model, PERTURBATION[condition])
        estimate, lo, hi = st.paired_wald(row.W, row.L, row.n, 0.95)
        return lo, estimate, hi
    plot_perturbation_pair(ax_d, d_row_y[row_index], paired_interval)
ax_d.set_yticks(d_row_y, D_ROW_LABELS)
ax_d.set_ylim(-2.55, 0.55); ax_d.set_xlim(-6, 22); ax_d.set_xticks([0, 10, 20])
ax_d.set_xlabel("DNA contribution (pp)")
st.clean_y(ax_d); st.xgrid(ax_d)

ax_d_accuracy = add_axes(5.86, BOTTOM_Y, 0.56, BOTTOM_H)
for row_index, model in enumerate(D_MODELS[1:] + [TEXT_ONLY_MODEL], start=1):
    row = genemask_row(model, "intact")
    if model == TEXT_ONLY_MODEL:   # reference line with its Wilson interval as a band
        ax_d_accuracy.axvspan(row.lo, row.hi, color=st.tint(TEXT_ONLY_COLOR, 0.80), lw=0, zorder=0)
        ax_d_accuracy.axvline(row.accuracy_intact, color=TEXT_ONLY_COLOR, lw=1.0, zorder=1)
        continue
    st.errbar(ax_d_accuracy, row.lo, row.hi, d_row_y[row_index], DNA_TEXT_COLOR)
    ax_d_accuracy.plot(row.accuracy_intact, d_row_y[row_index], zorder=3, **st.mk("o", DNA_TEXT_COLOR))
ax_d_accuracy.set_yticks(d_row_y, D_ROW_LABELS)
ax_d_accuracy.set_ylim(-2.55, 0.55); ax_d_accuracy.set_xlim(62, 84); ax_d_accuracy.set_xticks([65, 75])
ax_d_accuracy.set_xlabel("Accuracy (%)")
st.clean_y(ax_d_accuracy); st.xgrid(ax_d_accuracy)
st.share_rows([ax_d, ax_d_accuracy])
add_legend([Line2D([], [], label="Sequence shuffle", **st.mk("s", SHUFFLE_COLOR)),
            Line2D([], [], label="DNA swap", **st.mk("D", SWAP_COLOR)),
            Line2D([], [], label="DNA-LLM", **st.mk("o", DNA_TEXT_COLOR)),
            Line2D([], [], color=TEXT_ONLY_COLOR, lw=1.0, label="Text-only LLM (gene name masked)")], 3.60, 0.40, 2)
st.panel_letter(fig, ax_d, "d", x_in=3.30, dy_in=0.20)

st.save(fig, "fig2")
