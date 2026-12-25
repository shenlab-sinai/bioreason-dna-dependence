"""Fig S2. KEGG models trained and tested with the gene name masked (released split).

a  DNA contribution under sequence shuffle and DNA swap (Wald 95% CI) for the model trained with the gene name
   (reference row) and the two gene-masked models (two-part and three-part DNA input).
b  Accuracy of the gene-masked DNA-LLMs versus the gene-masked text-only LLM (orange line and Wilson 95% band).

Data: figures/data/figS2_genemask_training.csv (written by export/export_figS2.py).
"""
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

import style as st
from style import COLORS

genemask_training = st.data("figS2_genemask_training.csv")

SHUFFLE_COLOR = st.COND_COLOR["nucshuf"]
SWAP_COLOR = st.COND_COLOR["swap"]
DNA_TEXT_COLOR = COLORS["dna_real"]
TEXT_ONLY_COLOR = COLORS["text_only"]
ROW_OFFSET = 0.17
PERTURBATION = {"nucshuf": "sequence shuffle", "swap": "DNA swap"}


def genemask_row(model, condition):
    return genemask_training[(genemask_training.model == model) & (genemask_training.condition == condition)].iloc[0]


def plot_perturbation_pair(ax, row_y, get_interval):
    for condition, offset, marker, color in (("nucshuf", ROW_OFFSET, "s", SHUFFLE_COLOR),
                                             ("swap", -ROW_OFFSET, "D", SWAP_COLOR)):
        lo, estimate, hi = get_interval(condition)
        st.errbar(ax, lo, hi, row_y + offset, color)
        ax.plot(estimate, row_y + offset, zorder=3, **st.mk(marker, color))


FIG_W, FIG_H = st.WIDTH_2COL, 1.95
fig = plt.figure(figsize=(FIG_W, FIG_H))
BOT_Y, BOT_H = 0.42, 1.40

ROW_LABELS = ["Gene name in prompt", "Gene name masked,\ntwo-part DNA input", "Gene name masked,\nthree-part DNA input"]
MODELS = ["gene name in prompt", "gene name masked, two-part DNA input", "gene name masked, three-part DNA input"]
TEXT_ONLY_MODEL = "gene name masked, text-only LLM"
row_y_values = [0, -1, -2]

ax_a = st.axes_in(fig, 1.32, BOT_Y, 1.75, BOT_H)
st.ref_line(ax_a, 0)
for row_index, model in enumerate(MODELS):
    def paired_interval(condition, model=model):
        row = genemask_row(model, PERTURBATION[condition])
        estimate, lo, hi = st.paired_wald(row.W, row.L, row.n, 0.95)
        print(model, condition, round(estimate, 1), round(lo, 1), round(hi, 1))
        return lo, estimate, hi
    plot_perturbation_pair(ax_a, row_y_values[row_index], paired_interval)
ax_a.set_yticks(row_y_values, ROW_LABELS)
ax_a.set_ylim(-2.55, 0.55); ax_a.set_xlim(-6, 22); ax_a.set_xticks([0, 10, 20])
ax_a.set_xlabel("DNA contribution (pp)")
st.clean_y(ax_a); st.xgrid(ax_a)

ax_b = st.axes_in(fig, 3.42, BOT_Y, 1.15, BOT_H)
for row_index, model in enumerate(MODELS[1:] + [TEXT_ONLY_MODEL], start=1):
    row = genemask_row(model, "intact")
    if model == TEXT_ONLY_MODEL:
        ax_b.axvspan(row.lo, row.hi, color=st.tint(TEXT_ONLY_COLOR, 0.80), lw=0, zorder=0)
        ax_b.axvline(row.accuracy_intact, color=TEXT_ONLY_COLOR, lw=1.0, zorder=1)
        continue
    st.errbar(ax_b, row.lo, row.hi, row_y_values[row_index], DNA_TEXT_COLOR)
    ax_b.plot(row.accuracy_intact, row_y_values[row_index], zorder=3, **st.mk("o", DNA_TEXT_COLOR))
ax_b.set_yticks(row_y_values, ROW_LABELS)
ax_b.set_ylim(-2.55, 0.55); ax_b.set_xlim(62, 84); ax_b.set_xticks([65, 70, 75, 80])
ax_b.set_xlabel("Accuracy (%)")
st.clean_y(ax_b); st.xgrid(ax_b)
st.share_rows([ax_a, ax_b])

fig.legend(handles=[Line2D([], [], label="Sequence shuffle", **st.mk("s", SHUFFLE_COLOR)),
                    Line2D([], [], label="DNA swap", **st.mk("D", SWAP_COLOR)),
                    Line2D([], [], label="DNA-LLM", **st.mk("o", DNA_TEXT_COLOR)),
                    Line2D([], [], color=TEXT_ONLY_COLOR, lw=1.0, label="Text-only LLM\n(gene name masked)")],
           loc="center left", bbox_to_anchor=(4.85 / FIG_W, (BOT_Y + BOT_H / 2) / FIG_H), ncol=1, frameon=False,
           fontsize=st.FS_TICK, handlelength=1.3, handletextpad=0.4, labelspacing=0.6, borderaxespad=0, borderpad=0)
st.panel_letter(fig, ax_a, "a", x_in=0.0, dy_in=0.06)
st.panel_letter(fig, ax_b, "b", dx_in=-0.16, dy_in=0.06)
st.save(fig, "figS2")
