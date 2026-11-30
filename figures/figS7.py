"""Fig S7. GRPO on the ClinVar reasoning models (greedy decoding, n = 1,000 variants per test subset).

a  Accuracy of the 4B reasoning model after SFT only, plain GRPO and GRPO with a perception term, on two disjoint
   1,000-variant test subsets (one training run per model; the subsets are not training replicates). Dashed line: the
   DNA+evidence model without reasoning on subset 1. Wilson 95% CIs.
b  DNA contribution under embedding shuffle (accuracy with intact minus shuffled DNA, subset 1), Wald 95% CIs of the
   paired difference. No plain-GRPO 1.7B model was trained.

Data: figures/data/figS7_*.csv (written by export/export_figS7.py).
"""
import matplotlib.pyplot as plt

import style as st
from style import COLORS, INK

accuracy = st.data("figS7_a_accuracy.csv")
embedding_shuffle = st.data("figS7_b_embshuf_contribution.csv")

FIG_W, FIG_H = st.WIDTH_2COL, 2.0
fig = plt.figure(figsize=(FIG_W, FIG_H))
PANEL_X0, PANEL_W, PANEL_GAP, PANEL_Y0, PANEL_H = 0.42, 2.55, 0.62, 0.34, 1.42
ax_accuracy = st.axes_in(fig, PANEL_X0, PANEL_Y0, PANEL_W, PANEL_H)
ax_shuffle = st.axes_in(fig, PANEL_X0 + PANEL_W + PANEL_GAP, PANEL_Y0, PANEL_W, PANEL_H)

DARK_PURPLE = COLORS["dark_purple"]
MARKER_COLOR = {"SFT": COLORS["reasoning_light"], "GRPO": COLORS["reasoning"], "GRPO + perception": DARK_PURPLE}
INTERVAL_COLOR = {"SFT": COLORS["reasoning"], "GRPO": COLORS["reasoning"], "GRPO + perception": DARK_PURPLE}
X_OFFSET = {"SFT": -0.22, "GRPO": 0.0, "GRPO + perception": 0.22}


def plot_point(ax, x, value, lo, hi, training):
    st.errbar(ax, lo, hi, x, INTERVAL_COLOR[training], horizontal=False)
    ax.plot(x, value, zorder=3, **st.mk("o", MARKER_COLOR[training], edge=DARK_PURPLE if training == "SFT" else INK))


# a: accuracy
no_reasoning_accuracy = accuracy[accuracy.training == "none"].iloc[0].accuracy
ax_accuracy.axhline(no_reasoning_accuracy, color=st.CHANCE, lw=st.CHANCE_LW, ls=st.CHANCE_DASH, zorder=1)
st.direct_label(ax_accuracy, 1.5, no_reasoning_accuracy + 0.35, "DNA+evidence model, no reasoning", color=st.CHANCE,
                ha="right", va="bottom")
for subset_index, subset in enumerate(("subset 1", "subset 2")):
    for training in ("SFT", "GRPO", "GRPO + perception"):
        row = accuracy[(accuracy.subset == subset) & (accuracy.training == training)].iloc[0]
        lo, hi = st.wilson(int(row.k), int(row.n))
        plot_point(ax_accuracy, subset_index + X_OFFSET[training], row.accuracy, lo, hi, training)
        if training != "SFT":
            print("McNemar vs SFT", subset, training, f"{row.mcnemar_p_vs_sft:.3g}", int(row.n))
ax_accuracy.set_xticks([0, 1], ["Subset 1", "Subset 2"])
ax_accuracy.set_xlim(-0.55, 1.55)
ax_accuracy.tick_params(axis="x", length=0)
ax_accuracy.set_ylim(74, 90); ax_accuracy.set_yticks([75, 80, 85, 90])
ax_accuracy.set_ylabel("Accuracy (%)")
ax_accuracy.set_xlabel("1,000-variant test subset")
ax_accuracy.set_title("4B reasoning model")
ax_accuracy.grid(axis="y", color=st.GRID, lw=st.GRID_LW); ax_accuracy.set_axisbelow(True)

# b: DNA contribution under embedding shuffle (the 1.7B pair sits side by side: no plain-GRPO 1.7B model)
SHUFFLE_X = {("1.7B", "SFT"): -0.11, ("1.7B", "GRPO + perception"): 0.11,
             ("4B", "SFT"): 1 - 0.22, ("4B", "GRPO"): 1.0, ("4B", "GRPO + perception"): 1 + 0.22}
for row in embedding_shuffle.itertuples():
    contribution, lo, hi = st.paired_wald(row.W, row.L, row.n, 0.95)
    plot_point(ax_shuffle, SHUFFLE_X[(row.model_size, row.training)], contribution, lo, hi, row.training)
print(embedding_shuffle.round(4).to_string())
st.ref_line(ax_shuffle, 0, vertical=False)
ax_shuffle.set_xticks([0, 1], ["1.7B", "4B"])
ax_shuffle.set_xlim(-0.55, 1.55)
ax_shuffle.tick_params(axis="x", length=0)
ax_shuffle.set_ylim(-3, 24); ax_shuffle.set_yticks([0, 5, 10, 15, 20])
ax_shuffle.set_ylabel("DNA contribution (pp)")
ax_shuffle.set_xlabel("Reasoning model, subset 1")
ax_shuffle.set_title("Embedding shuffle")
ax_shuffle.grid(axis="y", color=st.GRID, lw=st.GRID_LW); ax_shuffle.set_axisbelow(True)

legend_handles = [plt.Line2D([], [], label=training, **st.mk("o", color, edge=DARK_PURPLE if training == "SFT" else INK))
                  for training, color in MARKER_COLOR.items()]
ax_shuffle.legend(handles=legend_handles, loc="upper right", frameon=False, fontsize=st.FS_TICK, handletextpad=0.3,
                  labelspacing=0.35, borderaxespad=0.1)
st.panel_letter(fig, ax_accuracy, "a", dx_in=-0.40)
st.panel_letter(fig, ax_shuffle, "b", dx_in=-0.40)
print(accuracy.round(2).to_string())
st.save(fig, "figS7")
