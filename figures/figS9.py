"""Fig S9. KEGG DNA contributions and ClinVar macro-F1 across training replicates (final checkpoints).

a, b  KEGG held-out-question and held-out-gene splits, sharing one y axis: accuracy of the DNA-LLM with intact DNA and
      with embedding shuffle, and of the text-only model trained with the same seed, for the main 1.7B model, 1.7B
      replicates A and B, and the 4B model. Wilson 95% CIs; exact McNemar's test of intact vs embedding shuffle printed.
c     ClinVar macro-F1 on the full test set of the DNA-only and DNA+evidence models: main models and replicates.

Data: figures/data/figS9_*.csv (written by export/export_figS9.py).
"""
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

import style as st
from style import COLORS

kegg_accuracy = st.data("figS9_ab_kegg_accuracy.csv")
kegg_tests = st.data("figS9_ab_kegg_intact_vs_embshuf.csv")
clinvar_macro_f1 = st.data("figS9_c_clinvar_macro_f1.csv")

FIG_W, FIG_H = st.WIDTH_2COL, 2.16
fig = plt.figure(figsize=(FIG_W, FIG_H))
PANEL_Y0, PANEL_H = 0.50, 1.38
ax_question = st.axes_in(fig, 0.42, PANEL_Y0, 1.86, PANEL_H)
ax_gene = st.axes_in(fig, 0.42 + 1.86 + 0.20, PANEL_Y0, 1.86, PANEL_H, sharey=ax_question)
ax_clinvar = st.axes_in(fig, 0.42 + 2 * 1.86 + 0.20 + 0.66, PANEL_Y0, 1.44, PANEL_H)

# ---------------------------------------------------------------- a, b: KEGG held-out splits
KEGG_MODELS = [("1.7B", "main", "1.7B\nmain"), ("1.7B", "replicate A", "1.7B\nrep. A"),
               ("1.7B", "replicate B", "1.7B\nrep. B"), ("4B", "main", "4B\n")]
CONDITIONS = [("intact DNA", -0.22, COLORS["dna_real"]), ("embedding shuffle", 0.0, COLORS["dna_shuffled"]),
              ("text-only model", 0.22, COLORS["text_only"])]
for ax, split, title in ((ax_question, "held-out question", "KEGG held-out-question split"),
                         (ax_gene, "held-out gene", "KEGG held-out-gene split")):
    for model_index, (size, run, tick_label) in enumerate(KEGG_MODELS):
        rows = kegg_accuracy[(kegg_accuracy.split == split) & (kegg_accuracy.model_size == size) & (kegg_accuracy.run == run)]
        for condition, offset, color in CONDITIONS:
            row = rows[rows.condition == condition].iloc[0]
            st.errbar(ax, row.lo, row.hi, model_index + offset, color, horizontal=False)
            ax.plot(model_index + offset, row.accuracy, zorder=3, **st.mk("o", color))
        test = kegg_tests[(kegg_tests.split == split) & (kegg_tests.model_size == size) & (kegg_tests.run == run)].iloc[0]
        print("McNemar intact vs embshuf", split, tick_label.replace("\n", " "), f"{st.mcnemar(test.W, test.L):.2g}")
    ax.set_xticks(range(len(KEGG_MODELS)), [tick_label for *_, tick_label in KEGG_MODELS])
    ax.tick_params(axis="x", length=0)
    ax.set_xlim(-0.5, 3.5)
    ax.grid(axis="y", color=st.GRID, lw=st.GRID_LW); ax.set_axisbelow(True)
    ax.set_title(title)
ax_question.set_ylim(58, 95); ax_question.set_yticks([60, 70, 80, 90])
ax_question.set_ylabel("Accuracy (%)")
st.share_rows([ax_question, ax_gene])

# ---------------------------------------------------------------- c: ClinVar replicates
RUN_X = {"main": 0, "replicate A": 1, "replicate B": 2}
for model, color, offset in (("DNA-only", COLORS["dna_only"], -0.13), ("DNA+evidence", COLORS["dna_real"], 0.13)):
    for run in ("main", "replicate A", "replicate B"):
        value = clinvar_macro_f1[(clinvar_macro_f1.model == model) & (clinvar_macro_f1.run == run)].iloc[0].macro_f1
        print(f"ClinVar {model} {run} final macro-F1 {value:.2f}")
        ax_clinvar.plot(RUN_X[run] + offset, value, zorder=3, **st.mk("o", color))
ax_clinvar.set_xticks([0, 1, 2], ["Main", "Rep. A", "Rep. B"])
ax_clinvar.tick_params(axis="x", length=0)
ax_clinvar.set_xlim(-0.5, 2.5)
ax_clinvar.set_ylim(84.5, 89.5); ax_clinvar.set_yticks([85, 86, 87, 88, 89])
ax_clinvar.grid(axis="y", color=st.GRID, lw=st.GRID_LW); ax_clinvar.set_axisbelow(True)
ax_clinvar.set_ylabel("Macro-F1 (%)")
ax_clinvar.set_title("ClinVar full test set")

legend_handles = [Line2D([], [], label="DNA-LLM, intact DNA", **st.mk("o", COLORS["dna_real"])),
                  Line2D([], [], label="Embedding shuffle", **st.mk("o", COLORS["dna_shuffled"])),
                  Line2D([], [], label="Text-only model", **st.mk("o", COLORS["text_only"])),
                  Line2D([], [], label="ClinVar DNA-only", **st.mk("o", COLORS["dna_only"])),
                  Line2D([], [], label="ClinVar DNA+evidence", **st.mk("o", COLORS["dna_real"]))]
st.shared_legend(fig, legend_handles, ncol=5, y=0.19 / FIG_H, x=0.5, handletextpad=0.25, columnspacing=1.1)
for ax, letter in zip((ax_question, ax_gene, ax_clinvar), "abc"):
    st.panel_letter(fig, ax, letter, dx_in=-0.36 if letter != "b" else -0.12)
st.save(fig, "figS9")
