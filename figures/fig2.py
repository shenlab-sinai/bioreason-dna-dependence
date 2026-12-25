"""Fig 2. ClinVar predictions depend on DNA in genes held out of training.

DNA-only and DNA+evidence models: 1.7B, main training run of each, final checkpoint.

a  DNA contribution (macro-F1 with intact DNA minus macro-F1 with perturbed DNA, 1,000-variant subset) under sequence
   shuffle and DNA swap, with gene-level bootstrap CIs.
b  Macro-F1 on the full test set: classical models and the two DNA-LLMs; gene-level bootstrap CIs.
c  Change in macro-F1 from adding the evidence record: XGBoost (NT + evidence) minus XGBoost (NT), and DNA+evidence
   model minus DNA-only model; gene-level bootstrap 95% CIs.

Data: figures/data/fig2_*.csv and figures/data/clinvar_per_variant.csv (written by export/export_fig2.py).
"""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

import style as st
from style import COLORS, INK

DNA_EVIDENCE_COLOR = COLORS["dna_real"]
DNA_ONLY_COLOR = COLORS["dna_only"]
EVIDENCE_ONLY_COLOR = COLORS["text_only"]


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
per_variant = st.data("clinvar_per_variant.csv", dtype={"variation_id": str, "gene": str}, keep_default_na=False)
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

classical_macro_f1 = [tuple(row) for row in st.data("fig2_b_classical_macro_f1.csv")[["model", "macro_f1", "lo", "hi"]]
                      .itertuples(index=False)]
xgboost_gain_row = st.data("fig2_c_classical_evidence_gain.csv").iloc[0]
xgboost_evidence_gain, xgboost_evidence_gain_ci = xgboost_gain_row["diff"], (xgboost_gain_row.lo, xgboost_gain_row.hi)
print("classical", [(row[0], round(row[1], 2)) for row in classical_macro_f1], "xgb gain", round(xgboost_evidence_gain, 2),
      np.round(xgboost_evidence_gain_ci, 2))

dna_contribution = st.data("fig2_a_dna_contribution.csv")
PERTURBATION = {"nucshuf": "sequence shuffle", "swap": "DNA swap"}

# ---------------------------------------------------------------- figure
FIG_W, FIG_H = st.WIDTH_2COL, 2.30
fig = plt.figure(figsize=(FIG_W, FIG_H))
MODEL_ROWS = [(1.0, "DNA-only model"), (0.0, "DNA+evidence model")]
MODEL_ROWS_YLIM = (-0.6, 1.6)
TOP_Y, TOP_H = 0.72, 1.42

# a: DNA contributions
ax_a = st.axes_in(fig, 1.02, TOP_Y, 1.45, TOP_H)
for model, row_y, color in (("DNA-only", 1.0, DNA_ONLY_COLOR), ("DNA+evidence", 0.0, DNA_EVIDENCE_COLOR)):
    for condition, offset, marker in (("nucshuf", 0.12, "o"), ("swap", -0.12, "D")):
        row = dna_contribution[(dna_contribution.model == model) & (dna_contribution.perturbation == PERTURBATION[condition])].iloc[0]
        st.errbar(ax_a, row.ci_lo, row.ci_hi, row_y + offset, color)
        ax_a.plot(row.dna_contribution, row_y + offset, zorder=3, **st.mk(marker, color))
        print("a", model, condition, round(row.dna_contribution, 1), round(row.ci_lo, 1), round(row.ci_hi, 1))
ax_a.set_xlim(0, 85); ax_a.set_xticks([0, 20, 40, 60, 80]); ax_a.set_xlabel("DNA contribution (pp)")
ax_a.set_ylim(*MODEL_ROWS_YLIM); ax_a.set_yticks([y for y, _ in MODEL_ROWS], [label for _, label in MODEL_ROWS])
st.clean_y(ax_a); st.xgrid(ax_a)

# b: macro-F1 on the full test set
ax_b = st.axes_in(fig, 3.72, TOP_Y, 1.25, TOP_H)
CLASSICAL_ROWS = [(6.0, DNA_ONLY_COLOR, classical_macro_f1[0]), (5.0, DNA_ONLY_COLOR, classical_macro_f1[1]),
                  (4.0, DNA_ONLY_COLOR, classical_macro_f1[2]), (3.0, EVIDENCE_ONLY_COLOR, classical_macro_f1[3]),
                  (2.0, DNA_EVIDENCE_COLOR, classical_macro_f1[4])]
for row_y, color, (_, value, lo, hi) in CLASSICAL_ROWS:
    st.errbar(ax_b, lo, hi, row_y, color)
    ax_b.plot(value, row_y, ls="none", zorder=3, **st.classical_kw(color))
for row_y, model, color in ((1.0, "DNA-only", DNA_ONLY_COLOR), (0.0, "DNA+evidence", DNA_EVIDENCE_COLOR)):
    value, lo, hi = llm_macro_f1[model]
    st.errbar(ax_b, lo, hi, row_y, color)
    ax_b.plot(value, row_y, zorder=3, **st.mk("o", color))
ax_b.set_ylim(-0.6, 6.6)
ax_b.set_yticks(range(7), ["DNA+evidence model", "DNA-only model", "XGBoost, NT + evidence", "XGBoost, evidence",
                           "RBF SVM, NT", "XGBoost, NT", "Logistic reg., NT"])
ax_b.set_xlim(62, 90); ax_b.set_xticks([65, 75, 85]); ax_b.set_xlabel("Macro-F1, full test set (%)")
st.clean_y(ax_b); st.xgrid(ax_b)

# c: change in macro-F1 from adding the evidence record
ax_c = st.axes_in(fig, 5.38, TOP_Y, 1.02, TOP_H)
evidence_gain_bars = [("XGBoost\non NT", xgboost_evidence_gain, xgboost_evidence_gain_ci, True),
                      ("DNA-LLM", llm_evidence_gain, llm_evidence_gain_ci, False)]
for bar_index, (_, value, interval, is_classical) in enumerate(evidence_gain_bars):
    face = st.tint(DNA_EVIDENCE_COLOR, 0.55) if is_classical else DNA_EVIDENCE_COLOR
    ax_c.bar(bar_index, value, width=0.6, color=face, edgecolor=INK, lw=0.5, zorder=2)
    st.errbar(ax_c, interval[0], interval[1], bar_index, INK, horizontal=False, zorder=3)
st.ref_line(ax_c, 0, vertical=False)
ax_c.set_xticks([0, 1], [label for label, *_ in evidence_gain_bars]); ax_c.set_xlim(-0.6, 1.6)
ax_c.set_ylim(-2.5, 3.0); ax_c.set_yticks([-2, -1, 0, 1, 2, 3])
ax_c.set_ylabel("Change in macro-F1\nwith evidence (pp)")
ax_c.tick_params(axis="x", length=0)

for ax, letter, x_in in ((ax_a, "a", 0.0), (ax_b, "b", 2.62), (ax_c, "c", 4.90)):
    st.panel_letter(fig, ax, letter, x_in=x_in, dy_in=0.06)
LEGEND_GREY = "#8C8C8C"
fig.legend(handles=[Line2D([], [], label="Sequence shuffle", **st.mk("o", LEGEND_GREY)),
                    Line2D([], [], label="DNA swap", **st.mk("D", LEGEND_GREY)),
                    Line2D([], [], ls="none", label="Classical model", **st.classical_kw(LEGEND_GREY)),
                    Patch(fc=DNA_ONLY_COLOR, ec="none", label="DNA only"),
                    Patch(fc=DNA_EVIDENCE_COLOR, ec="none", label="DNA and evidence"),
                    Patch(fc=EVIDENCE_ONLY_COLOR, ec="none", label="Evidence only")],
           loc="upper center", bbox_to_anchor=(0.5, 0.15 / FIG_H), ncol=6, frameon=False, fontsize=st.FS_TICK,
           handlelength=1.0, handletextpad=0.3, columnspacing=1.2, borderaxespad=0)
st.save(fig, "fig2")
