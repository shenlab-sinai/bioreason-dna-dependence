"""Fig 1. KEGG predictions depend strongly on the gene name.

a  Schematic: KEGG prompt (verbatim, truncated) and the three test-time edits used on KEGG (sequence shuffle,
   DNA swap, gene-name masking), each shown intact and perturbed.
b  DNA contribution (accuracy with intact DNA minus accuracy with perturbed DNA) under sequence shuffle and DNA swap,
   with Wald 90% CIs (the TOST convention) and the +-5 pp equivalence band.
c  Accuracy with the gene name in the prompt and with it masked at test time (Wilson 95% CIs); the drop is printed
   on the connector.
d  Baselines on the released and held-out-gene splits (Wilson 95% CIs): gene-name lookup, text-only and NT XGBoost,
   text-only LLM and DNA-LLM. Dashed line: majority-class accuracy.

Data: figures/data/fig1_*.csv (written by export/export_fig1.py).
"""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, Patch, Rectangle

import style as st
from style import COLORS, INK, INK2

dna_contribution = st.data("fig1_b_dna_contribution.csv")
gene_masking = st.data("fig1_c_gene_masking.csv")
baselines = st.data("fig1_d_baselines.csv")
print("lookup", dict(baselines[baselines.model == "gene-name lookup"][["split", "accuracy"]].values),
      "majority", dict(baselines[baselines.model == "majority class"][["split", "accuracy"]].values))

SHUFFLE_COLOR = st.COND_COLOR["nucshuf"]
SWAP_COLOR = st.COND_COLOR["swap"]
DNA_TEXT_COLOR = COLORS["dna_real"]
TEXT_ONLY_COLOR = COLORS["text_only"]
DNA_ONLY_COLOR = COLORS["dna_only"]
GENE_MASK_COLOR = COLORS["genemask"]
ROW_OFFSET = 0.17

# ---------------------------------------------------------------- inch grid (bottom-up)
FIG_W = st.WIDTH_2COL
D_Y, D_H = 0.42, 1.08            # d: baselines
BC_Y, BC_H = 2.14, 1.06          # b | c
A_TOP_GAP = 0.10                 # gap between top of b/c (incl. c's legend) and bottom of a
LINE_HEIGHT = 0.104
KEGG_LINES = [
    ("[ref] [var]  (projected DNA embeddings)", None),
    ("Chromosome Number: 1", None),
    ("Network Definition of the pathway:", None),
    ("  TARDBP* -| CxI -> Q", "TARDBP"),
    ("Genes in the pathway: TARDBP; TAR DNA", "TARDBP"),
    ("  binding protein | ND1; NADH dehydrogenase,", None),
    ("  subunit 1 (complex I) | ...", None),
    ("Given this context, what is the biological", None),
    ("effect of this TARDBP allele, specifically", "TARDBP"),
    ("what disease does this contribute to?", None),
]
PROMPT_H = len(KEGG_LINES) * LINE_HEIGHT + 0.08
A_H = 0.17 + PROMPT_H + 0.20
A_BOT = BC_Y + BC_H + 0.22 + A_TOP_GAP
FIG_H = A_BOT + A_H + 0.04
fig = plt.figure(figsize=(FIG_W, FIG_H))


def add_axes(x0, y0, width, height):
    return st.axes_in(fig, x0, y0, width, height)


# =============================================================================== a: schematic
sx = fig.add_axes([0.03 / FIG_W, 0, (FIG_W - 0.06) / FIG_W, 1], zorder=-1)
sx.set_xlim(0.03, FIG_W - 0.03); sx.set_ylim(0, FIG_H); sx.axis("off")
MONO_FONT = "DejaVu Sans Mono"
LABEL_SIZE, SMALL_SIZE = 7.0, st.FS_TICK
VAR_TOKEN_COLOR, TEXT_TOKEN_COLOR = "#6B6B6B", "#F3F3F3"
MONO_CHAR_WIDTH = 0.0542


def draw_box(x, y, w, h, fc="white", ec=INK, lw=0.6):
    sx.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.03", fc=fc, ec=ec, lw=lw, zorder=1))


def draw_text(x, y, s, size=LABEL_SIZE, ha="left", va="center", **kw):
    kw.setdefault("color", INK)
    sx.text(x, y, s, fontsize=size, ha=ha, va=va, zorder=5, **kw)


def draw_tokens(x, y, n, fc, s=0.09, gap=0.018, ec=INK):
    for i in range(n):
        sx.add_patch(Rectangle((x + i * (s + gap), y), s, s, fc=fc, ec=ec, lw=0.35, zorder=4))
    return x + n * (s + gap) - gap


def draw_mono(x, y, s, color=INK, bold=None):
    for i, ch in enumerate(s):
        is_bold = bold is not None and i in bold
        sx.text(x + (i + 0.5) * MONO_CHAR_WIDTH, y, ch, fontsize=SMALL_SIZE, family=MONO_FONT, ha="center", va="center",
                color=color if (bold is None or is_bold) else INK, fontweight="bold" if is_bold else "normal", zorder=5)
    return x + len(s) * MONO_CHAR_WIDTH


A_TOP = FIG_H - 0.04
st.panel_letter_xy(fig, "a", 0.0, FIG_H)
PX = 0.14
PW = max(len(s) for s, _ in KEGG_LINES) * MONO_CHAR_WIDTH + 0.14
py = A_TOP - 0.17 - PROMPT_H
draw_text(PX, A_TOP - 0.07, "KEGG prompt", weight="bold")
draw_box(PX, py, PW, PROMPT_H, ec=INK2, lw=0.5)
for i, (line, gene) in enumerate(KEGG_LINES):
    bold = None
    if gene:
        g0 = line.index(gene)
        bold = set(range(g0, g0 + len(gene)))
    draw_mono(PX + 0.07, py + PROMPT_H - 0.09 - i * LINE_HEIGHT, line, color=INK2 if i == 0 else INK, bold=bold)
draw_text(PX, py - 0.11, "Answer: amyotrophic lateral sclerosis", size=SMALL_SIZE, family=MONO_FONT, color=INK2)

TX0 = PX + PW + 0.22
x0s = [TX0 + 0.58, TX0 + 1.56, TX0 + 2.53]
yh = A_TOP - 0.07
yo = py + PROMPT_H * 0.70
yp = py + PROMPT_H * 0.30
for x0, title in zip(x0s, ("Sequence shuffle", "DNA swap", "Gene-name masking")):
    draw_text(x0, yh, title, weight="bold")
sx.plot([TX0, FIG_W - 0.03], [yh - 0.11, yh - 0.11], color="#BFBFBF", lw=0.5)
draw_text(TX0, yo, "Intact", size=SMALL_SIZE, color=INK2)
draw_text(TX0, yp, "Perturbed", size=SMALL_SIZE, color=INK2)
draw_mono(x0s[0], yo, "ACGTTGCAGC")
draw_mono(x0s[0], yp, "GCTAGCAGTC", color=SHUFFLE_COLOR, bold=set(range(10)))
for y, fc, lab in ((yo, VAR_TOKEN_COLOR, "DNA of A, text of A"), (yp, SWAP_COLOR, "DNA of B, text of A")):
    dna_end = draw_tokens(x0s[1], y - 0.02, 2, fc)
    draw_tokens(dna_end + 0.04, y - 0.02, 4, TEXT_TOKEN_COLOR, ec=INK2)
    draw_text(x0s[1], y - 0.13, lab, size=SMALL_SIZE, color=INK2)
draw_mono(x0s[2], yo, "TARDBP", bold=set(range(6)))
draw_mono(x0s[2], yp, "[masked gene]", color=INK2, bold=set())


# ================================================================ b | c (shared row labels)
def plot_perturbation_pair(ax, row_y, get_interval):
    intervals = {}
    for condition, offset, marker, color in (("nucshuf", ROW_OFFSET, "s", SHUFFLE_COLOR),
                                             ("swap", -ROW_OFFSET, "D", SWAP_COLOR)):
        lo, estimate, hi = get_interval(condition)
        st.errbar(ax, lo, hi, row_y + offset, color)
        ax.plot(estimate, row_y + offset, zorder=3, **st.mk(marker, color))
        intervals[condition] = (lo, estimate, hi)
    return intervals


TOP_ROWS = [("released", "1.7B", "Released split, 1.7B"),
            ("released", "4B", "Released split, 4B"),
            ("held-out gene", "1.7B", "Held-out-gene split, 1.7B")]
TOP_YLIM = (-2.45, 0.62)
row_labels_top = [label for _, _, label in TOP_ROWS]
PERTURBATION = {"nucshuf": "sequence shuffle", "swap": "DNA swap"}

ax_b = add_axes(1.22, BC_Y, 1.95, BC_H)
ax_b.axvspan(-5, 5, color="#F2F2F2", lw=0, zorder=0)
st.ref_line(ax_b, 0)
first_row_intervals = None
for row_index, (split, size, _) in enumerate(TOP_ROWS):
    def tost_interval(condition, split=split, size=size):
        row = dna_contribution[(dna_contribution.split == split) & (dna_contribution.model_size == size)
                               & (dna_contribution.perturbation == PERTURBATION[condition])].iloc[0]
        return row.ci90_lo, row.dna_contribution, row.ci90_hi
    intervals = plot_perturbation_pair(ax_b, -row_index, tost_interval)
    first_row_intervals = first_row_intervals or intervals
ax_b.set_yticks([0, -1, -2], row_labels_top)
ax_b.set_ylim(*TOP_YLIM)
ax_b.set_xlim(-8, 8); ax_b.set_xticks([-5, 0, 5], ["−5", "0", "5"])
ax_b.set_xlabel("DNA contribution (pp, 90% CI)")
st.clean_y(ax_b)
st.direct_label(ax_b, first_row_intervals["nucshuf"][2] + 0.4, ROW_OFFSET, "Sequence shuffle", "nucshuf")
st.direct_label(ax_b, first_row_intervals["swap"][2] + 0.4, -ROW_OFFSET, "DNA swap", "swap")
st.panel_letter(fig, ax_b, "b", x_in=0.0, dy_in=0.04)

ax_c = add_axes(3.55, BC_Y, 2.80, BC_H)
for row_index, (split, size, _) in enumerate(TOP_ROWS):
    row_y = -row_index
    row = gene_masking[(gene_masking.split == split) & (gene_masking.model_size == size)].iloc[0]
    ax_c.plot([row.accuracy_gene_masked, row.accuracy_gene_in_prompt], [row_y, row_y], color="#D9D9D9", lw=3.2,
              solid_capstyle="butt", zorder=1)
    ax_c.text((row.accuracy_gene_masked + row.accuracy_gene_in_prompt) / 2, row_y, f"{row.accuracy_drop:.1f} pp",
              ha="center", va="center", fontsize=st.FS_TICK, color=INK, zorder=4,
              bbox=dict(boxstyle="square,pad=0.12", fc="#D9D9D9", ec="none"))
    for variant, color in (("gene_in_prompt", DNA_TEXT_COLOR), ("gene_masked", GENE_MASK_COLOR)):
        st.errbar(ax_c, row[f"lo_{variant}"], row[f"hi_{variant}"], row_y, color, zorder=2)
        ax_c.plot(row[f"accuracy_{variant}"], row_y, zorder=3, **st.mk("o", color))
ax_c.set_yticks([0, -1, -2], row_labels_top)
ax_c.set_ylim(*TOP_YLIM)
ax_c.set_xlim(0, 100); ax_c.set_xticks([0, 25, 50, 75, 100])
ax_c.set_xlabel("Accuracy (%)")
st.clean_y(ax_c)
st.share_rows([ax_b, ax_c])
ax_c.legend(handles=[Line2D([], [], label="Gene name in prompt", **st.mk("o", DNA_TEXT_COLOR)),
                     Line2D([], [], label="Gene name masked", **st.mk("o", GENE_MASK_COLOR))],
            loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False, fontsize=st.FS_TICK,
            handletextpad=0.3, columnspacing=1.2, borderaxespad=0.2)
st.panel_letter(fig, ax_c, "c", x_in=3.30, dy_in=0.04)

# ================================================================ d: baselines on the two splits
BASELINE_ROWS = [("gene-name lookup", "Gene-name lookup"), ("text-only XGBoost", "Text-only XGBoost"),
                 ("DNA-only XGBoost", "DNA-only XGBoost"), ("text-only LLM", "Text-only LLM"), ("DNA-LLM", "DNA-LLM")]
BASELINE_STYLE = {"gene-name lookup": dict(marker="x", color=INK, mfc=INK, mec=INK, ms=st.MS["x"], mew=0.9, ls="none"),
                  "text-only XGBoost": st.classical_kw(TEXT_ONLY_COLOR), "DNA-only XGBoost": st.classical_kw(DNA_ONLY_COLOR),
                  "text-only LLM": st.mk("o", TEXT_ONLY_COLOR), "DNA-LLM": st.mk("o", DNA_TEXT_COLOR)}
baseline_y = np.arange(len(BASELINE_ROWS))[::-1].astype(float)
d_axes = []
printed_values = {}
for split_index, (split, title) in enumerate((("released", "Released split"), ("held-out gene", "Held-out-gene split"))):
    ax_d = add_axes(1.22 + split_index * 2.08, D_Y, 1.84, D_H)
    d_axes.append(ax_d)
    split_rows = baselines[baselines.split == split].set_index("model")
    printed_values[split] = {model: round(split_rows.loc[model].accuracy, 1) for model, _ in BASELINE_ROWS}
    st.chance_line(ax_d, split_rows.loc["majority class"].accuracy)
    for row_y, (model, _) in zip(baseline_y, BASELINE_ROWS):
        row = split_rows.loc[model]
        marker_style = BASELINE_STYLE[model]
        if not np.isnan(row.lo):
            st.errbar(ax_d, row.lo, row.hi, row_y, marker_style["color"])
        ax_d.plot(row.accuracy, row_y, zorder=3, **marker_style)
    ax_d.set_xlim(-6, 106); ax_d.set_xticks([0, 25, 50, 75, 100])
    ax_d.set_ylim(-0.6, len(BASELINE_ROWS) - 0.4)
    ax_d.set_title(title, fontsize=st.FS_LABEL)
    ax_d.set_yticks(baseline_y, [label for _, label in BASELINE_ROWS])
    st.clean_y(ax_d); st.xgrid(ax_d)
    ax_d.set_xlabel("Accuracy (%)")
st.share_rows(d_axes)
print("d values:", printed_values)
fig.legend(handles=[Line2D([], [], ls="none", label="XGBoost", **st.classical_kw("#8C8C8C")),
                    Line2D([], [], label="LLM (1.7B)", **st.mk("o", "#8C8C8C")),
                    Line2D([], [], color=st.CHANCE, lw=st.CHANCE_LW, ls=st.CHANCE_DASH, label="Majority class"),
                    Patch(fc=TEXT_ONLY_COLOR, ec="none", label="Text only"),
                    Patch(fc=DNA_ONLY_COLOR, ec="none", label="DNA only"),
                    Patch(fc=DNA_TEXT_COLOR, ec="none", label="DNA and text")],
           loc="center left", bbox_to_anchor=(5.42 / FIG_W, (D_Y + D_H / 2) / FIG_H), ncol=1, frameon=False,
           fontsize=st.FS_TICK, handlelength=1.3, handletextpad=0.4, labelspacing=0.45, borderaxespad=0, borderpad=0)
st.panel_letter(fig, d_axes[0], "d", x_in=0.0, dy_in=0.20)

st.save(fig, "fig1")
