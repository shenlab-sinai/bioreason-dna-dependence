"""Fig S1. BioReason-style DNA-LLM, example prompts and input perturbations (schematic, no data).

a  Architecture: reference and variant DNA -> frozen Nucleotide Transformer v2 -> trained linear projection ->
   DNA embeddings followed by the prompt text -> Qwen3 with LoRA -> answer. The DNA letters are illustrative.
b  Example prompts of the two tasks, verbatim and truncated (ClinVar: variation 727365, LRP1, benign).
c  The input perturbations, each shown as the intact and the perturbed input.
"""
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

import style as st
from style import COLORS, INK, INK2

FIG_W, FIG_H = 6.45, 4.55
fig = plt.figure(figsize=(FIG_W, FIG_H))
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, FIG_W); ax.set_ylim(0, FIG_H); ax.axis("off")   # data units = inches

MONO_FONT = "DejaVu Sans Mono"
LABEL_SIZE = 7.0                      # box labels
SMALL_SIZE = st.FS_TICK               # secondary labels, prompt text
REF_TOKEN_COLOR, VAR_TOKEN_COLOR, DIFF_TOKEN_COLOR = "#D9D9D9", "#6B6B6B", "#A6A6A6"
TEXT_TOKEN_COLOR = "#F3F3F3"
SHUFFLE_COLOR, SWAP_COLOR, TRACE_COLOR = COLORS["dna_shuffled"], COLORS["dna_swapped"], COLORS["reasoning"]
MONO_CHAR_WIDTH = 0.0542              # width of one 6.5 pt monospace character (in)


def draw_box(x, y, width, height, fc="white", ec=INK, lw=0.6):
    ax.add_patch(FancyBboxPatch((x, y), width, height, boxstyle="round,pad=0,rounding_size=0.03", fc=fc, ec=ec, lw=lw,
                                zorder=1))


def draw_text(x, y, text, size=LABEL_SIZE, ha="left", va="center", **kwargs):
    kwargs.setdefault("color", INK)
    ax.text(x, y, text, fontsize=size, ha=ha, va=va, zorder=5, **kwargs)


def draw_arrow(x0, y0, x1, y1):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=6, color=INK, lw=0.6,
                                 shrinkA=0, shrinkB=0, zorder=3))


def draw_tokens(x, y, n_tokens, fc, size=0.09, gap=0.018, hatch=None, ec=INK):
    """A row of small square tokens; returns the x of its right end."""
    for i in range(n_tokens):
        ax.add_patch(Rectangle((x + i * (size + gap), y), size, size, fc=fc, ec=ec, lw=0.35, hatch=hatch, zorder=4))
    return x + n_tokens * (size + gap) - gap


def draw_mono(x, y, text, color=INK, bold=None):
    """Monospace string; characters whose index is in `bold` are bold and drawn in `color`. Returns the right end x."""
    for i, char in enumerate(text):
        is_bold = bold is not None and i in bold
        ax.text(x + (i + 0.5) * MONO_CHAR_WIDTH, y, char, fontsize=SMALL_SIZE, family=MONO_FONT, ha="center", va="center",
                color=color if (bold is None or is_bold) else INK, fontweight="bold" if is_bold else "normal", zorder=5)
    return x + len(text) * MONO_CHAR_WIDTH


# =============================================================================== a: architecture
st.panel_letter_xy(fig, "a", 0.0, FIG_H)
row_y = 4.16                          # center line of the architecture row
box_height = 0.44

draw_text(0.08, row_y + 0.20, "Reference", size=SMALL_SIZE, color=INK2)
draw_mono(0.08, row_y + 0.08, "CCTCCAGGCTCGCG")
draw_text(0.08, row_y - 0.08, "Variant", size=SMALL_SIZE, color=INK2)
draw_mono(0.08, row_y - 0.20, "CCTCCAGGCTGGCG", bold={10})
ax.add_patch(Rectangle((0.08 + 10 * MONO_CHAR_WIDTH, row_y - 0.27), MONO_CHAR_WIDTH, 0.43, fc="none", ec=INK, lw=0.5, zorder=4))
draw_text(0.08 + 7 * MONO_CHAR_WIDTH, row_y - 0.38, "±1,024 bp", size=SMALL_SIZE, color=INK2, ha="center")

# The five arrows share the leftover width equally, so the row spans the full figure width.
ANSWER_BOX_WIDTH = 0.80
DNA_TOKEN_WIDTH, DNA_TOKEN_HEIGHT = 0.20, 0.13       # the ref / var / diff tokens
TOKEN_STRIP_WIDTH = 3 * DNA_TOKEN_WIDTH + 2 * 0.02 + 0.07 + 7 * 0.108 - 0.018
row_start_x = 0.08 + 14 * MONO_CHAR_WIDTH + 0.06
arrow_length = (FIG_W - 0.03 - (row_start_x + 0.82 + 0.64 + TOKEN_STRIP_WIDTH + 0.80 + ANSWER_BOX_WIDTH)) / 5
x = row_start_x
draw_arrow(x, row_y, x + arrow_length, row_y); x += arrow_length
draw_box(x, row_y - box_height / 2, 0.82, box_height, fc="#ECECEC")
draw_text(x + 0.41, row_y + 0.06, "Nucleotide\nTransformer v2", ha="center", linespacing=1.05)
draw_text(x + 0.41, row_y - 0.15, "frozen", size=SMALL_SIZE, ha="center", color=INK2, style="italic")
x += 0.82
draw_arrow(x, row_y, x + arrow_length, row_y); x += arrow_length
draw_box(x, row_y - box_height / 2, 0.64, box_height)
draw_text(x + 0.32, row_y + 0.06, "Linear\nprojection", ha="center", linespacing=1.05)
draw_text(x + 0.32, row_y - 0.15, "trained", size=SMALL_SIZE, ha="center", color=INK2, style="italic")
x += 0.64
draw_arrow(x, row_y, x + arrow_length, row_y); x += arrow_length

strip_x = x                                            # LLM input: DNA tokens, then prompt-text tokens
dna_token_y = row_y - DNA_TOKEN_HEIGHT / 2
for i, (fc, label, text_color) in enumerate(((REF_TOKEN_COLOR, "ref", INK), (VAR_TOKEN_COLOR, "var", "white"),
                                             (DIFF_TOKEN_COLOR, "diff", INK))):
    ax.add_patch(Rectangle((strip_x + i * (DNA_TOKEN_WIDTH + 0.02), dna_token_y), DNA_TOKEN_WIDTH, DNA_TOKEN_HEIGHT,
                           fc=fc, ec=INK, lw=0.35, zorder=4))
    draw_text(strip_x + i * (DNA_TOKEN_WIDTH + 0.02) + DNA_TOKEN_WIDTH / 2, row_y, label, size=SMALL_SIZE, ha="center",
              color=text_color)
text_tokens_x = strip_x + 3 * DNA_TOKEN_WIDTH + 2 * 0.02 + 0.07
strip_end = draw_tokens(text_tokens_x, row_y - 0.045, 7, TEXT_TOKEN_COLOR, ec=INK2)
draw_text(strip_x, row_y + 0.16, "DNA", size=SMALL_SIZE, color=INK2)
draw_text(text_tokens_x, row_y + 0.16, "prompt text", size=SMALL_SIZE, color=INK2)
draw_arrow(strip_end, row_y, strip_end + arrow_length, row_y)
llm_box_x = strip_end + arrow_length
draw_box(llm_box_x, row_y - box_height / 2, 0.80, box_height, fc="#ECECEC")
draw_text(llm_box_x + 0.40, row_y + 0.06, "Qwen3\n1.7B or 4B", ha="center", linespacing=1.05)
draw_text(llm_box_x + 0.40, row_y - 0.15, "LoRA", size=SMALL_SIZE, ha="center", color=INK2, style="italic")
answer_box_x = llm_box_x + 0.80 + arrow_length
draw_arrow(llm_box_x + 0.80, row_y, answer_box_x, row_y)
draw_box(answer_box_x, row_y - box_height / 2, ANSWER_BOX_WIDTH, box_height)
draw_text(answer_box_x + ANSWER_BOX_WIDTH / 2, row_y + 0.08, "Answer", size=SMALL_SIZE, color=INK2, ha="center")
draw_text(answer_box_x + ANSWER_BOX_WIDTH / 2, row_y - 0.09, "benign", ha="center", family=MONO_FONT, size=SMALL_SIZE)

# =============================================================================== b: example prompts (verbatim, truncated)
prompts_top_y = row_y - 0.56
st.panel_letter_xy(fig, "b", 0.0, prompts_top_y)
# (line, gene symbol to set in bold or None)
KEGG_PROMPT_LINES = [
    ("[ref] [var]   (projected DNA embeddings)", None),
    ("Chromosome Number: 1", None),
    ("Network Definition of the pathway:", None),
    ("  TARDBP* -| CxI -> Q", "TARDBP"),
    ("Genes in the pathway: TARDBP; TAR DNA binding", "TARDBP"),
    ("  protein | ND1; NADH dehydrogenase, subunit 1", None),
    ("  (complex I) | ND2; MTND2 | ...", None),
    ("Given this context, what is the biological effect", None),
    ("of this TARDBP allele, specifically what disease", "TARDBP"),
    ("does this contribute to?", None),
]
CLINVAR_PROMPT_LINES = [
    ("[ref] [var] [diff]   (projected DNA embeddings)", None),
    ('{"gene": "LRP1", "chromosome": "12",', "LRP1"),
    (' "local_sequence_motif": {', None),
    ('   "cpg_dinucleotide_change":', None),
    ('     "disrupts CpG dinucleotide", ...},', None),
    (' "alphagenome_local_regulatory_prediction": {', None),
    ('   "atac_chromatin_accessibility": {', None),
    ('     "summary_percentile": 0.5473, ...}, ...}}', None),
    ("Based on the evidence above, determine whether this", None),
    ("variant is pathogenic or benign.", None),
]
LINE_HEIGHT = 0.112
n_lines = max(len(KEGG_PROMPT_LINES), len(CLINVAR_PROMPT_LINES))
prompt_box_height = n_lines * LINE_HEIGHT + 0.10
prompt_box_width = 52 * MONO_CHAR_WIDTH + 0.14
prompt_box_gap = FIG_W - 0.03 - 0.08 - 2 * prompt_box_width
prompt_box_y = prompts_top_y - 0.30 - prompt_box_height
for box_index, (title, answer, lines) in enumerate((("KEGG prompt", "Answer: amyotrophic lateral sclerosis", KEGG_PROMPT_LINES),
                                                   ("ClinVar prompt (DNA+evidence model)", "Answer: benign", CLINVAR_PROMPT_LINES))):
    box_x = 0.08 + box_index * (prompt_box_width + prompt_box_gap)
    draw_text(box_x, prompt_box_y + prompt_box_height + 0.09, title, weight="bold")
    draw_box(box_x, prompt_box_y, prompt_box_width, prompt_box_height, ec=INK2, lw=0.5)
    for line_index, (line, gene) in enumerate(lines):
        bold = None
        if gene:
            gene_start = line.index(gene)
            bold = set(range(gene_start, gene_start + len(gene)))
        draw_mono(box_x + 0.07, prompt_box_y + prompt_box_height - 0.10 - line_index * LINE_HEIGHT, line,
                  color=INK2 if line_index == 0 else INK, bold=bold)
    draw_text(box_x, prompt_box_y - 0.10, answer, size=SMALL_SIZE, family=MONO_FONT, color=INK2)
prompt_box_y -= 0.22

# =============================================================================== c: perturbations
perturbations_top_y = prompt_box_y - 0.22
st.panel_letter_xy(fig, "c", 0.0, perturbations_top_y)
COLUMN_TITLES = ["Sequence shuffle", "DNA swap", "Gene-name masking", "Label hint (training)", "Trace swap"]
column_width = (FIG_W - 0.03 - 0.62) / 5
column_x = [0.62 + i * column_width for i in range(5)]
header_y = perturbations_top_y - 0.10
intact_y, perturbed_y = header_y - 0.34, header_y - 0.80
for x, title in zip(column_x, COLUMN_TITLES):
    draw_text(x, header_y, title, weight="bold")
ax.plot([0.04, FIG_W - 0.03], [header_y - 0.11, header_y - 0.11], color="#BFBFBF", lw=0.5)
draw_text(0.04, intact_y, "Intact", size=SMALL_SIZE, color=INK2)
draw_text(0.04, perturbed_y, "Perturbed", size=SMALL_SIZE, color=INK2)

# sequence shuffle: bases permuted, then re-encoded
draw_mono(column_x[0], intact_y, "ACGTTGCAGC")
draw_mono(column_x[0], perturbed_y, "GCTAGCAGTC", color=SHUFFLE_COLOR, bold=set(range(10)))
# DNA swap: DNA from another test example (B) with a different label
for y, fc, label in ((intact_y, VAR_TOKEN_COLOR, "DNA of A, text of A"), (perturbed_y, SWAP_COLOR, "DNA of B, text of A")):
    dna_end = draw_tokens(column_x[1], y - 0.02, 3, fc)
    draw_tokens(dna_end + 0.04, y - 0.02, 4, TEXT_TOKEN_COLOR, ec=INK2)
    draw_text(column_x[1], y - 0.12, label, size=SMALL_SIZE, color=INK2)
# gene-name masking
draw_mono(column_x[2], intact_y, '"LRP1"')
draw_mono(column_x[2], perturbed_y, '"[masked gene]"', color=INK2, bold=set())
# label hint (training time)
draw_text(column_x[3], intact_y, "no hint", size=SMALL_SIZE, color=INK2)
for line_index, line in enumerate(("“A prior curated", "assessment classified", "this variant as X.”")):
    draw_text(column_x[3], perturbed_y + 0.11 - line_index * 0.11, line, size=SMALL_SIZE, color=COLORS["hint_edge"])
# trace swap (reasoning models)
for y, fc, label, text_color in ((intact_y, COLORS["reasoning_light"], "trace of A", INK),
                                 (perturbed_y, TRACE_COLOR, "trace of B", "white")):
    ax.add_patch(Rectangle((column_x[4], y - 0.055), 0.58, 0.11, fc=fc, ec=INK, lw=0.35, zorder=4))
    draw_text(column_x[4] + 0.29, y, label, size=SMALL_SIZE, ha="center", color=text_color)
    draw_arrow(column_x[4] + 0.60, y, column_x[4] + 0.68, y)
    draw_text(column_x[4] + 0.70, y, "Answer", size=SMALL_SIZE, color=INK2)

# Crop the empty band below c: keep the inch scale and move the bottom edge up to the lowest drawn element.
figure_bottom = perturbed_y - 0.22
ax.set_ylim(figure_bottom, FIG_H)
fig.set_size_inches(FIG_W, FIG_H - figure_bottom)
st.save(fig, "figS1")
