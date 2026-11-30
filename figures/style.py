"""Shared style, colors, layout helpers and statistics for the paper figures.

Every figure script imports this module. Figures are built at print size (6.5 in wide) on an inch grid, with
7 pt axis labels, 6.5 pt tick and legend text and 8 pt bold panel letters. Colors are the Okabe-Ito palette,
each color fixed to one kind of model or input condition (see COLORS).

Run any figure from the repository root with:  python figures/figN.py   (writes figures/output/figN.pdf/.png)
"""
import glob
import os

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import binomtest, norm  # noqa: E402

# ----------------------------------------------------------------------------- paths
HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "data")                       # plotted values, see data/README.md
OUTPUT_DIR = os.environ.get("FIG_OUTDIR", os.path.join(HERE, "output"))


def data(name, **read_csv_kwargs):
    """Read one plotted-value table from figures/data/."""
    return pd.read_csv(os.path.join(DATA_DIR, name), **read_csv_kwargs)


# ----------------------------------------------------------------------------- sizes
WIDTH_2COL = 6.5                 # full text width (in); every figure prints at 100%
MAX_WIDTH = 6.5
FS_MIN = 6                       # smallest font allowed at print size (pt)
FS_LABEL = 7.0                   # axis labels, panel titles
FS_TICK = 6.5                    # tick labels, legends, direct labels, row labels
LETTER_FS = 8                    # panel letters
MARKER_SIZE = {"o": 4.0, "s": 3.6, "D": 3.8, "^": 4.2, "v": 4.2, "<": 4.2, ">": 4.2, "x": 4.0}   # area-matched
MS = MARKER_SIZE
MARKER_EDGE_WIDTH = 0.5
ERR_LW = 0.9                     # confidence-interval lines (in the series color, no caps)
REF_LW = 0.6                     # zero / reference line (black)
CHANCE_LW = 0.7                  # chance / majority-class line (dashed grey)
CHANCE_DASH = (0, (2, 1.5))
GRID_LW = 0.5
ROW_INDENT = 0.12                # indent of row labels under a bold group header (in)

# ----------------------------------------------------------------------------- colors
# One color per kind of model or input condition, the same in every figure.
COLORS = {
    "dna_real": "#0072B2",      # DNA and text in the prompt (DNA+evidence model, KEGG DNA-LLMs)
    "dna_shuffled": "#56B4E9",  # sequence or embedding shuffle
    "dna_none": "#999999",
    "dna_swapped": "#D55E00",   # DNA swap
    "text_only": "#E69F00",     # text-only model, evidence-only XGBoost
    "dna_only": "#009E73",      # DNA-only model
    "reasoning": "#CC79A7",     # reasoning models
    "hint": "#C9B200",          # hint-reliability models
    "hint_edge": "#736900",
    "hint_light": "#F0E442",    # XGBoost with the hint
    "evidence": "#0072B2",
    "reference": "#000000",
    "genemask": "#999999",      # gene-name masking
    "dna_only_light": "#7FCEB9",
    "reasoning_light": "#E5BCD3",
    "neutral_light": "#D9D9D9",
    "dna_real_light": "#9FC7E0",
    "mismatched": "#555555",    # mismatched-evidence model
    "dark_purple": "#8F4F75",
}
INK = "#000000"
INK2 = "#4D4D4D"     # secondary text
GRID = "#EBEBEB"     # light grid behind the data
CHANCE = "#555555"   # chance / majority-class line
COND_COLOR = {"intact": COLORS["dna_real"], "embshuf": COLORS["dna_shuffled"], "nucshuf": COLORS["dna_shuffled"],
              "swap": COLORS["dna_swapped"], "genemask": COLORS["genemask"], "textonly": COLORS["text_only"]}


def tint(color, fraction=0.70):
    """Light tint of a color (mixed with white by `fraction`)."""
    rgb = np.array(mpl.colors.to_rgb(color))
    return tuple(rgb + (1 - rgb) * fraction)


def classical_kw(color, ms=None):
    """Marker style of a classical (non-LLM) model: light-tint square with an edge in the series color."""
    return dict(marker="s", color=color, mfc=tint(color), mec=color, mew=0.75, ms=MARKER_SIZE["s"] if ms is None else ms)


def mk(marker, color, ms=None, edge=INK, **kwargs):
    """Style of a standard filled marker (area-matched size, 0.5 pt dark edge)."""
    style = dict(marker=marker, color=color, mfc=color, mec=edge, mew=MARKER_EDGE_WIDTH,
                 ms=MARKER_SIZE.get(marker, 4.0) if ms is None else ms, ls="none")
    style.update(kwargs)
    return style


def apply():
    mpl.rcParams.update({
        "font.family": "sans-serif",
        # Arial is often not installed on Linux; Nimbus Sans is a metric-compatible Helvetica clone.
        "font.sans-serif": ["Arial", "Helvetica", "Nimbus Sans", "DejaVu Sans"],
        "font.size": 7,
        "axes.titlesize": 7,
        "axes.titleweight": "normal",
        "axes.labelsize": 7,
        "axes.labelweight": "normal",
        "xtick.direction": "out",
        "ytick.direction": "out",
        "grid.color": GRID,
        "grid.linewidth": 0.5,
        "axes.axisbelow": True,
        "lines.markeredgewidth": 0.5,
        "xtick.labelsize": 6.5,
        "ytick.labelsize": 6.5,
        "legend.fontsize": 6.5,
        "legend.frameon": False,
        "legend.handlelength": 1.4,
        "legend.handletextpad": 0.5,
        "legend.borderaxespad": 0.2,
        "legend.columnspacing": 1.0,
        "axes.linewidth": 0.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.titlepad": 3,
        "axes.labelpad": 2,
        "axes.edgecolor": INK,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "xtick.major.pad": 1.5,
        "ytick.major.pad": 1.5,
        "lines.linewidth": 1.0,
        "lines.markersize": 4.0,
        "errorbar.capsize": 0,
        "patch.linewidth": 0.4,
        "hatch.linewidth": 0.4,
        "savefig.dpi": 600,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "mathtext.default": "regular",
        "mathtext.fontset": "custom",
        "mathtext.rm": "Nimbus Sans",
        "mathtext.it": "Nimbus Sans:italic",
        "mathtext.bf": "Nimbus Sans:bold",
    })


def _check_font_sizes(fig):
    too_small = []
    for text in fig.findobj(mpl.text.Text):
        if text.get_visible() and text.get_text().strip() and text.get_fontsize() < FS_MIN - 1e-6:
            too_small.append((round(text.get_fontsize(), 2), text.get_text()[:30]))
    assert not too_small, f"text below {FS_MIN} pt: {too_small[:8]}"


def save(fig, name, max_width=MAX_WIDTH):
    """Save the figure as PDF and 600 dpi PNG; check its print width and minimum font size."""
    _check_font_sizes(fig)
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    out = os.path.join(OUTPUT_DIR, name)
    fig.canvas.draw()
    bbox = fig.get_tightbbox(fig.canvas.get_renderer()).padded(mpl.rcParams["savefig.pad_inches"])
    if bbox.width > max_width + 0.01:
        raise AssertionError(f"{name}: tight width {bbox.width:.2f} in > {max_width} in")
    fig.savefig(out + ".pdf", format="pdf")
    fig.savefig(out + ".png", dpi=600)
    plt.close(fig)
    print(f"wrote {out}.pdf/.png  size {bbox.width:.2f} x {bbox.height:.2f} in")


# ----------------------------------------------------------------------------- statistics
def wilson(k, n, z=1.959964):
    """95% Wilson interval for a proportion k/n, in percent."""
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    denominator = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denominator
    half_width = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denominator
    return 100 * (center - half_width), 100 * (center + half_width)


def mcnemar(wins, losses):
    """Exact McNemar's test: two-sided binomial test on the discordant pairs."""
    wins, losses = int(wins), int(losses)
    return binomtest(wins, wins + losses).pvalue if (wins + losses) else 1.0


def paired_wald(wins, losses, n, level=0.90):
    """Paired accuracy difference (pp) and its Wald CI, from the discordant counts."""
    difference = (wins - losses) / n
    standard_error = np.sqrt(((wins + losses) / n - difference * difference) / n)
    z = norm.ppf(0.5 + level / 2)
    return 100 * difference, 100 * (difference - z * standard_error), 100 * (difference + z * standard_error)


def gene_boot(statistic, genes, B=10000, seed=0):
    """Gene-level bootstrap: statistic(row_indices) on genes resampled with replacement. Returns the 95% percentile CI."""
    rng = np.random.default_rng(seed)
    unique_genes, gene_index = np.unique(np.asarray(genes), return_inverse=True)
    rows_of_gene = [np.where(gene_index == g)[0] for g in range(len(unique_genes))]
    replicates = []
    for _ in range(B):
        sampled = rng.integers(0, len(unique_genes), len(unique_genes))
        replicates.append(statistic(np.concatenate([rows_of_gene[g] for g in sampled])))
    return tuple(np.percentile(replicates, [2.5, 97.5]))


def latest(pattern):
    """Last file (in sorted order) matching a glob pattern, or None."""
    files = sorted(glob.glob(pattern))
    return files[-1] if files else None


# ----------------------------------------------------------------------------- layout
def axes_in(fig, x0, y0, width, height, **kwargs):
    """Axes at an absolute rectangle in inches (x0, y0 from the bottom-left of the figure)."""
    fig_w, fig_h = fig.get_size_inches()
    return fig.add_axes([x0 / fig_w, y0 / fig_h, width / fig_w, height / fig_h], **kwargs)


def panel_letter(fig, ax, letter, dx_in=-0.30, dy_in=0.06, x_in=None):
    """Bold panel letter at a fixed inch offset from the axes' top-left corner.

    x_in, if given, is an absolute x in inches (to align the letters of panels stacked in a column)."""
    position = ax.get_position()
    fig_w, fig_h = fig.get_size_inches()
    x = (x_in / fig_w) if x_in is not None else position.x0 + dx_in / fig_w
    y = position.y1 + dy_in / fig_h
    fig.text(x, y, letter, fontsize=LETTER_FS, fontweight="bold", va="bottom", ha="left", color=INK)


def panel_letter_xy(fig, letter, x_in, y_in):
    """Panel letter at an absolute position in inches from the bottom-left (schematic figures)."""
    fig_w, fig_h = fig.get_size_inches()
    fig.text(x_in / fig_w, y_in / fig_h, letter, fontsize=LETTER_FS, fontweight="bold", va="top", ha="left", color=INK)


def shared_legend(fig, handles, labels=None, ncol=4, y=0.0, x=0.5, loc="upper center", **kwargs):
    """One legend for the whole figure, centered below the panels (y = top of the legend, figure fraction)."""
    if labels is None:
        labels = [h.get_label() for h in handles]
    kwargs.setdefault("fontsize", 6.5)
    kwargs.setdefault("handletextpad", 0.4)
    kwargs.setdefault("columnspacing", 1.4)
    return fig.legend(handles, labels, loc=loc, bbox_to_anchor=(x, y), ncol=ncol, frameon=False, **kwargs)


def share_rows(axes):
    """Hide the y tick labels of every axes except the leftmost, for a row of panels with identical rows."""
    axes = sorted(axes, key=lambda a: a.get_position().x0)
    for ax in axes[1:]:
        ax.tick_params(axis="y", labelleft=False, length=0)
    return axes[0]


def errbar(ax, lo, hi, y, color, horizontal=True, lw=ERR_LW, zorder=2):
    """Confidence-interval line in the series color, without caps (horizontal: from lo to hi at height y)."""
    if horizontal:
        return ax.plot([lo, hi], [y, y], color=color, lw=lw, solid_capstyle="butt", zorder=zorder)
    return ax.plot([y, y], [lo, hi], color=color, lw=lw, solid_capstyle="butt", zorder=zorder)


def ref_line(ax, value=0, vertical=True, **kwargs):
    """Zero / reference line: black, 0.6 pt."""
    kwargs.setdefault("zorder", 1)
    draw = ax.axvline if vertical else ax.axhline
    return draw(value, color=INK, lw=REF_LW, **kwargs)


def chance_line(ax, value, vertical=True, ymin=0, ymax=1, **kwargs):
    """Chance / majority-class line: grey, 0.7 pt, dashed."""
    kwargs.setdefault("zorder", 1)
    draw = ax.axvline if vertical else ax.axhline
    return draw(value, ymin, ymax, color=CHANCE, lw=CHANCE_LW, ls=CHANCE_DASH, **kwargs)


def xgrid(ax):
    """Light vertical grid lines behind the data (forest plots)."""
    ax.grid(axis="x", color=GRID, lw=GRID_LW)
    ax.grid(axis="y", visible=False)
    ax.set_axisbelow(True)


def clean_y(ax):
    """Forest-plot y axis: no spine and no ticks (row labels only)."""
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)


def direct_label(ax, x, y, text, role=None, color=None, ha="left", va="center", fontsize=None, **kwargs):
    """Label a series directly, in its color (data coordinates). role: a key of COLORS or COND_COLOR.
    Light colors (sky blue, ochre, orange) are drawn in a darker shade for legibility."""
    if color is None:
        color = COLORS.get(role, COND_COLOR.get(role, INK)) if role else INK
    darker = {COLORS["dna_shuffled"]: "#2A8CC4", COLORS["hint"]: COLORS["hint_edge"], COLORS["text_only"]: "#B07800"}
    color = darker.get(color, color)
    kwargs.setdefault("clip_on", False)
    return ax.text(x, y, text, color=color, ha=ha, va=va, fontsize=FS_TICK if fontsize is None else fontsize, **kwargs)


def row_labels(ax, items, x_in, fig=None):
    """Row labels left of a forest plot. items: (y, text, is_header). Headers are bold at x_in (inches from the axes'
    left edge, negative); items are regular and indented by ROW_INDENT."""
    fig = fig or ax.figure
    axes_width_in = ax.get_position().width * fig.get_size_inches()[0]
    transform = ax.get_yaxis_transform()
    for y, text, is_header in items:
        x = (x_in + (0 if is_header else ROW_INDENT)) / axes_width_in
        ax.text(x, y, text, transform=transform, ha="left", va="center", fontsize=FS_TICK,
                fontweight="bold" if is_header else "normal", clip_on=False)


apply()
