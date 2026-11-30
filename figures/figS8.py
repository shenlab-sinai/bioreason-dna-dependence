"""Fig S8. KEGG trace statements about the variant under every input condition, and ClinVar trace statements.

a-d  Share of each KEGG reasoning model's own traces in which a statement holds: stated position correct (a), stated
     position found verbatim in training traces (b), stated SNV allele correct (c) and indel described as an SNV (d).
     Blue: intact DNA (Wilson 95% CI). Grey bar: range over embedding shuffle, sequence shuffle, DNA swap and the
     text-only model. Grey tick in c: allele chance level with intact DNA. Differences between conditions were not tested.
e    ClinVar DNA+evidence reasoning models (1,000-variant subset, intact DNA): share of trace statements that match the
     evidence record in the prompt (Wilson 95% CIs).

Data: figures/data/figS8_*.csv (written by export/export_figS8.py).
"""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.legend_handler import HandlerTuple
from matplotlib.lines import Line2D

import style as st
from style import COLORS

kegg_claims = st.data("figS8_ad_kegg_claims.csv")
allele_chance = st.data("figS8_c_allele_chance.csv").set_index("model").snv_allele_chance_pct
clinvar_claims = st.data("figS8_e_clinvar_claims.csv")

KEGG_MODELS = ["Released split, 1.7B", "Released split, 4B", "Held-out-question split, 1.7B", "Held-out-gene split, 1.7B"]
OTHER_CONDITIONS = ["Embedding shuffle", "Sequence shuffle", "DNA swap", "Text-only model"]
KEGG_PANELS = [("position correct", "Position\ncorrect", (-0.8, 18), [0, 5, 10, 15]),
               ("position in training traces", "Position in\ntraining traces", (-3, 70), [0, 20, 40, 60]),
               ("SNV allele correct", "SNV allele\ncorrect", (-0.8, 20), [0, 5, 10, 15, 20]),
               ("indel described as SNV", "Indel described\nas SNV", (-3, 70), [0, 20, 40, 60])]
CLINVAR_ROWS = [("splice effect", "Splice effect"), ("CpG context", "CpG context"), ("homopolymer", "Homopolymer"),
                ("TF motif named", "TF motif named"), ("numeric value", "Numeric value")]

FIG_W, FIG_H = st.WIDTH_2COL, 3.55
fig = plt.figure(figsize=(FIG_W, FIG_H))
ROW_LABEL_X, PANEL_X0, PANEL_W, PANEL_GAP = 0.02, 1.52, 1.04, 0.24
TOP_Y0, TOP_H = 2.02, 1.12
CLINVAR_Y0, CLINVAR_H = 0.34, 1.06
RANGE_COLOR = "#D4D4D4"
INTACT_COLOR = COLORS["dna_real"]
PURPLE = COLORS["reasoning"]


def add_row_label(ax, y, text):
    """Row label at a fixed x in inches from the figure's left edge."""
    position = ax.get_position()
    x_axes = (ROW_LABEL_X / FIG_W - position.x0) / position.width
    ax.text(x_axes, y, text, transform=ax.get_yaxis_transform(), ha="left", va="center", fontsize=st.FS_TICK, clip_on=False)


# ---------------------------------------------------------------- a-d: KEGG
kegg_axes = []
for panel_index, (claim, title, xlim, xticks) in enumerate(KEGG_PANELS):
    ax = st.axes_in(fig, PANEL_X0 + panel_index * (PANEL_W + PANEL_GAP), TOP_Y0, PANEL_W, TOP_H)
    kegg_axes.append(ax)
    for model_index, model in enumerate(KEGG_MODELS):
        row_y = -model_index
        cells = kegg_claims[(kegg_claims.claim == claim) & (kegg_claims.model == model)].set_index("condition")
        other_values = [cells.loc[c].pct for c in OTHER_CONDITIONS if c in cells.index]
        ax.plot([min(other_values), max(other_values)], [row_y, row_y], color=RANGE_COLOR, lw=4.2, solid_capstyle="round",
                zorder=1)
        intact = cells.loc["Intact DNA"]
        if claim == "SNV allele correct":
            chance = allele_chance[model]
            ax.plot([chance, chance], [row_y - 0.22, row_y + 0.22], color=st.CHANCE, lw=0.7, zorder=1.5)
        lo, hi = st.wilson(int(intact.k), int(intact.n))
        st.errbar(ax, lo, hi, row_y, INTACT_COLOR, zorder=2)
        ax.plot(intact.pct, row_y, zorder=3, **st.mk("o", INTACT_COLOR))
        if panel_index == 0:
            add_row_label(ax, row_y, model)
    ax.set_ylim(-3.5, 0.5); ax.set_yticks([])
    st.clean_y(ax); st.xgrid(ax)
    ax.set_xlim(*xlim); ax.set_xticks(xticks)
    ax.spines["bottom"].set_bounds(0, xlim[1])
    ax.set_title(title, va="bottom")
    ax.set_xlabel("Traces (%)")

# ---------------------------------------------------------------- e: ClinVar reasoning models
ax_clinvar = st.axes_in(fig, PANEL_X0, CLINVAR_Y0, 2 * PANEL_W + PANEL_GAP, CLINVAR_H)
row_y_values = -np.arange(len(CLINVAR_ROWS), dtype=float)
for offset, (model, marker) in zip((0.17, -0.17), (("1.7B", "o"), ("4B", "s"))):
    for row_y, (claim, _) in zip(row_y_values, CLINVAR_ROWS):
        row = clinvar_claims[(clinvar_claims.model == model) & (clinvar_claims.claim == claim)].iloc[0]
        lo, hi = st.wilson(int(row.k), int(row.n))
        st.errbar(ax_clinvar, lo, hi, row_y + offset, PURPLE)
        ax_clinvar.plot(row.pct, row_y + offset, zorder=3, **st.mk(marker, PURPLE))
for row_y, (_, label) in zip(row_y_values, CLINVAR_ROWS):
    add_row_label(ax_clinvar, row_y, label)
ax_clinvar.set_yticks([])
ax_clinvar.set_xlim(94, 100.6); ax_clinvar.set_xticks([94, 95, 96, 97, 98, 99, 100])
ax_clinvar.spines["bottom"].set_bounds(94, 100.6)
ax_clinvar.set_ylim(row_y_values[-1] - 0.55, 0.55)
st.clean_y(ax_clinvar); st.xgrid(ax_clinvar)
ax_clinvar.set_xlabel("Claims matching the evidence record (%)")
ax_clinvar.set_title("ClinVar reasoning models")

# ---------------------------------------------------------------- key, in the free space right of e
intact_handle = (Line2D([], [], color=INTACT_COLOR, lw=st.ERR_LW), Line2D([], [], **st.mk("o", INTACT_COLOR)))
range_handle = Line2D([], [], color=RANGE_COLOR, lw=4.2, solid_capstyle="round")
chance_handle = Line2D([], [], color=st.CHANCE, lw=0.7, marker="|", ms=6, mew=0.7, ls="none")
fig.legend([intact_handle, range_handle, chance_handle, Line2D([], [], **st.mk("o", PURPLE)), Line2D([], [], **st.mk("s", PURPLE))],
           ["KEGG, intact DNA", "KEGG, range under embedding shuffle,\nsequence shuffle, DNA swap and\ntext-only model",
            "Allele chance (c)", "ClinVar 1.7B (e)", "ClinVar 4B (e)"],
           handler_map={tuple: HandlerTuple(ndivide=None, pad=-1.6)}, loc="center left",
           bbox_to_anchor=((PANEL_X0 + 2 * PANEL_W + PANEL_GAP + 0.30) / FIG_W, (CLINVAR_Y0 + CLINVAR_H / 2 + 0.05) / FIG_H),
           frameon=False, fontsize=st.FS_TICK, handlelength=2.0, handletextpad=0.6, labelspacing=0.7, borderaxespad=0)
for ax, letter in zip(kegg_axes, "abcd"):
    st.panel_letter(fig, ax, letter, x_in=0.0 if letter == "a" else None, dy_in=0.30, dx_in=-0.16)
st.panel_letter(fig, ax_clinvar, "e", x_in=0.0, dy_in=0.16)
st.save(fig, "figS8")
