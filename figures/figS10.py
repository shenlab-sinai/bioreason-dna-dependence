"""Fig S10. DNA follow rate across the models in this study.

DNA follow rate under DNA swap: among examples answered correctly with intact inputs, the percentage whose answer changes
to the label of the swapped-in DNA (from another gene with a different label). Wilson 95% CIs. Color = kind of model;
the hint-reliability models are connected in order of r.

Data: figures/data/figS10_follow_rates.csv (written by export/export_figS10.py).
"""
import matplotlib.pyplot as plt

import style as st
from style import COLORS

follow_rates = st.data("figS10_follow_rates.csv")

GROUP_HEADER = {"KEGG, gene name in prompt": "KEGG, gene name in prompt",
                "KEGG, gene-masked training": "KEGG, gene-masked training, released split",
                "ClinVar": "ClinVar", "ClinVar, hint reliability r": "ClinVar, hint reliability $\\mathit{r}$"}


def model_color(label, group):
    """Color of the kind of model in a row (see COLORS in style.py)."""
    if label.startswith("DNA-only") or label.lower().startswith("never shown"):
        return COLORS["dna_only"]
    if label.startswith("Mismatched"):
        return COLORS["mismatched"]
    if label.startswith("Reasoning"):
        return COLORS["reasoning"]
    if group.startswith("ClinVar, hint"):
        return COLORS["hint"]
    return COLORS["dna_real"]   # KEGG DNA-LLMs, released BioReason (Evo 2) checkpoints, DNA+evidence model


def row_label(label, group):
    """Short row label shown under the group header."""
    text = label
    if group == "KEGG, gene name in prompt":
        text = text.replace("DNA-LLM ", "").replace("Released BioReason (Evo 2) ", "Released BioReason (Evo 2), ")
    elif group == "KEGG, gene-masked training":
        text = text.replace(", released split", "").replace("-block input", "-part DNA input")
    elif group == "ClinVar":
        text = text.replace("Reasoning model ", "Reasoning model, ")
    elif group.startswith("ClinVar, hint"):
        if text.lower().startswith("never"):
            text = "Never shown a hint"
        else:
            text = "$\\mathit{r}$ = " + f"{float(text.split('=')[1]):g}"
    return text if text.startswith("$") else text[0].upper() + text[1:]


FIG_W, FIG_H = st.WIDTH_2COL, 3.95
fig = plt.figure(figsize=(FIG_W, FIG_H))
AXES_X0, AXES_W, AXES_Y0 = 2.06, 4.32, 0.34
ax = st.axes_in(fig, AXES_X0, AXES_Y0, AXES_W, FIG_H - AXES_Y0 - 0.06)

# One row per model, with a bold header row above each group.
y, row_y, previous_group, label_rows = 0.0, [], None, []
for group, label in zip(follow_rates.group, follow_rates.label):
    if group != previous_group:
        y -= 0.0 if previous_group is None else 0.55
        label_rows.append((y, GROUP_HEADER[group], True)); y -= 1.0
        previous_group = group
    row_y.append(y)
    label_rows.append((y, row_label(label, group), False)); y -= 1.0
follow_rates["y"] = row_y

hint_rows = follow_rates[follow_rates.group.str.startswith("ClinVar, hint") & ~follow_rates.label.str.lower().str.startswith("never")]
ax.plot(hint_rows.pct, hint_rows.y, color=COLORS["hint_edge"], lw=0.7, zorder=2)
for _, row in follow_rates.iterrows():
    color = model_color(row.label, row.group)
    interval_color = COLORS["hint_edge"] if color == COLORS["hint"] else color
    st.errbar(ax, row.lo, row.hi, row.y, interval_color)
    ax.plot(row.pct, row.y, zorder=3, **st.mk("o", color))

st.row_labels(ax, label_rows, x_in=-(AXES_X0 - 0.02))
ax.set_xlim(-1.5, 101.5); ax.set_xticks([0, 25, 50, 75, 100])
ax.spines["bottom"].set_bounds(0, 100)
ax.set_ylim(min(row_y) - 0.7, 0.6)
st.clean_y(ax); ax.set_yticks([])
for grid_x in (25, 50, 75):
    ax.axvline(grid_x, color=st.GRID, lw=st.GRID_LW, zorder=0)
ax.set_xlabel("DNA follow rate (%)")
print(follow_rates.round(1).to_string())
st.save(fig, "figS10", max_width=6.5)
