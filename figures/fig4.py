"""Fig 4. Reduced DNA dependence with increasing training-hint reliability.

One 1.7B DNA-LLM (DNA-only prompt) per hint reliability r, trained with the hint "A prior curated assessment classified
this variant as X", correct with probability r; 1,000-variant test subset, greedy decoding.
a  DNA contribution = accuracy with the hint as in training minus accuracy with swapped DNA and the same hint
   (gene-level bootstrap 95% CI). Squares: XGBoost on NT embeddings and the hint.
b  Conflicts with the hint present: DNA follow rate under DNA swap (variants answered correctly with intact inputs) and
   percentage of answers following an always-wrong hint (all variants); Wilson 95% CIs.
c  Accuracy with the hint removed at test (Wilson 95% CI). Squares: the trained XGBoost with the hint feature set to
   missing. Dotted line: the DNA-LLM never shown a hint; dashed line: chance.

Data: figures/data/fig4_*.csv (written by export/export_fig4.py).
"""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

import style as st
from style import COLORS, INK2

hint_models = st.data("fig4_hint_models.csv").set_index("model")
xgboost = st.data("fig4_xgboost.csv").set_index("model")
# hint-reliability models in order of r ("r050" ... "r100"); "c000" is the model never shown a hint
reliability_models = [(model, r) for model, r, kind in zip(hint_models.index, hint_models.hint_reliability, hint_models.kind)
                      if kind == "hint reliability"]
arms = [arm for arm, _ in reliability_models]
x_position = {arm: i for i, arm in enumerate(arms)}
x_tick_labels = [f"{r:g}" for _, r in reliability_models]
x = np.array([x_position[arm] for arm in arms], dtype=float)
llm = hint_models.loc[arms]
never_hinted = hint_models.loc["c000"]

HINT_COLOR, HINT_EDGE = COLORS["hint"], COLORS["hint_edge"]
SWAP_COLOR = COLORS["dna_swapped"]
DODGE = 0.12                  # horizontal offset (category units) of the two series in each panel
LLM_STYLE = st.mk("o", HINT_COLOR)
XGBOOST_STYLE = dict(st.classical_kw(HINT_EDGE), mfc=COLORS["hint_light"], ls="none")
SWAP_STYLE = st.mk("D", SWAP_COLOR)
NEVER_HINTED_LINE = dict(color=INK2, lw=0.7, ls=(0, (1, 1.5)), zorder=1)

# ---------------------------------------------------------------- layout (inches)
FIG_W, FIG_H = st.WIDTH_2COL, 2.40
fig = plt.figure(figsize=(FIG_W, FIG_H))
PANEL_X0, PANEL_W, PANEL_GAP, PANEL_Y0, PANEL_H = 0.40, 1.70, 0.50, 0.71, 1.48
panels = [st.axes_in(fig, PANEL_X0 + i * (PANEL_W + PANEL_GAP), PANEL_Y0, PANEL_W, PANEL_H) for i in range(3)]
ax_contribution, ax_conflicts, ax_hint_removed = panels      # panels a, b, c


def format_panel(ax, ylabel, ylim, yticks, title):
    ax.set_xticks(range(len(reliability_models)), x_tick_labels)
    ax.set_xlim(-0.55, len(reliability_models) - 0.45)
    ax.set_ylim(*ylim); ax.set_yticks(yticks)
    ax.set_xlabel("Hint reliability $\\mathit{r}$")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(axis="y", color=st.GRID, lw=st.GRID_LW); ax.set_axisbelow(True)


def plot_points(ax, xs, values, lows, highs, marker_style, interval_color):
    for x_i, lo, hi in zip(xs, lows, highs):
        st.errbar(ax, lo, hi, x_i, interval_color, horizontal=False)
    ax.plot(xs, values, zorder=3, **marker_style)


# ---------------------------------------------------------------- a: DNA contribution with the hint present
format_panel(ax_contribution, "DNA contribution (pp)", (-4, 76), [0, 20, 40, 60], "Hint present, DNA swapped")
ax_contribution.axhline(never_hinted.dna_contribution_swap, **NEVER_HINTED_LINE)
ax_contribution.plot(x - DODGE, xgboost.loc[arms].dna_contribution_swap, zorder=3, **XGBOOST_STYLE)
plot_points(ax_contribution, x + DODGE, llm.dna_contribution_swap, llm.swap_lo, llm.swap_hi, LLM_STYLE, HINT_EDGE)

# ---------------------------------------------------------------- c: accuracy with the hint removed
format_panel(ax_hint_removed, "Accuracy (%)", (40, 92), [40, 50, 60, 70, 80, 90], "Hint removed at test")
ax_hint_removed.axhline(never_hinted.accuracy_hint_removed, **NEVER_HINTED_LINE)
st.chance_line(ax_hint_removed, 50, vertical=False)
ax_hint_removed.plot(x - DODGE, xgboost.loc[arms].accuracy_hint_removed, zorder=3, **XGBOOST_STYLE)
plot_points(ax_hint_removed, x + DODGE, llm.accuracy_hint_removed, llm.hint_removed_lo, llm.hint_removed_hi, LLM_STYLE, HINT_EDGE)

# ---------------------------------------------------------------- b: conflicts (follow rates)
format_panel(ax_conflicts, "Follow rate (%)", (-4, 106), [0, 25, 50, 75, 100], "Hint present, DNA or hint made wrong")
n_follow_swap = np.round(llm.dna_follow_rate * llm.n_correct_intact / 100).astype(int)
swap_interval = np.array([st.wilson(k, n) for k, n in zip(n_follow_swap, llm.n_correct_intact)])
n_follow_wrong_hint = np.round(llm.wrong_hint_follow_rate * llm.n / 100).astype(int)
wrong_hint_interval = np.array([st.wilson(k, n) for k, n in zip(n_follow_wrong_hint, llm.n)])
plot_points(ax_conflicts, x - DODGE, llm.dna_follow_rate, swap_interval[:, 0], swap_interval[:, 1], SWAP_STYLE, SWAP_COLOR)
plot_points(ax_conflicts, x + DODGE, llm.wrong_hint_follow_rate, wrong_hint_interval[:, 0], wrong_hint_interval[:, 1],
            LLM_STYLE, HINT_EDGE)
st.direct_label(ax_conflicts, x_position["r090"] + 0.1, 37, "Follows\nswapped DNA", role="dna_swapped", linespacing=1.0)
st.direct_label(ax_conflicts, x_position["r095"] + DODGE + 0.25, llm.loc["r095"].wrong_hint_follow_rate - 9,
                "Follows\nwrong hint", role="hint", linespacing=1.0)

for ax, letter in zip(panels, "abc"):
    st.panel_letter(fig, ax, letter, dx_in=-0.36)
fig.legend(handles=[Line2D([], [], label="DNA-LLM", **LLM_STYLE),
                    Line2D([], [], label="XGBoost on NT embeddings and the hint", **XGBOOST_STYLE),
                    Line2D([], [], label="DNA-LLM never shown a hint",
                           **{key: value for key, value in NEVER_HINTED_LINE.items() if key != "zorder"}),
                    Line2D([], [], color=st.CHANCE, lw=st.CHANCE_LW, ls=st.CHANCE_DASH, label="Chance")],
           loc="upper center", bbox_to_anchor=(0.5, 0.22 / FIG_H), ncol=4, frameon=False, fontsize=st.FS_TICK,
           handlelength=1.5, handletextpad=0.4, columnspacing=1.4, borderaxespad=0)
st.save(fig, "fig4")
