"""Write the plotted rows of Fig. S10 (DNA follow rate of every model) to figures/data/figS10_follow_rates.csv.
Needs the evaluation outputs ($BIOREASON_DATA, $BIOREASON_ANALYSIS).

The rows are selected from the follow-rate table written by experiments/statistics/follow_rates.py, which recomputes
every DNA follow rate from per-example predictions. Kept: the models reported in the paper (one model per setting,
final checkpoints); dropped: held-out-question and full-test-set rows, the warm-start model, the hint model shown an
always-correct hint, and rows marked for the supplement tables only.
"""
import pandas as pd

import paths

GROUP_ORDER = {"KEGG, gene name in prompt": 0, "KEGG, gene-masked training": 1, "ClinVar": 2, "ClinVar, hint reliability r": 3}


def group_and_label(setting, model, split):
    """(group, row label) of one row of the follow-rate table, or None if the row is not plotted."""
    if setting.startswith("KEGG DNA-LLM, gene in prompt (1,024"):
        return "KEGG, gene name in prompt", f"DNA-LLM {model}, {split} split"
    if setting.startswith("Released BioReason"):
        return "KEGG, gene name in prompt", f"Released BioReason (Evo 2) {model}"
    if setting.startswith("KEGG gene-masked"):
        return "KEGG, gene-masked training", model.replace("1.7B, ", "") + f", {split} split"
    if setting.startswith("ClinVar hint"):
        label = (model.replace("1.7B, ", "").replace("hint reliability ", "").replace("r = 1.00", "r = 1")
                 .replace("no hint in training (c = 0)", "never shown a hint"))
        return "ClinVar, hint reliability r", label
    if setting.startswith("ClinVar reasoning"):
        return "ClinVar", f"Reasoning model {model}"
    if setting.startswith("ClinVar"):
        name = setting.replace("ClinVar ", "")
        # the DNA-only and DNA+evidence models shown are the main runs at the final checkpoint
        if name in ("DNA-only model", "DNA+evidence model") and "main model" not in model:
            return None
        return "ClinVar", name[0].upper() + name[1:]
    return None


follow_rates = pd.read_csv(paths.find_reanalysis("follow_rates.csv"))
follow_rates["note"] = follow_rates.note.fillna("")
rows = []
for row in follow_rates.itertuples():
    if ("supplement" in row.note or row.split in ("held-out-question", "ClinVar full test set") or "warm start" in row.setting
            or "always-correct hint" in row.model):
        continue
    group_label = group_and_label(row.setting, row.model, row.split)
    if group_label is None:
        continue
    rows.append((*group_label, row.follow_rate, int(row.n_intact_correct), row.ci_lo, row.ci_hi))
plotted = pd.DataFrame(rows, columns=["group", "label", "pct", "n", "lo", "hi"])
plotted = plotted[~plotted.label.str.contains(r"\(epoch 2\)")]
plotted = plotted.sort_values("group", key=lambda groups: groups.map(GROUP_ORDER), kind="stable").reset_index(drop=True)
paths.write(plotted, "figS10_follow_rates.csv")
