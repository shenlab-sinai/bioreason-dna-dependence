"""Write the plotted values of Fig. S2 (KEGG gene-masked training) to figures/data/figS2_genemask_training.csv.
Needs the evaluation outputs ($BIOREASON_DATA, $BIOREASON_ANALYSIS).
"""
import pandas as pd

import paths

CONDITION_NAME = {"nucshuf": "sequence shuffle", "swap": "DNA swap"}
contributions = pd.read_csv(f"{paths.KEGG_STATS_DIR}/kegg_dna_contribution.csv")
genemask_training = pd.read_csv(paths.KEGG_GENEMASK_TABLE)

rows = []
reference = contributions[contributions.intact == "A_rel_dna_1p7b_none"]
for condition in ("nucshuf", "swap"):
    r = reference[reference.cond == condition].iloc[0]
    rows.append(("gene name in prompt", CONDITION_NAME[condition], int(r.n), r.acc_intact, None, None, r.acc_pert, int(r.W), int(r.L)))

GENEMASK_MODELS = [("1.7B DNA concat", "gene name masked, two-part DNA input"),
                   ("1.7B DNA delta_full", "gene name masked, three-part DNA input"),
                   ("1.7B text-only", "gene name masked, text-only LLM")]
for model, label in GENEMASK_MODELS:
    model_rows = genemask_training[(genemask_training.block == "gene_masked_training") & (genemask_training.model == model)
                                   & (genemask_training.split == "rel")]
    for condition in ("none", "nucshuf", "swap"):
        r = model_rows[model_rows.cond == condition]
        if not len(r):
            continue
        r = r.iloc[0]
        if condition == "none":
            rows.append((label, "intact", int(r.n), r.acc_intact, r.acc_lo, r.acc_hi, None, None, None))
        else:
            rows.append((label, CONDITION_NAME[condition], int(r.n), r.acc_intact, None, None, r.acc_pert, int(r.W), int(r.L)))

genemask_table = pd.DataFrame(rows, columns=["model", "condition", "n", "accuracy_intact", "lo", "hi", "accuracy_perturbed", "W", "L"])
genemask_table[["W", "L"]] = genemask_table[["W", "L"]].astype("Int64")
paths.write(genemask_table, "figS2_genemask_training.csv")
