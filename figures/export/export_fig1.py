"""Write the plotted values of Fig. 1 (KEGG) to figures/data/fig1_*.csv. Needs the evaluation outputs ($BIOREASON_DATA, $BIOREASON_ANALYSIS).

Accuracies use substring-match scoring. Wilson intervals are taken from the KEGG summary table, where they are
rounded to 0.1 pp.
"""
import re

import pandas as pd

import paths

SPLIT_NAME = {"released": "released", "gene": "held-out gene"}
MAIN_MODELS = [("released", "1.7B DNA-LLM ep4 retrain", "rel_dna_1p7b", "1.7B"),
               ("released", "4B DNA-LLM ep4 retrain", "rel_dna_4b", "4B"),
               ("gene", "1.7B DNA-LLM ep4 retrain", "g_dna_1p7b", "1.7B")]
CONDITION_NAME = {"nucshuf": "sequence shuffle", "swap": "DNA swap"}


def parse_wilson(text):
    """(lo, hi) from a Wilson interval stored as text, e.g. "[89.2,95.2]"."""
    lo, hi = re.findall(r"[-+]?\d+\.?\d*", text)[:2]
    return float(lo), float(hi)


def kegg_gene_from_question(question):
    """Gene symbol named in a KEGG question ("... of this TARDBP allele ...")."""
    return (re.findall(r"this (\S+) allele", question) or [None])[-1]


tost = pd.read_csv(paths.KEGG_TOST_TABLE)
kegg_results = pd.read_csv(f"{paths.KEGG_STATS_DIR}/kegg_results.csv").set_index("tag")
contributions = pd.read_csv(f"{paths.KEGG_STATS_DIR}/kegg_dna_contribution.csv")


def accuracy_with_interval(tag):
    row = kegg_results.loc[tag]
    return (row.acc_loose, *parse_wilson(row.wilson))


# b: DNA contribution with the Wald 90% CI (the TOST convention)
rows = []
for split, model, _, size in MAIN_MODELS:
    for condition in ("nucshuf", "swap"):
        r = tost[(tost.split == split) & (tost.model == model) & (tost.cond == condition)].iloc[0]
        rows.append((SPLIT_NAME[split], size, CONDITION_NAME[condition], int(r.n), r.acc_intact, r.acc_pert, r.d_pp,
                     r.ci90_lo, r.ci90_hi))
paths.write(pd.DataFrame(rows, columns=["split", "model_size", "perturbation", "n", "accuracy_intact", "accuracy_perturbed",
                                        "dna_contribution", "ci90_lo", "ci90_hi"]), "fig1_b_dna_contribution.csv")

# c: accuracy with the gene name in the prompt and masked at test time
rows = []
for split, _, tag, size in MAIN_MODELS:
    drop = contributions[(contributions.intact == f"A_{tag}_none") & (contributions.cond == "genemask")].iloc[0]
    rows.append((SPLIT_NAME[split], size, int(drop.n), *accuracy_with_interval(f"A_{tag}_none"),
                 *accuracy_with_interval(f"A_{tag}_genemask"), drop.contribution_acc))
paths.write(pd.DataFrame(rows, columns=["split", "model_size", "n", "accuracy_gene_in_prompt", "lo_gene_in_prompt",
                                        "hi_gene_in_prompt", "accuracy_gene_masked", "lo_gene_masked", "hi_gene_masked",
                                        "accuracy_drop"]), "fig1_c_gene_masking.csv")

# d: baselines. Gene-name lookup and majority class are recomputed from the split parquets (eval = test + val).
rows = []
for split, split_dir, tag_prefix in (("released", "data", "rel"), ("gene", "heldout_gene", "g")):
    parts = {part: pd.read_parquet(f"{paths.KEGG_DATA_DIR}/{split_dir}/{part}-00000-of-00001.parquet",
                                   columns=["question", "answer"]) for part in ("train", "val", "test")}
    train = parts["train"].assign(gene=parts["train"].question.map(kegg_gene_from_question))
    evaluation = pd.concat([parts["test"], parts["val"]])
    evaluation = evaluation.assign(gene=evaluation.question.map(kegg_gene_from_question))
    most_common_label_of_gene = train.groupby("gene").answer.agg(lambda labels: labels.value_counts().index[0])
    lookup_correct = evaluation.gene.map(most_common_label_of_gene).fillna("").str.lower() == evaluation.answer.str.lower()
    n = len(evaluation)
    rows.append((SPLIT_NAME[split], "majority class", n, 100 * evaluation.answer.value_counts().iloc[0] / n, None, None))
    rows.append((SPLIT_NAME[split], "gene-name lookup", n, 100 * lookup_correct.mean(), None, None))
    for baseline, tag in (("text-only XGBoost", f"{split}:classical:text/xgb"),
                          ("DNA-only XGBoost", f"{split}:classical:dna[ref]/xgb"),
                          ("text-only LLM", f"A_{tag_prefix}_txt_1p7b_none"),
                          ("DNA-LLM", f"A_{tag_prefix}_dna_1p7b_none")):
        rows.append((SPLIT_NAME[split], baseline, n, *accuracy_with_interval(tag)))
paths.write(pd.DataFrame(rows, columns=["split", "model", "n", "accuracy", "lo", "hi"]), "fig1_d_baselines.csv")
