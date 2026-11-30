"""Recompute every main-text ClinVar comparison for the main models (final checkpoint).
Writes main_model_stats.csv and main_model_alluvial.csv. Uses experiments/statistics/common.py (gene-level tests).
"""

import os

BIOREASON_CODE = os.environ.get("BIOREASON_CODE", ".")
BIOREASON_ANALYSIS = os.environ.get("BIOREASON_ANALYSIS", "analysis")

import sys; sys.path.insert(0, f"{BIOREASON_CODE}/experiments/statistics")
from common import *
OUT = f"{BIOREASON_ANALYSIS}/clinvar_supplementary"
R = "eval_clinvar_json_evidence_gptoss_reasoning_delta_full_nt"
DNA, FUS = "eval_clinvar_dna_s24_ep4_none_full", "eval_clinvar_fus_s24_ep4_none_full"

def pair(da, db, label, sub=None, seed=3):
    a, b = load_eval(da), load_eval(db)
    ix = a.index.intersection(b.index).sort_values()
    if sub is not None: ix = ix[ix.isin(sub)]
    y = a.loc[ix, "ground_truth"].values
    r = cluster_paired(y, a.loc[ix, "predicted_label"].values, b.loc[ix, "predicted_label"].values, ix, B=10000, seed=seed)
    r["comparison"] = label; print(label, {k: round(v, 4) if isinstance(v, float) else v for k, v in r.items() if k in
          ("n", "f1_a", "f1_b", "d_f1", "f1_ci_lo", "f1_ci_hi", "p_perm_f1", "acc_a", "acc_b", "W", "L", "p_mcnemar_iid", "p_durkalski")}, flush=True)
    return r

rows = [pair(FUS, DNA, "DNA+evidence minus DNA-only, main models, full test set"),
        pair(FUS, DNA, "DNA+evidence minus DNA-only, main models, 1,000-variant subset", sub=T1K),
        pair(FUS, f"{R}_1p7b_greedy1k_none_latestckpt", "DNA+evidence main model minus 1.7B reasoning model, 1,000-variant subset", sub=T1K),
        pair(FUS, f"{R}_4b_greedy1k_none_latestckpt", "DNA+evidence main model minus 4B reasoning model, 1,000-variant subset", sub=T1K),
        pair(FUS, "eval_clinvar_ctrl4b_ck200_none_1k", "DNA+evidence main model minus 4B GRPO model, 1,000-variant subset", sub=T1K)]
gm = eval_dir("eval_clinvar_fus_s24_ep4_genemask_full")
if gm: rows.append(pair(FUS, "eval_clinvar_fus_s24_ep4_genemask_full", "gene-name masking, DNA+evidence main model, full test set"))
pd.DataFrame(rows).to_csv(f"{OUT}/main_model_stats.csv", index=False)

# alluvial: DNA-only -> DNA+evidence predictions, by true class (full test set)
a, b = load_eval(DNA), load_eval(FUS)
ix = a.index.intersection(b.index)
d = pd.DataFrame({"truth": a.loc[ix, "ground_truth"], "dna_only": a.loc[ix, "predicted_label"], "dna_evidence": b.loc[ix, "predicted_label"]})
al = d.value_counts().rename("n").reset_index().sort_values(["truth", "dna_only", "dna_evidence"])
al.to_csv(f"{OUT}/main_model_alluvial.csv", index=False); print(al.to_string(index=False))
