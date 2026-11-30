"""Gene-level bootstrap CIs (B = 10,000) and permutation tests for the ClinVar model comparisons in the supplement:
the paired DNA+evidence minus DNA-only differences of the main runs and replicates A and B, the DNA contributions of
the mismatched-evidence model, and the warm-start and mismatched-evidence models against DNA-only replicate A.
Contributions are macro-F1 with intact DNA minus macro-F1 with perturbed DNA on the 1,000-variant test subset; all
other comparisons use the full test set.
  python clinvar_model_comparisons.py  -> $BIOREASON_ANALYSIS/clinvar_models/clinvar_model_comparisons.csv
"""

import os

BIOREASON_CODE = os.environ.get("BIOREASON_CODE", ".")
BIOREASON_ANALYSIS = os.environ.get("BIOREASON_ANALYSIS", "analysis")

import sys; sys.path.insert(0, f"{BIOREASON_CODE}/experiments/statistics")
from common import *

COLUMNS = ("n", "d_f1", "f1_ci_lo", "f1_ci_hi", "p_perm_f1", "W", "L", "p_mcnemar_iid")


def compare(model_a, model_b, test_subset=False, seed=1):
    """Model a minus model b, paired on the shared variants (only the 1,000-variant subset if test_subset)."""
    a, b = load_eval(model_a), load_eval(model_b)
    if test_subset:
        a = a[a.index.isin(T1K)]
    ids = a.index.intersection(b.index).sort_values()
    result = cluster_paired(a.loc[ids, "ground_truth"].values, a.loc[ids, "predicted_label"].values,
                            b.loc[ids, "predicted_label"].values, ids, B=10000, seed=seed)
    return {column: result[column] for column in COLUMNS}


COMPARISONS = [
    # (comparison, model a, model b, 1,000-variant subset, random seed)
    ("DNA+evidence minus DNA-only, main", "eval_clinvar_fus_s24_ep4_none_full", "eval_clinvar_dna_s24_ep4_none_full", False, 3),
    ("DNA+evidence minus DNA-only, replicate A", "eval_clinvar_fus_s23_ep4_none_full", "eval_clinvar_dna4_none_full", False, 1),
    ("DNA+evidence minus DNA-only, replicate B", "eval_clinvar_fus_s25_ep4_none_full", "eval_clinvar_dna_s25_ep4_none_full", False, 1),
    ("Mismatched evidence, DNA swap contribution", "eval_clinvar_c3_ep4_none_full", "eval_clinvar_c3_ep4_swap_1k", True, 1),
    ("Mismatched evidence, sequence-shuffle contribution", "eval_clinvar_c3_ep4_none_full", "eval_clinvar_c3_ep4_nucshuf_1k", True, 1),
    ("Mismatched evidence minus DNA-only replicate A", "eval_clinvar_c3_ep4_none_full", "eval_clinvar_dna4_none_full", False, 1),
    ("Warm-start DNA+evidence minus DNA-only replicate A", "eval_clinvar_fus_warm_ep4_none_full", "eval_clinvar_dna4_none_full", False, 1),
]

rows = [dict(comparison=name, **compare(a, b, subset, seed)) for name, a, b, subset, seed in COMPARISONS]
table = pd.DataFrame(rows)
out_dir = f"{BIOREASON_ANALYSIS}/clinvar_models"
os.makedirs(out_dir, exist_ok=True)
table.to_csv(f"{out_dir}/clinvar_model_comparisons.csv", index=False)
print(table.round(3).to_string(index=False))
