"""Write the follow-rate table of Fig. S3a to figures/data/figS3_a_follow_rates.csv.
Needs the evaluation outputs ($BIOREASON_DATA, $BIOREASON_ANALYSIS).

Panels S3b and S3c read figures/data/clinvar_per_variant.csv (written by export_fig2.py).
"""
import glob

import pandas as pd

import paths
from style import wilson

EVAL_OUTPUTS = f"{paths.CLINVAR_EVAL_OUTPUTS}"
MAIN_RUN_SEED = 24
MODEL_NAME = {"DNA-only": "DNA-only", "DNA+evidence": "DNA+evidence"}

follow_rate_table = pd.read_csv(f"{paths.CLINVAR_SUMMARY_DIR}/clinvar_follow_rates.csv")
test_subset_ids = set(pd.read_parquet(f"{paths.CLINVAR_EVAL_DATA}/greedy_trace_subset/test_1k.parquet", columns=["variation_id"])
                      .variation_id.astype(str))


def load_predictions(eval_name):
    csv_path = sorted(glob.glob(f"{EVAL_OUTPUTS}/{eval_name}/eval_test_*.csv"))[-1]
    predictions = pd.read_csv(csv_path, dtype={"variation_id": str}, usecols=lambda column: column != "generated_text")
    predictions = predictions.drop_duplicates("variation_id").set_index("variation_id")
    for column in ("ground_truth", "predicted_label"):
        predictions[column] = predictions[column].astype(str).str.lower().str.strip()
    return predictions


dna_evidence = load_predictions(f"eval_clinvar_fus_s{MAIN_RUN_SEED}_ep4_none_full")

rows = []
for arm in ("DNA-only", "DNA+evidence"):
    row = follow_rate_table[(follow_rate_table.arm == arm) & (follow_rate_table.seed == MAIN_RUN_SEED)
                            & (follow_rate_table.ckpt == "ep4")].iloc[0]
    n_follow = round(row.follows_swapped_DNA * row.n_correct_intact / 100)
    rows.append((MODEL_NAME[arm], "DNA swap", row.follows_swapped_DNA, n_follow, int(row.n_correct_intact),
                 *wilson(n_follow, row.n_correct_intact)))

evidence_swap = load_predictions(f"eval_clinvar_fus_s{MAIN_RUN_SEED}_ep4_evswap_1k")
evidence_donors = pd.read_csv(f"{paths.CLINVAR_EVAL_DATA}/clinvar_supplementary/evidence_swap_donors.csv", dtype={"variation_id": str}).set_index("variation_id")
subset = dna_evidence.loc[dna_evidence.index.isin(test_subset_ids)]
correct_with_intact_inputs = subset[subset.predicted_label == subset.ground_truth].index.intersection(evidence_swap.index)
n_follow = int((evidence_swap.loc[correct_with_intact_inputs, "predicted_label"].values
                == evidence_donors.loc[correct_with_intact_inputs, "donor_label"].values).sum())
n_correct = len(correct_with_intact_inputs)
rows.append(("DNA+evidence", "evidence swap", 100 * n_follow / n_correct, n_follow, n_correct, *wilson(n_follow, n_correct)))
paths.write(pd.DataFrame(rows, columns=["model", "test", "follow_rate", "k", "n", "lo", "hi"]), "figS3_a_follow_rates.csv")
