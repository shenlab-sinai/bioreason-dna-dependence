"""Write the plotted values of Fig. S9 (training replicates) to figures/data/figS9_*.csv. Needs the evaluation outputs ($BIOREASON_DATA, $BIOREASON_ANALYSIS).

a, b: KEGG held-out-question and held-out-gene splits; main 1.7B model, replicates A and B, and the 4B model.
c: ClinVar full-test macro-F1 (final checkpoint) of each training run, from per-example predictions.
Training seeds: ClinVar main = 24, replicate A = 23, replicate B = 25; KEGG main = 23, replicates A and B = 24 and 25.
"""
import glob
import re

import pandas as pd
from sklearn.metrics import f1_score

import paths
from style import mcnemar

kegg_results = pd.read_csv(f"{paths.KEGG_STATS_DIR}/kegg_results.csv").set_index("tag")
kegg_contributions = pd.read_csv(f"{paths.KEGG_STATS_DIR}/kegg_dna_contribution.csv")


def parse_wilson(text):
    """(lo, hi) from a Wilson interval stored as text, e.g. "[89.2,95.2]"."""
    return tuple(float(value) for value in re.findall(r"[-+]?\d+\.?\d*", text)[:2])


def kegg_evaluation_tags(split, tag_prefix):
    """(model size, run, intact tag, embedding-shuffle tag, text-only tag) of every KEGG model on one held-out split."""
    return [("1.7B", "main", f"A_{tag_prefix}_dna_1p7b_none", f"A_{tag_prefix}_dna_1p7b_embshuf", f"A_{tag_prefix}_txt_1p7b_none"),
            ("1.7B", "replicate A", f"D_{split}_dna_1p7b_s24_none", f"D_{split}_dna_1p7b_s24_shuffle", f"D_{split}_textonly_1p7b_s24_textonly"),
            ("1.7B", "replicate B", f"D_{split}_dna_1p7b_s25_none", f"D_{split}_dna_1p7b_s25_shuffle", f"D_{split}_textonly_1p7b_s25_textonly"),
            ("4B", "main", f"D_{split}_dna_4b_s23_none", f"D_{split}_dna_4b_s23_shuffle", f"D_{split}_textonly_4b_s23_textonly")]


accuracy_rows, test_rows = [], []
for split, tag_prefix, split_name in (("question", "q", "held-out question"), ("gene", "g", "held-out gene")):
    for size, run, intact_tag, shuffle_tag, text_only_tag in kegg_evaluation_tags(split, tag_prefix):
        for condition, tag in (("intact DNA", intact_tag), ("embedding shuffle", shuffle_tag), ("text-only model", text_only_tag)):
            result = kegg_results.loc[tag]
            accuracy_rows.append((split_name, size, run, condition, int(result.n), result.acc_loose, *parse_wilson(result.wilson)))
        pair = kegg_contributions[(kegg_contributions.intact == intact_tag) & (kegg_contributions.perturbed == shuffle_tag)].iloc[0]
        test_rows.append((split_name, size, run, int(pair.n), int(pair.W), int(pair.L), mcnemar(pair.W, pair.L)))
paths.write(pd.DataFrame(accuracy_rows, columns=["split", "model_size", "run", "condition", "n", "accuracy", "lo", "hi"]),
            "figS9_ab_kegg_accuracy.csv")
paths.write(pd.DataFrame(test_rows, columns=["split", "model_size", "run", "n", "W", "L", "mcnemar_p"]),
            "figS9_ab_kegg_intact_vs_embshuf.csv")

CLINVAR_EVALUATIONS = {
    ("DNA-only", "main"): f"{paths.CLINVAR_EVAL_OUTPUTS}/eval_clinvar_dna_s24_ep4_none_full",
    ("DNA-only", "replicate A"): f"{paths.CLINVAR_EVAL_ARCHIVE}/eval_clinvar_dna4_none_full",
    ("DNA-only", "replicate B"): f"{paths.CLINVAR_EVAL_OUTPUTS}/eval_clinvar_dna_s25_ep4_none_full",
    ("DNA+evidence", "main"): f"{paths.CLINVAR_EVAL_OUTPUTS}/eval_clinvar_fus_s24_ep4_none_full",
    ("DNA+evidence", "replicate A"): f"{paths.CLINVAR_EVAL_OUTPUTS}/eval_clinvar_fus_s23_ep4_none_full",
    ("DNA+evidence", "replicate B"): f"{paths.CLINVAR_EVAL_OUTPUTS}/eval_clinvar_fus_s25_ep4_none_full",
}
rows = []
for (model, run), eval_dir in CLINVAR_EVALUATIONS.items():
    predictions = pd.read_csv(sorted(glob.glob(f"{eval_dir}/eval_test_*.csv"))[-1], dtype={"variation_id": str})
    predictions = predictions.drop_duplicates("variation_id")
    macro_f1 = 100 * f1_score(predictions.ground_truth.astype(str).str.lower(), predictions.predicted_label.astype(str).str.lower(),
                              average="macro")
    rows.append((model, run, len(predictions), macro_f1))
paths.write(pd.DataFrame(rows, columns=["model", "run", "n", "macro_f1"]), "figS9_c_clinvar_macro_f1.csv")
