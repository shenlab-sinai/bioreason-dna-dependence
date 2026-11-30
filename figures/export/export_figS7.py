"""Write the plotted values of Fig. S7 (GRPO) to figures/data/figS7_*.csv. Needs the evaluation outputs ($BIOREASON_DATA, $BIOREASON_ANALYSIS).

Accuracies and paired discordant counts are recomputed from per-example predictions (greedy decoding), paired on
variation_id.
"""
import pandas as pd

import paths
from eval_loader import load   # per-example evaluation loader (experiments/clinvar_models/eval_loader.py)
from style import mcnemar, paired_wald

SUBSET_1_IDS = set(pd.read_parquet(f"{paths.CLINVAR_EVAL_DATA}/greedy_trace_subset/test_1k.parquet", columns=["variation_id"])
                   .variation_id.astype(str))
REASONING_4B_SFT = "eval_clinvar_json_evidence_gptoss_reasoning_delta_full_nt_4b_greedy1k_{}_latestckpt"


def is_correct(eval_dir, subset=None):
    """Per-variant correctness (indexed by variation_id) of one evaluation output directory."""
    predictions, _ = load(eval_dir if eval_dir.startswith("/") else f"{paths.CLINVAR_EVAL_ARCHIVE}/{eval_dir}")
    predictions = predictions.drop_duplicates("variation_id").set_index("variation_id")
    if subset is not None:
        predictions = predictions[predictions.index.isin(subset)]
    return predictions.predicted_label.astype(str).str.lower() == predictions.ground_truth.astype(str).str.lower()


def discordant_counts(correct_a, correct_b):
    """(wins of a, wins of b, n, accuracy a, accuracy b) on the variants evaluated in both."""
    shared = correct_a.index.intersection(correct_b.index)
    a, b = correct_a.loc[shared], correct_b.loc[shared]
    return int((a & ~b).sum()), int((~a & b).sum()), len(shared), 100 * a.mean(), 100 * b.mean()


# a: 4B reasoning-model accuracy on the two disjoint 1,000-variant test subsets
correct = {
    ("subset 1", "SFT"): is_correct(REASONING_4B_SFT.format("none")),
    ("subset 1", "GRPO"): is_correct("eval_clinvar_ctrl4b_ck200_none_1k"),
    ("subset 1", "GRPO + perception"): is_correct("eval_clinvar_prc4b_ck200_none_1k"),
    ("subset 2", "SFT"): is_correct("eval_clinvar_sft4b_none_1kb"),
    ("subset 2", "GRPO"): is_correct("eval_clinvar_ctrl4b_ck200_none_1kb"),
    ("subset 2", "GRPO + perception"): is_correct("eval_clinvar_prc4b_ck200_none_1kb"),
}
no_reasoning = is_correct(f"{paths.CLINVAR_EVAL_OUTPUTS}/eval_clinvar_fus_s24_ep4_none_full", SUBSET_1_IDS)   # DNA+evidence main model
rows = []
for (subset, training), model_correct in correct.items():
    wins = losses = p_value = None
    if training != "SFT":
        wins, losses, _, _, _ = discordant_counts(model_correct, correct[(subset, "SFT")])
        p_value = mcnemar(wins, losses)
    rows.append((subset, "4B reasoning model", training, int(model_correct.sum()), len(model_correct),
                 100 * model_correct.mean(), wins, losses, p_value))
rows.append(("subset 1", "DNA+evidence model, no reasoning", "none", int(no_reasoning.sum()), len(no_reasoning),
             100 * no_reasoning.mean(), None, None, None))
accuracy_table = pd.DataFrame(rows, columns=["subset", "model", "training", "k", "n", "accuracy", "W_vs_sft", "L_vs_sft",
                                             "mcnemar_p_vs_sft"])
accuracy_table[["W_vs_sft", "L_vs_sft"]] = accuracy_table[["W_vs_sft", "L_vs_sft"]].astype("Int64")
paths.write(accuracy_table, "figS7_a_accuracy.csv")

# b: DNA contribution under embedding shuffle, subset 1
EMBEDDING_SHUFFLE_PAIRS = [
    ("1.7B", "SFT", "eval_grpo_json_evidence_1p7b_sft_test_1k_greedy_none", "eval_grpo_json_evidence_1p7b_sft_test_1k_greedy_shuffle"),
    ("1.7B", "GRPO + perception", "eval_clinvar_prc17_ck200_none_1k", "eval_clinvar_prc17_ck200_shuffle_1k"),
    ("4B", "SFT", REASONING_4B_SFT.format("none"), REASONING_4B_SFT.format("shuffle")),
    ("4B", "GRPO", "eval_clinvar_ctrl4b_ck200_none_1k", "eval_clinvar_ctrl4b_ck200_shuffle_1k"),
    ("4B", "GRPO + perception", "eval_clinvar_prc4b_ck200_none_1k", "eval_clinvar_prc4b_ck200_shuffle_1k"),
]
rows = []
for size, training, intact_dir, shuffled_dir in EMBEDDING_SHUFFLE_PAIRS:
    wins, losses, n, accuracy_intact, accuracy_shuffled = discordant_counts(is_correct(intact_dir), is_correct(shuffled_dir))
    contribution, lo, hi = paired_wald(wins, losses, n, 0.95)
    rows.append((size, training, n, accuracy_intact, accuracy_shuffled, wins, losses, contribution, lo, hi, mcnemar(wins, losses)))
paths.write(pd.DataFrame(rows, columns=["model_size", "training", "n", "accuracy_intact", "accuracy_embedding_shuffle", "W", "L",
                                        "dna_contribution", "lo", "hi", "mcnemar_p"]), "figS7_b_embshuf_contribution.csv")
