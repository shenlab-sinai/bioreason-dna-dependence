"""Write the plotted values of Fig. 4 (hint reliability) to figures/data/fig4_*.csv. Needs the evaluation outputs ($BIOREASON_DATA, $BIOREASON_ANALYSIS).

fig4_hint_models.csv: one row per 1.7B DNA-LLM, recomputed from per-example predictions on the 1,000-variant test subset
(hint_models.py). fig4_xgboost.csv: XGBoost on NT embeddings plus the hint feature, with the hint set to missing at test
time for the no-hint condition (encoding nan_test).
"""
import os

import pandas as pd

import paths
from hint_models import COVERAGE_MODELS, RELIABILITY_MODELS, all_models

COLUMN_NAMES = {
    "arm": "model", "intact": "intact_condition", "acc_hint": "accuracy_hint", "acc_nohint": "accuracy_hint_removed",
    "acc_flip": "accuracy_wrong_hint", "acc_swap": "accuracy_dna_swap", "acc_nucshuf": "accuracy_sequence_shuffle",
    "contrib_swap": "dna_contribution_swap", "ci_lo": "swap_lo", "ci_hi": "swap_hi", "W": "swap_W", "L": "swap_L",
    "p": "swap_mcnemar_p", "contrib_nuc": "dna_contribution_shuffle", "nuc_lo": "shuffle_lo", "nuc_hi": "shuffle_hi",
    "p_nuc": "shuffle_mcnemar_p", "follow_swap_all": "dna_follow_rate_all_variants", "follow_swap_ic": "dna_follow_rate",
    "n_ic": "n_correct_intact", "follow_hint_flip": "wrong_hint_follow_rate", "nohint_lo": "hint_removed_lo",
    "nohint_hi": "hint_removed_hi", "n": "n",
}

models = all_models()
assert {model for model, _ in RELIABILITY_MODELS} <= set(models.index), "every hint-reliability model must be evaluated"
table = models.reset_index().rename(columns=COLUMN_NAMES)
reliability = dict(RELIABILITY_MODELS)
coverage = dict(COVERAGE_MODELS)
table.insert(1, "kind", ["hint reliability" if m in reliability else "never shown a hint" if m == "c000" else "hint coverage"
                         for m in table.model])
table.insert(2, "hint_reliability", table.model.map(reliability))
table.insert(3, "hint_coverage", table.model.map(coverage))
paths.write(table, "fig4_hint_models.csv")

xgboost = pd.read_csv(paths.find_reanalysis("hint_xgboost_missing_hint_summary.csv"))
xgboost = xgboost[xgboost.enc == os.environ.get("XGB_ENC", "nan_test")]
xgboost = xgboost.rename(columns={"arm": "model", "r": "hint_reliability", "enc": "missing_hint_encoding",
                                  "acc_hint": "accuracy_hint", "acc_nohint": "accuracy_hint_removed",
                                  "acc_flip": "accuracy_wrong_hint", "acc_swap": "accuracy_dna_swap",
                                  "acc_nucshuf": "accuracy_sequence_shuffle", "contrib_swap": "dna_contribution_swap",
                                  "contrib_nucshuf": "dna_contribution_shuffle", "follow_hint_conflict": "wrong_hint_follow_rate",
                                  "follow_dna_swap_intactcorrect": "dna_follow_rate", "n_intact_correct": "n_correct_intact"})
paths.write(xgboost, "fig4_xgboost.csv")
