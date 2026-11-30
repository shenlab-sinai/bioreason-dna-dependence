"""Per-model statistics of the hint-reliability models, recomputed from per-example predictions (Fig. 4, Fig. S10).

Every model is evaluated on the 1,000-variant test subset under five stacked conditions (column `cond` of its test
parquet): hint as in training ("hint"), no hint ("nohint"), always-wrong hint ("flip"), DNA swap with the training-style
hint ("swap") and sequence shuffle with that hint ("nucshuf"). The model never shown a hint (c000) uses no hint as its
intact condition.
"""
import os

import pandas as pd

import paths
from style import gene_boot, latest, mcnemar, wilson

# (model id, hint reliability r) in order of r; c000 = never shown a hint; c025-c080 = hint shown on part of the rows
RELIABILITY_MODELS = [("r050", 0.50), ("r075", 0.75), ("r085", 0.85), ("r090", 0.90), ("r095", 0.95), ("r098", 0.98),
                      ("r099", 0.99), ("r100", 1.00)]
COVERAGE_MODELS = [("c000", 0.0), ("c025", 0.25), ("c050", 0.50), ("c080", 0.80)]
CONDITIONS = ["hint", "nohint", "flip", "swap", "nucshuf"]

test_manifest = pd.read_csv(f"{paths.HINT_DATA_DIR}/manifest_test1k.csv", dtype={"variation_id": str})
swap_donor_label = test_manifest.partner_label.str.lower().values
test_genes = test_manifest.gene.values


def has_evaluation(model):
    return latest(f"{paths.HINT_EVAL_OUTPUTS}/eval_{model}/eval_test_*.csv") is not None


def correct_by_condition(model):
    """{condition: per-variant correctness}, plus the swap predictions, in test-manifest order."""
    predictions = pd.read_csv(latest(f"{paths.HINT_EVAL_OUTPUTS}/eval_{model}/eval_test_*.csv"), dtype={"variation_id": str},
                              usecols=["variation_id", "predicted_label", "ground_truth"])
    data_dir = paths.HINT_DATA_DIR if os.path.exists(f"{paths.HINT_DATA_DIR}/eval_{model}.parquet") else paths.HINT_DATA_DIR_EXTRA
    layout = pd.read_parquet(f"{data_dir}/eval_{model}.parquet", columns=["cond", "row"])
    predictions["cond"], predictions["row"] = layout.cond.values, layout.row.values
    by_condition = {c: predictions[predictions.cond == c].sort_values("row").reset_index(drop=True) for c in CONDITIONS}
    assert (by_condition["hint"].variation_id.values == test_manifest.variation_id.values).all()
    true_label = by_condition["hint"].ground_truth.str.lower().values
    correct = {c: by_condition[c].predicted_label.astype(str).str.lower().values == true_label for c in CONDITIONS}
    swap_predictions = by_condition["swap"].predicted_label.astype(str).str.lower().values
    return correct, swap_predictions


def model_statistics(model):
    correct, swap_predictions = correct_by_condition(model)
    accuracy = {c: 100 * correct[c].mean() for c in CONDITIONS}
    intact_condition = "nohint" if model == "c000" else "hint"
    correct_intact = correct[intact_condition]

    def contribution_vs(condition):
        """DNA contribution (accuracy intact minus perturbed) with gene-level CI and McNemar's P."""
        correct_perturbed = correct[condition]
        lo, hi = gene_boot(lambda rows: 100 * (correct_intact[rows].mean() - correct_perturbed[rows].mean()),
                           test_genes, B=10000, seed=0)
        wins, losses = int((correct_intact & ~correct_perturbed).sum()), int((~correct_intact & correct_perturbed).sum())
        return accuracy[intact_condition] - accuracy[condition], lo, hi, wins, losses, mcnemar(wins, losses)

    swap_contribution, swap_lo, swap_hi, wins, losses, swap_p = contribution_vs("swap")
    shuffle_contribution, shuffle_lo, shuffle_hi, _, _, shuffle_p = contribution_vs("nucshuf")
    follows_donor = swap_predictions == swap_donor_label
    n_correct_no_hint = int(correct["nohint"].sum())
    no_hint_lo, no_hint_hi = wilson(n_correct_no_hint, len(correct_intact))
    return dict(arm=model, intact=intact_condition, **{f"acc_{c}": v for c, v in accuracy.items()},
                contrib_swap=swap_contribution, ci_lo=swap_lo, ci_hi=swap_hi, W=wins, L=losses, p=swap_p,
                contrib_nuc=shuffle_contribution, nuc_lo=shuffle_lo, nuc_hi=shuffle_hi, p_nuc=shuffle_p,
                follow_swap_all=100 * follows_donor.mean(), follow_swap_ic=100 * follows_donor[correct_intact].mean(),
                n_ic=int(correct_intact.sum()), follow_hint_flip=100 - accuracy["flip"],
                nohint_lo=no_hint_lo, nohint_hi=no_hint_hi, n=len(correct_intact))


def all_models():
    """Statistics of every evaluated hint model, indexed by model id."""
    models = [model for model, _ in RELIABILITY_MODELS + COVERAGE_MODELS if has_evaluation(model)]
    return pd.DataFrame([model_statistics(model) for model in models]).set_index("arm")
