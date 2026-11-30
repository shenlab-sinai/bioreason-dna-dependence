"""Write the plotted values of Fig. 3 (ClinVar) to figures/data/fig3_*.csv. Needs the evaluation outputs ($BIOREASON_DATA, $BIOREASON_ANALYSIS).

fig3_per_variant.csv has one row per full-test variant (n = 9,998): the true label, the greedy predicted label and the
first-token class scores (log P("pathogenic"), log P("benign"), their difference = log odds) of the DNA-only and
DNA+evidence models (main runs, final checkpoint), and the gene used for the gene-level bootstrap. Panels c (LLM rows),
d (LLM bar), e and f are computed from it; the other values are summary tables.
"""
import glob

import numpy as np
import pandas as pd

import paths
from style import gene_boot, wilson

EVAL_OUTPUTS = f"{paths.CLINVAR_EVAL_OUTPUTS}"
MAIN_RUN_SEED = 24
MODEL_NAME = {"DNA-only": "DNA-only", "DNA+evidence": "DNA+evidence"}
CONDITION_NAME = {"nucshuf": "sequence shuffle", "swap": "DNA swap"}

summary_results = pd.read_csv(f"{paths.CLINVAR_SUMMARY_DIR}/clinvar_model_results.csv")
follow_rate_table = pd.read_csv(f"{paths.CLINVAR_SUMMARY_DIR}/clinvar_follow_rates.csv")
swap_donors = pd.read_csv(f"{paths.CLINVAR_EVAL_DATA}/perturbations/swap_partners.csv", dtype={"variation_id": str}).set_index("variation_id")
test_subset_ids = set(pd.read_parquet(f"{paths.CLINVAR_EVAL_DATA}/greedy_trace_subset/test_1k.parquet", columns=["variation_id"])
                      .variation_id.astype(str))


def genes_of(variation_ids):
    return swap_donors.reindex(list(variation_ids)).gene.fillna("NA").values


def macro_f1(y_true, y_pred):
    """Macro-F1 (%) over the two classes, coded 0 (benign) and 1 (pathogenic)."""
    per_class_f1 = []
    for label in (0, 1):
        true_pos = np.sum((y_pred == label) & (y_true == label))
        false_pos = np.sum((y_pred == label) & (y_true != label))
        false_neg = np.sum((y_pred != label) & (y_true == label))
        denominator = 2 * true_pos + false_pos + false_neg
        per_class_f1.append(2 * true_pos / denominator if denominator else 0.0)
    return 100 * np.mean(per_class_f1)


def load_predictions(eval_name):
    """Per-variant predictions of one evaluation (latest run), indexed by variation_id."""
    csv_path = sorted(glob.glob(f"{EVAL_OUTPUTS}/{eval_name}/eval_test_*.csv"))[-1]
    predictions = pd.read_csv(csv_path, dtype={"variation_id": str}, usecols=lambda column: column != "generated_text")
    predictions = predictions.drop_duplicates("variation_id").set_index("variation_id")
    for column in ("ground_truth", "predicted_label"):
        predictions[column] = predictions[column].astype(str).str.lower().str.strip()
    return predictions


# ---------------------------------------------------------------- per-variant table (c, d, e, f)
dna_only = load_predictions(f"eval_clinvar_dna_s{MAIN_RUN_SEED}_ep4_none_full")
dna_evidence = load_predictions(f"eval_clinvar_fus_s{MAIN_RUN_SEED}_ep4_none_full")
variant_ids = dna_only.index.intersection(dna_evidence.index).sort_values()
per_variant = pd.DataFrame({"variation_id": variant_ids, "gene": genes_of(variant_ids),
                            "true_label": dna_only.loc[variant_ids, "ground_truth"].values})
for prefix, predictions, scores_file in (("dna_only", dna_only, "probs_dna_s24_ep4"),
                                         ("dna_evidence", dna_evidence, "probs_fus_s24_ep4")):
    class_scores = pd.read_csv(f"{EVAL_OUTPUTS}/class_scores/{scores_file}.csv", dtype={"variation_id": str}).set_index("variation_id")
    assert (class_scores.loc[variant_ids, "label"].values == per_variant.true_label.values).all()
    per_variant[f"{prefix}_pred"] = predictions.loc[variant_ids, "predicted_label"].values
    per_variant[f"{prefix}_lp_pathogenic"] = class_scores.loc[variant_ids, "lp_pathogenic"].values
    per_variant[f"{prefix}_lp_benign"] = class_scores.loc[variant_ids, "lp_benign"].values
    per_variant[f"{prefix}_log_odds"] = per_variant[f"{prefix}_lp_pathogenic"] - per_variant[f"{prefix}_lp_benign"]
paths.write(per_variant, "fig3_per_variant.csv")

# ---------------------------------------------------------------- a: follow rates (1,000-variant subset, intact-correct)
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
paths.write(pd.DataFrame(rows, columns=["model", "test", "follow_rate", "k", "n", "lo", "hi"]), "fig3_a_follow_rates.csv")

# ---------------------------------------------------------------- b: DNA contribution (macro-F1, 1,000-variant subset)
contribution = summary_results[summary_results.arm.isin(MODEL_NAME) & (summary_results.seed == MAIN_RUN_SEED)
                               & (summary_results.ckpt == "ep4") & summary_results.cond.isin(CONDITION_NAME)].copy()
contribution["model"] = contribution.arm.map(MODEL_NAME)
contribution["perturbation"] = contribution.cond.map(CONDITION_NAME)
contribution = contribution.rename(columns={"intact_f1_1k": "macro_f1_intact", "f1": "macro_f1_perturbed",
                                            "contribution": "dna_contribution"})
# Gene-level bootstrap CI (B = 10,000) of each macro-F1 drop, from the per-variant predictions.
label_code = lambda labels: (np.asarray(labels) == "pathogenic").astype(int)
for i, row in contribution.iterrows():
    intact = (dna_only if row.arm == "DNA-only" else dna_evidence)
    intact = intact[intact.index.isin(test_subset_ids)]
    model_prefix = "dna" if row.arm == "DNA-only" else "fus"
    perturbed = load_predictions(f"eval_clinvar_{model_prefix}_s{MAIN_RUN_SEED}_ep4_{row.cond}_1k")
    ids = intact.index.intersection(perturbed.index).sort_values()
    y_true = label_code(intact.loc[ids, "ground_truth"])
    y_intact, y_perturbed = label_code(intact.loc[ids, "predicted_label"]), label_code(perturbed.loc[ids, "predicted_label"])
    assert abs(macro_f1(y_true, y_intact) - macro_f1(y_true, y_perturbed) - row.dna_contribution) < 1e-6
    contribution.loc[i, ["ci_lo", "ci_hi"]] = gene_boot(
        lambda rows_: macro_f1(y_true[rows_], y_intact[rows_]) - macro_f1(y_true[rows_], y_perturbed[rows_]),
        genes_of(ids), B=10000, seed=0)
paths.write(contribution[["model", "perturbation", "n", "macro_f1_intact", "macro_f1_perturbed", "dna_contribution",
                          "ci_lo", "ci_hi"]], "fig3_b_dna_contribution.csv")

# ---------------------------------------------------------------- c, d: classical models (full test set; gene-level bootstrap)
rows = []
for model, predictions_file, score_column in (("Logistic reg. (NT)", "preds_local_logreg", "p"),
                                              ("XGBoost (NT)", "preds_local_xgboost", "p"),
                                              ("RBF SVM (NT)", "preds_local_rbfsvm", "d")):
    predictions = pd.read_csv(f"{paths.CLASSICAL_PREDICTIONS_DIR}/{predictions_file}.csv", dtype={"variation_id": str})
    y_true = predictions.label.values.astype(int)
    threshold = 0 if score_column == "d" else 0.5    # SVM decision value vs probability
    y_pred = (predictions[score_column].values > threshold).astype(int)
    lo, hi = gene_boot(lambda rows_: macro_f1(y_true[rows_], y_pred[rows_]), genes_of(predictions.variation_id), B=10000, seed=0)
    rows.append((model, len(predictions), macro_f1(y_true, y_pred), lo, hi))
evidence_study = pd.read_csv(f"{paths.CLASSICAL_PREDICTIONS_DIR}/preds_fused_study.csv", dtype={"variation_id": str})
y_true = evidence_study.label.values.astype(int)
study_genes = genes_of(evidence_study.variation_id)
for model, score_column in (("XGBoost (evidence only)", "p_text"), ("XGBoost (NT + evidence)", "p_fused")):
    y_pred = (evidence_study[score_column].values > 0.5).astype(int)
    lo, hi = gene_boot(lambda rows_: macro_f1(y_true[rows_], y_pred[rows_]), study_genes, B=10000, seed=0)
    rows.append((model, len(evidence_study), macro_f1(y_true, y_pred), lo, hi))
paths.write(pd.DataFrame(rows, columns=["model", "n", "macro_f1", "lo", "hi"]), "fig3_c_classical_macro_f1.csv")

nt_only_pred = (evidence_study.p_nt.values > 0.5).astype(int)
nt_evidence_pred = (evidence_study.p_fused.values > 0.5).astype(int)
gain_ci = gene_boot(lambda rows_: macro_f1(y_true[rows_], nt_evidence_pred[rows_]) - macro_f1(y_true[rows_], nt_only_pred[rows_]),
                    study_genes, B=10000, seed=0)
paths.write(pd.DataFrame([("XGBoost on NT: (NT + evidence) minus NT", len(evidence_study),
                           macro_f1(y_true, nt_evidence_pred) - macro_f1(y_true, nt_only_pred), *gain_ci)],
                         columns=["comparison", "n", "diff", "lo", "hi"]), "fig3_d_classical_evidence_gain.csv")
