#!/usr/bin/env python3
"""XGBoost on the evidence features of the DNA+evidence prompt (the "XGBoost, evidence" baseline).

Rebuilds the same tabular merge that build_json_evidence_dataset.py renders into JSON (sequence
parquet, local-motif TSV, AlphaGenome biosample-level jsonl) on the gene-disjoint training
(49,988 rows) and test (9,998 rows) sets and trains XGBoost on it directly. Gene and chromosome
are not used as features.

Features:
  - motif: 4 categorical fields (one-hot) + motif_tf_score_delta (numeric)
  - per AlphaGenome category (7 categories x 5 numeric fields = 35 features):
    median_absq, n, and the signed quantile scores of the top-3 |quantile_score| tracks
    (not biosample/track identity)

Usage:
    python3 xgboost_json_evidence_baseline.py
"""

import os

BIOREASON_WORK = os.environ.get("BIOREASON_WORK", "work")

import json

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

from build_motif_evidence_dataset import _MOTIF_NEUTRAL, _NO_TF_DISRUPTION

SCRATCH = f"{BIOREASON_WORK}/outputs/clinvar_labels"
GH = f"{SCRATCH}/dna_llm_dataset_gene_holdout"

AG_CATEGORIES = ["atac", "dnase", "chip_tf", "cage", "procap", "chip_histone", "splice_junctions_local"]
MOTIF_CATEGORICAL_COLS = ["motif_gt_ag_change", "motif_cpg_change", "motif_repeat_context", "motif_tf_disrupted_name"]


def load_ag_biosample_jsonl(path: str) -> pd.DataFrame:
    rows = []
    with open(path) as f:
        for line in f:
            d = json.loads(line)
            if not d.get("ok"):
                continue
            row = {"variation_id": str(d["variation_id"])}
            for cat in AG_CATEGORIES:
                row[f"ag_{cat}_median_absq"] = d.get(f"ag_{cat}_median_absq")
                row[f"ag_{cat}_n"] = d.get(f"ag_{cat}_n")
                top = d.get(f"ag_{cat}_top") or []
                for i in range(3):
                    row[f"ag_{cat}_top{i+1}_score"] = top[i]["quantile_score"] if i < len(top) else np.nan
            rows.append(row)
    return pd.DataFrame(rows)


def load_motif(local_motif_tsv: str) -> pd.DataFrame:
    motif = pd.read_csv(local_motif_tsv, sep="\t")
    motif["variation_id"] = motif["variation_id"].astype(str)
    return motif


def motif_features(row) -> dict:
    if str(row.get("in_motif_scan")) != "True":
        return {c: np.nan for c in MOTIF_CATEGORICAL_COLS} | {"motif_tf_score_delta": np.nan}
    feats = {}
    for c in MOTIF_CATEGORICAL_COLS:
        val = row.get(c)
        if c == "motif_tf_disrupted_name":
            feats[c] = val if pd.notna(val) and val and val != _NO_TF_DISRUPTION else "none"
        else:
            feats[c] = val if pd.notna(val) and val else _MOTIF_NEUTRAL.get(c, "none")
    feats["motif_tf_score_delta"] = float(row["motif_tf_score_delta"]) if pd.notna(row.get("motif_tf_score_delta")) else np.nan
    return feats


def build_raw_frame(split_name: str, local_motif_tsv: str, split_tsv: str) -> pd.DataFrame:
    seq_path = f"{GH}/{split_name}_motif_evidence_full.parquet"
    ag_path = f"{SCRATCH}/ag_local_full_biosample_{split_name}.jsonl"

    seq_df = pd.read_parquet(seq_path)
    seq_df["variation_id"] = seq_df["variation_id"].astype(str)
    print(f"[{split_name}] {len(seq_df):,} rows in {seq_path}")

    motif = load_motif(local_motif_tsv)
    split_meta = pd.read_csv(split_tsv, sep="\t", low_memory=False)
    split_meta["variation_id"] = split_meta["variation_id"].astype(str)
    split_meta = split_meta.drop_duplicates(subset="variation_id", keep="first")

    ag = load_ag_biosample_jsonl(ag_path)
    print(f"[{split_name}] {len(ag):,} rows with AlphaGenome biosample data in {ag_path}")

    df = seq_df.merge(motif, on="variation_id", how="left")
    df = df.merge(split_meta[["variation_id"]], on="variation_id", how="left")
    df = df.merge(ag, on="variation_id", how="left")

    n_missing_ag = df["ag_atac_n"].isna().sum() if "ag_atac_n" in df.columns else len(df)
    if n_missing_ag:
        print(f"[{split_name}]  WARNING: {n_missing_ag:,}/{len(df):,} rows missing AlphaGenome data")

    return df


def build_feature_frame(df: pd.DataFrame) -> pd.DataFrame:
    motif_feats = pd.DataFrame([motif_features(row) for _, row in df.iterrows()])
    ag_numeric_cols = [f"ag_{cat}_{suffix}" for cat in AG_CATEGORIES
                        for suffix in ("median_absq", "n", "top1_score", "top2_score", "top3_score")]
    ag_feats = df[ag_numeric_cols].reset_index(drop=True)
    feats = pd.concat([motif_feats, ag_feats], axis=1)
    feats["label"] = (df["answer"].values == "pathogenic").astype(int)
    return feats


def main():
    train_raw = build_raw_frame("train", f"{SCRATCH}/local_motif_features_gene_holdout.tsv", f"{SCRATCH}/splits_gene_holdout/train.tsv")
    test_raw = build_raw_frame("test", f"{SCRATCH}/local_motif_features_gene_holdout.tsv", f"{SCRATCH}/splits_gene_holdout/test.tsv")

    train = build_feature_frame(train_raw)
    test = build_feature_frame(test_raw)

    cat_cols = MOTIF_CATEGORICAL_COLS
    num_cols = [c for c in train.columns if c not in cat_cols + ["label"]]

    combined = pd.concat([train[cat_cols], test[cat_cols]], axis=0)
    combined_encoded = pd.get_dummies(combined.astype(str), columns=cat_cols)
    train_cat = combined_encoded.iloc[: len(train)].reset_index(drop=True)
    test_cat = combined_encoded.iloc[len(train):].reset_index(drop=True)

    train_X = pd.concat([train_cat, train[num_cols].reset_index(drop=True)], axis=1)
    test_X = pd.concat([test_cat, test[num_cols].reset_index(drop=True)], axis=1)

    feature_cols = list(train_X.columns)
    print(f"\ntrain rows: {len(train)}  test rows: {len(test)}  n_features: {len(feature_cols)}")
    print("train label balance:\n", train["label"].value_counts(normalize=True))
    print()

    dtrain = xgb.DMatrix(train_X[feature_cols], label=train["label"], missing=np.nan)
    dtest = xgb.DMatrix(test_X[feature_cols], label=test["label"], missing=np.nan)

    params = {
        "objective": "binary:logistic",
        "eval_metric": "logloss",
        "max_depth": 4,
        "eta": 0.1,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "seed": 42,
        "nthread": 4,
    }
    bst = xgb.train(
        params, dtrain, num_boost_round=300,
        evals=[(dtrain, "train"), (dtest, "test")],
        early_stopping_rounds=20, verbose_eval=False,
    )

    pred_proba = bst.predict(dtest, iteration_range=(0, bst.best_iteration + 1))
    pred_label = (pred_proba >= 0.5).astype(int)

    acc = accuracy_score(test["label"], pred_label)
    macro_f1 = f1_score(test["label"], pred_label, average="macro")
    auc = roc_auc_score(test["label"], pred_proba)

    print()
    print(f"=== held-out gene-holdout test set (n={len(test)}) ===")
    print(f"accuracy:  {acc*100:.2f}%")
    print(f"macro F1:  {macro_f1*100:.2f}%")
    print(f"ROC-AUC:   {auc*100:.2f}%")
    print()
    print("=== feature importance (gain), top 20 ===")
    importance = bst.get_score(importance_type="gain")
    for feat, gain in sorted(importance.items(), key=lambda x: -x[1])[:20]:
        print(f"  {feat}: {gain:.2f}")

    print()
    print("For comparison:")
    print("  delta_full reasoning-trace checkpoint (quick, n=1000, ablate_dna=none): acc=76.38%, macro_f1=76.34%")
    print("  train_tabular_baseline.py (independent features, unrelated corpus):     acc=84.30%, macro_f1=78.70%")
    print("  4k-row aggregate-only AlphaGenome probe (predates this corpus):         acc=63.50%, macro_f1=63.20%")


if __name__ == "__main__":
    main()
