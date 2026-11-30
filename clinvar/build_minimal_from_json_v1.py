#!/usr/bin/env python3
"""Rebuild {train,val,test}_minimal.parquet (DNA-only prompt) from the gene-holdout json_v1 parquets.
The json_v1 parquets have the identical per-row fields
(variation_id, reference_sequence, variant_sequence, answer, clinvar_raw_label), and using the same
split guarantees row alignment with the reasoning-model features. Only `question` is replaced by
build_minimal_dataset.MINIMAL_QUESTION."""

import os

BIOREASON_WORK = os.environ.get("BIOREASON_WORK", "work")

import os, sys
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from build_minimal_dataset import MINIMAL_QUESTION, OUTPUT_COLS

D = f"{BIOREASON_WORK}/outputs/clinvar_labels/dna_llm_dataset_gene_holdout"
for s in ("train", "val", "test"):
    df = pd.read_parquet(f"{D}/{s}_motif_evidence_json_v1.parquet")
    df["question"] = MINIMAL_QUESTION
    cols = [c for c in OUTPUT_COLS if c in df.columns]
    assert "variation_id" in cols and "answer" in cols and "reference_sequence" in cols
    df[cols].to_parquet(f"{D}/{s}_minimal.parquet", index=False)
    print(s, len(df), cols, df.answer.value_counts().to_dict())
