#!/usr/bin/env python3
"""
build_minimal_dataset.py

Build the DNA-only prompts: the prompt carries no textual evidence at all
(no gene symbol, chromosome or evidence record), so a correct prediction can only
come from the DNA input.

Reuses the EXACT same sampled variation_id / reference_sequence /
variant_sequence / answer from the existing train/val/test.parquet built by
build_independent_dataset.py -- does NOT re-stream the 28GB dna_sequences.tsv
and does NOT need any of the feature tables (gnomAD/constraint/ClinGen/SIFT/
SpliceAI) or splits/*.tsv (gene_symbol/chrom aren't even read).

Usage:
  python build_minimal_dataset.py \\
      --dataset_dir outputs/clinvar_labels/dna_llm_dataset_gene_holdout
"""
import argparse
import os

import pandas as pd

OUTPUT_COLS = ["variation_id", "question", "answer", "reference_sequence", "variant_sequence", "clinvar_raw_label"]

MINIMAL_QUESTION = (
    "Based on the reference and variant DNA sequences, "
    "determine whether this variant is pathogenic or benign."
)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset_dir", default="outputs/clinvar_labels/dna_llm_dataset",
                     help="Directory containing the existing train/val/test.parquet built by build_independent_dataset.py")
    ap.add_argument("--output_dir", default=None,
                     help="Defaults to --dataset_dir; writes {split}_minimal.parquet there")
    args = ap.parse_args()

    output_dir = args.output_dir or args.dataset_dir
    os.makedirs(output_dir, exist_ok=True)

    for split_name in ("train", "val", "test"):
        print(f"\n=== {split_name} ===")
        existing_path = os.path.join(args.dataset_dir, f"{split_name}.parquet")
        df = pd.read_parquet(existing_path)
        print(f"  loaded {len(df):,} rows from {existing_path}")

        df["question"] = MINIMAL_QUESTION

        out_path = os.path.join(output_dir, f"{split_name}_minimal.parquet")
        cols = [c for c in OUTPUT_COLS if c in df.columns]
        df[cols].to_parquet(out_path, index=False)
        print(f"  wrote {len(df):,} rows -> {out_path}")

    print("\nDone.")


if __name__ == "__main__":
    main()
