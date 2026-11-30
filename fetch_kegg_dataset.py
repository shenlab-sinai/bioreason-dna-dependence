#!/usr/bin/env python3
"""
fetch_kegg_dataset.py

Download the KEGG dataset wanglab/kegg from the Hugging Face Hub into the local parquet
layout that train_dna_qwen.py:load_kegg_local() expects
(train-00000-of-00001.parquet / val-00000-of-00001.parquet / test-00000-of-00001.parquet).

`datasets.load_dataset("wanglab/kegg")` fails with "Repetition level histogram size
mismatch" inside the datasets build pipeline, so the raw .parquet files are downloaded
with huggingface_hub (hf_hub_download/list_repo_files) and read with pandas instead.

The default --revision is the dataset revision used in the paper; split files in splits/kegg/ index its rows by
position, so another revision may point to different examples.

Usage:
  python fetch_kegg_dataset.py --output_dir kegg_data/data
"""

import os

BIOREASON_WORK = os.environ.get("BIOREASON_WORK", "work")
KEGG_REVISION = "9f0ef941a362f0e308e11861ed82c36338e23586"

import argparse
import os
import shutil

import pandas as pd
from huggingface_hub import hf_hub_download, list_repo_files


def read_parquet_safe(path):
    for engine in ("fastparquet", "pyarrow"):
        try:
            df = pd.read_parquet(path, engine=engine)
            print(f"    read with {engine} engine OK ({len(df):,} rows)")
            return df
        except Exception as e:
            print(f"    {engine} failed: {e}")
    raise RuntimeError(f"Could not read {path} with any engine")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo_id", default="wanglab/kegg")
    ap.add_argument("--revision", default=KEGG_REVISION, help="Dataset revision (commit hash) to list and download")
    ap.add_argument("--output_dir", default="kegg_data/data")
    ap.add_argument("--cache_dir", default=f"{BIOREASON_WORK}/cache")
    args = ap.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    print(f"Listing files in {args.repo_id} (revision {args.revision}) on the HF Hub...")
    all_files = list(list_repo_files(args.repo_id, repo_type="dataset", revision=args.revision))
    parquet_files = sorted(f for f in all_files if f.endswith(".parquet"))
    print(f"  found {len(parquet_files)} parquet files: {parquet_files}")

    split_map = {"train": "train", "val": "val", "validation": "val", "test": "test"}

    for pf in parquet_files:
        split = None
        for key, mapped in split_map.items():
            if key in pf:
                split = mapped
                break
        if split is None:
            print(f"  WARNING: could not infer split from filename {pf!r}, skipping")
            continue

        print(f"\n=== {split} ({pf}) ===")
        local = hf_hub_download(repo_id=args.repo_id, filename=pf, repo_type="dataset", revision=args.revision,
                                cache_dir=args.cache_dir)
        df = read_parquet_safe(local)

        out_path = os.path.join(args.output_dir, f"{split}-00000-of-00001.parquet")
        df.to_parquet(out_path, index=False)
        print(f"  wrote {len(df):,} rows -> {out_path}")

    print("\nDone.")


if __name__ == "__main__":
    main()
