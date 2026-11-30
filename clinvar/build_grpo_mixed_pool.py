#!/usr/bin/env python
"""
Build the GRPO train pool: keep only train rows whose pass-rate-probe rollouts
disagree (0 < n_correct < n_samples), since all-right / all-wrong groups give GRPO zero
advantage. Reads every samples_train*.jsonl under the given probe dirs, dedups by variation_id,
and writes the matching rows of the train parquet.

Usage:
  python clinvar/build_grpo_mixed_pool.py --probe_dirs <dir> [<dir> ...] --out <pool.parquet>
"""

import os

BIOREASON_WORK = os.environ.get("BIOREASON_WORK", "work")


import argparse
import glob
import json
import os

import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe_dirs", nargs="+", required=True)
    ap.add_argument("--train_path", default=f"{BIOREASON_WORK}/outputs/clinvar_labels/dna_llm_dataset_gene_holdout/train_motif_evidence_json_v1.parquet")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n_samples", type=int, default=8)
    ap.add_argument("--min_rows", type=int, default=500)
    args = ap.parse_args()

    n_correct = {}
    for d in args.probe_dirs:
        for p in sorted(glob.glob(os.path.join(d, "samples_train*.jsonl"))):
            for line in open(p):
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                n_correct[str(r["variation_id"])] = r["n_correct"]
    ks = list(n_correct.values())
    mixed = {v for v, k in n_correct.items() if 0 < k < args.n_samples}
    print(f"probed={len(ks)} all_correct={sum(k == args.n_samples for k in ks)} "
          f"all_wrong={sum(k == 0 for k in ks)} mixed={len(mixed)} ({len(mixed) / max(1, len(ks)):.1%})")
    if len(mixed) < args.min_rows:
        raise SystemExit(f"only {len(mixed)} mixed rows (< {args.min_rows}); not writing a pool")

    train = pd.read_parquet(args.train_path)
    pool = train[train["variation_id"].astype(str).isin(mixed)].reset_index(drop=True)
    print(f"pool rows={len(pool)}  label counts:\n{pool['answer'].str.strip().str.lower().value_counts().to_string()}")
    print(f"n_correct histogram:\n{pool['variation_id'].astype(str).map(n_correct).value_counts().sort_index().to_string()}")
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    pool.to_parquet(args.out)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
