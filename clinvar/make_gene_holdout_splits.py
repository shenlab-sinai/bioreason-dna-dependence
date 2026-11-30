#!/usr/bin/env python3
"""
Gene-held-out train/val/test split of the labeled ClinVar rows.

Unlike make_splits.py (which splits by variation_id and can put the same
gene's variants in both train and test), this assigns every gene's variants
entirely to ONE split. This tests whether a model's accuracy depends on
having seen that gene's label distribution during training (gene-identity
shortcut), rather than reading variant-level evidence.

Reads the full labeled set by concatenating make_splits.py's output
(train.tsv + val.tsv + test.tsv), so the variant set is exactly the one
make_splits.py produced. conflict.tsv is copied through unchanged —
gene-disjointness is not enforced there since it's a held-out diagnostic set,
not part of train/val/test.

Grouping: rows with a real gene_symbol group by gene_symbol. Rows with a
blank gene_symbol (intergenic/no-gene variants) each get a unique singleton
group so they aren't artificially clustered into a single split.

Splitting: StratifiedGroupKFold(n_splits=10) keeps every gene's rows in one
fold while approximately preserving the label distribution across folds;
folds are combined 7/1/2 into train/val/test to match make_splits.py's
default 70/10/20 ratio for direct comparability.

Usage:
  python make_gene_holdout_splits.py \
      --splits_dir outputs/clinvar_labels/splits \
      --output_dir outputs/clinvar_labels/splits_gene_holdout
"""

import argparse
import csv
import json
import shutil
import sys
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

from make_splits import write_tsv

PATHOGENIC_LABELS = {"P", "LP"}
BENIGN_LABELS = {"LB", "B"}


def load_rows(path: Path) -> list[dict]:
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh, delimiter="\t"))


def gene_set(rows: list[dict]) -> set[str]:
    return {r["gene_symbol"] for r in rows if r["gene_symbol"]}


def split_stats(name: str, rows: list[dict], genes: set[str]) -> dict:
    n_path = sum(1 for r in rows if r["label"] in PATHOGENIC_LABELS)
    n_ben = sum(1 for r in rows if r["label"] in BENIGN_LABELS)
    n_vus = sum(1 for r in rows if r["label"] == "VUS")
    denom = n_path + n_ben
    stats = {
        "n_variants": len(rows),
        "n_genes": len(genes),
        "n_pathogenic": n_path,
        "n_benign": n_ben,
        "n_vus": n_vus,
        "pathogenic_fraction": (n_path / denom) if denom else None,
    }
    print(
        f"  {name}: n_variants={stats['n_variants']:>8,}  n_genes={stats['n_genes']:>7,}  "
        f"pathogenic_fraction={stats['pathogenic_fraction']}",
        file=sys.stderr,
    )
    return stats


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--splits_dir", type=Path, required=True,
                     help="Directory with make_splits.py's train.tsv/val.tsv/test.tsv/conflict.tsv.")
    ap.add_argument("--output_dir", type=Path, required=True)
    ap.add_argument("--n_splits", type=int, default=10)
    ap.add_argument("--train_folds", type=int, default=7)
    ap.add_argument("--val_folds", type=int, default=1)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    if args.train_folds + args.val_folds >= args.n_splits:
        ap.error("--train_folds + --val_folds must be < --n_splits (remainder goes to test)")

    args.output_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict] = []
    for name in ("train.tsv", "val.tsv", "test.tsv"):
        rows.extend(load_rows(args.splits_dir / name))
    print(f"Loaded {len(rows):,} labeled rows from {args.splits_dir}/{{train,val,test}}.tsv", file=sys.stderr)

    labels = np.array([r["label"] for r in rows])
    groups = np.array([
        r["gene_symbol"] if r["gene_symbol"] else f"__nogene_{r['variation_id']}__"
        for r in rows
    ])
    n_genes_total = len({g for g in groups if not g.startswith("__nogene_")})
    print(f"  {n_genes_total:,} distinct genes ({len(set(groups)) - n_genes_total:,} no-gene singleton rows)",
          file=sys.stderr)

    sgkf = StratifiedGroupKFold(n_splits=args.n_splits, shuffle=True, random_state=args.seed)
    fold_of = np.empty(len(rows), dtype=int)
    for fold_idx, (_, fold_idx_rows) in enumerate(sgkf.split(np.zeros(len(rows)), labels, groups)):
        fold_of[fold_idx_rows] = fold_idx

    train_fold_ids = set(range(args.train_folds))
    val_fold_ids = set(range(args.train_folds, args.train_folds + args.val_folds))

    train_rows, val_rows, test_rows = [], [], []
    for row, fold in zip(rows, fold_of):
        if fold in train_fold_ids:
            train_rows.append(row)
        elif fold in val_fold_ids:
            val_rows.append(row)
        else:
            test_rows.append(row)

    train_genes, val_genes, test_genes = gene_set(train_rows), gene_set(val_rows), gene_set(test_rows)
    overlap = (train_genes & val_genes) | (train_genes & test_genes) | (val_genes & test_genes)
    if overlap:
        shown = sorted(overlap)[:10]
        raise AssertionError(f"Gene leakage across splits: {shown} ({len(overlap)} genes total)")

    write_tsv(train_rows, args.output_dir / "train.tsv")
    write_tsv(val_rows, args.output_dir / "val.tsv")
    write_tsv(test_rows, args.output_dir / "test.tsv")

    conflict_path = args.splits_dir / "conflict.tsv"
    if conflict_path.exists():
        shutil.copy(conflict_path, args.output_dir / "conflict.tsv")

    print("\nGene-held-out split summary (no gene appears in more than one split):", file=sys.stderr)
    report = {
        "train": split_stats("train", train_rows, train_genes),
        "val": split_stats("val", val_rows, val_genes),
        "test": split_stats("test", test_rows, test_genes),
        "n_genes_total": n_genes_total,
        "seed": args.seed,
        "n_splits": args.n_splits,
        "train_folds": args.train_folds,
        "val_folds": args.val_folds,
    }
    with open(args.output_dir / "gene_holdout_report.json", "w") as f:
        json.dump(report, f, indent=2)

    print(f"\nOutput: {args.output_dir}/", file=sys.stderr)


if __name__ == "__main__":
    main()
