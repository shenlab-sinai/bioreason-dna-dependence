#!/usr/bin/env python3
"""
Stratified train/val/test split of the parsed ClinVar TSV.

Splits on VariationID so that a single variant never appears in two splits.
Stratifies by label class to preserve the original class distribution.
Conflict rows (if present) are always written to a separate conflict.tsv —
they are never included in train/val/test.

Usage:
  python make_splits.py --input clinvar_parsed.tsv --output_dir splits/
  python make_splits.py --input clinvar_parsed.tsv --output_dir splits/ --train 0.8 --val 0.1
"""

import argparse
import csv
import random
import sys
from collections import defaultdict
from pathlib import Path


def write_tsv(rows: list[dict], path: Path) -> None:
    if not rows:
        return
    with open(path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def label_dist(rows: list[dict]) -> dict[str, int]:
    counts: dict[str, int] = defaultdict(int)
    for row in rows:
        counts[row["label"]] += 1
    return dict(counts)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", type=Path, required=True, help="Parsed ClinVar TSV from parse_clinvar.py.")
    ap.add_argument("--output_dir", type=Path, required=True, help="Directory for train/val/test/conflict TSVs.")
    ap.add_argument("--train", type=float, default=0.7, dest="train_frac", help="Train fraction (default: 0.7).")
    ap.add_argument("--val", type=float, default=0.1, dest="val_frac", help="Val fraction (default: 0.1).")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    test_frac = 1.0 - args.train_frac - args.val_frac
    if test_frac < 0:
        ap.error("--train + --val must be < 1.0")

    random.seed(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    # Group by label; deduplicate by VariationID (keep first occurrence).
    seen_vids: set[str] = set()
    by_label: dict[str, list[dict]] = defaultdict(list)
    conflict_rows: list[dict] = []

    with open(args.input, newline="") as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        for row in reader:
            vid = row["variation_id"]
            label = row["label"]

            if label == "CONFLICT":
                conflict_rows.append(row)
                continue

            if vid in seen_vids:
                continue
            seen_vids.add(vid)
            by_label[label].append(row)

    train_rows: list[dict] = []
    val_rows: list[dict] = []
    test_rows: list[dict] = []

    print("Per-class split counts:", file=sys.stderr)
    for label in ("P", "LP", "VUS", "LB", "B"):
        rows = by_label.get(label, [])
        if not rows:
            continue
        random.shuffle(rows)
        n = len(rows)
        n_train = int(n * args.train_frac)
        n_val = int(n * args.val_frac)
        n_test = n - n_train - n_val
        train_rows.extend(rows[:n_train])
        val_rows.extend(rows[n_train : n_train + n_val])
        test_rows.extend(rows[n_train + n_val :])
        print(f"  {label}: {n:>7,} total → train {n_train:>6,}  val {n_val:>6,}  test {n_test:>6,}", file=sys.stderr)

    # Shuffle so classes are interleaved within each split.
    random.shuffle(train_rows)
    random.shuffle(val_rows)
    random.shuffle(test_rows)

    write_tsv(train_rows, args.output_dir / "train.tsv")
    write_tsv(val_rows, args.output_dir / "val.tsv")
    write_tsv(test_rows, args.output_dir / "test.tsv")

    print(f"\nSplit totals:", file=sys.stderr)
    print(f"  train : {len(train_rows):>8,}", file=sys.stderr)
    print(f"  val   : {len(val_rows):>8,}", file=sys.stderr)
    print(f"  test  : {len(test_rows):>8,}", file=sys.stderr)

    if conflict_rows:
        write_tsv(conflict_rows, args.output_dir / "conflict.tsv")
        print(f"  conflict (held-out): {len(conflict_rows):>8,}", file=sys.stderr)

    print(f"\nOutput: {args.output_dir}/", file=sys.stderr)


if __name__ == "__main__":
    main()
