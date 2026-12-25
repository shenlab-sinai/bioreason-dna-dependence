#!/usr/bin/env python3
"""Rescore stored ClinVar predictions on the paralog-free test gene subset (Methods, Note S15)."""
import argparse
import collections
import csv
import os
import random

from summarize_paralogs import load_hgnc_map, load_paralog_records, parse_homologies

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_DIR = os.environ.get("BIOREASON_CODE", os.path.abspath(os.path.join(HERE, "..", "..")))


def macro_f1(rows, key):
    f1s = []
    for cls in ("pathogenic", "benign"):
        tp = sum(1 for r in rows if r[key] == cls and r["true_label"] == cls)
        fp = sum(1 for r in rows if r[key] == cls and r["true_label"] != cls)
        fn = sum(1 for r in rows if r[key] != cls and r["true_label"] == cls)
        p = tp / (tp + fp) if tp + fp else 0.0
        rc = tp / (tp + fn) if tp + fn else 0.0
        f1s.append(2 * p * rc / (p + rc) if p + rc else 0.0)
    return 100 * sum(f1s) / len(f1s)


def acc(rows, key):
    return 100 * sum(1 for r in rows if r[key] == r["true_label"]) / len(rows)


def boot_ci(rows, key, B=10000, seed=0):
    by_gene = collections.defaultdict(list)
    for r in rows:
        by_gene[r["gene"]].append(r)
    gs = list(by_gene)
    rnd = random.Random(seed)
    vals = []
    for _ in range(B):
        samp = []
        for _ in range(len(gs)):
            samp.extend(by_gene[gs[rnd.randrange(len(gs))]])
        vals.append(macro_f1(samp, key))
    vals.sort()
    return vals[int(0.025 * B)], vals[int(0.975 * B)]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--hgnc", required=True, help="Path to hgnc_complete_set.txt")
    ap.add_argument("--splits", default=f"{REPO_DIR}/splits/clinvar/clinvar_splits.csv")
    ap.add_argument("--per_variant", default=f"{REPO_DIR}/figures/data/clinvar_per_variant.csv")
    ap.add_argument("--cache_dir", default=None)
    ap.add_argument("--cache_tar", default=f"{HERE}/results/paralog_cache.tar.gz")
    ap.add_argument("--bootstraps", type=int, default=10000)
    args = ap.parse_args()

    sym2ens = load_hgnc_map(args.hgnc)
    records = load_paralog_records(args.cache_dir, args.cache_tar)

    split_genes = collections.defaultdict(set)
    with open(args.splits, newline="") as fh:
        for r in csv.DictReader(fh):
            if r["gene"]:
                split_genes[r["split"]].add(r["gene"])
    train_ens = {sym2ens[g] for g in split_genes["train"] if g in sym2ens}

    clean_genes = set()
    for g in split_genes["test"]:
        d = parse_homologies(records.get(g.replace("/", "_")))
        if d is None:
            continue
        partners = set().union(*d.values()) if d else set()
        if not (partners & train_ens):
            clean_genes.add(g)

    with open(args.per_variant, newline="") as fh:
        rows = list(csv.DictReader(fh))
    sub = [r for r in rows if r["gene"] in clean_genes]
    print(f"paralog-free genes: {len(clean_genes)} of {len(split_genes['test'])}")
    print(f"paralog-free variants: {len(sub)} of {len(rows)}")
    print(f"  pathogenic fraction: {100 * sum(1 for r in sub if r['true_label'] == 'pathogenic') / len(sub):.1f}%\n")

    for key, name in (("dna_only_pred", "DNA-only"), ("dna_evidence_pred", "DNA+evidence")):
        fa, fs = macro_f1(rows, key), macro_f1(sub, key)
        lo, hi = boot_ci(sub, key, B=args.bootstraps)
        print(f"{name}:")
        print(f"  full test  (n={len(rows)}): macro-F1 {fa:.2f}  acc {acc(rows, key):.2f}")
        print(f"  paralog-free (n={len(sub)}): macro-F1 {fs:.2f} (95% CI {lo:.2f} to {hi:.2f})  acc {acc(sub, key):.2f}")
        print(f"  difference: {fs - fa:+.2f} pp\n")


if __name__ == "__main__":
    main()
