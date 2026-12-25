#!/usr/bin/env python3
"""Summarize Ensembl paralog overlap between ClinVar test/validation genes and training genes (Note S15)."""
import argparse
import collections
import csv
import json
import os
import tarfile

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_DIR = os.environ.get("BIOREASON_CODE", os.path.abspath(os.path.join(HERE, "..", "..")))


def load_hgnc_map(hgnc_path):
    sym2ens = {}
    with open(hgnc_path, newline="") as fh:
        for row in csv.DictReader(fh, delimiter="\t"):
            ensg = (row.get("ensembl_gene_id") or "").strip()
            if not ensg:
                continue
            names = (
                [row.get("symbol", "")]
                + [a.strip('" ') for a in (row.get("alias_symbol") or "").split("|")]
                + [p.strip('" ') for p in (row.get("prev_symbol") or "").split("|")]
            )
            for n in names:
                if n:
                    sym2ens.setdefault(n, ensg)
    return sym2ens


def load_paralog_records(cache_dir=None, cache_tar=None):
    records = {}
    if cache_dir and os.path.isdir(cache_dir):
        for fn in os.listdir(cache_dir):
            if not fn.endswith(".json"):
                continue
            with open(os.path.join(cache_dir, fn)) as fh:
                try:
                    records[fn[:-5]] = json.load(fh)
                except Exception:
                    records[fn[:-5]] = None
    elif cache_tar and os.path.isfile(cache_tar):
        with tarfile.open(cache_tar, "r:gz") as tf:
            for member in tf.getmembers():
                if not member.isfile() or not member.name.endswith(".json"):
                    continue
                key = os.path.basename(member.name)[:-5]
                fh = tf.extractfile(member)
                try:
                    records[key] = json.load(fh)
                except Exception:
                    records[key] = None
    else:
        raise FileNotFoundError("Provide --cache_dir or --cache_tar")
    return records


def parse_homologies(rec):
    if rec is None or "error" in rec:
        return None
    out = collections.defaultdict(set)
    for blk in rec.get("data", []):
        for h in blk.get("homologies", []):
            if h.get("id"):
                out[h.get("type", "unknown")].add(h["id"])
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--hgnc", required=True, help="Path to hgnc_complete_set.txt")
    ap.add_argument("--splits", default=f"{REPO_DIR}/splits/clinvar/clinvar_splits.csv")
    ap.add_argument("--cache_dir", default=None, help="Directory of per-gene Ensembl JSON files")
    ap.add_argument("--cache_tar", default=f"{HERE}/results/paralog_cache.tar.gz",
                    help="Archived Ensembl JSON cache (used if --cache_dir is omitted)")
    ap.add_argument("--out_json", default=None, help="Optional JSON summary output path")
    args = ap.parse_args()

    sym2ens = load_hgnc_map(args.hgnc)
    records = load_paralog_records(args.cache_dir, args.cache_tar)

    split_genes = collections.defaultdict(set)
    with open(args.splits, newline="") as fh:
        for r in csv.DictReader(fh):
            if r["gene"]:
                split_genes[r["split"]].add(r["gene"])

    train = split_genes["train"]
    train_ens = {sym2ens[g] for g in train if g in sym2ens}
    print(f"train genes {len(train)}, mapped to ENSG {len(train_ens)} ({100 * len(train_ens) / len(train):.1f}%)")

    summary = {}
    for split in ("test", "val"):
        genes = sorted(split_genes[split])
        n = len(genes)
        no_data = any_par = leak_any = 0
        by_type = collections.Counter()
        for g in genes:
            d = parse_homologies(records.get(g.replace("/", "_")))
            if d is None:
                no_data += 1
                continue
            allp = set().union(*d.values()) if d else set()
            if allp:
                any_par += 1
            if allp & train_ens:
                leak_any += 1
            for t, s in d.items():
                if s & train_ens:
                    by_type[t] += 1
        print(f"\n== {split}: {n} genes ==")
        print(f"  no Ensembl paralogy record: {no_data}")
        print(f"  has >=1 human paralog: {any_par} ({100 * any_par / n:.1f}%)")
        print(f"  has a paralog among TRAIN genes (any type): {leak_any} ({100 * leak_any / n:.1f}%)")
        print(f"  paralog-free w.r.t. train: {n - leak_any} ({100 * (n - leak_any) / n:.1f}%)")
        print(f"  by homology type: {dict(by_type)}")
        summary[split] = {"n": n, "no_record": no_data, "any_paralog": any_par,
                          "train_paralog": leak_any, "by_type": dict(by_type)}

    if args.out_json:
        with open(args.out_json, "w") as fh:
            json.dump(summary, fh, indent=2)


if __name__ == "__main__":
    main()
