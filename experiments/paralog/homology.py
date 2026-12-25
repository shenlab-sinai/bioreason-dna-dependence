#!/usr/bin/env python3
"""Check HGNC gene-group overlap between ClinVar training, validation and test genes."""
import argparse
import collections
import csv
import os

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_DIR = os.environ.get("BIOREASON_CODE", os.path.abspath(os.path.join(HERE, "..", "..")))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--hgnc", required=True, help="Path to hgnc_complete_set.txt")
    ap.add_argument("--splits", default=f"{REPO_DIR}/splits/clinvar/clinvar_splits.csv")
    args = ap.parse_args()

    sym2grp = {}
    with open(args.hgnc, newline="") as fh:
        for row in csv.DictReader(fh, delimiter="\t"):
            gids = [g.strip() for g in (row.get("gene_group_id") or "").split("|") if g.strip()]
            if not gids:
                continue
            names = (
                [row.get("symbol", "")]
                + [a.strip('" ') for a in (row.get("alias_symbol") or "").split("|")]
                + [p.strip('" ') for p in (row.get("prev_symbol") or "").split("|")]
            )
            for n in names:
                if n:
                    sym2grp.setdefault(n, set()).update(gids)

    split_genes = collections.defaultdict(set)
    with open(args.splits, newline="") as fh:
        for row in csv.DictReader(fh):
            if row["gene"]:
                split_genes[row["split"]].add(row["gene"])

    train = split_genes["train"]
    train_grp = set()
    for g in train:
        train_grp |= sym2grp.get(g, set())

    def report(name, genes):
        annot = [g for g in genes if g in sym2grp]
        shared = [g for g in annot if sym2grp[g] & train_grp]
        print(
            f"{name}: {len(genes)} genes; {len(annot)} ({100 * len(annot) / len(genes):.1f}%) have an HGNC gene group; "
            f"of those, {len(shared)} ({100 * len(shared) / len(annot):.1f}%) share a group with a training gene; "
            f"as a fraction of all {name} genes: {100 * len(shared) / len(genes):.1f}%"
        )

    print(f"HGNC symbols with a gene group: {len(sym2grp):,}")
    print(f"training genes: {len(train)}, groups spanned: {len(train_grp):,}")
    report("test", split_genes["test"])
    report("val", split_genes["val"])


if __name__ == "__main__":
    main()
