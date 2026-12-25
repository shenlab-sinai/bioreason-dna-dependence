#!/usr/bin/env python3
"""Query Ensembl Compara REST API for human paralogs of ClinVar test and validation genes."""
import argparse
import collections
import csv
import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_DIR = os.environ.get("BIOREASON_CODE", os.path.abspath(os.path.join(HERE, "..", "..")))
WORK_DIR = os.environ.get("BIOREASON_WORK", "work")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--splits", default=f"{REPO_DIR}/splits/clinvar/clinvar_splits.csv")
    ap.add_argument("--out_dir", default=f"{WORK_DIR}/paralog_cache")
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    split_genes = collections.defaultdict(set)
    with open(args.splits, newline="") as fh:
        for row in csv.DictReader(fh):
            if row["gene"]:
                split_genes[row["split"]].add(row["gene"])
    targets = sorted(split_genes["test"] | split_genes["val"])
    print(f"querying {len(targets)} genes (test+val)", flush=True)

    def fetch(sym):
        p = os.path.join(args.out_dir, sym.replace("/", "_") + ".json")
        if os.path.exists(p):
            return
        url = (
            "https://rest.ensembl.org/homology/symbol/human/"
            + urllib.parse.quote(sym)
            + "?content-type=application/json;type=paralogues;format=condensed;target_taxon=9606"
        )
        for attempt in range(4):
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "bioreason-dna-dependence/1.1"})
                with urllib.request.urlopen(req, timeout=90) as r:
                    data = r.read()
                with open(p, "wb") as fh:
                    fh.write(data)
                return
            except urllib.error.HTTPError as e:
                if e.code == 400:
                    with open(p, "w") as fh:
                        json.dump({"error": "not_found"}, fh)
                    return
                if e.code == 429:
                    time.sleep(int(e.headers.get("Retry-After", 5)) + 1)
                    continue
                time.sleep(2 * (attempt + 1))
            except Exception:
                time.sleep(2 * (attempt + 1))
        with open(p, "w") as fh:
            json.dump({"error": "failed"}, fh)

    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        for i, _ in enumerate(ex.map(fetch, targets), 1):
            if i % 100 == 0:
                print(f"  {i}/{len(targets)}", flush=True)
    print("DONE fetching", flush=True)


if __name__ == "__main__":
    main()
