#!/usr/bin/env python
"""Test-time input perturbations on the gene-disjoint ClinVar test set (random seed 0).

Writes, for the full test set (n=9,998) in both prompt views (minimal = DNA-only prompt,
json = AlphaGenome+motif evidence prompt), plus the test_1k subset of the json view:

  nucshuf  : nucleotide shuffle, re-encoded by NT at eval time. Within the 2,048 bp window the eval
             keeps (truncate_dna_per_side=1024 on 4,096 bp), one random permutation per variant is
             applied to BOTH ref and var, so composition and the single ref/var mismatch survive but
             the sequence context is destroyed. Text untouched.
  swap     : cross-variant DNA swap / evidence conflict. ref+var sequences replaced by those of a
             random partner test variant with the OPPOSITE label and a DIFFERENT gene; text (and the
             scored label) stay those of the original variant. A model that follows the DNA predicts
             the partner's label. Partner table -> swap_partners.csv.
  genemask : json view only; the "gene" and "chromosome" JSON values replaced by "not available"
             (the same phrase the JSON already uses for missing fields). DNA untouched.

Seeded (default 0) and deterministic, so every model sees the identical perturbation.
"""

import os

BIOREASON_WORK = os.environ.get("BIOREASON_WORK", "work")

import argparse
import os
import random

import polars as pl

BASE = f"{BIOREASON_WORK}/outputs/clinvar_labels"
TRUNC = 1024


def json_str_field(q: str, field: str) -> str:
    key = f'"{field}": "'
    i = q.find(key)
    if i < 0:
        return ""
    j = q.find('"', i + len(key))
    return q[i + len(key):j]


def nucshuffle(ref: str, var: str, rng: random.Random):
    n = len(ref)
    assert len(var) == n, "SNV-only test set expected"
    lo, hi = (TRUNC, n - TRUNC) if n > 2 * TRUNC + 8 else (0, n)
    perm = list(range(lo, hi))
    rng.shuffle(perm)
    r = ref[:lo] + "".join(ref[p] for p in perm) + ref[hi:]
    v = var[:lo] + "".join(var[p] for p in perm) + var[hi:]
    return r, v


def mask_gene(q: str) -> str:
    g, c = json_str_field(q, "gene"), json_str_field(q, "chromosome")
    q = q.replace(f'"gene": "{g}"', '"gene": "not available"', 1)
    q = q.replace(f'"chromosome": "{c}"', '"chromosome": "not available"', 1)
    return q


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out_dir", default=f"{BASE}/perturbations")
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)

    js = pl.read_parquet(f"{BASE}/dna_llm_dataset_gene_holdout/test_motif_evidence_json_v1.parquet")
    mn = pl.read_parquet(f"{BASE}/dna_llm_dataset_gene_holdout/test_minimal.parquet")
    t1k = pl.read_parquet(f"{BASE}/greedy_trace_subset/test_1k.parquet")
    assert js["variation_id"].to_list() == mn["variation_id"].to_list(), "json/minimal row order differs"
    assert (js["reference_sequence"] == mn["reference_sequence"]).all()
    assert set(t1k["variation_id"]) <= set(js["variation_id"])

    rows = js.to_dicts()
    genes = [json_str_field(r["question"], "gene") for r in rows]
    assert all(genes), "gene missing from some json prompts"
    labels = [r["answer"].strip().lower() for r in rows]

    # --- swap partners: opposite label, different gene ---
    rng = random.Random(a.seed)
    by_label = {"benign": [], "pathogenic": []}
    for i, l in enumerate(labels):
        by_label[l].append(i)
    partner = []
    for i in range(len(rows)):
        pool = by_label["pathogenic" if labels[i] == "benign" else "benign"]
        while True:
            j = pool[rng.randrange(len(pool))]
            if genes[j] != genes[i]:
                break
        partner.append(j)

    # --- nucleotide shuffle, one permutation per variant ---
    shuf = []
    for r in rows:
        prng = random.Random(f"{a.seed}-{r['variation_id']}")
        shuf.append(nucshuffle(r["reference_sequence"], r["variant_sequence"], prng))
    mm = [sum(x != y for x, y in zip(rs, vs)) for rs, vs in shuf]
    print(f"nucshuf: ref/var mismatches per variant min {min(mm)} max {max(mm)}")

    def view(df: pl.DataFrame, kind: str) -> pl.DataFrame:
        if kind == "nucshuf":
            return df.with_columns(
                pl.Series("reference_sequence", [s[0] for s in shuf]),
                pl.Series("variant_sequence", [s[1] for s in shuf]),
            )
        if kind == "swap":
            return df.with_columns(
                pl.Series("reference_sequence", [rows[j]["reference_sequence"] for j in partner]),
                pl.Series("variant_sequence", [rows[j]["variant_sequence"] for j in partner]),
            )
        if kind == "genemask":
            return df.with_columns(pl.Series("question", [mask_gene(r["question"]) for r in rows]))
        raise ValueError(kind)

    ids_1k = pl.DataFrame({"variation_id": t1k["variation_id"].to_list()})
    for kind in ("nucshuf", "swap", "genemask"):
        vj = view(js, kind)
        vj.write_parquet(f"{a.out_dir}/test_full_json_{kind}.parquet")
        sub = ids_1k.join(vj, on="variation_id", how="left")  # keeps test_1k row order
        assert sub.height == 1000 and sub["question"].null_count() == 0
        sub.write_parquet(f"{a.out_dir}/test_1k_json_{kind}.parquet")
        if kind != "genemask":
            view(mn, kind).write_parquet(f"{a.out_dir}/test_full_minimal_{kind}.parquet")

    pl.DataFrame({
        "variation_id": [r["variation_id"] for r in rows],
        "label": labels,
        "gene": genes,
        "partner_id": [rows[j]["variation_id"] for j in partner],
        "partner_label": [labels[j] for j in partner],
        "partner_gene": [genes[j] for j in partner],
    }).write_csv(f"{a.out_dir}/swap_partners.csv")

    # sanity
    gm = pl.read_parquet(f"{a.out_dir}/test_1k_json_genemask.parquet")
    assert all('"gene": "not available"' in q and '"chromosome": "not available"' in q for q in gm["question"])
    g1k = [json_str_field(q, "gene") for q in t1k["question"]]
    leaked = sum(g in q for g, q in zip(g1k, gm["question"]))
    print(f"genemask: gene symbol still present elsewhere in {leaked}/1000 prompts")
    sw = pl.read_parquet(f"{a.out_dir}/test_1k_json_swap.parquet")
    assert (sw["question"] == t1k["question"]).all() and not (sw["reference_sequence"] == t1k["reference_sequence"]).any()
    print("wrote", sorted(os.listdir(a.out_dir)))


if __name__ == "__main__":
    main()
