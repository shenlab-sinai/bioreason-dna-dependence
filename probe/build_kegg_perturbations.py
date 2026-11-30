#!/usr/bin/env python
"""Test-time input perturbations for KEGG (the KEGG counterpart of probe/build_clinvar_perturbations.py).

1. Builds the held-out splits (kegg_data/heldout_{question,gene}) from the split assignment table
   (splits/kegg/kegg_splits.csv) and the released split (rows joined on orig_split+orig_idx).
2. For each split (released `data`, heldout_question, heldout_gene) writes perturbed EVAL dirs
   (test + val parquets, same schema, row order unchanged; eval_kegg_dna_vllm.py evaluates
   concat(test, val)) under kegg_data/perturbations/<split>/<kind>/:

  nucshuf  : nucleotide shuffle, re-encoded by NT at eval time. Only the window the eval keeps
             (truncate_dna_per_side=1024) is permuted. SNVs (equal length): one permutation applied to
             BOTH ref and var, exactly as on ClinVar (composition + the single mismatch survive, context
             destroyed). Indels/MNVs (unequal length or >1 mismatch): ref = A+R+C, var = A+V+C (common
             prefix/suffix); one permutation over the shared context positions (A,C inside the window)
             is applied to both, the edited block R/V stays in place.
  swap     : ref+var replaced by those of a random partner EVAL example with a DIFFERENT answer and a
             DIFFERENT gene; question (and scored label) stay the original. Partner table in manifest.
  genemask : the variant gene's symbol (whole word, everywhere in the question, incl. the gene-list
             entry and the final question sentence) -> "[masked gene]", its gene-list description ->
             "[masked]", and "Chromosome Number: N" -> "Chromosome Number: not available". DNA untouched.

Manifest per split: kegg_data/perturbations/<split>/manifest.csv (eval_idx = row in concat(test,val)).
Seeded (default 0), deterministic.
"""

import os

BIOREASON_DATA = os.environ.get("BIOREASON_DATA", "data")
BIOREASON_ANALYSIS = os.environ.get("BIOREASON_ANALYSIS", "analysis")

import argparse
import os
import random
import re

import polars as pl

DATA_ROOT = f"{BIOREASON_DATA}"
KD = f"{DATA_ROOT}/kegg_data"
TRUNC = 1024
SPLITS_CSV = f"{BIOREASON_ANALYSIS}/kegg_heldout_splits.csv"
F = "{}-00000-of-00001.parquet"


def build_heldout():
    rel = {s: pl.read_parquet(f"{KD}/data/{F.format(s)}") for s in ("train", "val", "test")}
    h = pl.read_csv(SPLITS_CSV)
    for name, col in (("question", "split_question"), ("gene", "split_gene")):
        out = f"{KD}/heldout_{name}"
        os.makedirs(out, exist_ok=True)
        for s in ("train", "val", "test"):
            sub = h.filter(pl.col(col) == s)
            rows = []
            for r in sub.iter_rows(named=True):
                o = rel[r["orig_split"]].row(r["orig_idx"], named=True)
                assert o["question"] == r["question"] and o["answer"] == r["answer"], (name, s, r["orig_idx"])
                rows.append(o)
            pl.DataFrame(rows, schema=rel["train"].schema).write_parquet(f"{out}/{F.format(s)}")
        tr = pl.read_parquet(f"{out}/{F.format('train')}")
        ev = pl.concat([pl.read_parquet(f"{out}/{F.format(s)}") for s in ("test", "val")])
        qdup = ev["question"].is_in(tr["question"]).mean()
        rdup = ev["reference_sequence"].is_in(tr["reference_sequence"]).mean()
        print(f"heldout_{name}: train {tr.height} eval {ev.height} | eval q in train {qdup:.3f} ref in train {rdup:.3f}")


def window(n):
    return (TRUNC, n - TRUNC) if n > 2 * TRUNC + 8 else (0, n)


def nucshuffle(ref, var, rng):
    lo_r, hi_r = window(len(ref))
    if len(ref) == len(var) and sum(a != b for a, b in zip(ref, var)) <= 1:
        perm = list(range(lo_r, hi_r))
        rng.shuffle(perm)
        r = ref[:lo_r] + "".join(ref[p] for p in perm) + ref[hi_r:]
        v = var[:lo_r] + "".join(var[p] for p in perm) + var[hi_r:]
        return r, v, "snv"
    # common prefix / suffix decomposition
    a = 0
    while a < min(len(ref), len(var)) and ref[a] == var[a]:
        a += 1
    c = 0
    while c < min(len(ref), len(var)) - a and ref[-1 - c] == var[-1 - c]:
        c += 1
    R, V = ref[a:len(ref) - c], var[a:len(var) - c]
    A, C = ref[:a], ref[len(ref) - c:]
    # context positions inside ref's eval window (indexing the concatenated A+C string)
    ctx = A + C
    pos = [i for i in range(len(A)) if lo_r <= i < hi_r] + \
          [len(A) + j for j in range(len(C)) if lo_r <= a + len(R) + j < hi_r]
    perm = pos[:]
    rng.shuffle(perm)
    lst = list(ctx)
    for dst, src in zip(pos, perm):
        lst[dst] = ctx[src]
    A2, C2 = "".join(lst[:len(A)]), "".join(lst[len(A):])
    return A2 + R + C2, A2 + V + C2, "indel"


def mask_gene(q, gene):
    q = re.sub(r"Chromosome Number: [^\n]*", "Chromosome Number: not available", q, count=1)
    q = re.sub(rf"(?<![A-Za-z0-9]){re.escape(gene)}; [^|\n]*", "[masked gene]; [masked] ", q)
    q = re.sub(rf"(?<![A-Za-z0-9-]){re.escape(gene)}(?![A-Za-z0-9-])", "[masked gene]", q)
    return q


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    build_heldout()

    h = pl.read_csv(SPLITS_CSV)
    gene_of = {(r["question"], r["answer"]): r["gene"] for r in h.iter_rows(named=True)}

    for split in ("data", "heldout_question", "heldout_gene"):
        parts = {s: pl.read_parquet(f"{KD}/{split}/{F.format(s)}") for s in ("test", "val")}
        ev = pl.concat([parts["test"], parts["val"]])
        rows = ev.to_dicts()
        genes = [gene_of[(r["question"], r["answer"])] for r in rows]
        labels = [r["answer"].strip().lower() for r in rows]
        rng = random.Random(f"{a.seed}-{split}")
        partner = []
        for i in range(len(rows)):
            pool = [j for j in range(len(rows)) if labels[j] != labels[i] and genes[j] != genes[i]]
            partner.append(pool[rng.randrange(len(pool))])
        shuf, kinds = [], []
        for i, r in enumerate(rows):
            r2, v2, k = nucshuffle(r["reference_sequence"], r["variant_sequence"], random.Random(f"{a.seed}-{split}-{i}"))
            assert len(r2) == len(r["reference_sequence"]) and len(v2) == len(r["variant_sequence"])
            assert sorted(r2) == sorted(r["reference_sequence"]) and sorted(v2) == sorted(r["variant_sequence"])
            shuf.append((r2, v2)); kinds.append(k)
        masked = [mask_gene(r["question"], g) for r, g in zip(rows, genes)]
        leak = sum(re.search(rf"(?<![A-Za-z0-9-]){re.escape(g)}(?![A-Za-z0-9-])", q) is not None for g, q in zip(genes, masked))
        print(f"{split}: n={len(rows)} snv={kinds.count('snv')} indel={kinds.count('indel')} genemask residual hits={leak}")

        views = {
            "nucshuf": ev.with_columns(pl.Series("reference_sequence", [s[0] for s in shuf]),
                                       pl.Series("variant_sequence", [s[1] for s in shuf])),
            "swap": ev.with_columns(pl.Series("reference_sequence", [rows[j]["reference_sequence"] for j in partner]),
                                    pl.Series("variant_sequence", [rows[j]["variant_sequence"] for j in partner])),
            "genemask": ev.with_columns(pl.Series("question", masked)),
        }
        nt = parts["test"].height
        for kind, df in views.items():
            od = f"{KD}/perturbations/{split}/{kind}"
            os.makedirs(od, exist_ok=True)
            df[:nt].write_parquet(f"{od}/{F.format('test')}")
            df[nt:].write_parquet(f"{od}/{F.format('val')}")
        pl.DataFrame({
            "eval_idx": list(range(len(rows))),
            "example_id": list(range(len(rows))),  # = example_id in eval_kegg_dna_vllm.py results CSV (C_stats key)
            "orig_part": ["test"] * nt + ["val"] * (len(rows) - nt),
            "label": labels, "gene": genes, "nucshuf_kind": kinds,
            "partner_idx": partner,
            "partner_label": [labels[j] for j in partner],
            "partner_gene": [genes[j] for j in partner],
        }).write_csv(f"{KD}/perturbations/{split}/manifest.csv")
        sw = views["swap"]
        assert (sw["question"] == ev["question"]).all()
        print("  wrote", f"{KD}/perturbations/{split}", sorted(os.listdir(f"{KD}/perturbations/{split}")))


if __name__ == "__main__":
    main()
