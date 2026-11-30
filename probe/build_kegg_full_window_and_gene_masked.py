#!/usr/bin/env python
"""KEGG evaluation sets on the full DNA window, and gene-masked training data. Reuses build_kegg_perturbations.py.

Full window  kegg_data/perturbations_full_window/<split>/{nucshuf,swap}: eval sets for --truncate_dna_per_side 0 (the window training
    actually saw: train_dna_qwen.py formats KEGG before truncating, so training used the full ~4,001bp).
    nucshuf = same SNV/indel-preserving permutation as the central-window perturbations, but over the WHOLE window (TRUNC=0) and same per-row seeds;
    swap = identical to the central-window DNA swap (whole sequences already replaced; same partners, manifest unchanged).
Gene-masked training  kegg_data/genemask_train/<split>/{train,val,test} for split in data, heldout_question: the variant gene is
    removed from TRAINING inputs and targets, not only at eval.
      question : build_kegg_perturbations.mask_gene (gene symbol everywhere incl. network string + gene-list entry ->
                 "[masked gene]", its gene-list description -> "[masked]", "Chromosome Number: N" -> "not available").
      reasoning: gene symbol (whole word) -> "[masked gene]"; its gene-list description (case-insensitive) -> "[masked]";
                 "chromosome N"/"chr N" -> "chromosome [masked]"; 5+ digit numbers (genomic positions) -> "[masked position]".
      answer   : unchanged (the label).
    Eval perturbations on the masked data: genemask_train/<split>/perturbations/{nucshuf,swap} = perturbations_full_window views with the
    masked question column (row order identical, same manifest).
"""
import os
import re
import random
import sys

import polars as pl

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import build_kegg_perturbations as b  # noqa: E402

KD = b.KD
F = b.F
gene_of = {(r["question"], r["answer"]): r["gene"] for r in pl.read_csv(b.SPLITS_CSV).iter_rows(named=True)}


def gene_desc(q, gene):
    m = re.search(rf"(?<![A-Za-z0-9]){re.escape(gene)}; ([^|\n]*)", q)
    return m.group(1).strip() if m else None


def mask_reasoning(t, gene, desc):
    if desc and len(desc) >= 4:
        t = re.sub(re.escape(desc), "[masked]", t, flags=re.I)
    t = re.sub(rf"(?<![A-Za-z0-9-]){re.escape(gene)}(?![A-Za-z0-9-])", "[masked gene]", t)
    t = re.sub(r"\b(chromosome|chr)\s*([0-9]{1,2}|X|Y)\b", r"\1 [masked]", t, flags=re.I)
    t = re.sub(r"(?<![A-Za-z0-9])\d{1,3}(?:,\d{3})+(?![0-9])|(?<![A-Za-z0-9.])\d{5,}(?![0-9])", "[masked position]", t)
    return t


def build_full_window_sets():
    b.TRUNC = 0  # window() now spans the whole sequence
    for split in ("data", "heldout_question", "heldout_gene"):
        parts = {s: pl.read_parquet(f"{KD}/{split}/{F.format(s)}") for s in ("test", "val")}
        ev = pl.concat([parts["test"], parts["val"]])
        rows = ev.to_dicts()
        shuf = []
        for i, r in enumerate(rows):
            r2, v2, _ = b.nucshuffle(r["reference_sequence"], r["variant_sequence"], random.Random(f"0-{split}-{i}"))
            assert sorted(r2) == sorted(r["reference_sequence"]) and sorted(v2) == sorted(r["variant_sequence"])
            shuf.append((r2, v2))
        frac = sum(a != r["reference_sequence"][j] for (s, _), r in zip(shuf[:20], rows[:20])
                   for j, a in enumerate(s)) / sum(len(r["reference_sequence"]) for r in rows[:20])
        nt = parts["test"].height
        views = {"nucshuf": ev.with_columns(pl.Series("reference_sequence", [s[0] for s in shuf]),
                                            pl.Series("variant_sequence", [s[1] for s in shuf])),
                 "swap": pl.concat([pl.read_parquet(f"{KD}/perturbations/{split}/swap/{F.format(s)}") for s in ("test", "val")])}
        for kind, df in views.items():
            od = f"{KD}/perturbations_full_window/{split}/{kind}"
            os.makedirs(od, exist_ok=True)
            df[:nt].write_parquet(f"{od}/{F.format('test')}")
            df[nt:].write_parquet(f"{od}/{F.format('val')}")
        print(f"full window {split}: n={len(rows)} nucshuf changed-base fraction (first 20 refs) {frac:.3f}")


def build_gene_masked_sets():
    for split in ("data", "heldout_question"):
        out = f"{KD}/genemask_train/{split}"
        os.makedirs(out, exist_ok=True)
        stats = {}
        for s in ("train", "val", "test"):
            df = pl.read_parquet(f"{KD}/{split}/{F.format(s)}")
            qs, rs, leak_q, leak_r = [], [], 0, 0
            for r in df.iter_rows(named=True):
                g = gene_of[(r["question"], r["answer"])]
                d = gene_desc(r["question"], g)
                q2 = b.mask_gene(r["question"], g)
                r2 = mask_reasoning(r["reasoning"], g, d)
                pat = rf"(?<![A-Za-z0-9-]){re.escape(g)}(?![A-Za-z0-9-])"
                leak_q += re.search(pat, q2) is not None
                leak_r += re.search(pat, r2) is not None
                qs.append(q2); rs.append(r2)
            df.with_columns(pl.Series("question", qs), pl.Series("reasoning", rs)).write_parquet(f"{out}/{F.format(s)}")
            stats[s] = (df.height, leak_q, leak_r)
        print(f"gene-masked {split}: (n, residual gene hits in question, in reasoning) {stats}")
        # masked eval perturbations, rows aligned with concat(test, val)
        mt = pl.read_parquet(f"{out}/{F.format('test')}")
        mev = pl.concat([mt, pl.read_parquet(f"{out}/{F.format('val')}")])
        nt = mt.height
        for kind in ("nucshuf", "swap"):
            src = pl.concat([pl.read_parquet(f"{KD}/perturbations_full_window/{split}/{kind}/{F.format(s)}") for s in ("test", "val")])
            assert src.height == mev.height and (src["answer"] == mev["answer"]).all()
            df = src.with_columns(mev["question"])
            od = f"{out}/perturbations/{kind}"
            os.makedirs(od, exist_ok=True)
            df[:nt].write_parquet(f"{od}/{F.format('test')}")
            df[nt:].write_parquet(f"{od}/{F.format('val')}")
        # residual text shortcut: exact masked-question -> train-majority label lookup
        tr = pl.read_parquet(f"{out}/{F.format('train')}")
        maj = tr.group_by("question").agg(pl.col("answer").mode().first().alias("pred"))
        j = mev.join(maj, on="question", how="left")
        print(f"gene-masked {split}: masked-question exact lookup acc on eval = {(j['pred'] == j['answer']).mean():.3f} "
              f"(covered {j['pred'].is_not_null().mean():.3f}); distinct masked train questions {tr['question'].n_unique()} / {tr.height}")


if __name__ == "__main__":
    build_full_window_sets()
    build_gene_masked_sets()
