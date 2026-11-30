#!/usr/bin/env python
"""
fetch_ag_local_full_biosample.py

AlphaGenome local-evidence fetch for every variant of the gene-disjoint split
(train + val + test, ~65K variants), on a 1 Mb interval centered on the variant.

Covers all 7 local categories (ATAC, DNASE, CHIP_TF, CAGE, PROCAP, CHIP_HISTONE and
locality-filtered SPLICE_JUNCTIONS). AlphaGenome's tidy_scores() output has one row per
track/biosample/output type (~2K-10K rows per variant); for each category this keeps the
median |quantile_score|, the number of tracks scored, and the top-3 biosample/track rows
by |quantile_score| (biosample_name, track_name, signed quantile_score).

Usage (one split at a time, so train/val/test can run as parallel LSF jobs):
    python3 fetch_ag_local_full_biosample.py \
        --motif_parquet outputs/clinvar_labels/dna_llm_dataset_gene_holdout/train_motif_evidence_full.parquet \
        --output outputs/clinvar_labels/ag_local_full_biosample_train.jsonl \
        --n_workers 6
"""
import argparse
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd

CENTERMASK_CATEGORIES = ["ATAC", "DNASE", "CHIP_TF", "CAGE", "PROCAP", "CHIP_HISTONE"]
TOP_K = 3
NA = None


def chrom_to_ag(chrom: str) -> str:
    return "chrM" if chrom == "MT" else f"chr{chrom}"


def _top_k_rows(sub: pd.DataFrame, k: int = TOP_K) -> list:
    sub = sub.reindex(sub["quantile_score"].abs().sort_values(ascending=False).index)
    out = []
    for _, row in sub.head(k).iterrows():
        biosample = row.get("biosample_name")
        track = row.get("track_name")
        out.append({
            "biosample": str(biosample) if pd.notna(biosample) else None,
            "track": str(track) if pd.notna(track) else None,
            "quantile_score": round(float(row["quantile_score"]), 4),
        })
    return out


def summarize_local_with_biosample(tidy_df, variant_pos: int, junction_window: int = 1000) -> dict:
    out = {}
    for cat in CENTERMASK_CATEGORIES:
        key = cat.lower()
        sub = tidy_df[tidy_df["output_type"] == cat]
        if sub.empty:
            out[f"ag_{key}_median_absq"] = NA
            out[f"ag_{key}_n"] = 0
            out[f"ag_{key}_top"] = []
            continue
        out[f"ag_{key}_median_absq"] = float(sub["quantile_score"].abs().median())
        out[f"ag_{key}_n"] = int(len(sub))
        out[f"ag_{key}_top"] = _top_k_rows(sub)

    sj = tidy_df[tidy_df["output_type"] == "SPLICE_JUNCTIONS"]
    if not sj.empty and "junction_Start" in sj.columns and "junction_End" in sj.columns:
        local_sj = sj[
            (sj["junction_Start"].astype(float) >= variant_pos - junction_window)
            & (sj["junction_End"].astype(float) <= variant_pos + junction_window)
        ]
    else:
        local_sj = sj.iloc[0:0]
    if local_sj.empty:
        out["ag_splice_junctions_local_median_absq"] = NA
        out["ag_splice_junctions_local_n"] = 0
        out["ag_splice_junctions_local_top"] = []
    else:
        out["ag_splice_junctions_local_median_absq"] = float(local_sj["quantile_score"].abs().median())
        out["ag_splice_junctions_local_n"] = int(len(local_sj))
        out["ag_splice_junctions_local_top"] = _top_k_rows(local_sj)

    return out


def score_one(model, variant_scorers_mod, genome_mod, chrom, pos, ref, alt, interval_size):
    variant = genome_mod.Variant(
        chromosome=chrom_to_ag(chrom), position=pos, reference_bases=ref, alternate_bases=alt,
    )
    interval = variant.reference_interval.resize(interval_size)
    scores = model.score_variant(
        interval=interval, variant=variant,
        variant_scorers=list(variant_scorers_mod.RECOMMENDED_VARIANT_SCORERS.values()),
    )
    tidy = variant_scorers_mod.tidy_scores(scores)
    if tidy is None or tidy.empty:
        return None
    return summarize_local_with_biosample(tidy, variant_pos=pos)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--motif_parquet", required=True,
                     help="train_motif_evidence_full.parquet / val_.../ test_... -- source of "
                          "the FULL variation_id/answer set for this split (no sampling).")
    ap.add_argument("--universe_tsv",
                     default="outputs/clinvar_labels/clinvar_full_labeled_universe.tsv")
    ap.add_argument("--output", required=True)
    ap.add_argument("--api_key_file", default=os.path.expanduser("~/.alphagenome_key"))
    ap.add_argument("--interval_size", type=int, default=1048576)
    ap.add_argument("--n_workers", type=int, default=6)
    args = ap.parse_args()

    full_df = pd.read_parquet(args.motif_parquet, columns=["variation_id", "answer"])
    full_df["variation_id"] = full_df["variation_id"].astype(str)
    print(f"{len(full_df):,} variants in {args.motif_parquet} (full split, no sampling).")

    universe = pd.read_csv(args.universe_tsv, sep="\t", dtype={"chrom": str},
                            usecols=["variation_id", "chrom", "pos", "ref", "alt", "variant_type"])
    universe["variation_id"] = universe["variation_id"].astype(str)
    full_df = full_df.merge(universe, on="variation_id", how="left")
    n_missing = full_df["chrom"].isna().sum()
    if n_missing:
        print(f"  WARNING: {n_missing} variants not found in {args.universe_tsv} -- dropped.")
        full_df = full_df.dropna(subset=["chrom"])
    n_non_snv = (full_df["variant_type"] != "single nucleotide variant").sum()
    if n_non_snv:
        print(f"  WARNING: {n_non_snv} non-SNV variants -- dropped (AlphaGenome scoring here is SNV-only).")
        full_df = full_df[full_df["variant_type"] == "single nucleotide variant"]
    print(f"{len(full_df):,} variants ready to fetch.")

    done_ids = set()
    if os.path.exists(args.output):
        with open(args.output) as fh:
            for line in fh:
                try:
                    done_ids.add(json.loads(line)["variation_id"])
                except Exception:
                    continue
        print(f"Resuming: {len(done_ids):,} already done in {args.output}")
    todo = [row for _, row in full_df.iterrows() if row["variation_id"] not in done_ids]
    print(f"{len(todo):,} remaining to score.")

    if not todo:
        print("Nothing to do.")
        return

    with open(args.api_key_file) as fh:
        api_key = fh.read().strip()
    from alphagenome.data import genome
    from alphagenome.models import dna_client, variant_scorers
    model = dna_client.create(api_key)

    def _run(row):
        vid = row["variation_id"]
        try:
            summary = score_one(model, variant_scorers, genome, row["chrom"], int(row["pos"]),
                                 row["ref"], row["alt"], args.interval_size)
            if summary is None:
                return {"variation_id": vid, "answer": row["answer"], "ok": False}
            return {"variation_id": vid, "answer": row["answer"], "ok": True, **summary}
        except Exception as e:
            return {"variation_id": vid, "answer": row["answer"], "ok": False, "error": f"{type(e).__name__}: {e}"}

    n_done = n_err = 0
    t0 = time.time()
    with open(args.output, "a") as fout:
        with ThreadPoolExecutor(max_workers=args.n_workers) as pool:
            futures = [pool.submit(_run, row) for row in todo]
            for fut in as_completed(futures):
                result = fut.result()
                fout.write(json.dumps(result) + "\n")
                fout.flush()
                n_done += 1
                if not result.get("ok"):
                    n_err += 1
                if n_done % 200 == 0:
                    elapsed = time.time() - t0
                    print(f"  {n_done:,}/{len(todo):,} done, {n_err} errors, "
                          f"{elapsed/n_done:.2f}s/variant avg (n_workers={args.n_workers})", flush=True)

    print(f"Done. {n_done:,} scored this run ({n_err} errors) -> {args.output}")


if __name__ == "__main__":
    main()
