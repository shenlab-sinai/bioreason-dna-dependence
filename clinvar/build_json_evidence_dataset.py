#!/usr/bin/env python
"""build_json_evidence_dataset.py

Build the DNA+evidence prompts. The evidence record is a JSON object (json.dumps(..., indent=2))
followed by the closing question. It holds all 7 local AlphaGenome categories, each with the summary
score, the number of tracks and the top-3 biosample/track hits (from fetch_ag_local_full_biosample.py),
and the local sequence-motif features (from fetch_local_motif_features.py). Every category is always
shown; "not available" means AlphaGenome returned no tracks for that category and variant.

--evidence_mode selects which parts appear in the record (both are always fetched and merged):
    full             -- local_sequence_motif and alphagenome_local_regulatory_prediction (default)
    motif_only       -- local_sequence_motif only
    alphagenome_only -- alphagenome_local_regulatory_prediction only

Usage:
    python3 build_json_evidence_dataset.py --split train
    python3 build_json_evidence_dataset.py --split train --evidence_mode motif_only
    python3 build_json_evidence_dataset.py --split train --evidence_mode alphagenome_only
"""

import os

BIOREASON_WORK = os.environ.get("BIOREASON_WORK", "work")

import argparse
import json

import pandas as pd

from build_motif_evidence_dataset import _MOTIF_NEUTRAL, _NO_TF_DISRUPTION

AG_CATEGORIES = [
    ("atac", "atac_chromatin_accessibility"),
    ("dnase", "dnase_chromatin_accessibility"),
    ("chip_tf", "chip_transcription_factor_binding"),
    ("cage", "cage_transcription_initiation"),
    ("procap", "procap_nascent_transcription"),
    ("chip_histone", "chip_histone_marks"),
    ("splice_junctions_local", "local_splice_junction_usage"),
]

SCRATCH = f"{BIOREASON_WORK}/outputs/clinvar_labels"
GH = f"{SCRATCH}/dna_llm_dataset_gene_holdout"

EVIDENCE_MODE_SUFFIX = {
    "full": "v1",
    "motif_only": "motif_only_v1",
    "alphagenome_only": "alphagenome_only_v1",
}


def load_ag_biosample_jsonl(path: str) -> pd.DataFrame:
    rows = []
    with open(path) as f:
        for line in f:
            d = json.loads(line)
            if not d.get("ok"):
                continue
            row = {"variation_id": str(d["variation_id"])}
            for key, _ in AG_CATEGORIES:
                row[f"ag_{key}_median_absq"] = d.get(f"ag_{key}_median_absq")
                row[f"ag_{key}_n"] = d.get(f"ag_{key}_n")
                row[f"ag_{key}_top"] = d.get(f"ag_{key}_top") or []
            rows.append(row)
    return pd.DataFrame(rows)


def load_motif(local_motif_tsv: str) -> pd.DataFrame:
    motif = pd.read_csv(local_motif_tsv, sep="\t")
    motif["variation_id"] = motif["variation_id"].astype(str)
    return motif


def render_motif_json(row) -> dict:
    if str(row.get("in_motif_scan")) != "True":
        return "not available"
    gt_ag = row.get("motif_gt_ag_change") or _MOTIF_NEUTRAL["motif_gt_ag_change"]
    cpg = row.get("motif_cpg_change") or _MOTIF_NEUTRAL["motif_cpg_change"]
    repeat = row.get("motif_repeat_context") or _MOTIF_NEUTRAL["motif_repeat_context"]
    tf_name = row.get("motif_tf_disrupted_name")
    if pd.notna(tf_name) and tf_name and tf_name != _NO_TF_DISRUPTION:
        tf_disruption = {
            "transcription_factor": str(tf_name),
            "binding_score_change": round(float(row.get("motif_tf_score_delta")), 3)
            if pd.notna(row.get("motif_tf_score_delta")) else None,
        }
    else:
        tf_disruption = None
    return {
        "splice_site_gt_ag_dinucleotide_change": gt_ag,
        "cpg_dinucleotide_change": cpg,
        "homopolymer_repeat_context": repeat,
        "transcription_factor_binding_disruption": tf_disruption,
    }


def render_ag_category_json(row, key: str) -> dict:
    n = row.get(f"ag_{key}_n")
    median = row.get(f"ag_{key}_median_absq")
    if n is None or pd.isna(n) or int(n) == 0 or median is None or pd.isna(median):
        return "not available"
    top = row.get(f"ag_{key}_top") or []
    return {
        "summary_percentile": round(float(median), 4),
        "n_tracks_scored": int(n),
        "top_affected_biosamples": [
            {
                "biosample": t.get("biosample") or "unspecified",
                "assay_track": t.get("track") or "unspecified",
                "percentile_score": round(float(t["quantile_score"]), 4) if t.get("quantile_score") is not None else None,
            }
            for t in top
        ],
    }


def render_question_json(row, evidence_mode: str = "full") -> str:
    gene = row["gene_symbol"] if pd.notna(row.get("gene_symbol")) and row.get("gene_symbol") else "unknown"
    chrom = row["chrom"] if pd.notna(row.get("chrom")) and row.get("chrom") else "unknown"

    payload = {"gene": str(gene), "chromosome": str(chrom)}
    if evidence_mode in ("full", "motif_only"):
        payload["local_sequence_motif"] = render_motif_json(row)
    if evidence_mode in ("full", "alphagenome_only"):
        payload["alphagenome_local_regulatory_prediction"] = {
            "scale": "0.0-1.0 percentile score relative to other ClinVar variants scored the same way; "
                     "higher = larger predicted local effect at that assay/track near this variant.",
            **{label: render_ag_category_json(row, key) for key, label in AG_CATEGORIES},
        }
    return (
        json.dumps(payload, indent=2)
        + "\n\nBased on the evidence above, determine whether this variant is pathogenic or benign."
    )


def build_split(split_name: str, local_motif_tsv: str, split_tsv: str, evidence_mode: str = "full"):
    seq_path = f"{GH}/{split_name}_motif_evidence_full.parquet"
    ag_path = f"{SCRATCH}/ag_local_full_biosample_{split_name}.jsonl"

    seq_df = pd.read_parquet(seq_path)
    seq_df["variation_id"] = seq_df["variation_id"].astype(str)
    print(f"[{split_name}] {len(seq_df):,} rows in {seq_path}")

    motif = load_motif(local_motif_tsv)
    split_meta = pd.read_csv(split_tsv, sep="\t", low_memory=False)
    split_meta["variation_id"] = split_meta["variation_id"].astype(str)
    split_meta = split_meta.drop_duplicates(subset="variation_id", keep="first")

    ag = load_ag_biosample_jsonl(ag_path)
    print(f"[{split_name}] {len(ag):,} rows with AlphaGenome biosample data in {ag_path}")

    df = seq_df.merge(motif, on="variation_id", how="left")
    df = df.merge(split_meta[["variation_id", "gene_symbol", "chrom"]], on="variation_id", how="left")
    df = df.merge(ag, on="variation_id", how="left")

    n_missing_ag = df["ag_atac_n"].isna().sum() if "ag_atac_n" in df.columns else len(df)
    if n_missing_ag and evidence_mode != "motif_only":
        print(f"[{split_name}]  WARNING: {n_missing_ag:,}/{len(df):,} rows missing AlphaGenome data "
              f"(fetch not finished yet, or fetch errors) -- these rows will show 'not available' for all 7 categories.")

    df["question"] = df.apply(render_question_json, axis=1, evidence_mode=evidence_mode)

    out_path = f"{GH}/{split_name}_motif_evidence_json_{EVIDENCE_MODE_SUFFIX[evidence_mode]}.parquet"
    keep_cols = ["variation_id", "question", "answer", "reference_sequence", "variant_sequence", "clinvar_raw_label"]
    keep_cols = [c for c in keep_cols if c in df.columns]
    df[keep_cols].to_parquet(out_path, index=False)
    print(f"[{split_name}] Written: {out_path} ({len(df):,} rows)")

    print(f"[{split_name}] Example question:\n{df.iloc[0]['question']}\n")
    return df


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", required=True, choices=["train", "val", "test"])
    ap.add_argument("--evidence_mode", default="full", choices=list(EVIDENCE_MODE_SUFFIX))
    ap.add_argument("--local_motif_tsv", default=f"{SCRATCH}/local_motif_features_gene_holdout.tsv")
    ap.add_argument("--split_tsv_dir", default=f"{SCRATCH}/splits_gene_holdout")
    args = ap.parse_args()

    split_tsv = f"{args.split_tsv_dir}/{args.split}.tsv"
    build_split(args.split, args.local_motif_tsv, split_tsv, evidence_mode=args.evidence_mode)


if __name__ == "__main__":
    main()
