#!/usr/bin/env python3
"""Sequence-motif evidence prompts for the gene-disjoint ClinVar split, and the motif-feature
loading and rendering helpers that build_json_evidence_dataset.py reuses.

Two prompt renderers:
  - render_question_motif_evidence(): gene symbol, chromosome and the disrupted transcription-factor
    motif (name and score change) when the JASPAR scan found one.
  - render_question_motif_evidence_full(): gene symbol, chromosome and the full local-motif summary
    (TF disruption, CpG, homopolymer and GT/AG dinucleotide findings).

Usage:
  python build_motif_evidence_dataset.py \
      --dataset_dir outputs/clinvar_labels/dna_llm_dataset_gene_holdout \
      --splits_dir outputs/clinvar_labels/splits_gene_holdout \
      --local_motif_tsv outputs/clinvar_labels/local_motif_features_gene_holdout.tsv
"""
import argparse
import os

import pandas as pd

OUTPUT_COLS = ["variation_id", "question", "answer", "reference_sequence", "variant_sequence", "clinvar_raw_label"]

_NO_TF_DISRUPTION = "no notable motif disruption"

NO_TF_DISRUPTION_SENTENCE = "No notable transcription-factor binding motif disruption was detected."

_MOTIF_NEUTRAL = {
    "motif_gt_ag_change": "no splice dinucleotide change",
    "motif_cpg_change": "no CpG dinucleotide change",
    "motif_repeat_context": "not in a homopolymer run",
    "motif_tf_disrupted_name": _NO_TF_DISRUPTION,
}


def summarize_full_motif_row(row) -> str:
    """Full local-motif summary (GT/AG splice-dinucleotide change, CpG change,
    homopolymer-repeat context, TF-binding-motif disruption) as ONE sentence --
    mirrors generate_clinvar_reasoning_motif_evidence.py's summarize_motif_row()
    exactly (same neutral-value filtering, same join), but this copy renders text
    the STUDENT sees, not just the teacher."""
    if str(row.get("in_motif_scan")) != "True":
        return "not available"
    parts = []
    for col in ("motif_gt_ag_change", "motif_cpg_change", "motif_repeat_context"):
        val = row.get(col)
        if val and val != _MOTIF_NEUTRAL[col]:
            parts.append(val)
    tf_name = row.get("motif_tf_disrupted_name")
    if pd.notna(tf_name) and tf_name and tf_name != _MOTIF_NEUTRAL["motif_tf_disrupted_name"]:
        parts.append(f"predicted to disrupt a {tf_name} transcription-factor binding motif "
                      f"(score change {row.get('motif_tf_score_delta')})")
    return "; ".join(parts) if parts else "no notable local sequence motif changes detected"


def render_question_motif_evidence_full(row) -> str:
    """Gene, chromosome and the full local-motif summary (TF disruption and CpG/homopolymer/GT-AG
    dinucleotide findings), as prompt text.
    """
    motif_evidence = summarize_full_motif_row(row)
    gene = row["gene_symbol"] if pd.notna(row.get("gene_symbol")) and row.get("gene_symbol") else "unknown"
    chrom = row["chrom"] if pd.notna(row.get("chrom")) and row.get("chrom") else "unknown"
    return (
        f"Gene: {gene}. Chromosome: {chrom}. Local sequence motif findings: {motif_evidence}. "
        "Based on the reference and variant DNA sequences, "
        "determine whether this variant is pathogenic or benign."
    )


def render_question_motif_evidence(row) -> str:
    """Gene, chromosome and the TF-disruption sentence (motif name and score change, when present),
    as prompt text.
    """
    tf_name = row.get("motif_tf_disrupted_name")
    if pd.notna(tf_name) and tf_name and tf_name != _NO_TF_DISRUPTION and str(row.get("in_motif_scan")) == "True":
        motif_evidence = (
            f"predicted to disrupt a {tf_name} transcription-factor binding motif "
            f"(score change {row.get('motif_tf_score_delta')})"
        )
    else:
        motif_evidence = "no notable transcription-factor binding motif disruption detected"

    gene = row["gene_symbol"] if pd.notna(row.get("gene_symbol")) and row.get("gene_symbol") else "unknown"
    chrom = row["chrom"] if pd.notna(row.get("chrom")) and row.get("chrom") else "unknown"

    return (
        f"Gene: {gene}. Chromosome: {chrom}. Local sequence evidence: {motif_evidence}. "
        "Based on the reference and variant DNA sequences, "
        "determine whether this variant is pathogenic or benign."
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset_dir", default="outputs/clinvar_labels/dna_llm_dataset_gene_holdout",
                     help="Directory containing the existing train/val/test.parquet (gene-holdout split)")
    ap.add_argument("--splits_dir", default="outputs/clinvar_labels/splits_gene_holdout",
                     help="Directory containing splits/{train,val,test}.tsv, source of gene_symbol/chrom")
    ap.add_argument("--local_motif_tsv", default="outputs/clinvar_labels/local_motif_features_gene_holdout.tsv",
                     help="Output of fetch_local_motif_features.py -- source of motif_tf_disrupted_name / "
                          "motif_tf_score_delta. Rows not found here get the 'no disruption' sentence.")
    ap.add_argument("--output_dir", default=None,
                     help="Defaults to --dataset_dir; writes {split}_motif_evidence.parquet there")
    ap.add_argument("--full_motif_input", action="store_true", default=False,
                     help="Render the full local-motif summary (TF disruption and CpG/homopolymer/GT-AG dinucleotide findings) with render_question_motif_evidence_full() instead of the TF-only render_question_motif_evidence(). Writes {split}_motif_evidence_full.parquet files.")
    args = ap.parse_args()

    output_dir = args.output_dir or args.dataset_dir
    os.makedirs(output_dir, exist_ok=True)

    print(f"Loading local motif features from {args.local_motif_tsv} ...")
    motif_df = pd.read_csv(args.local_motif_tsv, sep="\t", dtype=str)
    motif_df["variation_id"] = motif_df["variation_id"].astype(str)
    if args.full_motif_input:
        motif_cols = ["variation_id", "motif_gt_ag_change", "motif_cpg_change", "motif_repeat_context",
                      "motif_tf_disrupted_name", "motif_tf_score_delta", "in_motif_scan"]
    else:
        motif_cols = ["variation_id", "motif_tf_disrupted_name", "motif_tf_score_delta", "in_motif_scan"]
    motif_df = motif_df[motif_cols]

    for split_name in ("train", "val", "test"):
        print(f"\n=== {split_name} ===")
        existing_path = os.path.join(args.dataset_dir, f"{split_name}.parquet")
        df = pd.read_parquet(existing_path)
        print(f"  loaded {len(df):,} rows from {existing_path}")

        df["variation_id"] = df["variation_id"].astype(str)
        df = df.merge(motif_df, on="variation_id", how="left")
        n_matched = df["in_motif_scan"].eq("True").sum()
        n_disrupted = ((df["in_motif_scan"] == "True") & (df["motif_tf_disrupted_name"] != _NO_TF_DISRUPTION)).sum()
        print(f"  matched {n_matched:,}/{len(df):,} rows in motif scan, {n_disrupted:,} with a TF disruption")

        split_tsv = pd.read_csv(os.path.join(args.splits_dir, f"{split_name}.tsv"), sep="\t", low_memory=False)
        split_tsv["variation_id"] = split_tsv["variation_id"].astype(str)
        split_tsv = split_tsv.drop_duplicates(subset="variation_id", keep="first")
        df = df.merge(split_tsv[["variation_id", "gene_symbol", "chrom"]], on="variation_id", how="left")

        if args.full_motif_input:
            df["question"] = df.apply(render_question_motif_evidence_full, axis=1)
            out_path = os.path.join(output_dir, f"{split_name}_motif_evidence_full.parquet")
        else:
            df["question"] = df.apply(render_question_motif_evidence, axis=1)
            out_path = os.path.join(output_dir, f"{split_name}_motif_evidence.parquet")

        cols = [c for c in OUTPUT_COLS if c in df.columns]
        df[cols].to_parquet(out_path, index=False)
        print(f"  wrote {len(df):,} rows -> {out_path}")
        print(f"  sample question: {df['question'].iloc[0]}")

    print("\nDone.")


if __name__ == "__main__":
    main()
