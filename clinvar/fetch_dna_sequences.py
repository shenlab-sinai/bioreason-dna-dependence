#!/usr/bin/env python3
"""fetch_dna_sequences.py

Fetch reference/variant DNA sequence windows for ClinVar SNVs from a GRCh38 FASTA
(GENCODE primary assembly, "chr1"-style contigs). ClinVar is used only as the label source.

clinvar_parsed.tsv's `chrom` column is un-prefixed ("1", "2", ..., "X", "Y", "MT") and is mapped
to "chr1".."chrX", "chrY", "chrM"; unplaced scaffolds ("Un") are skipped.

Window: WINDOW bp (default 4096, as in wanglab/variant_effect_coding) centered on the variant.
reference_sequence is the FASTA slice; variant_sequence is the same slice with the variant
position substituted (ref -> alt). Only SNVs are processed. The FASTA base at `pos` (1-based)
was checked to match `ref` for 500 randomly sampled SNVs across all autosomes and X.

Usage:
  python fetch_dna_sequences.py \\
      --input       outputs/clinvar_labels/clinvar_parsed.tsv \\
      --output      outputs/clinvar_labels/dna_sequences.tsv \\
      --fasta       <GRCh38.primary_assembly.genome.fa> \\
      --fasta_index <writable path>/GRCh38.primary_assembly.genome.fa.fai \\
      --window 4096
"""

import os

BIOREASON_DATA = os.environ.get("BIOREASON_DATA", "data")
BIOREASON_WORK = os.environ.get("BIOREASON_WORK", "work")


import argparse
import csv
import os
from collections import defaultdict

import pyfaidx

VALID_BASES = set("ACGT")

# Autosomes + X/Y/M — "Un" (unplaced scaffolds) skipped, see module docstring.
CONTIGS_IN_ORDER = [f"chr{i}" for i in range(1, 23)] + ["chrX", "chrY", "chrM"]


def chrom_to_contig(chrom: str) -> str:
    if chrom == "MT":
        return "chrM"
    return "chr" + chrom


def process(args):
    out_dir = os.path.dirname(args.output)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    index_dir = os.path.dirname(args.fasta_index)
    if index_dir:
        os.makedirs(index_dir, exist_ok=True)

    print(f"Opening FASTA {args.fasta} with index {args.fasta_index} ...")
    fa = pyfaidx.Fasta(args.fasta, indexname=args.fasta_index, build_index=True, rebuild=False)

    print(f"Reading {args.input} ...")
    with open(args.input, newline="") as fin:
        reader = csv.DictReader(fin, delimiter="\t")
        all_rows = list(reader)
    print(f"  {len(all_rows):,} total rows")

    half = args.window // 2

    # Group SNV rows by contig so each chromosome's sequence is read from disk once
    # (random per-row seeks over a 3 GB FASTA are slow on a network filesystem).
    rows_by_contig = defaultdict(list)
    n_total = len(all_rows)
    n_snv = 0
    n_skip_un = 0
    for row in all_rows:
        if row["variant_type"] != "single nucleotide variant":
            continue
        ref, alt = row["ref"], row["alt"]
        if len(ref) != 1 or len(alt) != 1 or ref.upper() not in VALID_BASES or alt.upper() not in VALID_BASES:
            continue
        n_snv += 1
        chrom = row["chrom"]
        if chrom == "Un":
            n_skip_un += 1
            continue
        rows_by_contig[chrom_to_contig(chrom)].append(row)

    out_cols = ["variation_id", "reference_sequence", "variant_sequence"]
    n_written = 0
    n_skip_bounds = 0
    n_skip_ref_mismatch = 0
    n_skip_contig_missing = 0

    with open(args.output, "w", newline="") as fout:
        writer = csv.DictWriter(fout, fieldnames=out_cols, delimiter="\t")
        writer.writeheader()

        for contig in CONTIGS_IN_ORDER:
            rows = rows_by_contig.get(contig, [])
            if not rows:
                continue
            if contig not in fa:
                n_skip_contig_missing += len(rows)
                continue

            print(f"  {contig}: {len(rows):,} SNVs, loading full sequence into memory ...", end=" ", flush=True)
            contig_seq = str(fa[contig])  # single sequential read, whole chromosome
            contig_len = len(contig_seq)
            print(f"{contig_len:,} bp", flush=True)

            for row in rows:
                pos = int(row["pos"])
                start = pos - 1 - half  # 0-based
                end = start + args.window
                if start < 0 or end > contig_len:
                    n_skip_bounds += 1
                    continue

                ref_seq = contig_seq[start:end].upper()
                ref = row["ref"].upper()
                if ref_seq[half] != ref:
                    n_skip_ref_mismatch += 1
                    continue

                var_seq = ref_seq[:half] + row["alt"].upper() + ref_seq[half + 1:]

                writer.writerow({
                    "variation_id": row["variation_id"],
                    "reference_sequence": ref_seq,
                    "variant_sequence": var_seq,
                })
                n_written += 1

            # Free the chromosome string before loading the next one.
            del contig_seq

    # Any remaining contigs in rows_by_contig not in CONTIGS_IN_ORDER (shouldn't happen)
    stray = set(rows_by_contig) - set(CONTIGS_IN_ORDER)
    if stray:
        print(f"  WARNING: rows on unexpected contigs, skipped: {stray}")

    print("Done.")
    print(f"  total rows read:        {n_total:,}")
    print(f"  SNV rows (1bp ref/alt): {n_snv:,}")
    print(f"  skipped (Un contig):    {n_skip_un:,}")
    print(f"  skipped (contig missing in FASTA): {n_skip_contig_missing:,}")
    print(f"  skipped (window off contig bounds): {n_skip_bounds:,}")
    print(f"  skipped (ref base mismatch):        {n_skip_ref_mismatch:,}")
    print(f"  written: {n_written:,} -> {args.output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="clinvar_parsed.tsv")
    parser.add_argument("--output", required=True, help="dna_sequences.tsv output path")
    parser.add_argument(
        "--fasta",
        default=f"{BIOREASON_DATA}/reference/GRCh38.primary_assembly.genome.fa",
        help="GRCh38 reference FASTA (chr-prefixed contigs)",
    )
    parser.add_argument(
        "--fasta_index",
        default=f"{BIOREASON_WORK}/cache/reference_genome/GRCh38.primary_assembly.genome.fa.fai",
        help="Writable path for the .fai index (we lack write access to the FASTA's own directory)",
    )
    parser.add_argument("--window", type=int, default=4096, help="Total window size in bp, centered on the variant")
    args = parser.parse_args()
    process(args)


if __name__ == "__main__":
    main()
