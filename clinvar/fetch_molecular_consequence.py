#!/usr/bin/env python3
"""
fetch_molecular_consequence.py

Annotate ClinVar variants with molecular consequence from the ClinVar GRCh38 VCF.

The ClinVar VCF encodes each variant's consequence as SO (Sequence Ontology) terms
in the MC INFO field.  Example:
  SO:0001587|nonsense,SO:0001619|non_coding_transcript_variant

The VCF ID column = ClinVar VariationID (direct join, no coordinate matching needed).

Source (public NCBI FTP):
  https://ftp.ncbi.nlm.nih.gov/pub/clinvar/vcf_GRCh38/clinvar.vcf.gz

Input:  clinvar_parsed.tsv  (from parse_clinvar.py)
Output: molecular_consequence.tsv with columns:
  variation_id, most_severe_consequence, most_severe_so_id, is_lof, mc_found

Severity ranking follows VEP's canonical order (lower = more severe).
LoF flag set for: transcript_ablation, splice_acceptor_variant,
  splice_donor_variant, stop_gained, frameshift_variant, stop_lost, start_lost.

Chromosome format:  ClinVar VCF uses bare numbers (1, 2, … X, Y, MT) — no chr prefix.
Requires bcftools ≥1.17 in PATH and internet access.
"""

import argparse
import csv
import multiprocessing
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# ClinVar GRCh38 VCF (public NCBI FTP)
_CLINVAR_VCF = "https://ftp.ncbi.nlm.nih.gov/pub/clinvar/vcf_GRCh38/clinvar.vcf.gz"

# ClinVar VCF uses bare chromosome names (no chr prefix); MT maps to MT
_CHROM_CV_TO_VCF: Dict[str, str] = {str(i): str(i) for i in range(1, 23)}
_CHROM_CV_TO_VCF.update({"X": "X", "Y": "Y", "MT": "MT"})

OUTPUT_COLS = [
    "variation_id",
    "most_severe_consequence",
    "most_severe_so_id",
    "is_lof",
    "mc_found",
]

_NULL = {
    "most_severe_consequence": ".",
    "most_severe_so_id": ".",
    "is_lof": "False",
    "mc_found": "False",
}

# ---------------------------------------------------------------------------
# SO consequence severity ranking (lower index = more severe, as in Ensembl VEP)
# ---------------------------------------------------------------------------
_SO_SEVERITY_ORDER: List[str] = [
    "transcript_ablation",          # SO:0001893
    "splice_acceptor_variant",      # SO:0001574
    "splice_donor_variant",         # SO:0001575
    "stop_gained", "nonsense",      # SO:0001587 (ClinVar uses "nonsense")
    "frameshift_variant",           # SO:0001589
    "stop_lost",                    # SO:0001578
    "start_lost",                   # SO:0002012
    "transcript_amplification",     # SO:0001889
    "inframe_insertion",            # SO:0001821
    "inframe_deletion",             # SO:0001822
    "missense_variant",             # SO:0001583
    "protein_altering_variant",     # SO:0001818
    "splice_region_variant",        # SO:0001630
    "splice_donor_5th_base_variant",
    "splice_donor_region_variant",
    "splice_polypyrimidine_tract_variant",
    "incomplete_terminal_codon_variant",
    "start_retained_variant",
    "stop_retained_variant",
    "synonymous_variant",           # SO:0001819
    "coding_sequence_variant",      # SO:0001580
    "mature_miRNA_variant",
    "5_prime_UTR_variant",          # SO:0001623
    "3_prime_UTR_variant",          # SO:0001624
    "non_coding_transcript_exon_variant",
    "intron_variant",               # SO:0001627
    "NMD_transcript_variant",
    "non_coding_transcript_variant",# SO:0001619
    "upstream_gene_variant",
    "downstream_gene_variant",
    "intergenic_variant",
]
_SEVERITY_RANK: Dict[str, int] = {term: i for i, term in enumerate(_SO_SEVERITY_ORDER)}
# Anything not listed gets a rank just past the last position
_UNRANKED = len(_SO_SEVERITY_ORDER)

_LOF_TERMS = frozenset([
    "transcript_ablation",
    "splice_acceptor_variant",
    "splice_donor_variant",
    "stop_gained", "nonsense",
    "frameshift_variant",
    "stop_lost",
    "start_lost",
])


def _most_severe(mc_field: str) -> Tuple[str, str]:
    """
    Parse the ClinVar MC field and return (most_severe_term, so_id) by VEP rank.

    mc_field: e.g. "SO:0001587|nonsense,SO:0001619|non_coding_transcript_variant"
    Returns: ("nonsense", "SO:0001587")
    """
    if not mc_field or mc_field == ".":
        return ".", "."

    best_rank = _UNRANKED + 1
    best_term = "."
    best_so_id = "."

    for entry in mc_field.split(","):
        entry = entry.strip()
        if "|" not in entry:
            continue
        so_id, term = entry.split("|", 1)
        so_id = so_id.strip()
        term = term.strip()
        rank = _SEVERITY_RANK.get(term, _UNRANKED)
        if rank < best_rank:
            best_rank = rank
            best_term = term
            best_so_id = so_id

    return best_term, best_so_id


# ---------------------------------------------------------------------------
# Per-chromosome bcftools query
# ---------------------------------------------------------------------------

def _query_chrom_worker(
    args: Tuple[str, int, List[Tuple[int, str, str]]]
) -> Tuple[str, Dict[str, dict]]:
    """
    Query ClinVar VCF for one chromosome and return VariationID → MC dict.

    Regions file uses VCF chromosome names (bare numbers, no chr prefix).
    Matching is done by VariationID (VCF ID column), not by coordinate.
    """
    vcf_chrom, max_pos, variants = args
    result: Dict[str, dict] = {}  # variation_id (str) → consequence dict

    if not variants:
        return vcf_chrom, result

    # Build merged regions (1-based, inclusive) for tabix efficiency
    regions: List[Tuple[int, int]] = []
    for pos, ref, alt in variants:
        start = max(1, pos - 2)
        end = pos + max(len(ref), len(alt)) + 2
        regions.append((start, end))

    regions.sort()
    merged: List[List[int]] = []
    for s, e in regions:
        if merged and s <= merged[-1][1] + 1:
            merged[-1][1] = max(merged[-1][1], e)
        else:
            merged.append([s, e])

    with tempfile.NamedTemporaryFile(mode="w", suffix=".regions", delete=False) as fh:
        regions_path = fh.name
        for s, e in merged:
            fh.write(f"{vcf_chrom}\t{s}\t{e}\n")

    try:
        # Extract: CHROM, POS, REF, ALT, ID (=VariationID), MC
        # Retry up to 3 times — NCBI FTP throttles concurrent connections.
        cmd = [
            "bcftools", "query",
            "-R", regions_path,
            "-f", r"%CHROM\t%POS\t%REF\t%ALT\t%ID\t%INFO/MC\n",
            _CLINVAR_VCF,
        ]
        proc = None
        for attempt in range(3):
            if attempt > 0:
                time.sleep(30 * attempt)  # back off: 30s, 60s
                print(f"  [{vcf_chrom}] retry {attempt} …", file=sys.stderr, flush=True)
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=900)
            if proc.returncode == 0:
                break
            print(
                f"  [warn] bcftools attempt {attempt+1} exited {proc.returncode} for {vcf_chrom}: "
                f"{proc.stderr.strip()[:200]}",
                file=sys.stderr, flush=True,
            )

        if proc.returncode != 0:
            print(
                f"  [error] all retries failed for {vcf_chrom}",
                file=sys.stderr, flush=True,
            )

        for line in proc.stdout.splitlines():
            parts = line.strip().split("\t")
            if len(parts) < 6:
                continue
            _chrom, _pos, _ref, _alt, var_id, mc = parts[:6]
            if not var_id or var_id in (".", ""):
                continue

            term, so_id = _most_severe(mc)
            result[var_id] = {
                "most_severe_consequence": term,
                "most_severe_so_id": so_id,
                "is_lof": "True" if term in _LOF_TERMS else "False",
                "mc_found": "True",
            }

    finally:
        Path(regions_path).unlink(missing_ok=True)

    return vcf_chrom, result


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--input", type=Path, required=True,
                    help="clinvar_parsed.tsv from parse_clinvar.py")
    ap.add_argument("--output", type=Path, required=True,
                    help="Output TSV: variation_id + consequence columns")
    ap.add_argument("--workers", type=int, default=4,
                    help="Parallel bcftools workers (one per chromosome). Default: 4.")
    ap.add_argument("--chroms", nargs="*", default=None,
                    help="Restrict to ClinVar chromosome values (e.g. --chroms 1 2 X)")
    args = ap.parse_args()

    # -----------------------------------------------------------------------
    # 1. Load ClinVar variants, group by VCF chromosome
    # -----------------------------------------------------------------------
    print(f"Reading {args.input} …", file=sys.stderr, flush=True)
    all_rows: List[dict] = []
    by_vcf_chrom: Dict[str, List[dict]] = defaultdict(list)

    with open(args.input, newline="") as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        for row in reader:
            cv_chrom = row["chrom"]
            vcf_chrom = _CHROM_CV_TO_VCF.get(cv_chrom, cv_chrom)
            row["_vcf_chrom"] = vcf_chrom
            all_rows.append(row)
            by_vcf_chrom[vcf_chrom].append(row)

    print(f"Loaded {len(all_rows):,} rows across {len(by_vcf_chrom)} chromosomes.",
          file=sys.stderr, flush=True)

    # -----------------------------------------------------------------------
    # 2. Build per-chromosome worker args
    # -----------------------------------------------------------------------
    def _sort_key(c: str) -> Tuple:
        return (0, int(c)) if c.isdigit() else (1, c)

    if args.chroms:
        target_chroms = [_CHROM_CV_TO_VCF.get(c, c) for c in args.chroms]
    else:
        target_chroms = sorted(by_vcf_chrom.keys(), key=_sort_key)

    worker_args: List[Tuple[str, int, List[Tuple[int, str, str]]]] = []
    for vcf_chrom in target_chroms:
        rows = by_vcf_chrom.get(vcf_chrom, [])
        if not rows:
            continue
        variants: List[Tuple[int, str, str]] = []
        max_pos = 0
        for r in rows:
            try:
                pos = int(r["pos"])
            except ValueError:
                continue
            max_pos = max(max_pos, pos)
            variants.append((pos, r["ref"], r["alt"]))
        worker_args.append((vcf_chrom, max_pos, variants))

    # -----------------------------------------------------------------------
    # 3. Query ClinVar VCF in parallel
    # -----------------------------------------------------------------------
    lookup: Dict[str, dict] = {}  # variation_id (str) → consequence dict

    n_workers = min(args.workers, len(worker_args))
    print(f"\nQuerying ClinVar VCF for {len(worker_args)} chromosomes "
          f"with {n_workers} parallel workers …", file=sys.stderr, flush=True)

    ctx = multiprocessing.get_context("fork")
    with ctx.Pool(processes=n_workers) as pool:
        for vcf_chrom, chrom_result in pool.imap_unordered(_query_chrom_worker, worker_args):
            print(f"  [{vcf_chrom}] {len(chrom_result):,} records matched",
                  file=sys.stderr, flush=True)
            lookup.update(chrom_result)

    print(f"Total variants with MC: {len(lookup):,}", file=sys.stderr, flush=True)

    # -----------------------------------------------------------------------
    # 4. Write output
    # -----------------------------------------------------------------------
    args.output.parent.mkdir(parents=True, exist_ok=True)
    found = not_found = 0

    with open(args.output, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=OUTPUT_COLS, delimiter="\t")
        writer.writeheader()
        for row in all_rows:
            var_id = str(row["variation_id"])
            mc = lookup.get(var_id, _NULL)
            out = {"variation_id": row["variation_id"]}
            out.update(mc)
            writer.writerow(out)
            if mc["mc_found"] == "True":
                found += 1
            else:
                not_found += 1

    total = found + not_found
    print(f"\nDone. {total:,} variants written to {args.output}", file=sys.stderr)
    print(f"  MC found    : {found:>8,}  ({found/total*100:.1f}%)", file=sys.stderr)
    print(f"  MC not found: {not_found:>8,}  ({not_found/total*100:.1f}%)", file=sys.stderr)


if __name__ == "__main__":
    main()
