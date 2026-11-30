#!/usr/bin/env python3
"""
Parse ClinVar variant_summary.txt into a clean, label-normalized TSV.

Label scheme:
  P        - Pathogenic
  LP       - Likely pathogenic  (includes Pathogenic/Likely pathogenic)
  VUS      - Uncertain significance
  LB       - Likely benign      (includes Benign/Likely benign)
  B        - Benign
  CONFLICT - Conflicting interpretations (written only with --include_conflict)

Excluded entirely: drug response, risk factor, association, protective,
not provided, not classified, other.

Usage:
  # Download from NCBI and parse (min 1 review star, germline, GRCh38):
  python parse_clinvar.py --output clinvar_parsed.tsv

  # Use a pre-downloaded file:
  python parse_clinvar.py --input /path/to/variant_summary.txt.gz --output clinvar_parsed.tsv

  # Also write conflict rows (held-out eval set):
  python parse_clinvar.py --output clinvar_parsed.tsv --conflict_output clinvar_conflict.tsv

  # Stricter: require ≥2 stars (multiple submitters, no conflicts):
  python parse_clinvar.py --output clinvar_parsed.tsv --min_stars 2
"""

import argparse
import csv
import gzip
import sys
import urllib.request
from pathlib import Path
from typing import Optional

CLINVAR_FTP = (
    "https://ftp.ncbi.nlm.nih.gov/pub/clinvar/tab_delimited/variant_summary.txt.gz"
)

# Lowercase → canonical label.
# For "/" combos we take the less certain half (LP over P; LB over B).
_SIG_MAP: dict[str, str] = {
    "pathogenic": "P",
    "likely pathogenic": "LP",
    "pathogenic/likely pathogenic": "LP",
    "uncertain significance": "VUS",
    "likely benign": "LB",
    "benign": "B",
    "benign/likely benign": "LB",
    "conflicting interpretations of pathogenicity": "CONFLICT",
    "conflicting classifications of pathogenicity": "CONFLICT",
}

# If a semicolon-separated component matches any of these, the whole row is excluded.
_EXCLUDE: frozenset[str] = frozenset(
    [
        "drug response",
        "risk factor",
        "association",
        "protective",
        "not provided",
        "not classified",
        "other",
        "affects",
        "confers sensitivity",
        "uncertain risk allele",
    ]
)

_REVIEW_STARS: dict[str, int] = {
    "no assertion provided": 0,
    "no assertion criteria provided": 0,
    "criteria provided, single submitter": 1,
    "criteria provided, conflicting interpretations": 1,
    "criteria provided, conflicting classifications": 1,
    "criteria provided, multiple submitters, no conflicts": 2,
    "reviewed by expert panel": 3,
    "practice guideline": 4,
}

OUTPUT_COLS = [
    "variation_id",
    "chrom",
    "pos",
    "ref",
    "alt",
    "gene_symbol",
    "gene_id",
    "variant_type",
    "label",
    "review_stars",
    "num_submitters",
    "last_evaluated",
    "phenotype_list",
    "rs_id",
    "clinical_significance_raw",
    "review_status_raw",
]


def normalize_label(sig: str) -> Optional[str]:
    """
    Map a ClinicalSignificance string to P/LP/VUS/LB/B/CONFLICT, or None to exclude.

    ClinVar uses several compound forms:
      "Pathogenic/Likely pathogenic"  → single "/" merges two adjacent categories
      "Pathogenic; risk factor"        → ";" separates a pathogenicity call from a type tag
    """
    sig = sig.strip()
    lower = sig.lower()

    # Fast path: exact match
    if lower in _SIG_MAP:
        return _SIG_MAP[lower]

    # Semicolon-separated: "Pathogenic; risk factor", "Uncertain significance; other"
    parts = [p.strip() for p in lower.split(";")]

    # If every part is an exclude term, drop the row.
    if all(p in _EXCLUDE for p in parts):
        return None

    # If any part is a pure exclude term and there is no pathogenicity part, drop.
    has_patho = any(p in _SIG_MAP for p in parts)
    has_exclude = any(p in _EXCLUDE for p in parts)

    if has_exclude and not has_patho:
        return None

    # Collect pathogenicity labels found in parts.
    found: list[str] = [_SIG_MAP[p] for p in parts if p in _SIG_MAP]
    if not found:
        return None

    # Among found labels return the most uncertain (CONFLICT > VUS > LP > P > LB > B).
    for label in ("CONFLICT", "VUS", "LP", "P", "LB", "B"):
        if label in found:
            return label

    return None


def review_stars(status: str) -> int:
    return _REVIEW_STARS.get(status.strip().lower(), 0)


def download(dest: Path) -> None:
    print(f"Downloading {CLINVAR_FTP} → {dest}", file=sys.stderr)
    urllib.request.urlretrieve(CLINVAR_FTP, dest)
    print("Download complete.", file=sys.stderr)


def parse(
    src: Path,
    out_tsv: Path,
    conflict_tsv: Optional[Path],
    min_stars: int,
) -> dict:
    counts = {
        k: 0 for k in ["P", "LP", "VUS", "LB", "B", "CONFLICT", "SKIP"]
    }

    opener = gzip.open if src.suffix == ".gz" else open

    conflict_fh = None
    conflict_writer = None

    try:
        with (
            opener(src, "rt", encoding="utf-8") as fh,
            open(out_tsv, "w", newline="") as main_fh,
        ):
            main_writer = csv.DictWriter(
                main_fh, fieldnames=OUTPUT_COLS, delimiter="\t"
            )
            main_writer.writeheader()

            if conflict_tsv is not None:
                conflict_tsv.parent.mkdir(parents=True, exist_ok=True)
                conflict_fh = open(conflict_tsv, "w", newline="")
                conflict_writer = csv.DictWriter(
                    conflict_fh, fieldnames=OUTPUT_COLS, delimiter="\t"
                )
                conflict_writer.writeheader()

            reader = csv.DictReader(fh, delimiter="\t")

            for i, row in enumerate(reader):
                if i % 200_000 == 0 and i > 0:
                    print(f"  {i:,} rows processed …", file=sys.stderr)

                # --- hard filters ---
                if row.get("Assembly", "") != "GRCh38":
                    continue

                origin = row.get("OriginSimple", "").lower()
                if origin not in ("germline", "unknown", ""):
                    continue

                ref = row.get("ReferenceAlleleVCF", "").strip()
                alt = row.get("AlternateAlleleVCF", "").strip()
                if ref.lower() in ("na", "") or alt.lower() in ("na", ""):
                    continue

                stars = review_stars(row.get("ReviewStatus", ""))
                if stars < min_stars:
                    counts["SKIP"] += 1
                    continue

                label = normalize_label(row.get("ClinicalSignificance", ""))
                if label is None:
                    counts["SKIP"] += 1
                    continue

                counts[label] += 1

                out_row = {
                    "variation_id": row.get("VariationID", ""),
                    "chrom": row.get("Chromosome", ""),
                    "pos": row.get("PositionVCF", ""),
                    "ref": ref,
                    "alt": alt,
                    "gene_symbol": row.get("GeneSymbol", ""),
                    "gene_id": row.get("GeneID", ""),
                    "variant_type": row.get("Type", ""),
                    "label": label,
                    "review_stars": stars,
                    "num_submitters": row.get("NumberSubmitters", ""),
                    "last_evaluated": row.get("LastEvaluated", ""),
                    "phenotype_list": row.get("PhenotypeList", ""),
                    "rs_id": row.get("RS# (dbSNP)", ""),
                    "clinical_significance_raw": row.get("ClinicalSignificance", ""),
                    "review_status_raw": row.get("ReviewStatus", ""),
                }

                if label == "CONFLICT":
                    if conflict_writer is not None:
                        conflict_writer.writerow(out_row)
                else:
                    main_writer.writerow(out_row)

    finally:
        if conflict_fh is not None:
            conflict_fh.close()

    return counts


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument(
        "--input",
        type=Path,
        default=None,
        help="Path to variant_summary.txt[.gz]. Downloads from NCBI FTP if omitted.",
    )
    ap.add_argument("--output", type=Path, required=True, help="Main output TSV (P/LP/VUS/LB/B rows).")
    ap.add_argument(
        "--conflict_output",
        type=Path,
        default=None,
        help="Optional: write CONFLICT rows here (held-out eval set).",
    )
    ap.add_argument(
        "--min_stars",
        type=int,
        default=1,
        choices=[0, 1, 2, 3, 4],
        help="Minimum ClinVar review star rating (default: 1 = criteria provided).",
    )
    ap.add_argument(
        "--cache_dir",
        type=Path,
        default=Path("."),
        help="Directory to cache the downloaded variant_summary.txt.gz (default: current dir).",
    )
    args = ap.parse_args()

    src = args.input
    if src is None:
        src = args.cache_dir / "variant_summary.txt.gz"
        if not src.exists():
            args.cache_dir.mkdir(parents=True, exist_ok=True)
            download(src)
        else:
            print(f"Using cached {src}", file=sys.stderr)

    args.output.parent.mkdir(parents=True, exist_ok=True)

    print(f"Parsing {src} (min_stars={args.min_stars}) …", file=sys.stderr)
    counts = parse(src, args.output, args.conflict_output, args.min_stars)

    print("\nLabel counts:", file=sys.stderr)
    total = 0
    for label in ("P", "LP", "VUS", "LB", "B"):
        print(f"  {label:<10s}: {counts[label]:>8,}", file=sys.stderr)
        total += counts[label]
    print(f"  {'CONFLICT':<10s}: {counts['CONFLICT']:>8,}  {'(written to conflict_output)' if args.conflict_output else '(not written — pass --conflict_output)'}", file=sys.stderr)
    print(f"  {'SKIP':<10s}: {counts['SKIP']:>8,}", file=sys.stderr)
    print(f"  {'TOTAL':<10s}: {total:>8,}", file=sys.stderr)
    print(f"\nOutput: {args.output}", file=sys.stderr)
    if args.conflict_output:
        print(f"Conflict output: {args.conflict_output}", file=sys.stderr)


if __name__ == "__main__":
    main()
