#!/usr/bin/env python3
"""
fetch_local_motif_features.py

Compute local sequence-context/motif features for ClinVar SNVs, purely from the
DNA sequence itself (no external database, no ClinVar-derived signal). These
features form the sequence-motif part of the evidence record of the DNA+evidence
prompt (build_json_evidence_dataset.py).

Reads the already-fetched 4096bp windows from dna_sequences.tsv (variant base
at index WINDOW//2 = 2048, see fetch_dna_sequences.py) and slices a smaller
local flank (default 150bp each side, 301bp total) for motif scanning --
splice/TF motifs are local phenomena, no need for the full 4kb window.

Features computed (ref vs alt diffed at the variant position):
  - motif_gt_ag_change: gain/loss of a canonical GT (donor-like) or AG
    (acceptor-like) dinucleotide overlapping the variant position. This is a
    raw dinucleotide check, NOT a validated splice site (no exon/intron
    annotation available), so it is described as "disrupts/creates a GT/AG
    dinucleotide", not as a splice site.
  - motif_cpg_change: gain/loss of a CG dinucleotide overlapping the variant
    position (mutation-rate/methylation-context relevance).
  - motif_local_gc_ref / motif_local_gc_alt: GC% of the local flank window.
  - motif_repeat_context: homopolymer run length at the variant position in
    the reference sequence (e.g. "5bp run of A").
  - motif_tf_disrupted_name / motif_tf_score_delta: the single JASPAR
    CORE vertebrates motif (scanned both strands) whose PSSM score changes
    most between ref and alt, restricted to motif occurrences whose footprint
    overlaps the variant position. Requires a one-time-cached JASPAR flat
    file (see --jaspar_pfm; fetch once from the login node with internet
    access via jaspar.elixir.no, no network needed inside the job after that).

Output (one row per ClinVar SNV, variation_id-keyed):
  variation_id, motif_gt_ag_change, motif_cpg_change, motif_local_gc_ref,
  motif_local_gc_alt, motif_repeat_context, motif_tf_disrupted_name,
  motif_tf_score_delta, in_motif_scan

Usage:
  python fetch_local_motif_features.py \\
      --input  outputs/clinvar_labels/clinvar_parsed.tsv \\
      --dna_sequences outputs/clinvar_labels/dna_sequences.tsv \\
      --dna_sequences_conflict outputs/clinvar_labels/dna_sequences_conflict.tsv \\
      --output outputs/clinvar_labels/local_motif_features.tsv \\
      --jaspar_pfm <cache_dir>/JASPAR2024_CORE_vertebrates_non-redundant_pfms_jaspar.txt \\
      --variation_ids_file <optional: newline file of variation_ids to restrict to, e.g. a pilot sample>
"""

import argparse
import csv

from Bio import motifs as bio_motifs
from Bio.Seq import Seq

NAN = "NA"
FULL_WINDOW_CENTER = 4096 // 2  # matches fetch_dna_sequences.py's default --window
LOCAL_FLANK_DEFAULT = 150  # each side; 301bp total local window
TF_OCCURRENCE_REL_THRESHOLD = 0.75  # fraction of a motif's max possible PSSM score
# counted as a plausible binding-site "occurrence" -- standard relative-score
# motif-scanning convention (comparable to FIMO/MEME-style relative thresholds).
# Raw PSSM log-odds scores are not comparable across motifs (they depend on matrix
# length and information content), so a site is called by presence/absence relative to
# each motif's own threshold rather than by raw score magnitude.


def _miss():
    return {
        "motif_gt_ag_change": NAN,
        "motif_cpg_change": NAN,
        "motif_local_gc_ref": NAN,
        "motif_local_gc_alt": NAN,
        "motif_repeat_context": NAN,
        "motif_tf_disrupted_name": NAN,
        "motif_tf_score_delta": NAN,
        "in_motif_scan": "False",
    }


def slice_local(seq: str, full_center: int, flank: int):
    """Slice `flank` bp on each side of full_center from a full-window seq,
    returning (local_seq, local_center_index)."""
    start = max(0, full_center - flank)
    end = min(len(seq), full_center + flank + 1)
    return seq[start:end], full_center - start


def gt_ag_change(ref_local: str, alt_local: str, center: int) -> str:
    def has_dinuc(seq, dinuc):
        for start in (center - 1, center):
            if 0 <= start and start + 2 <= len(seq) and seq[start:start + 2] == dinuc:
                return True
        return False

    changes = []
    for dinuc, label in (("GT", "donor-like GT"), ("AG", "acceptor-like AG")):
        ref_has, alt_has = has_dinuc(ref_local, dinuc), has_dinuc(alt_local, dinuc)
        if ref_has and not alt_has:
            changes.append(f"disrupts {label} dinucleotide")
        elif alt_has and not ref_has:
            changes.append(f"creates {label} dinucleotide")
    return "; ".join(changes) if changes else "no splice dinucleotide change"


def cpg_change(ref_local: str, alt_local: str, center: int) -> str:
    def has_cpg(seq):
        for start in (center - 1, center):
            if 0 <= start and start + 2 <= len(seq) and seq[start:start + 2] == "CG":
                return True
        return False

    ref_has, alt_has = has_cpg(ref_local), has_cpg(alt_local)
    if ref_has and not alt_has:
        return "disrupts CpG dinucleotide"
    if alt_has and not ref_has:
        return "creates CpG dinucleotide"
    return "no CpG dinucleotide change"


def gc_content(seq: str) -> float:
    if not seq:
        return 0.0
    gc = sum(1 for b in seq if b in "GC")
    return round(100.0 * gc / len(seq), 1)


def homopolymer_run(ref_local: str, center: int) -> str:
    if not (0 <= center < len(ref_local)):
        return NAN
    base = ref_local[center]
    length = 1
    i = center - 1
    while i >= 0 and ref_local[i] == base:
        length += 1
        i -= 1
    i = center + 1
    while i < len(ref_local) and ref_local[i] == base:
        length += 1
        i += 1
    if length >= 4:
        return f"{length}bp run of {base}"
    return "not in a homopolymer run"


def load_jaspar_pssms(path: str):
    """Parse the cached JASPAR CORE flat file once; returns a list of
    (name, pssm_forward, pssm_reverse, occurrence_threshold) tuples reused
    across all variants. Pseudocounts computed per-motif via Biopython's
    JASPAR-calibrated helper (Bio.motifs.jaspar.calculate_pseudocounts) --
    NOT a flat constant, which produces wildly unstable log-odds scores for
    short/near-deterministic matrices."""
    print(f"Loading JASPAR PFMs from {path} ...")
    pssms = []
    with open(path) as fh:
        for m in bio_motifs.parse(fh, "jaspar"):
            m.pseudocounts = bio_motifs.jaspar.calculate_pseudocounts(m)
            pssm_fwd = m.pssm
            pssm_rev = m.reverse_complement().pssm
            name = m.name or (m.matrix_id or "unknown")
            threshold = TF_OCCURRENCE_REL_THRESHOLD * pssm_fwd.max
            pssms.append((name, pssm_fwd, pssm_rev, threshold))
    print(f"  {len(pssms):,} motifs loaded")
    return pssms


def tf_motif_delta(ref_local: str, alt_local: str, center: int, pssms) -> tuple:
    """Scan every cached PSSM (both strands) over ref/alt, restricted to
    positions whose motif footprint overlaps `center`. A "hit" is a position
    scoring >= that motif's own occurrence_threshold (occurrence
    presence/absence, not raw score magnitude -- raw PSSM log-odds scores
    aren't comparable across different motifs). Reports the single motif+
    position with a hit in ref but not alt (disruption) or alt but not ref
    (creation), preferring the strongest original hit (highest ref score)
    among any that flip. Returns (None, 0.0) if nothing flips."""
    ref_seq = Seq(ref_local)
    alt_seq = Seq(alt_local)
    best_name, best_delta, best_ref_score = None, 0.0, -1e9
    for name, pssm_fwd, pssm_rev, threshold in pssms:
        motif_len = pssm_fwd.length
        if motif_len > len(ref_local):
            continue
        for pssm in (pssm_fwd, pssm_rev):
            try:
                ref_scores = pssm.calculate(ref_seq)
                alt_scores = pssm.calculate(alt_seq)
            except ValueError:
                continue  # sequence too short for this motif / contains ambiguous bases
            # positions (0-indexed start of the motif window) whose footprint
            # [pos, pos+motif_len) overlaps the variant position `center`
            lo = max(0, center - motif_len + 1)
            hi = min(len(ref_scores) - 1, center)
            if lo > hi:
                continue
            for pos in range(lo, hi + 1):
                r, a = float(ref_scores[pos]), float(alt_scores[pos])
                ref_hit, alt_hit = r >= threshold, a >= threshold
                if ref_hit == alt_hit:
                    continue  # no flip -- either both bind or neither does
                # prefer the flip with the strongest original (higher-confidence) hit
                confidence = max(r, a)
                if confidence > best_ref_score:
                    best_ref_score = confidence
                    best_name = name
                    best_delta = round(a - r, 2)
    if best_name is None:
        return None, 0.0
    return best_name, best_delta


def stream_fetch_dna_sequences(dna_sequences_paths, wanted_ids: set) -> dict:
    """Read the wanted variants' DNA windows in a single sequential pass over the TSV
    (memory bounded by len(wanted_ids), not file size)."""
    lookup = {}
    for path in dna_sequences_paths:
        remaining = wanted_ids - set(lookup.keys())
        if not remaining:
            break
        print(f"Streaming {path} for {len(remaining):,} still-wanted variation_ids ...")
        found_this_file = 0
        with open(path) as fh:
            header = fh.readline().rstrip("\n").split("\t")
            assert header == ["variation_id", "reference_sequence", "variant_sequence"], header
            for i, line in enumerate(fh):
                if (i + 1) % 1_000_000 == 0:
                    print(f"  scanned {i+1:,} rows, found {len(lookup):,}/{len(wanted_ids):,} so far ...", flush=True)
                vid, ref_seq, var_seq = line.rstrip("\n").split("\t")
                if vid in remaining:
                    lookup[vid] = (ref_seq, var_seq)
                    found_this_file += 1
                    if found_this_file == len(remaining):
                        break
        print(f"  after {path}: {len(lookup):,}/{len(wanted_ids):,} found")
    return lookup


def process(args):
    with open(args.input, newline="") as fin:
        reader = csv.DictReader(fin, delimiter="\t")
        all_rows = [r for r in reader if r["variant_type"] == "single nucleotide variant"]
    print(f"{len(all_rows):,} SNV rows in {args.input}")

    if args.variation_ids_file:
        with open(args.variation_ids_file) as fh:
            restrict = {line.strip() for line in fh if line.strip()}
        all_rows = [r for r in all_rows if r["variation_id"] in restrict]
        print(f"  restricted to {len(all_rows):,} rows via --variation_ids_file")

    wanted_ids = {r["variation_id"] for r in all_rows}
    dna_paths = [args.dna_sequences] + ([args.dna_sequences_conflict] if args.dna_sequences_conflict else [])
    dna_lookup = stream_fetch_dna_sequences(dna_paths, wanted_ids)

    pssms = load_jaspar_pssms(args.jaspar_pfm)

    out_cols = ["variation_id"] + list(_miss().keys())
    n_written = 0
    n_scanned = 0
    with open(args.output, "w", newline="") as fout:
        writer = csv.DictWriter(fout, fieldnames=out_cols, delimiter="\t")
        writer.writeheader()

        for row in all_rows:
            vid = row["variation_id"]
            n_scanned += 1
            if n_scanned % 5000 == 0:
                print(f"  scanned {n_scanned:,}/{len(all_rows):,} ...", flush=True)

            if vid not in dna_lookup:
                out = {"variation_id": vid, **_miss()}
                writer.writerow(out)
                continue

            ref_full, alt_full = dna_lookup[vid]
            ref_local, center = slice_local(ref_full, FULL_WINDOW_CENTER, args.local_flank)
            alt_local, _ = slice_local(alt_full, FULL_WINDOW_CENTER, args.local_flank)

            tf_name, tf_delta = tf_motif_delta(ref_local, alt_local, center, pssms)

            out = {
                "variation_id": vid,
                "motif_gt_ag_change": gt_ag_change(ref_local, alt_local, center),
                "motif_cpg_change": cpg_change(ref_local, alt_local, center),
                "motif_local_gc_ref": gc_content(ref_local),
                "motif_local_gc_alt": gc_content(alt_local),
                "motif_repeat_context": homopolymer_run(ref_local, center),
                "motif_tf_disrupted_name": tf_name if tf_name else "no notable motif disruption",
                "motif_tf_score_delta": tf_delta if tf_name else 0.0,
                "in_motif_scan": "True",
            }
            writer.writerow(out)
            n_written += 1

    print(f"Done. {n_written:,}/{len(all_rows):,} variants scanned -> {args.output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", required=True, help="clinvar_parsed.tsv")
    parser.add_argument("--dna_sequences", required=True, help="dna_sequences.tsv (4096bp windows)")
    parser.add_argument("--dna_sequences_conflict", default=None, help="dna_sequences_conflict.tsv, optional")
    parser.add_argument("--output", required=True, help="local_motif_features.tsv output path")
    parser.add_argument("--jaspar_pfm", required=True, help="Cached JASPAR CORE flat file (jaspar format)")
    parser.add_argument("--local_flank", type=int, default=LOCAL_FLANK_DEFAULT, help="bp on each side of the variant to scan")
    parser.add_argument("--variation_ids_file", default=None, help="Optional: restrict to these variation_ids (one per line) -- for pilot runs")
    args = parser.parse_args()
    process(args)


if __name__ == "__main__":
    main()
