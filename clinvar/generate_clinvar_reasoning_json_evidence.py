#!/usr/bin/env python
"""Teacher-trace generation for the DNA+evidence (JSON evidence record) prompts.

Reuses the pipeline of generate_clinvar_reasoning_motif_evidence.py (teacher loading, chunked
and resumable generation, validate_reasoning() filters, generate_batch()) and patches two parts:
  - SYSTEM_PROMPT gets one rule for the JSON evidence format: name a biosample only when its
    AlphaGenome category has a summary score of at least 0.9.
  - build_teacher_prompt() appends a "For reference:" line naming the AlphaGenome categories with
    a summary score of at least 0.9 (or stating that there are none), computed from the row's JSON,
    so the teacher does not have to compare decimals itself.

Usage: same CLI as generate_clinvar_reasoning_motif_evidence.py, e.g.
    python3 generate_clinvar_reasoning_json_evidence.py \
        --input_parquet <train_motif_evidence_json_v1.parquet> --output_file <out.jsonl> \
        --max_new_tokens 1280 --max_model_len 6144
"""
import json
import sys

import generate_clinvar_reasoning_motif_evidence as gen

_JSON_EVIDENCE_RULE_BODY = (
    "About the evidence format: what follows is the same real evidence described above "
    "(gene, chromosome, local sequence motif findings), plus a new local functional-genomics "
    "prediction, rendered together as a JSON object rather than a sentence -- read it as "
    "structured data, not something to quote verbatim or reproduce as JSON yourself; your "
    "reasoning must still be flowing prose per rule 6. The `local_sequence_motif` field carries "
    "the exact same local motif findings covered in rules 1-4 (`splice_site_gt_ag_dinucleotide_"
    "change`, `cpg_dinucleotide_change`, `homopolymer_repeat_context`, `transcription_factor_"
    "binding_disruption`, `null` when none was found) -- reason from it identically. The new "
    "`alphagenome_local_regulatory_prediction` field adds AlphaGenome local functional "
    "predictions across 7 categories (chromatin accessibility via ATAC, chromatin accessibility "
    "via DNase, transcription-factor occupancy via ChIP-TF, transcription initiation via CAGE, "
    "nascent transcription via PRO-cap, histone-mark state via ChIP-histone, and local "
    "splice-junction usage), always present for every variant -- this is real, sequence-derived, "
    "student-visible evidence, same status as the local motif finding, integrate it into steps "
    "(b)-(d) accordingly. Each category is either the literal string \"not available\" (AlphaGenome "
    "scored zero tracks for that category/variant -- a genuine absence, treat it exactly like an "
    "absent local motif finding, not something to apologize for) or an object with a "
    "`summary_percentile` (0.0-1.0, the aggregate signal across every scored track in that "
    "category), `n_tracks_scored`, and up to three `top_affected_biosamples`. Do NOT judge "
    "magnitude by eyeballing or mentally comparing the raw `summary_percentile` decimals "
    "yourself -- the evidence above ends with a \"For reference:\" line stating exactly which "
    "categories (if any) clear the near-maximal bar for this variant; treat every category NOT "
    "named there as unremarkable or not available, full stop, regardless of what its raw decimal "
    "looks like. IMPORTANT about `top_affected_biosamples`: these are the three highest-scoring "
    "tracks out of potentially thousands (`n_tracks_scored`) in that category, so their "
    "individual `percentile_score` values will ALWAYS look high by construction, regardless of "
    "whether the category's own `summary_percentile` is itself meaningful -- these three values "
    "are NEVER independent evidence on their own. When a category IS named in the \"For reference:\" "
    "line, you must ground that finding in at least one specific biosample/track name from its "
    "`top_affected_biosamples` (e.g. \"predicted to affect chromatin accessibility in liver\") -- "
    "never describe a near-maximal category only in the abstract (e.g. never write just "
    "\"chromatin accessibility was near-maximal\" with no tissue/cell type named); use the biosample "
    "purely as illustrative tissue/assay color for an already-real finding, not as independent "
    "evidence on its own. When several categories clear the bar together and are synthesized into "
    "one finding per the guidance below, ground that single finding in at least one biosample -- do "
    "not name a biosample per category if you're already synthesizing them. For every OTHER "
    "category (not named in the \"For reference:\" line), do "
    "NOT name any of its top_affected_biosamples under any framing -- not \"more accessible in "
    "tissues such as X\", not \"notable in cell types like Y\", not as a passing aside. For example, "
    "if atac_chromatin_accessibility's summary_percentile is 0.73 and it is not in the \"For "
    "reference:\" line, the correct move is to say only that ATAC accessibility was not "
    "near-maximal (or to say nothing about it at all) -- never write its biosample names (e.g. "
    "\"A549\", \"HepG2\"), because those three tracks were only the top 3 out of possibly thousands "
    "and carry no meaning when the category itself didn't clear the bar. Several categories "
    "(ATAC, DNase, ChIP-TF, CAGE, and PRO-cap) commonly "
    "clear the near-maximal bar together, since they jointly reflect the same underlying biology "
    "-- an open, transcriptionally active regulatory region -- so when several do, synthesize them "
    "into ONE coherent finding rather than restating each category name separately as if "
    "independent. ChIP-histone (chromatin marking, not accessibility/activity) and local "
    "splice-junction usage are each a distinct signal and can be discussed on their own terms. "
    "Never mention the \"For reference:\" line itself, or that any part of your input was "
    "precomputed or provided as an aid -- write about the biology only, exactly as you would for "
    "any other evidence field."
)

_ORIG_RULE_7_ANCHOR = "7. After thinking, your final response content must be exactly:"
_ORIG_RULE_8_ANCHOR = "8. Do NOT narrate the writing task itself,"


def _patch_system_prompt():
    prompt = gen.SYSTEM_PROMPT
    assert _ORIG_RULE_7_ANCHOR in prompt and _ORIG_RULE_8_ANCHOR in prompt, (
        "generate_clinvar_reasoning_motif_evidence.SYSTEM_PROMPT's rule 7/8 text changed -- "
        "update this patch's anchor strings before trusting the patched prompt."
    )
    # Insert the JSON-evidence rule as rule 7 and renumber the next two, so the output-format
    # rule and the don't-narrate rule remain the last two rules the model reads before generating.
    prompt = prompt.replace(
        _ORIG_RULE_7_ANCHOR,
        "7. " + _JSON_EVIDENCE_RULE_BODY + "\n8. After thinking, your final response content must be exactly:",
    )
    prompt = prompt.replace(_ORIG_RULE_8_ANCHOR, "9. Do NOT narrate the writing task itself,")
    gen.SYSTEM_PROMPT = prompt


_QUESTION_SUFFIX = "\n\nBased on the evidence above, determine whether this variant is pathogenic or benign."
_AG_CATEGORY_LABELS = [
    "atac_chromatin_accessibility", "dnase_chromatin_accessibility", "chip_transcription_factor_binding",
    "cage_transcription_initiation", "procap_nascent_transcription", "chip_histone_marks",
    "local_splice_junction_usage",
]
_NEAR_MAXIMAL_THRESHOLD = 0.9


def _compute_notable_categories(question: str):
    """Return the AlphaGenome categories in the row's JSON evidence whose summary_percentile is at least
    _NEAR_MAXIMAL_THRESHOLD, or None if the JSON cannot be parsed (no hint is added for that row).
    """
    payload_str = question[: -len(_QUESTION_SUFFIX)] if question.endswith(_QUESTION_SUFFIX) else question
    try:
        payload = json.loads(payload_str)
    except (ValueError, TypeError):
        return None
    ag = payload.get("alphagenome_local_regulatory_prediction", {})
    notable = []
    for label in _AG_CATEGORY_LABELS:
        val = ag.get(label)
        if isinstance(val, dict) and isinstance(val.get("summary_percentile"), (int, float)) \
                and val["summary_percentile"] >= _NEAR_MAXIMAL_THRESHOLD:
            notable.append(label)
    return notable


def _patch_build_teacher_prompt():
    """Append the "For reference:" line naming the categories that reach the 0.9 summary score, so the
    teacher never has to compare summary_percentile decimals against 0.9 itself.
    """
    _orig_build_teacher_prompt = gen.build_teacher_prompt

    def _wrapped(question, answer, ref_seq, var_seq):
        base_prompt = _orig_build_teacher_prompt(question, answer, ref_seq, var_seq)
        notable = _compute_notable_categories(question)
        if notable is None:
            hint = ("For reference: judge each AlphaGenome category's summary_percentile "
                     "magnitude directly against the 0.9 near-maximal bar described above.")
        elif notable:
            hint = ("For reference: of the 7 AlphaGenome categories above, only the following "
                     f"clear the near-maximal (0.9 or higher summary_percentile) bar for this "
                     f"variant: {', '.join(notable)}. Every other category above is unremarkable "
                     "or not available, regardless of its exact decimal value.")
        else:
            hint = ("For reference: none of the 7 AlphaGenome categories above clear the "
                     "near-maximal (0.9 or higher summary_percentile) bar for this variant -- "
                     "every category above is unremarkable or not available, regardless of its "
                     "exact decimal value.")
        return base_prompt + "\n\n" + hint

    gen.build_teacher_prompt = _wrapped


if __name__ == "__main__":
    _patch_system_prompt()
    _patch_build_teacher_prompt()
    print("=== Patched SYSTEM_PROMPT (JSON-evidence rule inserted as 7, original 7/8 renumbered to 8/9) ===")
    print(gen.SYSTEM_PROMPT[-3600:])
    print("=== Patched build_teacher_prompt() to append a neutrally-worded 'For reference:' hint ===")
    print("=" * 60)
    sys.argv[0] = "generate_clinvar_reasoning_motif_evidence.py"  # cosmetic, for argparse usage lines
    gen.main()
