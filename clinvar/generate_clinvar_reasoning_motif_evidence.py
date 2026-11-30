#!/usr/bin/env python
"""Shared teacher-prompt and trace-filter code for the ClinVar reasoning traces.

generate_clinvar_reasoning_json_evidence.py and generate_clinvar_reasoning_json_evidence_gptoss.py
import this module for:
  - SYSTEM_PROMPT and build_teacher_prompt(): the teacher's instructions and user message. The
    teacher sees the student's prompt text, the true label and the edit type, never the DNA.
  - get_variant_type_description(): the edit type without bases or positions.
  - validate_reasoning(): the rejection filters applied to every generated trace (missing trace
    delimiters, wrong final answer, restating the answer before the final sentence, mentioning
    the supplied label or the instructions, citing evidence absent from the prompt, citing
    literal bases or positions, dismissing the DNA evidence).
  - load_teacher_vllm() / generate_batch(): batched generation with vLLM.

Running this file directly generates traces for the earlier sequence-motif prompt format;
the paper's traces were generated with generate_clinvar_reasoning_json_evidence_gptoss.py.
"""

import os

BIOREASON_WORK = os.environ.get("BIOREASON_WORK", "work")


import json
import argparse
import re
from typing import List, Optional
from pathlib import Path

import pandas as pd


SYSTEM_PROMPT = """You are a clinical genomics expert writing biological reasoning to train a variant pathogenicity classifier.

You will be given, for one real ClinVar variant: the gene symbol, the chromosome, the variant's edit type (given to YOU for background understanding only, see rule 3 -- no literal DNA letters or position), the FULL local DNA sequence motif findings computed directly from the sequence (any splice-site dinucleotide change, CpG change, homopolymer-repeat context, and any transcription-factor binding motif disruption), and the TRUE classification (pathogenic or benign). You are NOT given the molecular consequence, allele frequency, gene constraint scores, SIFT, SpliceAI, or any other external database annotation -- none of that exists for this variant in your input, because the model being trained on this reasoning will not have access to it either. Unlike those excluded fields, the gene, chromosome, and full local motif findings ARE real input the trained model receives too, not teacher-only background -- reason from them accordingly.

Build a genuine multi-hop CAUSAL CHAIN from the evidence to the conclusion, working through the following five steps in order, as one piece of connected flowing prose -- do NOT label the steps, use headers, or write a bulleted/numbered list; the chain should read as reasoning, not a checklist:
  a. The concrete local sequence/motif finding(s) actually given (or their genuine absence).
  b. A mechanistic hypothesis: what that finding structurally implies at the molecular level (e.g. a disrupted transcription-factor binding site altering that factor's occupancy, a lost/gained splice dinucleotide altering splice-site recognition, a CpG change altering a mutation-prone or regulatory site) -- use your own real biological knowledge of the specific TF, motif, or gene named, where you actually have reliable knowledge of it.
  c. The downstream functional consequence that mechanism would plausibly produce (e.g. altered gene expression level, exon skipping or intron retention, altered protein sequence or dosage).
  d. The phenotypic/disease relevance: connect that functional consequence to this gene's known disease association, pathway role, or physiological function, using your real pretrained knowledge of the gene where you have it.
  e. The final classification, stated as the conclusion the chain above leads to -- never as a premise restated partway through.

STRICT RULES -- violating any rule makes the reasoning unusable:
1. You may state the given gene symbol and chromosome, and you may use your own real biological knowledge of the gene, any named transcription factor, and this gene's known disease/pathway associations to build steps (b)-(d) -- integrate that knowledge into the causal chain, don't just name it and move on. Do NOT state or imply a molecular consequence category (missense/nonsense/synonymous/splice/etc.) as if it were given evidence, and do NOT cite a LOEUF value, missense Z score, SIFT call, SpliceAI score, gnomAD allele frequency, or ClinGen validity class -- you were not given any of these specific per-variant database values and must not fabricate them.
2. Explicitly cite the CONCRETE local sequence motif finding(s) given in step (a) -- do not write generic reasoning that could apply to any variant.
3. IMPORTANT -- about the DNA sequence: the model being trained on this reasoning never sees literal DNA letters or positions -- it only ever receives an encoded (embedding) representation of the reference and variant sequence, produced by a separate genomic encoder, and you yourself are only told the variant's edit type (e.g. "a single-nucleotide substitution"), never the actual letters or position. So you cannot and must not state literal nucleotide identities or positions.
   - If the local sequence motif findings are marked "not available" or "no notable local sequence motif changes detected", say so plainly in step (a) and build the rest of the chain from the genuine absence of a notable finding (a real signal in its own right, not something to apologize for).
   - Special case -- no local motif finding AND the true classification is pathogenic: this is common and expected, not a contradiction. Most pathogenic variants are not caught by a local sequence-motif scan at all, since most pathogenic mechanisms act through protein structure, splicing at a distance, or distal regulatory effects a short local window cannot see. In this case, build steps (b)-(d) from the gene's known disease role and general mechanisms of pathogenicity beyond local motif disruption, rather than straining to make the absent local finding look like it supports pathogenicity -- and do NOT restate the given label as your reason for concluding it (rule 5 applies here without exception).
4. If the evidence is genuinely weak or absent for this label, say so honestly rather than overstating certainty -- a real chain can still be built from an honest "no local finding" starting point via steps (b)-(d).
5. Do NOT say "the label says", "I was told", "the true classification is", "the classification is [pathogenic/benign]", or otherwise restate/reference the answer you were given as a premise partway through your reasoning -- derive the conclusion from the chain, and state it exactly once, only in the final Answer line.
6. Keep the thinking to roughly 6-10 sentences of flowing prose (no bullet points, headers, or step labels) -- long enough to genuinely traverse steps (a)-(e), not so long that it pads with repetition.
7. After thinking, your final response content must be exactly: Answer: pathogenic  OR  Answer: benign (matching the given true classification) -- nothing else.
8. Do NOT narrate the writing task itself, these instructions, or the train/test setup (e.g. "the student model", "teacher-only", "the rules say", "I need to mention", "the user provided") -- write biological reasoning about the variant, not commentary about how to write it."""


def get_variant_type_description(ref: str, alt: str) -> str:
    """Describe the variant's edit type only, with no literal bases and no position numbers.
    Showing the teacher literal sequence context made it quote bases and positions in the trace,
    which the filters then reject.
    """
    min_len = min(len(ref), len(alt))
    if len(ref) == len(alt):
        return "a single-nucleotide substitution"
    elif len(alt) < len(ref):
        return f"a small deletion ({len(ref)-len(alt)}bp)"
    else:
        return f"a small insertion ({len(alt)-len(ref)}bp)"


NA = "not available"

# Columns written by fetch_local_motif_features.py -- see that script's docstring.
_MOTIF_COLS = [
    "motif_gt_ag_change", "motif_cpg_change", "motif_repeat_context",
    "motif_tf_disrupted_name", "motif_tf_score_delta", "in_motif_scan",
]
_MOTIF_NEUTRAL = {
    "motif_gt_ag_change": "no splice dinucleotide change",
    "motif_cpg_change": "no CpG dinucleotide change",
    "motif_repeat_context": "not in a homopolymer run",
    "motif_tf_disrupted_name": "no notable motif disruption",
}

def summarize_motif_row(row: dict) -> str:
    """One-sentence teacher-only summary of fetch_local_motif_features.py's
    output for this variant. Returns NA if the variant wasn't scanned (no
    --local_motif_tsv given, or the variant isn't in it yet)."""
    if str(row.get("in_motif_scan")) != "True":
        return NA
    parts = []
    for col in ("motif_gt_ag_change", "motif_cpg_change", "motif_repeat_context"):
        val = row.get(col)
        if val and val != _MOTIF_NEUTRAL[col]:
            parts.append(val)
    tf_name = row.get("motif_tf_disrupted_name")
    if tf_name and tf_name != _MOTIF_NEUTRAL["motif_tf_disrupted_name"]:
        parts.append(f"predicted to disrupt a {tf_name} transcription-factor binding motif "
                      f"(score change {row.get('motif_tf_score_delta')})")
    return "; ".join(parts) if parts else "no notable local sequence motif changes detected"


def build_teacher_prompt(question: str, answer: str, ref_seq: str, var_seq: str) -> str:
    """Build the teacher's user message: the student's prompt text (`question`, which already holds
    all the evidence the student sees), the true label and the edit type.
    """
    variant_type = get_variant_type_description(ref_seq, var_seq)
    return f"""Variant evidence (gene identity, chromosome, and full local sequence motif findings -- exactly as given to the student): {question}

True classification: {answer}

Variant type: {variant_type}, within the local genomic window a separate genomic encoder
processes (see rule 3). You are NOT shown the literal DNA letters or position -- only that
this edit type occurred there.

Build the causal chain (steps a-e), then give the Answer line, per the system prompt rules."""


def load_teacher_vllm(model_name: str, cache_dir: str, dtype: str = "bfloat16",
                       gpu_memory_utilization: float = 0.85, max_model_len: int = 2048):
    # Imported lazily (not at module level) so this module's CPU-only regex constants
    # (_ANSWER_RESTATEMENT_PATTERN, validate_reasoning, etc.) can be imported by small
    # standalone tools like strip_answer_restatement.py without pulling in vLLM/torch/
    # transformers or their thread-pool init on a login node.
    from transformers import AutoTokenizer
    from vllm import LLM
    tokenizer = AutoTokenizer.from_pretrained(model_name, cache_dir=cache_dir)
    llm = LLM(
        model=model_name,
        download_dir=cache_dir,
        dtype=dtype,
        gpu_memory_utilization=gpu_memory_utilization,
        max_model_len=max_model_len,
        # Single GPU, no tensor/pipeline parallelism: run vLLM in eager mode (no torch.compile).
        # Continuous batching still applies, and eager mode avoids the flashinfer.comm import
        # of the compiled allreduce-fusion pass.
        enforce_eager=True,
    )
    return tokenizer, llm


def build_chat_prompt(tokenizer, question: str, answer: str, ref_seq: str, var_seq: str) -> str:
    user_prompt = build_teacher_prompt(question, answer, ref_seq, var_seq)
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def generate_batch(tokenizer, llm, rows: List[dict], max_new_tokens: int = 768,
                    temperature: float = 0.6, top_p: float = 0.95, top_k: int = 20) -> List[Optional[str]]:
    """rows: list of dicts each with question/answer/reference_sequence/variant_sequence.
    Returns one reasoning string (or None on empty/malformed output) per row, same order."""
    from vllm import SamplingParams
    prompts = [
        build_chat_prompt(
            tokenizer, r["question"], r["answer"], r["reference_sequence"], r["variant_sequence"],
        )
        for r in rows
    ]
    sampling_params = SamplingParams(
        max_tokens=max_new_tokens, temperature=temperature, top_p=top_p, top_k=top_k,
    )
    outputs = llm.generate(prompts, sampling_params)
    results = []
    for out in outputs:
        gen_text = out.outputs[0].text.strip()
        if not gen_text:
            results.append(None)
        elif "<think>" in gen_text and "</think>" in gen_text:
            results.append(gen_text)
        else:
            results.append(f"<think>\n{gen_text}\n</think>\n")
    return results



_FORBIDDEN_EVIDENCE_PATTERNS = [
    re.compile(r"\bLOEUF\b", re.I),
    re.compile(r"\bmissense\s+Z\b", re.I),
    re.compile(r"\bSIFT\b", re.I),
    re.compile(r"\bSpliceAI\b", re.I),
    re.compile(r"\bgnomAD\b|\ballele frequency\b", re.I),
    re.compile(r"\bClinGen\b", re.I),
    re.compile(r"\b(missense|nonsense|synonymous|frameshift variant|intronic variant)\b", re.I),
]

_LEAKY_PHRASES = [
    "the label says",
    "i was told",
    "given classification",
    "as stated in the true classification",
]

_ANSWER_RESTATEMENT_PATTERN = re.compile(
    r"\b(true\s+)?(classification|label|answer)\s+is\s+(likely\s+|probably\s+)?(benign|pathogenic)\b"
    r"|\b(is|was|gets?)\s+(\w+\s+){0,2}classified\s+as\s+(likely\s+|probably\s+)?(benign|pathogenic)\b"
    r"|\bknown\s+to\s+be\s+(benign|pathogenic)\b"
    r"|\bgiven\s+as\s+(benign|pathogenic)\b"
    r"|\bis\s+labell?ed\s+(as\s+)?(benign|pathogenic)\b"
    r"|\bclassification\s+being\s+(benign|pathogenic)\b"
    r"|\b(since|because)\b.{0,25}\b(is|are|was)\s+(likely\s+|probably\s+)?(benign|pathogenic)\b"
    r"|\b(this|the)\s+variant\s+(is|was)\s+(\w+\s+){0,2}(likely\s+|probably\s+)?(benign|pathogenic)\b"
    r"|\b(true\s+)?classification\s+is\s+given\b"
    r"|\bthe\s+(given|known)\s+(true\s+)?(benign\s+|pathogenic\s+)?classification\b"
    r"|\b(true\s+)?classification\s+of\s+(benign|pathogenic)\b"
    r"|\b(given|based\s+on|per|align(?:ing|s)?\s+with|according\s+to|consistent\s+with)\b"
    r".{0,20}\bthe\s+(?:given\s+|known\s+|true\s+)*classification\b",
    re.I,
)

# Phrases indicating that the trace dismisses the DNA sequence evidence instead of
# integrating it (rule 3), e.g. "the DNA context is provided but I can't use it" or
# "not used in the reasoning". Such traces are rejected.
_DNA_DISMISSAL_PATTERNS = [
    re.compile(r"can'?t use the exact bases", re.I),
    re.compile(r"(can'?t|cannot|can not)\s+(use|process|read|interpret|access|analyze|see|verify|confirm|mention|state|specify|name|cite|quote|reveal|disclose|give)\b.{0,40}\b(dna|sequence|bases?|nucleotides?|letters?)", re.I),
    re.compile(r"\bwithout\s+(knowing\s+)?(the\s+)?(exact|literal|specific)\s+(sequence|bases?|nucleotides?|letters?)\b.{0,40}\b(rely|relying)\b", re.I),
    # Allows words between "context" and "is provided"
    # (e.g. "sequence context around the variant is provided, but...").
    re.compile(r"\b(dna|sequence) context\b.{0,40}\bis provided\b.{0,60}\b(but|however)\b", re.I),
    re.compile(r"not used in the reasoning", re.I),
    re.compile(r"\b(dna|sequence)\b.{0,60}\bnot\s+(directly\s+|explicitly\s+|actually\s+)?used\s+in\s+the\s+reasoning", re.I),
    re.compile(r"(so\s+)?i'?ll focus on the other evidence", re.I),
]

# Modality-leakage check: the student model never sees literal DNA text, only an
# NT/Evo2 embedding -- a reasoning trace that names specific bases/positions is
# teaching a hallucination the model can't faithfully reproduce (see rule 3).
_LITERAL_SEQUENCE_PATTERNS = [
    re.compile(r"\b[ACGT]\s*(?:→|->|to)\s*[ACGT]\b"),
    re.compile(r"\bposition\s+\d+\b", re.I),
]




_META_COMMENTARY_PATTERN = re.compile(
    r"\bteacher-only\b|\bthe student\b|\bstudent\s+(can'?t|cannot|shouldn'?t|will not|isn'?t|is not)\b"
    r"|\bthe rules\s+(say|says|state|states|mention|mentions)\b"
    r"|\b(according to|per)\s+the\s+rules?\b"
    r"|\brule\s+\d+\s+(says?|states?|mentions?)\b"
    r"|\baccording to\s+rule\s+\d+\b"
    r"|\ballowed under\s+rule\s+\d+\b|\brule\s+\d+'?s\s+(special case|exception)\b"
    r"|\bfollow\s+the\s+rules?\s+strictly\b"
    r"|\bthe user\s+(?:\w+\s+)?(said|says|stated|told|mentioned|provided|gave|emphasized|noted|instructed|clarified)\b"
    r"|\bthe user'?s\s+(instructions?|rules?|note)\s+(says?|states?|mentions?)\b"
    r"|\bthe (reasoning|model)\s+should\b"
    r"|\bI\s+(need|have)\s+to\s+(state|mention|explain|note|say|phrase|write)\b"
    r"|\b(they|the user)\s+(must|should|needs?\s+to|have\s+to)\s+(state|mention|explain|note|say)\b"
    r"|\bthe\s+instructions?\s+say\b"
    r"|\bwithout\s+violating\s+the\s+rules\b"
    r"|\bhow\s+to\s+phrase\s+(that|this)\b",
    re.I,
)




def validate_reasoning(reasoning: str, answer: str) -> Optional[str]:
    """Return a rejection reason string, or None if the trace passes every filter."""
    if "<think>" not in reasoning or "</think>" not in reasoning:
        return "missing <think> tags"
    r_lower = reasoning.lower()
    for phrase in _LEAKY_PHRASES:
        if phrase in r_lower:
            return f"leaky phrase: {phrase!r}"
    think_span = reasoning.split("<think>", 1)[1].split("</think>", 1)[0]
    m = _ANSWER_RESTATEMENT_PATTERN.search(think_span)
    if m:
        return f"answer restated as premise mid-reasoning: {m.group(0)!r}"
    for pat in _FORBIDDEN_EVIDENCE_PATTERNS:
        m2 = pat.search(think_span)
        if m2:
            return f"fabricated evidence not given to the teacher: {m2.group(0)!r}"
    for pat in _LITERAL_SEQUENCE_PATTERNS:
        if pat.search(think_span):
            return f"modality leakage: literal DNA base/position cited ({pat.search(think_span).group(0)!r})"
    for pat in _DNA_DISMISSAL_PATTERNS:
        if pat.search(think_span):
            return f"DNA evidence dismissed instead of integrated ({pat.search(think_span).group(0)!r})"
    m5 = _META_COMMENTARY_PATTERN.search(think_span)
    if m5:
        return f"meta-commentary about the pipeline instead of reasoning about the biology: {m5.group(0)!r}"
    after_think = reasoning.split("</think>", 1)[1].strip().lower()
    expected = answer.strip().lower()
    if expected not in after_think:
        return f"answer line missing/mismatched (expected {expected!r}, got {after_think[:60]!r})"
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input_parquet", default="outputs/clinvar_labels/dna_llm_dataset_gene_holdout/train_motif_evidence_full.parquet",
                     help="Input parquet; defaults to the full-motif prompts written by build_motif_evidence_dataset.py --full_motif_input.")
    ap.add_argument("--output_file", default="outputs/clinvar_labels/reasoning_train_motif_evidence_full.jsonl")
    ap.add_argument("--retry_rejected_from", type=str, default=None,
                     help="Path to a previous run's output jsonl. When set, --input_parquet is "
                          "ignored: every already-accepted row is carried forward into --output_file "
                          "unchanged, and only rows with a non-null rejection_reason (or failed "
                          "generation) are regenerated -- for iterating on prompt fixes without "
                          "re-paying for rows that already passed.")
    ap.add_argument("--max_examples", type=int, default=None,
                     help="Cap on total rows processed (balanced pathogenic/benign subsample). "
                          "Default: None = use every row in input_parquet.")
    ap.add_argument("--chunk_size", type=int, default=2000,
                     help="Rows per vLLM batched generate() call; output is flushed after each "
                          "chunk so a walltime kill can resume from where it left off.")
    ap.add_argument("--model", type=str, default="Qwen/Qwen3-4B")
    ap.add_argument("--cache_dir", type=str, default=f"{BIOREASON_WORK}/cache")
    ap.add_argument("--gpu_memory_utilization", type=float, default=0.85)
    ap.add_argument("--max_model_len", type=int, default=2048)
    ap.add_argument("--max_new_tokens", type=int, default=768,
                     help="Maximum number of generated tokens per trace.")
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--top_p", type=float, default=0.95)
    ap.add_argument("--top_k", type=int, default=20)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    output_path = Path(args.output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if args.retry_rejected_from:
        print(f"Retry mode: loading previous results from {args.retry_rejected_from} ...")
        prev_rows = []
        with open(args.retry_rejected_from) as f:
            for line in f:
                prev_rows.append(json.loads(line))
        accepted = [r for r in prev_rows if not r.get("rejection_reason")]
        rejected = [r for r in prev_rows if r.get("rejection_reason")]
        print(f"Previous run: {len(accepted):,} accepted, {len(rejected):,} rejected/failed.")
        df = pd.DataFrame(rejected)
        if not output_path.exists():
            with open(output_path, "w") as out_f:
                for r in accepted:
                    out_f.write(json.dumps(r) + "\n")
            print(f"Carried forward {len(accepted):,} accepted rows into {output_path}.")
        else:
            print(f"{output_path} already exists -- resuming an in-progress retry "
                  f"(accepted rows assumed already carried forward).")
    else:
        print(f"Loading {args.input_parquet} ...")
        df = pd.read_parquet(args.input_parquet)
        print(f"Loaded {len(df):,} rows.")

        df = df.sample(frac=1.0, random_state=args.seed).reset_index(drop=True)
        if args.max_examples is not None:
            # Balanced subsample: half pathogenic, half benign, shuffled.
            pathogenic = df[df["answer"] == "pathogenic"]
            benign = df[df["answer"] == "benign"]
            n_per_class = args.max_examples // 2
            df = pd.concat([
                pathogenic.head(n_per_class),
                benign.head(args.max_examples - n_per_class),
            ]).sample(frac=1.0, random_state=args.seed).reset_index(drop=True)
        print(f"Processing {len(df):,} rows "
              f"(pathogenic={int((df['answer']=='pathogenic').sum())}, benign={int((df['answer']=='benign').sum())}).")

    df["variation_id"] = df["variation_id"].astype(str)

    existing_ids = set()
    if output_path.exists():
        with open(output_path) as f:
            for line in f:
                try:
                    existing_ids.add(json.loads(line)["variation_id"])
                except Exception:
                    pass
        print(f"Resuming: {len(existing_ids)} examples already processed, will be skipped.")

    df["variation_id"] = df["variation_id"].astype(str)
    df = df[~df["variation_id"].isin(existing_ids)].reset_index(drop=True)
    print(f"{len(df):,} rows remaining to generate.")

    if len(df) == 0:
        print("Nothing to do.")
        return

    print(f"Loading teacher model {args.model} from {args.cache_dir} (vLLM) ...")
    tokenizer, llm = load_teacher_vllm(
        args.model, args.cache_dir,
        gpu_memory_utilization=args.gpu_memory_utilization, max_model_len=args.max_model_len,
    )
    print("Teacher model loaded.")

    n_generated = n_failed = 0
    n_chunks = (len(df) + args.chunk_size - 1) // args.chunk_size

    with open(output_path, "a") as out_f:
        for chunk_i in range(n_chunks):
            start = chunk_i * args.chunk_size
            end = min(start + args.chunk_size, len(df))
            chunk = df.iloc[start:end]
            print(f"\n=== chunk {chunk_i+1}/{n_chunks}: rows {start}-{end} ===", flush=True)

            rows = chunk.to_dict("records")
            reasonings = generate_batch(
                tokenizer, llm, rows,
                max_new_tokens=args.max_new_tokens, temperature=args.temperature,
                top_p=args.top_p, top_k=args.top_k,
            )

            for row, reasoning in zip(rows, reasonings):
                vid = row["variation_id"]
                rejection = validate_reasoning(reasoning, row["answer"]) if reasoning else "generation failed"
                record = {
                    "variation_id": vid,
                    "question": row["question"],
                    "answer": row["answer"],
                    "reference_sequence": row["reference_sequence"],
                    "variant_sequence": row["variant_sequence"],
                    "reasoning": reasoning,
                    "rejection_reason": rejection,
                }
                if rejection:
                    n_failed += 1
                else:
                    n_generated += 1
                out_f.write(json.dumps(record) + "\n")
            out_f.flush()
            print(f"  chunk done. running totals: generated={n_generated} failed/rejected={n_failed}", flush=True)

    print(f"\nDone. generated={n_generated}, failed/rejected={n_failed}")
    print(f"Output: {output_path}")


if __name__ == "__main__":
    main()
