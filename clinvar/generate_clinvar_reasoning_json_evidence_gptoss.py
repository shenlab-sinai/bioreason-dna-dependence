#!/usr/bin/env python
"""Teacher-trace generation with gpt-oss-120b for the DNA+evidence prompts (the traces used in the paper).

Reuses the JSON-evidence SYSTEM_PROMPT and "For reference:" line of
generate_clinvar_reasoning_json_evidence.py, and the chunked, resumable main(), validate_reasoning()
filters and CLI of generate_clinvar_reasoning_motif_evidence.py. Only the model-specific layer differs:

1. Harmony chat format: task instructions go in a "developer" message (gpt-oss reserves "system" for
   its own identity/reasoning-effort block); reasoning effort is passed to
   apply_chat_template(reasoning_effort=...), set by env GPTOSS_REASONING_EFFORT (default "high").
2. Trace source: gpt-oss's `analysis` channel is discarded. The output contract asks for the reasoning
   as flowing prose in the `final` channel followed by an "Answer: X" line; the adapter converts it
   into the "<think>\n{prose}\n</think>\n\nAnswer: X" form that validate_reasoning() expects.
3. Sampling: temperature 1.0, top_p 1.0, no top_k (as recommended for gpt-oss); --max_new_tokens must
   cover the analysis and final channels (use >= 6000).

Usage:
    python3 generate_clinvar_reasoning_json_evidence_gptoss.py \
        --model openai/gpt-oss-120b --input_parquet <train_motif_evidence_json_v1.parquet> \
        --output_file <out.jsonl> --max_new_tokens 8000 --max_model_len 14336 \
        --temperature 1.0 --top_p 1.0
"""
import os
import re
import sys

import generate_clinvar_reasoning_motif_evidence as gen
import generate_clinvar_reasoning_json_evidence as jsonev

_OLD_OUTPUT_RULE = (
    "After thinking, your final response content must be exactly: Answer: pathogenic  OR  "
    "Answer: benign (matching the given true classification) -- nothing else."
)
_NEW_OUTPUT_RULE = (
    "Your final response must be the flowing-prose causal-chain reasoning itself (per rule 6), "
    "then a last line, on its own, that is exactly: Answer: pathogenic  OR  Answer: benign "
    "(matching the given true classification). Write only the reasoning and that line -- no "
    "preamble, headers, or closing remarks."
)

_FINAL_RE = re.compile(r"<\|channel\|>final<\|message\|>(.*?)(?:<\|return\|>|<\|end\|>|$)", re.S)
_ANSWER_LINE_RE = re.compile(r"\n?\s*Answer:\s*(pathogenic|benign)\s*\.?\s*$", re.I)


def _patch_output_contract():
    assert _OLD_OUTPUT_RULE in gen.SYSTEM_PROMPT, "output-format rule text changed; update _OLD_OUTPUT_RULE"
    gen.SYSTEM_PROMPT = gen.SYSTEM_PROMPT.replace(_OLD_OUTPUT_RULE, _NEW_OUTPUT_RULE)


def load_teacher_vllm(model_name, cache_dir, dtype="bfloat16", gpu_memory_utilization=0.85, max_model_len=2048):
    from transformers import AutoTokenizer
    from vllm import LLM
    tokenizer = AutoTokenizer.from_pretrained(model_name, cache_dir=cache_dir)
    # No dtype override: gpt-oss ships MXFP4 MoE weights; vLLM picks the right kernels per GPU.
    llm = LLM(
        model=model_name,
        download_dir=cache_dir,
        gpu_memory_utilization=gpu_memory_utilization,
        max_model_len=max_model_len,
        enforce_eager=os.environ.get("GPTOSS_ENFORCE_EAGER", "1") == "1",
    )
    return tokenizer, llm


def build_chat_prompt(tokenizer, question, answer, ref_seq, var_seq):
    user_prompt = gen.build_teacher_prompt(question, answer, ref_seq, var_seq)
    messages = [
        {"role": "developer", "content": gen.SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]
    return tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True,
        reasoning_effort=os.environ.get("GPTOSS_REASONING_EFFORT", "high"),
    )


def parse_harmony(text):
    """Raw completion (special tokens kept) -> '<think>\\nPROSE\\n</think>\\n\\nAnswer: X' or None
    if there is no complete final-channel message ending in an Answer line."""
    m = _FINAL_RE.search(text)
    if not m:
        return None
    final = m.group(1).strip()
    a = _ANSWER_LINE_RE.search(final)
    if not a:
        return None
    prose = final[: a.start()].strip()
    if not prose:
        return None
    return f"<think>\n{prose}\n</think>\n\nAnswer: {a.group(1).lower()}"


def generate_batch(tokenizer, llm, rows, max_new_tokens=8000, temperature=1.0, top_p=1.0, top_k=-1):
    from vllm import SamplingParams
    prompts = [
        build_chat_prompt(tokenizer, r["question"], r["answer"], r["reference_sequence"], r["variant_sequence"])
        for r in rows
    ]
    sp = SamplingParams(max_tokens=max_new_tokens, temperature=temperature, top_p=top_p, top_k=-1,
                        skip_special_tokens=False)
    outs = llm.generate(prompts, sp)
    return [parse_harmony(o.outputs[0].text) for o in outs]


if __name__ == "__main__":
    jsonev._patch_system_prompt()
    jsonev._patch_build_teacher_prompt()
    _patch_output_contract()
    gen.load_teacher_vllm = load_teacher_vllm
    gen.build_chat_prompt = build_chat_prompt
    gen.generate_batch = generate_batch
    print("=== gpt-oss developer prompt tail ===")
    print(gen.SYSTEM_PROMPT[-900:])
    print("=" * 60)
    sys.argv[0] = "generate_clinvar_reasoning_motif_evidence.py"
    gen.main()
