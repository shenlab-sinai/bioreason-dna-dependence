import json
import os
import random
import sys
import torch
from functools import partial
from torch.utils.data import Dataset, DataLoader
from typing import Any, Dict, List, Tuple


def get_format_variant_effect_function(model_name: str) -> Any:
    """
    Get the appropriate format function for a given model name.
    """
    if model_name.lower() == "llm":
        return format_variant_effect_for_llm
    elif model_name.lower() == "dna-llm":
        return format_variant_effect_for_dna_llm
    else:
        raise ValueError(f"Unsupported model name: {model_name}")
    

def get_format_clinvar_variant_effect_function(model_name: str) -> Any:
    """Format function for the ClinVar dataset types (clinvar_independent and the validation path of
    clinvar_independent_reasoning). Unlike get_format_variant_effect_function, model_name="llm" gives a
    text-only model without the DNA input (no DNA content items, no DNA encoder call), rather than
    pasting the raw sequences into the prompt as text.
    """
    if model_name.lower() == "dna-llm":
        return format_variant_effect_for_dna_llm
    elif model_name.lower() == "llm":
        return partial(format_variant_effect_for_dna_llm, include_dna=False)
    else:
        raise ValueError(f"Unsupported model name: {model_name}")


def clean_variant_effect_example(example: Dict[str, Any]) -> Dict[str, Any]:
    """
    Strip to binary label only ("pathogenic" or "benign").
    Used for task4/task5 bioR_tasks training targets and for label-set computation.
    For wanglab/variant_effect_coding eval with disease names use
    clean_variant_effect_full_answer_example instead.
    """
    example['answer'] = example['answer'].split(";")[0].strip().lower()
    return example


def clean_variant_effect_full_answer_example(example: Dict[str, Any]) -> Dict[str, Any]:
    """
    Normalise the full answer (binary label + disease name) without stripping.
    e.g. "Pathogenic; Neuronal ceroid lipofuscinosis 8" -> "pathogenic; neuronal ceroid lipofuscinosis 8"
    Used for wanglab/variant_effect_coding eval to measure disease-name accuracy.
    """
    example['answer'] = example['answer'].strip().lower()
    return example


CANONICAL_VEP_QUESTION = (
    "Based on the reference and variant DNA sequences provided, determine whether "
    "this variant is benign or pathogenic. If pathogenic, name the associated disease."
)


def canonicalize_variant_effect_question(example: Dict[str, Any]) -> Dict[str, Any]:
    """
    Replace variant_effect_coding's templated question with one fixed wording.

    The dataset's question templates are picked based on whether ClinVar gene
    metadata was available, which only happens for pathogenic rows: benign and
    pathogenic questions are drawn from two fully disjoint template sets (0
    overlap), so the template choice alone leaks the label regardless of
    whether the gene symbol itself is masked. A single fixed question removes
    that signal entirely, forcing reliance on the DNA sequences.
    """
    example['question'] = CANONICAL_VEP_QUESTION
    return example


def clean_variant_effect_non_snv_example(example: Dict[str, Any]) -> Dict[str, Any]:
    """
    Clean a variant effect non-SNV example.
    """
    example['answer'] = example['answer'].replace("[", "").replace("]", "").replace("'", "").replace("_", " ").strip()
    return example


def format_variant_effect_for_dna_llm(
    example: Dict[str, Any], is_sft: bool = True, include_dna: bool = True, include_local_window: bool = False
) -> Dict[str, Any]:
    """
    Format a VEP example into the required chat format for DNA-LLM.
    Set is_sft=False for inference (omits the assistant turn).
    Set include_dna=False for a true text-only ablation baseline (no DNA
    encoder invoked): omits the "dna" content items and empties
    dna_sequences so tokenize_dna_sequences returns dna_tokenized=None for
    the whole batch and DNALLMModel.forward skips DNA-embedding injection
    entirely, rather than pasting the raw sequence text (that's what
    format_variant_effect_for_llm below is for, on datasets where the raw
    sequence letters are the point).

    Set include_local_window=True to append two more DNA sequences,
    reference_sequence_local/variant_sequence_local: a short (~256 bp) window centered on
    the variant, in addition to the full context window. No-op unless the example has
    the two _local columns (written by clinvar/fetch_dna_sequences.py --window 256).
    Order matters: content items and dna_sequences must stay in the same relative order
    (DLProcessor.__call__ expands each literal <|dna_pad|> occurrence in the templated
    text, in order, using the next tokenized sequence from the flattened dna_sequences
    list -- see bioreason/models/dl/processing_dl.py).
    """
    dna_sequences: list = []
    if include_dna:
        dna_sequences += [example["reference_sequence"], example["variant_sequence"]]
        if include_local_window:
            dna_sequences += [example["reference_sequence_local"], example["variant_sequence_local"]]

    content = [{"type": "dna", "text": None} for _ in range(len(dna_sequences))] + \
        [{"type": "text", "text": example["question"].strip()}]
    item = {
        "prompt": [
            {
                "role": "user",
                "content": content,
            }
        ],
        "dna_sequences": dna_sequences,
        "answer": example["answer"].strip(),
    }
    # Carried through (when present) so GRPO reward functions can look up per-variant side
    # information; the trainer passes every extra dataset column to the reward functions.
    if "variation_id" in example:
        item["variation_id"] = str(example["variation_id"])
    if is_sft:
        item["prompt"].append({
            "role": "assistant",
            "reasoning_content": f"Answer: {example['answer'].strip()}",
            "content": [{"type": "text", "text": f"Answer: {example['answer'].strip()}"}],
        })
    return item


def get_format_clinvar_reasoning_function(model_name: str) -> Any:
    """Format function for the ClinVar reasoning dataset (training parquet with a "reasoning" column,
    written by clinvar/build_reasoning_dataset.py). model_name="llm" gives a text-only model trained on
    the same traces, answers and question text, without the DNA input.
    """
    if model_name.lower() == "dna-llm":
        return format_clinvar_independent_reasoning_for_dna_llm
    elif model_name.lower() == "llm":
        return partial(format_clinvar_independent_reasoning_for_dna_llm, include_dna=False)
    else:
        raise ValueError(f"Reasoning-augmented clinvar_independent training is only supported for dna-llm or llm, got: {model_name}")


def format_clinvar_independent_reasoning_for_dna_llm(
    example: Dict[str, Any], is_sft: bool = True, include_dna: bool = True, include_local_window: bool = False
) -> Dict[str, Any]:
    """Same schema as format_variant_effect_for_dna_llm, but uses the example's reasoning trace as
    reasoning_content instead of the plain "Answer: X" target, so the model is trained to write a trace
    before answering. Falls back to the plain target when the example has no "reasoning" field
    (validation rows).

    The "reasoning" text must not contain <think>/</think> tags: the chat template
    (bioreason/models/dl/chat_template_dl.py) adds them. build_reasoning_dataset.py strips them.
    """
    dna_sequences: list = []
    if include_dna:
        dna_sequences += [example["reference_sequence"], example["variant_sequence"]]
        if include_local_window:
            dna_sequences += [example["reference_sequence_local"], example["variant_sequence_local"]]

    content = [{"type": "dna", "text": None} for _ in range(len(dna_sequences))] + \
        [{"type": "text", "text": example["question"].strip()}]
    item = {
        "prompt": [
            {
                "role": "user",
                "content": content,
            }
        ],
        "dna_sequences": dna_sequences,
        "answer": example["answer"].strip(),
    }
    if "variation_id" in example:
        item["variation_id"] = str(example["variation_id"])
    if is_sft:
        reasoning = example.get("reasoning")
        reasoning_content = reasoning.strip() if reasoning else f"Answer: {example['answer'].strip()}"
        item["prompt"].append({
            "role": "assistant",
            "reasoning_content": reasoning_content,
            "content": [{"type": "text", "text": f"Answer: {example['answer'].strip()}"}],
        })
    return item


def format_variant_effect_for_llm(example: Dict[str, Any]) -> Dict[str, Any]:
    """
    Format a VEP example into the required chat format for LLM.
    """
    question = f"Reference sequence: {example['reference_sequence']}\nVariant sequence: {example['variant_sequence']}\nQuestion: {example['question']}"
    return {
        "prompt": [
            {
                "role": "user",
                "content": [
                    *({"type": "dna", "text": None} for _ in range(2)),
                    {"type": "text", "text": question.strip()},
                ],
            },
            {
                "role": "assistant",
                "reasoning_content": f"Answer: {example['answer'].strip()}",
                "content": [
                    {"type": "text", "text": f"Answer: {example['answer'].strip()}"},
                ],
            },
        ],
        "dna_sequences": [
            "",
            "",
        ],
        "answer": example["answer"].strip(),
    }