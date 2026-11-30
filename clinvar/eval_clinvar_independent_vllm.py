#!/usr/bin/env python
"""ClinVar evaluation of a DNA-LLM checkpoint with vLLM.

Generates an answer for every variant of the given test parquet (greedy decoding with
--temperature 0), parses benign/pathogenic from the text after "Answer:", and reports accuracy,
macro-F1 and the confusion matrix. Per-example predictions are written to
<output_dir>/eval_test_<timestamp>.csv. --ablate_dna applies the embedding shuffle; sequence
shuffle, DNA swap and gene-name masking are applied by passing the perturbed parquets written by
probe/build_clinvar_perturbations.py.

Usage:
  python clinvar/eval_clinvar_independent_vllm.py \
      --ckpt_dir <hf_checkpoint_dir> --cache_dir <hf_cache_dir> \
      --val_path <test.parquet> --output_dir <output_dir> \
      --temperature 0 --truncate_dna_per_side 1024 --dna_fusion_mode delta_full
"""

import argparse
import json
import os
import re
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd
from datasets import Dataset
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from tqdm import tqdm
from trl.data_utils import maybe_apply_chat_template

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from bioreason.dataset.utils import truncate_dna
from bioreason.dataset.variant_effect import clean_variant_effect_example, format_variant_effect_for_dna_llm
from bioreason.models.dl.processing_dl import DLProcessor
from bioreason.models.dna_vllm import DNALLMModel

LABELS = ("benign", "pathogenic")


def load_parquet_dataset(
    path: str, truncate_dna_per_side: int, include_dna: bool = True, include_local_window: bool = False
) -> List[Dict[str, Any]]:
    print(f"Loading {path} ...")
    df = pd.read_parquet(path)
    dataset = Dataset.from_pandas(df)
    dataset = dataset.map(clean_variant_effect_example)
    if truncate_dna_per_side > 0:
        dataset = dataset.map(truncate_dna, fn_kwargs={"truncate_dna_per_side": truncate_dna_per_side})
    formatted = [
        format_variant_effect_for_dna_llm(example, include_dna=include_dna, include_local_window=include_local_window)
        for example in dataset
    ]
    # Carry variation_id/label through for post-hoc bookkeeping (not used in the prompt).
    for f, row in zip(formatted, dataset):
        f["variation_id"] = row.get("variation_id")
        f["clinvar_raw_label"] = row.get("clinvar_raw_label")
    print(f"  {len(formatted)} examples")
    return formatted


def initialize_model(
    ckpt_dir: str,
    cache_dir: str,
    text_model_name: str,
    dna_model_name: str,
    max_length_dna: int,
    max_length_text: int,
    gpu_memory_utilization: float,
    max_model_len: int,
    dna_is_evo2: bool,
    dna_embedding_layer: str,
    ablate_dna: str = "none",
    dna_fusion_mode: str = "concat",
) -> DNALLMModel:
    print("Initializing DNA-vLLM model...")
    if ablate_dna != "none":
        print(f"*** DNA ABLATION MODE: {ablate_dna!r} — DNA embeddings will NOT carry real variant signal ***")
    if dna_fusion_mode != "concat":
        print(f"*** DNA FUSION MODE: {dna_fusion_mode!r} ***")
    if not os.path.exists(ckpt_dir):
        raise FileNotFoundError(f"Checkpoint directory not found: {ckpt_dir}")
    model = DNALLMModel(
        ckpt_dir=str(Path(ckpt_dir).expanduser()),
        text_model_name=text_model_name,
        dna_model_name=dna_model_name,
        cache_dir=cache_dir,
        max_length_dna=max_length_dna,
        max_length_text=max_length_text,
        text_model_finetune=False,
        dna_model_finetune=False,
        dna_is_evo2=dna_is_evo2,
        dna_embedding_layer=dna_embedding_layer,
        gpu_memory_utilization=gpu_memory_utilization,
        max_model_len=max_model_len,
        ablate_dna=ablate_dna,
        dna_fusion_mode=dna_fusion_mode,
    )
    print("Model initialized successfully!")
    return model


def extract_predicted_label(generated_text: str) -> Dict[str, Any]:
    # Use the FIRST "Answer:" occurrence, not the last. Some checkpoints never emit an
    # EOS/<|im_end|> token and instead loop "Answer: <label>\n</think>\n\n" until
    # max_new_tokens truncates them mid-loop -- the LAST "Answer:" segment is then often a
    # truncated fragment that matches neither label, while the model's actual (repeated)
    # answer sits at the first occurrence. Taking the first occurrence is a no-op for
    # well-formed single-answer generations.
    predicted_answer = ""
    match = re.search(r"Answer:\s*(.*)", generated_text)
    if match:
        predicted_answer = match.group(1).strip().lower()
    for char in ".,!?\"'":
        predicted_answer = predicted_answer.replace(char, "")

    has_pathogenic = "pathogenic" in predicted_answer
    has_benign = "benign" in predicted_answer
    if has_pathogenic and not has_benign:
        label = "pathogenic"
    elif has_benign and not has_pathogenic:
        label = "benign"
    else:
        label = "unclear"  # both/neither present — degenerate or ambiguous generation
    return {"predicted_answer": predicted_answer, "predicted_label": label}


_UNCLEAR_DUMP_LIMIT = 30
_unclear_dump_count = 0
_WRONG_DUMP_LIMIT = 30
_wrong_dump_count = 0


def evaluate_single_example(
    model: DNALLMModel, processor: DLProcessor, example: Dict[str, Any], generation_kwargs: Dict[str, Any]
) -> Dict[str, Any]:
    prompt_only = {**example, "prompt": [m for m in example["prompt"] if m["role"] != "assistant"]}
    prompts_text = [maybe_apply_chat_template(prompt_only, processor)["prompt"]]
    prepared = processor(
        text=prompts_text,
        batch_dna_sequences=[example["dna_sequences"]],
        return_tensors="pt",
        padding=True,
        padding_side="left",
        add_special_tokens=False,
        max_length_text=model.max_length_text,
        max_length_dna=model.max_length_dna,
        dna_fusion_mode=model.dna_fusion_mode,
    )
    outputs = model.generate(
        input_ids=prepared["input_ids"],
        attention_mask=prepared["attention_mask"],
        dna_tokenized=prepared.get("dna_tokenized"),
        batch_idx_map=prepared.get("batch_idx_map"),
        **generation_kwargs,
    )
    generated_text = outputs[0] if outputs else ""
    parsed = extract_predicted_label(generated_text)

    if parsed["predicted_label"] == "unclear":
        global _unclear_dump_count
        if _unclear_dump_count < _UNCLEAR_DUMP_LIMIT:
            _unclear_dump_count += 1
            print(f"\n=====[UNCLEAR #{_unclear_dump_count} variation_id={example.get('variation_id')}]=====")
            print(f"raw generation ({len(generated_text)} chars):")
            print(generated_text if generated_text else "<EMPTY STRING>")
            print("=" * 40)

    ground_truth = example["answer"].strip().lower()
    for char in ".,!?\"'":
        ground_truth = ground_truth.replace(char, "")

    if parsed["predicted_label"] != "unclear" and parsed["predicted_label"] != ground_truth:
        global _wrong_dump_count
        if _wrong_dump_count < _WRONG_DUMP_LIMIT:
            _wrong_dump_count += 1
            print(f"\n-----[WRONG #{_wrong_dump_count} variation_id={example.get('variation_id')} "
                  f"ground_truth={ground_truth} predicted={parsed['predicted_label']}]-----")
            print(f"raw generation ({len(generated_text)} chars):")
            print(generated_text if generated_text else "<EMPTY STRING>")
            print("-" * 40)

    return {
        "variation_id": example.get("variation_id"),
        "clinvar_raw_label": example.get("clinvar_raw_label"),
        "generated_text": generated_text,
        "predicted_answer": parsed["predicted_answer"],
        "predicted_label": parsed["predicted_label"],
        "ground_truth": ground_truth,
        "is_correct": bool(ground_truth) and ground_truth in parsed["predicted_answer"],
    }


def load_partial_results(partial_path: str) -> List[Dict[str, Any]]:
    """Load rows already completed by an interrupted earlier run of the same split.
    Tolerates a truncated last line.
    """
    results = []
    if not os.path.exists(partial_path):
        return results
    with open(partial_path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                results.append(json.loads(line))
            except json.JSONDecodeError:
                break  # truncated last line from a mid-write kill -- stop here, redo it
    return results


def run_generation(model, processor, examples, generation_kwargs, desc, partial_path: str, checkpoint_every: int = 50):
    """Generate answers, appending each result to partial_path immediately so an interrupted job loses at
    most the example in flight. Resumes from partial_path if it already holds rows; this relies on
    `examples` being in the same order every run (same parquet, no shuffling).
    """
    results = load_partial_results(partial_path)
    n_done = len(results)
    if n_done:
        print(f"  Resuming {desc}: {n_done}/{len(examples)} examples already done (from {partial_path})")
    remaining = examples[n_done:]

    with open(partial_path, "a") as pf:
        for example in tqdm(remaining, desc=desc, initial=n_done, total=len(examples)):
            result = evaluate_single_example(model, processor, example, generation_kwargs)
            results.append(result)
            pf.write(json.dumps(result, default=str) + "\n")
            pf.flush()
            i = len(results)
            if i % checkpoint_every == 0 or i == len(examples):
                n_unclear = sum(1 for r in results if r["predicted_label"] == "unclear")
                clear_so_far = [r for r in results if r["predicted_label"] != "unclear"]
                if clear_so_far:
                    n_correct = sum(1 for r in clear_so_far if r["ground_truth"] == r["predicted_label"])
                    acc_so_far = n_correct / len(clear_so_far)
                else:
                    acc_so_far = float("nan")
                print(
                    f"  {desc} progress: {i}/{len(examples)}  unclear_so_far={n_unclear} "
                    f"({100*n_unclear/i:.1f}%)  acc_so_far={acc_so_far:.4f} (n_clear={len(clear_so_far)})"
                )
    return results


def eval_test_set(results: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Accuracy, macro-F1 and confusion matrix (sklearn) over rows with a parseable predicted label."""
    total = len(results)
    unclear = [r for r in results if r["predicted_label"] == "unclear"]
    clear = [r for r in results if r["predicted_label"] != "unclear"]

    loose_correct = sum(1 for r in results if r["is_correct"])
    loose_accuracy = loose_correct / total if total else 0.0

    metrics: Dict[str, Any] = {
        "total_examples": total,
        "n_unclear_generation": len(unclear),
        "pct_unclear_generation": len(unclear) / total if total else 0.0,
        "loose_substring_accuracy": loose_accuracy,
    }

    if clear:
        y_true = [1 if r["ground_truth"] == "pathogenic" else 0 for r in clear]
        y_pred = [1 if r["predicted_label"] == "pathogenic" else 0 for r in clear]
        acc = accuracy_score(y_true, y_pred)
        macro_f1 = f1_score(y_true, y_pred, average="macro")
        print(f"  [parseable rows n={len(clear)}] acc={acc:.4f}  macro_f1={macro_f1:.4f}")
        metrics.update({
            "n_scored": len(clear),
            "accuracy": float(acc),
            "macro_f1": float(macro_f1),
            "report": classification_report(y_true, y_pred, target_names=list(LABELS)),
            "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
        })
    return metrics


def eval_distribution_only(results: List[Dict[str, Any]], name: str) -> Dict[str, Any]:
    """For sets without a ground truth (VUS/conflicting): report the predicted-label distribution."""
    total = len(results)
    n_path = sum(1 for r in results if r["predicted_label"] == "pathogenic")
    n_ben = sum(1 for r in results if r["predicted_label"] == "benign")
    n_unclear = sum(1 for r in results if r["predicted_label"] == "unclear")
    print(f"  {name}: n={total}  predicted_pathogenic={n_path} ({100*n_path/total:.1f}%)  "
          f"predicted_benign={n_ben} ({100*n_ben/total:.1f}%)  unclear={n_unclear} ({100*n_unclear/total:.1f}%)")
    return {
        "n": total,
        "predicted_pathogenic": n_path,
        "predicted_benign": n_ben,
        "unclear": n_unclear,
        "pct_pathogenic_of_scored": n_path / (n_path + n_ben) if (n_path + n_ben) else None,
    }


def save_results(all_results: Dict[str, List[Dict]], all_metrics: Dict[str, Any], output_dir: str, ablate_dna: str = "none", dna_fusion_mode: str = "concat"):
    os.makedirs(output_dir, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")

    all_metrics = {**all_metrics, "ablate_dna": ablate_dna, "dna_fusion_mode": dna_fusion_mode}

    with open(os.path.join(output_dir, f"eval_results_{ts}.json"), "w") as f:
        json.dump(all_results, f, indent=2, default=str)
    with open(os.path.join(output_dir, f"eval_metrics_{ts}.json"), "w") as f:
        json.dump(all_metrics, f, indent=2, default=str)

    for name, results in all_results.items():
        pd.DataFrame(results).to_csv(os.path.join(output_dir, f"eval_{name}_{ts}.csv"), index=False)

    print("\n" + "=" * 80)
    print("CLINVAR INDEPENDENT-EVIDENCE EVALUATION SUMMARY")
    print(f"DNA ablation: {ablate_dna}")
    print("=" * 80)
    if "test" in all_metrics:
        m = all_metrics["test"]
        print(f"Test set (n={m['total_examples']}, unclear={m['n_unclear_generation']}):")
        print(f"  loose substring accuracy: {m['loose_substring_accuracy']:.4f}")
        if "macro_f1" in m:
            print(f"  binary accuracy: {m['accuracy']:.4f}  macro F1: {m['macro_f1']:.4f}"
                  f"   (XGBoost tabular baseline: acc=0.843, macro_f1=0.787)")
    for name in ("vus", "conflict"):
        if name in all_metrics:
            m = all_metrics[name]
            print(f"{name.upper()} distribution: n={m['n']}  "
                  f"pathogenic={m['predicted_pathogenic']}  benign={m['predicted_benign']}  unclear={m['unclear']}")
    print("=" * 80)
    print(f"Saved to {output_dir}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ckpt_dir", type=str, required=True)
    parser.add_argument("--cache_dir", type=str, required=True)
    parser.add_argument("--dataset_dir", type=str, default="outputs/clinvar_labels/dna_llm_dataset")
    parser.add_argument("--val_path", type=str, default=None,
                         help="Direct path to a val/test parquet, overriding the "
                              "{dataset_dir}/test.parquet convention -- use to guarantee exact "
                              "parity with a training job's --clinvar_independent_val_path. "
                              "When set, only the 'test' split is run (vus/conflict are skipped).")
    parser.add_argument("--output_dir", type=str, default="./eval_clinvar_independent_results")
    parser.add_argument("--text_model_name", type=str, default="Qwen/Qwen3-1.7B")
    parser.add_argument("--dna_model_name", type=str, default="InstaDeepAI/nucleotide-transformer-v2-500m-multi-species")
    parser.add_argument("--max_length_dna", type=int, default=2048)
    parser.add_argument("--max_length_text", type=int, default=1024)
    parser.add_argument("--truncate_dna_per_side", type=int, default=1024)
    parser.add_argument("--temperature", type=float, default=0)
    parser.add_argument("--top_p", type=float, default=0.95)
    parser.add_argument("--max_new_tokens", type=int, default=200)
    parser.add_argument("--gpu_memory_utilization", type=float, default=0.3)
    parser.add_argument("--max_examples", type=int, default=None, help="Cap examples per split (debugging)")
    parser.add_argument("--skip_vus_conflict", action="store_true", help="Only run the test-set eval")
    parser.add_argument(
        "--checkpoint_every", type=int, default=50,
        help="Write incremental progress to output_dir/partial_<split>.jsonl every N examples "
             "(also on every example, appended -- this only controls the printed progress-log "
             "cadence). Rerunning with the same --output_dir after a kill resumes from these files.",
    )
    parser.add_argument("--dna_is_evo2", action="store_true")
    parser.add_argument("--dna_embedding_layer", type=str, default=None)
    parser.add_argument(
        "--ablate_dna", type=str, default="none", choices=["none", "zero", "shuffle"],
        help="Ablation for the injected DNA embeddings: 'none' (real, default), "
             "'zero' (replace with zeros -- removes DNA signal entirely), "
             "'shuffle' (permute embedding vectors across their own token positions -- "
             "keeps embedding-shaped/magnitude signal but destroys position/content). "
             "Run once with 'none' and once with 'zero' on the same test set and compare "
             "accuracy/macro_f1 to test whether the NT embedding is causally contributing.",
    )
    parser.add_argument(
        "--model_type", type=str, default="dna-llm", choices=["llm", "dna-llm"],
        help="'dna-llm' (default): prompts include the DNA content items/embeddings, matching "
             "a checkpoint trained with the DNA encoder. 'llm': omits the DNA content items "
             "entirely (include_dna=False in format_variant_effect_for_dna_llm), matching a "
             "true text-only checkpoint (trained with --model_type llm in train_dna_qwen.py) -- "
             "necessary because such a checkpoint never saw <|dna_pad|> tokens during training, "
             "so evaluating it with real/zeroed/shuffled DNA embeddings injected would be "
             "out-of-distribution rather than a clean baseline. --ablate_dna is a no-op here.",
    )
    parser.add_argument(
        "--include_dna_local_window", action="store_true", default=False,
        help="Also feed the short (~256bp) variant-centered window (reference_sequence_local/"
             "variant_sequence_local columns) as two additional DNA content items -- must match "
             "whether the checkpoint being evaluated was trained with "
             "--include_dna_local_window in train_dna_qwen.py. Requires the eval parquet "
             "(test.parquet etc.) to have been joined with those columns first "
             "(see clinvar/fetch_dna_sequences.py --window 256).",
    )
    parser.add_argument(
        "--dna_fusion_mode", type=str, default="concat", choices=["concat", "delta", "delta_full"],
        help="Must match whatever the checkpoint being evaluated was trained with "
             "(train_dna_qwen.py's --dna_fusion_mode). 'concat' (default): raw reference "
             "+ variant embeddings back-to-back. 'delta': reference + explicit "
             "(variant_raw - reference_raw) difference. 'delta_full': reference + variant "
             "+ explicit difference (three blocks). See DNALLMModel.__init__'s "
             "docstring in bioreason/models/dna_llm.py.",
    )
    args = parser.parse_args()

    print("=" * 80)
    print("DNA-vLLM ClinVar Independent-Evidence Evaluation")
    print(f"Checkpoint: {args.ckpt_dir}")
    print(f"Dataset dir: {args.dataset_dir}")
    print(f"Model type: {args.model_type}")
    print(f"DNA ablation: {args.ablate_dna}")
    print(f"DNA fusion mode: {args.dna_fusion_mode}")
    print("=" * 80)

    os.makedirs(args.output_dir, exist_ok=True)

    if args.val_path:
        splits_to_run = [("test", args.val_path)]
    else:
        splits_to_run = [("test", os.path.join(args.dataset_dir, "test.parquet"))]
        if not args.skip_vus_conflict:
            splits_to_run += [
                ("vus", os.path.join(args.dataset_dir, "vus_eval.parquet")),
                ("conflict", os.path.join(args.dataset_dir, "conflict_eval.parquet")),
            ]

    examples_by_split = {}
    for name, path in splits_to_run:
        if not os.path.exists(path):
            print(f"  {path} not found, skipping {name}")
            continue
        examples = load_parquet_dataset(
            path, args.truncate_dna_per_side,
            include_dna=(args.model_type != "llm"),
            include_local_window=args.include_dna_local_window,
        )
        if args.max_examples:
            examples = examples[: args.max_examples]
        examples_by_split[name] = examples

    model = initialize_model(
        ckpt_dir=args.ckpt_dir, cache_dir=args.cache_dir,
        text_model_name=args.text_model_name, dna_model_name=args.dna_model_name,
        max_length_dna=args.max_length_dna, max_length_text=args.max_length_text,
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_model_len=8192, dna_is_evo2=args.dna_is_evo2, dna_embedding_layer=args.dna_embedding_layer,
        ablate_dna=args.ablate_dna,
        dna_fusion_mode=args.dna_fusion_mode,
    )
    processor = DLProcessor(tokenizer=model.text_tokenizer, dna_tokenizer=model.dna_tokenizer)
    generation_kwargs = {
        "temperature": args.temperature, "top_p": args.top_p,
        "max_new_tokens": args.max_new_tokens, "stop": ["<|im_end|>"],
    }

    all_results, all_metrics = {}, {}
    for name, examples in examples_by_split.items():
        print(f"\nEvaluating {name} ({len(examples)} examples)...")
        partial_path = os.path.join(args.output_dir, f"partial_{name}.jsonl")
        results = run_generation(
            model, processor, examples, generation_kwargs, desc=name,
            partial_path=partial_path, checkpoint_every=args.checkpoint_every,
        )
        all_results[name] = results
        if name == "test":
            all_metrics[name] = eval_test_set(results)
        else:
            all_metrics[name] = eval_distribution_only(results, name)

    save_results(all_results, all_metrics, args.output_dir, ablate_dna=args.ablate_dna, dna_fusion_mode=args.dna_fusion_mode)

    # Final results are in eval_{name}_{ts}.csv/eval_results_{ts}.json; remove the
    # incremental partial files so a later run in this output_dir does not resume from them.
    for name in all_results:
        partial_path = os.path.join(args.output_dir, f"partial_{name}.jsonl")
        if os.path.exists(partial_path):
            os.remove(partial_path)


if __name__ == "__main__":
    main()
