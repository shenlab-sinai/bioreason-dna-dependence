#!/usr/bin/env python
"""
Evaluation script for DNA-vLLM model on KEGG test set.
Evaluates the vLLM-backed DNA-LLM model performance on biological reasoning tasks.
"""

import os
import sys
import json
import argparse
from typing import Dict, List, Any
from tqdm import tqdm
import pandas as pd
from datetime import datetime
from pathlib import Path

# Add the bioreason package to the path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from bioreason.models.dna_vllm import DNALLMModel
from bioreason.models.dl.processing_dl import DLProcessor
from bioreason.dataset.utils import truncate_dna
from bioreason.dataset.kegg import format_kegg_for_dna_llm, format_kegg_for_llm
from trl.data_utils import maybe_apply_chat_template
from datasets import load_dataset, concatenate_datasets

def load_kegg_test_dataset(
    truncate_dna_per_side: int = 1024, kegg_data_dir: str = None, model_type: str = "dna-llm"
) -> List[Dict[str, Any]]:
    """
    Load the KEGG val and test datasets from local parquet files or HuggingFace.

    Args:
        truncate_dna_per_side: Number of base pairs to truncate from each end of the DNA sequence
        kegg_data_dir: Path to local directory containing parquet files (train/val/test splits)
        model_type: "dna-llm" (DNA sequences go through the DNA encoder, injected as
            <|dna_pad|> embeddings) or "llm" (text-only baseline -- reference/variant
            sequences are inlined as literal text in the question and dna_sequences is
            empty, so the DNA encoder is never invoked; matches how the text-only
            KEGG models are trained).

    Returns:
        List of validation and test examples formatted for DNA-LLM evaluation
    """
    if kegg_data_dir and os.path.isdir(kegg_data_dir):
        print(f"Loading KEGG val and test datasets from local dir: {kegg_data_dir}")
        from datasets import Dataset
        test_df = pd.read_parquet(os.path.join(kegg_data_dir, "test-00000-of-00001.parquet"))
        val_df = pd.read_parquet(os.path.join(kegg_data_dir, "val-00000-of-00001.parquet"))
        test_dataset = Dataset.from_pandas(test_df)
        val_dataset = Dataset.from_pandas(val_df)
    else:
        print("Loading KEGG val and test datasets from HuggingFace...")
        dataset = load_dataset('wanglab/kegg', 'default', revision='9f0ef941a362f0e308e11861ed82c36338e23586')
        test_dataset = dataset['test']
        val_dataset = dataset['val']

    test_val_dataset = concatenate_datasets([test_dataset, val_dataset])
    print(f"Loaded {len(test_val_dataset)} validation and test examples")

    # Truncate
    if truncate_dna_per_side > 0:
        test_val_dataset = test_val_dataset.map(
            truncate_dna, fn_kwargs={"truncate_dna_per_side": truncate_dna_per_side}
        )
    
    # Format examples for DNA-LLM (or the text-only "llm" baseline)
    format_fn = format_kegg_for_llm if model_type == "llm" else format_kegg_for_dna_llm
    formatted_test_val_examples = []
    for example in test_val_dataset:
        formatted_example = format_fn(example, is_sft=False)
        formatted_test_val_examples.append(formatted_example)
    
    print(f"Formatted {len(formatted_test_val_examples)} examples for DNA-LLM evaluation")
    return formatted_test_val_examples

def initialize_model(
    ckpt_dir: str,
    cache_dir: str,
    text_model_name: str = "Qwen/Qwen3-4B",
    dna_model_name: str = "InstaDeepAI/nucleotide-transformer-v2-500m-multi-species",
    max_length_dna: int = 1024,
    max_length_text: int = 512,
    gpu_memory_utilization: float = 0.4,
    max_model_len: int = 8192,
    dna_is_evo2: bool = False,
    dna_embedding_layer: str = None,
    ablate_dna: str = "none",
    dna_fusion_mode: str = "concat",
) -> DNALLMModel:
    """
    Initialize the DNA-vLLM model for evaluation.

    Args:
        ckpt_dir: Path to the checkpoint directory
        text_model_name: Name of the text model
        dna_model_name: Name of the DNA model
        cache_dir: Cache directory for models
        max_length_dna: Maximum length of the DNA sequence
        max_length_text: Maximum length of the text sequence
        gpu_memory_utilization: GPU memory utilization for vLLM
        max_model_len: Maximum model length
        dna_is_evo2: Whether the DNA model is Evo2
        dna_embedding_layer: Name of the layer to use for the Evo2 model
        ablate_dna: "none" (real DNA embeddings), "zero" (replace with zeros),
            or "shuffle" (permute embedding vectors across their own token
            positions; the embedding shuffle), as in clinvar/eval_clinvar_independent_vllm.py.

    Returns:
        Initialized DNA-vLLM model
    """
    print("Initializing DNA-vLLM model...")
    if ablate_dna != "none":
        print(f"*** DNA ABLATION MODE: {ablate_dna!r} — DNA embeddings will NOT carry real variant signal ***")

    # Check if checkpoint directory exists
    if not os.path.exists(ckpt_dir):
        raise FileNotFoundError(f"Checkpoint directory not found: {ckpt_dir}")

    # Initialize the model
    ckpt_dir = str(Path(ckpt_dir).expanduser())

    model = DNALLMModel(
        ckpt_dir=ckpt_dir,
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

    print("✅ Model initialized successfully!")
    return model


def evaluate_single_example(
    model: DNALLMModel,
    processor: DLProcessor,
    example: Dict[str, Any],
    generation_kwargs: Dict[str, Any]
) -> Dict[str, Any]:
    """
    Evaluate a single example and return the result.
    
    Args:
        model: The DNA-vLLM model
        processor: The DL processor for tokenization
        example: The example to evaluate
        generation_kwargs: Generation parameters
        
    Returns:
        Dictionary containing the evaluation result
    """
    # Prepare prompt text and inputs via DLProcessor to duplicate DNA pad tokens
    prompts_text = [maybe_apply_chat_template(example, processor)["prompt"]]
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

    # Generate response
    outputs = model.generate(
        input_ids=prepared["input_ids"],
        attention_mask=prepared["attention_mask"],
        dna_tokenized=prepared.get("dna_tokenized"),
        batch_idx_map=prepared.get("batch_idx_map"),
        **generation_kwargs
    )

    # Extract the generated text
    generated_text = outputs[0] if outputs else ""
    
    # Extract answer from generated text (look for "Answer:" pattern)
    predicted_answer = ""
    if "Answer:" in generated_text:
        answer_part = generated_text.split("Answer:")[-1].strip()
        predicted_answer = answer_part.lower()

    # Get ground truth answer
    ground_truth = example["answer"].strip().lower()

    # Clean both
    for char in ".,!?\"'":
        predicted_answer = predicted_answer.replace(char, "")
        ground_truth = ground_truth.replace(char, "")

    # Determine if prediction is correct -- LOOSE: substring match against the
    # whole "Answer:"-split tail. Inflates accuracy whenever the model hedges
    # with multiple candidate labels (e.g. "melanoma, pancreatic ductal
    # adenocarcinoma, chronic myeloid leukemia") and the true label happens to
    # be one of them -- this is credited as correct even though the model
    # never committed to a single answer.
    is_correct = ground_truth in predicted_answer

    # STRICT (exact match): only look at text after the last </think>, then require the extracted label to be an EXACT
    # match to ground truth, not a substring. Rejects hedged/multi-label
    # answers and any case where the true label merely appears somewhere in
    # a longer non-committal response.
    strict_tail = generated_text.split("</think>")[-1]
    if "Answer:" in strict_tail:
        strict_tail = strict_tail.split("Answer:")[-1]
    predicted_answer_strict = strict_tail.strip().lower()
    for char in ".,!?\"'":
        predicted_answer_strict = predicted_answer_strict.replace(char, "")
    is_correct_strict = predicted_answer_strict == ground_truth

    print('predicted_answer:', predicted_answer, 'ground_truth:', ground_truth,
          'is_correct:', is_correct, 'is_correct_strict:', is_correct_strict)

    return {
        'prompts_text': prompts_text,
        "generated_text": generated_text,
        "predicted_answer": predicted_answer,
        "predicted_answer_strict": predicted_answer_strict,
        "ground_truth": ground_truth,
        "is_correct": is_correct,
        "is_correct_strict": is_correct_strict,
        "dna_sequences": example["dna_sequences"],
        "question": example["prompt"][0]["content"][-1]["text"]  # Extract question text
    }


def calculate_metrics(results: List[Dict[str, Any]]) -> Dict[str, float]:
    """
    Calculate evaluation metrics from the results.
    
    Args:
        results: List of evaluation results
        
    Returns:
        Dictionary containing calculated metrics
    """
    total_examples = len(results)
    correct_predictions = sum(1 for r in results if r["is_correct"])
    correct_predictions_strict = sum(1 for r in results if r["is_correct_strict"])

    # Calculate accuracy
    accuracy = correct_predictions / total_examples if total_examples > 0 else 0.0
    accuracy_strict = correct_predictions_strict / total_examples if total_examples > 0 else 0.0

    # For binary classification metrics, we need to determine positive/negative labels.
    # Sort so the chosen positive label is deterministic across runs.
    all_answers = [r["ground_truth"] for r in results]
    unique_answers = sorted(set(all_answers))

    if len(unique_answers) == 2:
        # Binary classification case
        pos_label = unique_answers[0]
        neg_label = unique_answers[1]

        true_positives = sum(1 for r in results
                           if r["ground_truth"] == pos_label and r["predicted_answer"] == pos_label)
        false_positives = sum(1 for r in results
                            if r["ground_truth"] == neg_label and r["predicted_answer"] == pos_label)
        false_negatives = sum(1 for r in results
                            if r["ground_truth"] == pos_label and r["predicted_answer"] == neg_label)
        true_negatives = sum(1 for r in results
                           if r["ground_truth"] == neg_label and r["predicted_answer"] == neg_label)
        
        # Calculate precision, recall, and F1
        precision = true_positives / (true_positives + false_positives) if (true_positives + false_positives) > 0 else 0.0
        recall = true_positives / (true_positives + false_negatives) if (true_positives + false_negatives) > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        
        return {
            "accuracy": accuracy,
            "accuracy_strict": accuracy_strict,
            "precision": precision,
            "recall": recall,
            "f1_score": f1,
            "true_positives": true_positives,
            "false_positives": false_positives,
            "true_negatives": true_negatives,
            "false_negatives": false_negatives,
            "total_examples": total_examples,
            "correct_predictions": correct_predictions,
            "correct_predictions_strict": correct_predictions_strict,
            "positive_label": pos_label,
            "negative_label": neg_label
        }
    else:
        # Multi-class case - only accuracy is meaningful
        return {
            "accuracy": accuracy,
            "accuracy_strict": accuracy_strict,
            "total_examples": total_examples,
            "correct_predictions": correct_predictions,
            "correct_predictions_strict": correct_predictions_strict,
            "unique_labels": unique_answers
        }


def save_results(
    results: List[Dict[str, Any]],
    metrics: Dict[str, float],
    output_dir: str,
    model_name: str = "dna_vllm",
    ablate_dna: str = "none",
) -> None:
    """
    Save evaluation results and metrics to files.

    Args:
        results: List of evaluation results
        metrics: Calculated metrics
        output_dir: Directory to save results
        model_name: Name of the model for file naming
        ablate_dna: DNA ablation mode used for this run -- echoed into the
            saved metrics so none/zero/shuffle runs are distinguishable after
            the fact (mirrors clinvar/eval_clinvar_independent_vllm.py).
    """
    os.makedirs(output_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    metrics = {**metrics, "ablate_dna": ablate_dna}

    # Save detailed results
    results_file = os.path.join(output_dir, f"{model_name}_kegg_eval_results_{timestamp}.json")
    with open(results_file, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"Detailed results saved to: {results_file}")
    
    # Save metrics
    metrics_file = os.path.join(output_dir, f"{model_name}_kegg_eval_metrics_{timestamp}.json")
    with open(metrics_file, 'w') as f:
        json.dump(metrics, f, indent=2)
    print(f"Metrics saved to: {metrics_file}")
    
    # Save results as CSV for easy analysis
    csv_file = os.path.join(output_dir, f"{model_name}_kegg_eval_results_{timestamp}.csv")
    df_data = []
    for i, result in enumerate(results):
        df_data.append({
            "example_id": i,
            "question": result["question"],
            "predicted_answer": result["predicted_answer"],
            "predicted_answer_strict": result["predicted_answer_strict"],
            "ground_truth": result["ground_truth"],
            "is_correct": result["is_correct"],
            "is_correct_strict": result["is_correct_strict"],
            "generated_text": result["generated_text"]
        })
    
    df = pd.DataFrame(df_data)
    df.to_csv(csv_file, index=False)
    print(f"Results CSV saved to: {csv_file}")
    
    # Print summary
    print("\n" + "="*80)
    print("EVALUATION SUMMARY")
    print("="*80)
    print(f"Total examples: {metrics['total_examples']}")
    print(f"Correct predictions (loose, substring match): {metrics['correct_predictions']}")
    print(f"Accuracy (loose): {metrics['accuracy']:.4f}")
    print(f"Correct predictions (strict, exact match after </think>): {metrics['correct_predictions_strict']}")
    print(f"Accuracy (strict): {metrics['accuracy_strict']:.4f}")

    if 'precision' in metrics:
        print(f"Precision: {metrics['precision']:.4f}")
        print(f"Recall: {metrics['recall']:.4f}")
        print(f"F1 Score: {metrics['f1_score']:.4f}")
        print(f"Positive label: {metrics['positive_label']}")
        print(f"Negative label: {metrics['negative_label']}")
    
    print("="*80)


def main():
    """Main evaluation function."""
    parser = argparse.ArgumentParser(description="Evaluate DNA-vLLM on KEGG test set")
    parser.add_argument(
        "--ckpt_dir",
        type=str,
        required=True,
        help="Path to the checkpoint directory"
    )
    parser.add_argument(
        "--cache_dir",
        type=str,
        required=True,
        help="Cache directory for models"
    )
    parser.add_argument(
        "--text_model_name",
        type=str,
        default="Qwen/Qwen3-4B",
        help="Name of the text model"
    )
    parser.add_argument(
        "--dna_model_name",
        type=str,
        default="InstaDeepAI/nucleotide-transformer-v2-500m-multi-species",
        help="Name of the DNA model"
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="./eval_results",
        help="Directory to save evaluation results"
    )
    parser.add_argument(
        "--max_length_dna",
        type=int,
        default=1024,
        help="Maximum length of the DNA sequence"
    )
    parser.add_argument(
        "--max_length_text",
        type=int,
        default=1024,
        help="Maximum length of the text sequence"
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=1,
        help="Batch size for evaluation (currently only supports 1)"
    )
    parser.add_argument(
        "--max_examples",
        type=int,
        default=None,
        help="Maximum number of examples to evaluate (None for all)"
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0,
        help="Temperature for generation"
    )
    parser.add_argument(
        "--top_p",
        type=float,
        default=0.95,
        help="Top-p for generation"
    )
    parser.add_argument(
        "--max_new_tokens",
        type=int,
        default=800,
        help="Maximum number of new tokens to generate"
    )
    parser.add_argument(
        "--gpu_memory_utilization",
        type=float,
        default=0.3,
        help="GPU memory utilization for vLLM"
    )
    parser.add_argument(
        "--dna_is_evo2",
        type=bool,
        default=False,
        help="Whether the DNA model is Evo2"
    )
    parser.add_argument(
        "--dna_embedding_layer",
        type=str,
        default=None,
        help="Name of the layer to use for the Evo2 model"
    )
    parser.add_argument(
        "--truncate_dna_per_side",
        type=int,
        default=0,
        help="Number of base pairs to truncate from each end of the DNA sequence"
    )
    parser.add_argument(
        "--kegg_data_dir",
        type=str,
        default=None,
        help="Path to local KEGG data directory with parquet files (overrides HuggingFace download)"
    )
    parser.add_argument(
        "--model_type", type=str, default="dna-llm", choices=["llm", "dna-llm"],
        help="'dna-llm' (default): real DNA sequences go through the DNA encoder. "
             "'llm': text-only baseline checkpoint (trained with --model_type llm in "
             "train_dna_qwen.py) -- reference/variant sequences are inlined as literal "
             "text, DNA encoder never invoked. Must match how the checkpoint was trained.",
    )
    parser.add_argument(
        "--ablate_dna", type=str, default="none", choices=["none", "zero", "shuffle"],
        help="Ablation for the injected DNA embeddings: 'none' (real, default), "
             "'zero' (replace with zeros -- removes DNA signal entirely), "
             "'shuffle' (permute embedding vectors across their own token positions -- "
             "keeps embedding-shaped/magnitude signal but destroys position/content). "
             "Run once with 'none' and once with 'zero'/'shuffle' on the same test set and "
             "compare accuracy to test whether the NT embedding is causally contributing on KEGG "
             "(mirrors clinvar/eval_clinvar_independent_vllm.py's --ablate_dna).",
    )
    parser.add_argument("--dna_fusion_mode", type=str, default="concat", choices=["concat", "delta", "delta_full"],
                        help="Must match the --dna_fusion_mode the checkpoint was trained with (train_dna_qwen.py).")
    args = parser.parse_args()
    
    print("="*80)
    print("DNA-vLLM KEGG Evaluation Script")
    print("="*80)
    print(f"Checkpoint directory: {args.ckpt_dir}")
    print(f"Model type: {args.model_type}")
    print(f"Text model: {args.text_model_name}")
    print(f"DNA model: {args.dna_model_name}")
    print(f"Output directory: {args.output_dir}")
    print(f"Max examples: {args.max_examples if args.max_examples else 'All'}")
    print("="*80)
    
    try:
        # Load test dataset
        test_examples = load_kegg_test_dataset(
            truncate_dna_per_side=args.truncate_dna_per_side,
            kegg_data_dir=args.kegg_data_dir,
            model_type=args.model_type,
        )
        
        # Limit examples if specified
        if args.max_examples:
            test_examples = test_examples[:args.max_examples]
            print(f"Limited to {len(test_examples)} examples")
        
        # Initialize model
        model = initialize_model(
            ckpt_dir=args.ckpt_dir,
            cache_dir=args.cache_dir,
            text_model_name=args.text_model_name,
            dna_model_name=args.dna_model_name,
            max_length_dna=args.max_length_dna,
            max_length_text=args.max_length_text,
            gpu_memory_utilization=args.gpu_memory_utilization,
            dna_is_evo2=args.dna_is_evo2,
            dna_embedding_layer=args.dna_embedding_layer,
            ablate_dna=args.ablate_dna,
            dna_fusion_mode=args.dna_fusion_mode,
        )
        
        # Initialize processor
        processor = DLProcessor(
            tokenizer=model.text_tokenizer,
            dna_tokenizer=model.dna_tokenizer,
        )
        
        # Generation parameters
        generation_kwargs = {
            "temperature": args.temperature,
            "top_p": args.top_p,
            "max_new_tokens": args.max_new_tokens,
            "stop": ["<|im_end|>"],
        }
        
        print(f"\nStarting evaluation of {len(test_examples)} examples...")
        print("Generation parameters:")
        for key, value in generation_kwargs.items():
            print(f"  {key}: {value}")

        # Evaluate examples
        results = []
        for i, example in enumerate(tqdm(test_examples, desc="Evaluating")):
            result = evaluate_single_example(
                model=model,
                processor=processor,
                example=example,
                generation_kwargs=generation_kwargs
            )
            results.append(result)
            
            # Print progress every 10 examples
            if (i + 1) % 10 == 0:
                correct_so_far = sum(1 for r in results if r["is_correct"])
                accuracy_so_far = correct_so_far / (i + 1)
                correct_so_far_strict = sum(1 for r in results if r["is_correct_strict"])
                accuracy_so_far_strict = correct_so_far_strict / (i + 1)
                print(f"Progress: {i+1}/{len(test_examples)} | Accuracy so far (loose): {accuracy_so_far:.4f} | "
                      f"Accuracy so far (strict): {accuracy_so_far_strict:.4f}")
        
        # Calculate metrics
        print("\nCalculating metrics...")
        metrics = calculate_metrics(results)
        
        # Save results
        save_results(results, metrics, args.output_dir, ablate_dna=args.ablate_dna)
        
        print("\n✅ Evaluation completed successfully!")
        
    except Exception as e:
        print(f"\n❌ Error during evaluation: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
