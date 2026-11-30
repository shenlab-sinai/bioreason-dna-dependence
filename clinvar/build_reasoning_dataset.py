#!/usr/bin/env python3
"""build_reasoning_dataset.py

Merge accepted teacher traces (jsonl written by the trace generators, see
generate_clinvar_reasoning_json_evidence_gptoss.py and merge_revalidate_gptoss_full.py) into the
training parquet, producing the reasoning-model training data
(read by bioreason/dataset/variant_effect.py's format_clinvar_independent_reasoning_for_dna_llm).

Only accepted traces (rejection_reason is null) are kept; variants whose trace was rejected are
dropped, so every output row has a validated trace.

The stored trace is the raw "<think>\\n...\\n</think>\\n\\nAnswer: X" output. The chat template
(bioreason/models/dl/chat_template_dl.py) adds the <think>/</think> wrapper itself, so this script
stores only the prose in the "reasoning" column.

Validation rows keep the plain "Answer: X" target.

Usage:
  python build_reasoning_dataset.py \\
      --train_parquet <train parquet> \\
      --reasoning_jsonl <accepted traces jsonl> \\
      --output_parquet <train_with_reasoning.parquet>
"""
import argparse
import json
import re

import pandas as pd

_THINK_SPAN = re.compile(r"<think>\s*(.*?)\s*</think>", re.S)


def extract_reasoning_prose(raw_reasoning: str) -> str:
    """Strip <think>/</think> tags and any trailing 'Answer: ...' line, returning
    just the bare prose that goes into reasoning_content."""
    m = _THINK_SPAN.search(raw_reasoning)
    if m:
        return m.group(1).strip()
    # Shouldn't happen for accepted rows (validate_reasoning requires the tags),
    # but fall back to the raw text minus an "Answer:" suffix just in case.
    return raw_reasoning.split("Answer:")[0].strip()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train_parquet", default="outputs/clinvar_labels/dna_llm_dataset/train.parquet")
    ap.add_argument("--reasoning_jsonl", default="outputs/clinvar_labels/reasoning_train.jsonl")
    ap.add_argument("--output_parquet", default="outputs/clinvar_labels/dna_llm_dataset/train_with_reasoning.parquet")
    args = ap.parse_args()

    print(f"Loading {args.train_parquet} ...")
    train_df = pd.read_parquet(args.train_parquet)
    train_df["variation_id"] = train_df["variation_id"].astype(str)
    print(f"  {len(train_df):,} rows")

    print(f"Loading {args.reasoning_jsonl} ...")
    accepted = []
    n_total = n_rejected = 0
    with open(args.reasoning_jsonl) as f:
        for line in f:
            row = json.loads(line)
            n_total += 1
            if row["rejection_reason"]:
                n_rejected += 1
                continue
            accepted.append({
                "variation_id": str(row["variation_id"]),
                "reasoning": extract_reasoning_prose(row["reasoning"]),
            })
    print(f"  {n_total:,} total, {len(accepted):,} accepted, {n_rejected:,} rejected")

    reasoning_df = pd.DataFrame(accepted)
    # Sanity-check tag stripping worked and produced non-trivial prose.
    empty_or_tagged = reasoning_df["reasoning"].apply(
        lambda r: len(r) < 20 or "<think>" in r or "</think>" in r
    )
    if empty_or_tagged.any():
        print(f"  WARNING: {empty_or_tagged.sum()} rows have suspiciously short or still-tagged "
              "reasoning after extraction -- inspect before training on this file.")

    merged = train_df.merge(reasoning_df, on="variation_id", how="inner")
    print(f"\nMerged: {len(merged):,} rows (train.parquet rows with an accepted reasoning trace)")
    dropped = len(train_df) - len(merged)
    print(f"  dropped {dropped:,} train rows with no accepted reasoning trace")

    merged.to_parquet(args.output_parquet, index=False)
    print(f"\nWrote {len(merged):,} rows -> {args.output_parquet}")


if __name__ == "__main__":
    main()
