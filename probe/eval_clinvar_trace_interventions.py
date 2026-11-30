#!/usr/bin/env python
"""
Causal trace interventions for the ClinVar DNA+evidence reasoning models ("does the
reasoner reason?"). The assistant turn is prefilled and only the answer is generated (greedy):

  empty      -- "<think>\n\n</think>\n\nAnswer:"  (no reasoning at all)
  swap       -- variant A's inputs (real DNA + A's evidence) with the greedy trace of a random
                variant B whose predicted verdict was the OPPOSITE of A's
  self_swap  -- variant A's inputs (real DNA) with A's OWN shuffled-DNA trace, for variants
                whose greedy none/shuffle verdicts differ (same gene, opposite argument)
  swap_stripped -- as swap, but every sentence of B's trace that names a label
                (benign/pathogenic/pathogenicity) is deleted, so the inserted trace carries B's
                argument but no explicit verdict. Tests whether "follows the trace" = copying a verdict.
  truncate   -- variant A's inputs (real DNA) with the first frac of A's OWN greedy trace (by text
                tokens), one output per --truncate_fracs value; frac 1.0 should reproduce source_pred

Traces come from the greedy 1k reruns (eval_*_greedy1k_{none,shuffle}_latestckpt). Writes
interventions_<mode>.csv (truncate: interventions_truncate_<frac>.csv) with variation_id, ground_truth, source_pred (A's own greedy
prediction), trace_verdict (verdict the inserted trace argued), pred.
"""
import argparse
import glob
import os
import random
import re
import sys

import pandas as pd
from tqdm import tqdm

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "clinvar"))
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from eval_clinvar_independent_vllm import extract_predicted_label, initialize_model, load_parquet_dataset
from bioreason.models.dl.processing_dl import DLProcessor
from trl.data_utils import maybe_apply_chat_template


def load_greedy(d):
    f = sorted(glob.glob(os.path.join(d, "eval_test_*.csv")))[-1]
    x = pd.read_csv(f, dtype={"variation_id": str})
    x["think"] = x.generated_text.fillna("").str.split("</think>").str[0].str.replace("<think>", "", regex=False).str.strip()
    return x.set_index("variation_id")


LABEL_RE = re.compile(r"benign|pathogen", re.I)


def strip_verdict(t):
    sents = re.split(r"(?<=[.!?])\s+", t.strip())
    return " ".join(x for x in sents if not LABEL_RE.search(x))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt_dir", required=True)
    ap.add_argument("--cache_dir", required=True)
    ap.add_argument("--subset", required=True)
    ap.add_argument("--output_dir", required=True)
    ap.add_argument("--text_model_name", required=True)
    ap.add_argument("--mode", required=True, choices=["empty", "swap", "swap_stripped", "self_swap", "truncate"])
    ap.add_argument("--truncate_fracs", default="0.25,0.5,0.75,1.0")
    ap.add_argument("--limit", type=int, default=None, help="smoke test: first N variants only")
    ap.add_argument("--greedy_none_dir", default=None)
    ap.add_argument("--greedy_shuffle_dir", default=None)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--forced_choice", action="store_true",
                    help="1 token restricted to the first token of ' benign'/' pathogenic' (argmax of the two); "
                         "the free-text 8-token answer gets truncated when the model keeps reasoning after Answer:")
    args = ap.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    examples = {str(e["variation_id"]): e for e in load_parquet_dataset(args.subset, truncate_dna_per_side=1024)}
    if args.limit:
        examples = dict(list(examples.items())[:args.limit])
    jobs = []  # (vid, prefill_trace, trace_verdict, source_pred)
    if args.mode == "truncate":
        pass  # built per frac after the tokenizer is loaded
    elif args.mode == "empty":
        src = load_greedy(args.greedy_none_dir) if args.greedy_none_dir else None
        for vid in examples:
            jobs.append((vid, "", "", src.loc[vid, "predicted_label"] if src is not None and vid in src.index else ""))
    else:
        none = load_greedy(args.greedy_none_dir)
        none = none[none.predicted_label.isin(["benign", "pathogenic"])]
        if args.mode in ("swap", "swap_stripped"):
            rng = random.Random(args.seed)
            by_label = {l: list(none.index[none.predicted_label == l]) for l in ("benign", "pathogenic")}
            for vid in none.index:
                if vid not in examples:
                    continue
                a = none.loc[vid, "predicted_label"]
                b = rng.choice(by_label["pathogenic" if a == "benign" else "benign"])
                tr = none.loc[b, "think"]
                if args.mode == "swap_stripped":
                    tr = strip_verdict(tr)
                jobs.append((vid, tr, none.loc[b, "predicted_label"], a))
        else:
            shuf = load_greedy(args.greedy_shuffle_dir)
            for vid in none.index.intersection(shuf.index):
                a, s = none.loc[vid, "predicted_label"], shuf.loc[vid, "predicted_label"]
                if s in ("benign", "pathogenic") and s != a and vid in examples:
                    jobs.append((vid, shuf.loc[vid, "think"], s, a))
    print(f"mode={args.mode}: {len(jobs)} interventions")

    model = initialize_model(
        ckpt_dir=args.ckpt_dir, cache_dir=args.cache_dir, text_model_name=args.text_model_name,
        dna_model_name="InstaDeepAI/nucleotide-transformer-v2-500m-multi-species",
        max_length_dna=2048, max_length_text=4096, gpu_memory_utilization=0.4, max_model_len=8192,
        dna_is_evo2=False, dna_embedding_layer=None, ablate_dna="none", dna_fusion_mode="delta_full",
    )
    processor = DLProcessor(tokenizer=model.text_tokenizer, dna_tokenizer=model.dna_tokenizer)
    gen = {"temperature": 0.0, "top_p": 1.0, "max_new_tokens": 8, "stop": ["<|im_end|>", "\n"]}
    if args.forced_choice:
        tok = model.text_tokenizer
        first = {l: tok.encode(" " + l, add_special_tokens=False)[0] for l in ("benign", "pathogenic")}
        assert first["benign"] != first["pathogenic"], first
        print("forced-choice token ids:", first, {l: tok.decode([i]) for l, i in first.items()})
        tok2label = {tok.decode([i]).strip(): l for l, i in first.items()}
        gen = {"temperature": 0.0, "top_p": 1.0, "max_new_tokens": 1, "allowed_token_ids": list(first.values())}

    def run(jobs, tag):
        rows = []
        for i in tqdm(range(0, len(jobs), args.batch_size)):
            batch = jobs[i:i + args.batch_size]
            texts, dnas = [], []
            for vid, trace, _, _ in batch:
                ex = examples[vid]
                prompt_only = {**ex, "prompt": [m for m in ex["prompt"] if m["role"] != "assistant"]}
                p = maybe_apply_chat_template(prompt_only, processor)["prompt"]
                texts.append(p + "<think>\n" + trace + ("\n" if trace else "") + "</think>\n\nAnswer:")
                dnas.append(ex["dna_sequences"])
            prepared = processor(
                text=texts, batch_dna_sequences=dnas, return_tensors="pt", padding=True, padding_side="left",
                add_special_tokens=False, max_length_text=model.max_length_text, max_length_dna=model.max_length_dna,
                dna_fusion_mode=model.dna_fusion_mode,
            )
            outs = model.generate(
                input_ids=prepared["input_ids"], attention_mask=prepared["attention_mask"],
                dna_tokenized=prepared.get("dna_tokenized"), batch_idx_map=prepared.get("batch_idx_map"), **gen,
            )
            for (vid, _, verdict, src_pred), out in zip(batch, outs):
                rows.append({
                    "variation_id": vid, "ground_truth": examples[vid]["answer"].strip().lower().strip(".,!?\"'"),
                    "source_pred": src_pred, "trace_verdict": verdict,
                    "pred": tok2label.get(out.strip(), "unclear") if args.forced_choice else extract_predicted_label("Answer:" + out)["predicted_label"],
                    "raw": out,
                })
        df = pd.DataFrame(rows)
        df.to_csv(os.path.join(args.output_dir, f"interventions_{tag}{'_forced' if args.forced_choice else ''}.csv"), index=False)
        acc = (df.pred == df.ground_truth).mean()
        msg = f"mode={tag} n={len(df)} acc={acc:.4f} unclear={(df.pred == 'unclear').mean():.3f}"
        if args.mode in ("empty", "truncate"):
            msg += f"  agrees_with_full_reasoning={(df.pred == df.source_pred).mean():.4f}  frac_pathogenic={(df.pred == 'pathogenic').mean():.4f}"
        else:
            msg += f"  follows_trace={(df.pred == df.trace_verdict).mean():.4f}  keeps_own_verdict={(df.pred == df.source_pred).mean():.4f}"
        print(msg, flush=True)

    if args.mode == "truncate":
        none = load_greedy(args.greedy_none_dir)
        none = none[none.predicted_label.isin(["benign", "pathogenic"])]
        tt = model.text_tokenizer
        vids = [v for v in none.index if v in examples]
        toks = {v: tt.encode(none.loc[v, "think"], add_special_tokens=False) for v in vids}
        for frac in [float(f) for f in args.truncate_fracs.replace(":", ",").split(",")]:
            # cut at a token boundary; frac 1.0 keeps the whole (stripped) trace text unchanged
            jobs = [(v, none.loc[v, "think"] if frac >= 1.0 else tt.decode(toks[v][:int(round(frac * len(toks[v])))]).strip(),
                     "", none.loc[v, "predicted_label"]) for v in vids]
            print(f"truncate frac={frac}: {len(jobs)} interventions, mean kept tokens "
                  f"{sum(int(round(frac * len(t))) for t in toks.values()) / max(len(toks), 1):.0f}", flush=True)
            run(jobs, f"truncate_{frac:g}")
    else:
        run(jobs, args.mode)

if __name__ == "__main__":
    main()
