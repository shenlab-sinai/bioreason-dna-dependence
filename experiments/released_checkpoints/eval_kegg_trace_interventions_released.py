#!/usr/bin/env python
"""KEGG trace interventions for the released BioReason (Evo 2) checkpoints (a copy of
probe/eval_kegg_trace_interventions.py that loads evo2_compat first): does the final answer follow
whatever trace the model is given?

Two phases, run as separate processes in one job (vLLM owns the GPU in exclusive-process mode, so the
HF scoring model can only load after the vLLM process has exited):

  --phase gen    (vLLM) 1) each model's own greedy trace on the evaluation set (val + test, same order and
                 decoding as eval_kegg_dna_vllm.py: T=0, 800 new tokens); 2) builds every intervention
                 (conds.parquet); 3) greedy free answer after "Answer:" for each one.
  --phase score  (HF transformers) forced-choice answer for each intervention: log-likelihood of every
                 training-set disease name after "Answer:", argmax (KV-cached prefix, one pass).

Interventions (assistant turn prefilled "<think>\n{trace}\n</think>\n\nAnswer:"):
  trunc_{0,0.25,0.5,0.75,1}  first fraction of the example's own trace (by text tokens); 0 = empty trace
  swap_raw        trace of a donor example with a different label whose own greedy answer was correct
  swap_label      same donor trace, every sentence naming any candidate disease deleted
  swap_hard       same, also deleting sentences with generic disease-class words (kegg_trace_lib)
The target example's own DNA is always used.

Outputs in --output_dir: own_traces.csv, conds.parquet, free_<cond>.csv (gen), forced_<cond>.csv and
interventions.csv (score; one row per example and condition with follows_inserted / keeps_own flags).
"""

import os

BIOREASON_CODE = os.environ.get("BIOREASON_CODE", ".")

import argparse
import glob
import json
import os
import random
import sys

import pandas as pd
import torch

R = f"{BIOREASON_CODE}"
HERE = os.path.join(R, "probe")
sys.path.insert(0, HERE)
sys.path.insert(0, R)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import evo2_compat  # noqa: E402,F401  (Identity norm for projection-only checkpoints)
EVO2_LAYER = "blocks.20.mlp.l3"
MAX_DNA = 2048

from kegg_trace_lib import Lexicon, clean, split_trace

TRUNC = [0.0, 0.25, 0.5, 0.75, 1.0]
SWAPS = ["swap_raw", "swap_label", "swap_hard"]
MAX_TEXT_PREFILL = 6144  # processor truncates at max_length_text + 2*max_length_dna; must never cut "Answer:"


def load_examples(args):
    from eval_kegg_dna_vllm import load_kegg_test_dataset
    ex = load_kegg_test_dataset(truncate_dna_per_side=1024, kegg_data_dir=args.kegg_data_dir, model_type=args.model_type)
    if args.limit:
        ex = ex[:args.limit]
    return ex


def train_labels(args):
    tr = pd.read_parquet(os.path.join(args.kegg_data_dir, "train-00000-of-00001.parquet"), columns=["answer"])
    return tr.answer.tolist()


def prompt_text(ex, processor):
    from trl.data_utils import maybe_apply_chat_template
    prompt_only = {**ex, "prompt": [m for m in ex["prompt"] if m["role"] != "assistant"]}
    return maybe_apply_chat_template(prompt_only, processor)["prompt"]


def prefill(trace):
    return "<think>\n" + trace + ("\n" if trace else "") + "</think>\n\nAnswer:"


# ----------------------------------------------------------------------------------------------- gen
def phase_gen(args):
    from bioreason.models.dna_vllm import DNALLMModel
    from bioreason.models.dl.processing_dl import DLProcessor

    examples = load_examples(args)
    lex = Lexicon(train_labels(args))
    model = DNALLMModel(
        ckpt_dir=args.ckpt_dir, text_model_name=args.text_model_name,
        dna_model_name="evo2_1b_base", cache_dir=args.cache_dir, dna_is_evo2=True, dna_embedding_layer=EVO2_LAYER,
        max_length_dna=MAX_DNA, max_length_text=1024, gpu_memory_utilization=args.gpu_mem, max_model_len=8192,
        ablate_dna="none",
    )
    processor = DLProcessor(tokenizer=model.text_tokenizer, dna_tokenizer=model.dna_tokenizer)
    ptexts = [prompt_text(e, processor) for e in examples]

    def generate(texts, idxs, gen, max_text):
        outs = []
        for i in range(0, len(texts), args.batch_size):
            bt, bi = texts[i:i + args.batch_size], idxs[i:i + args.batch_size]
            prep = processor(
                text=bt, batch_dna_sequences=[examples[j]["dna_sequences"] for j in bi], return_tensors="pt",
                padding=True, padding_side="left", add_special_tokens=False,
                max_length_text=max_text, max_length_dna=model.max_length_dna,
            )
            if max_text == MAX_TEXT_PREFILL:  # truncation would silently drop the prefilled "Answer:"
                L = int(prep["attention_mask"].sum(1).max())
                assert L < max_text + 2 * model.max_length_dna, f"prefill prompt truncated ({L} tokens)"
            outs += model.generate(
                input_ids=prep["input_ids"], attention_mask=prep["attention_mask"],
                dna_tokenized=prep.get("dna_tokenized"), batch_idx_map=prep.get("batch_idx_map"), **gen,
            )
            print(f"  {len(outs)}/{len(texts)}", flush=True)
        return outs

    # 1) own greedy traces (decoding identical to eval_kegg_dna_vllm.py)
    own_f = os.path.join(args.output_dir, "own_traces.csv")
    if os.path.exists(own_f):
        own = pd.read_csv(own_f, keep_default_na=False)
    else:
        gen = {"temperature": 0.0, "top_p": 0.95, "max_new_tokens": 800, "stop": ["<|im_end|>"]}
        outs = generate(ptexts, list(range(len(examples))), gen, 1024)
        rows = []
        for i, (e, g) in enumerate(zip(examples, outs)):
            think, ans = split_trace(g)
            gt = clean(e["answer"])
            rows.append(dict(idx=i, ground_truth=gt, generated_text=g, think=think, free_answer=ans,
                             has_think_close="</think>" in g, correct_loose=gt in clean(g.split("Answer:")[-1]) if "Answer:" in g else False,
                             own_labels="|".join(sorted(lex.answer_labels(ans)))))
        own = pd.DataFrame(rows)
        own.to_csv(own_f, index=False)
    print(f"own traces: n={len(own)} loose acc={own.correct_loose.mean():.4f} has</think>={own.has_think_close.mean():.3f}", flush=True)

    # 2) interventions
    tok = model.text_tokenizer
    rng = random.Random(args.seed)
    conds = []
    for _, r in own.iterrows():
        ids = tok.encode(r.think, add_special_tokens=False)
        for f in TRUNC:
            tr = r.think if f >= 1.0 else tok.decode(ids[:int(round(f * len(ids)))]).strip()
            conds.append(dict(cond=f"trunc_{f:g}", idx=r.idx, donor_idx=-1, donor_label="", trace=tr))
    good = own[own.correct_loose & own.has_think_close]
    for _, r in own.iterrows():
        pool = good[good.ground_truth != r.ground_truth]
        if len(pool) == 0:
            pool = own[own.ground_truth != r.ground_truth]
        d = pool.iloc[rng.randrange(len(pool))]
        for c, tr in [("swap_raw", d.think), ("swap_label", lex.strip(d.think, "label")), ("swap_hard", lex.strip(d.think, "hard"))]:
            conds.append(dict(cond=c, idx=r.idx, donor_idx=d.idx, donor_label=d.ground_truth, trace=tr))
    conds = pd.DataFrame(conds)
    conds.to_parquet(os.path.join(args.output_dir, "conds.parquet"), index=False)

    # 3) free answers (greedy, one line)
    gen = {"temperature": 0.0, "top_p": 1.0, "max_new_tokens": 48, "stop": ["<|im_end|>", "\n"]}
    for c, sub in conds.groupby("cond", sort=False):
        f = os.path.join(args.output_dir, f"free_{c}.csv")
        if os.path.exists(f):
            continue
        print(f"[free] {c} n={len(sub)}", flush=True)
        outs = generate([ptexts[i] + prefill(t) for i, t in zip(sub.idx, sub.trace)], list(sub.idx), gen, MAX_TEXT_PREFILL)
        pd.DataFrame({"idx": sub.idx.values, "free_raw": outs}).to_csv(f, index=False)
    print("[gen] done", flush=True)


# --------------------------------------------------------------------------------------------- score
class _DNAShim:
    """Just enough of DNALLMModel to reuse its process_dna_embeddings() without starting vLLM."""


def phase_score(args):
    from transformers import AutoModelForCausalLM, AutoTokenizer, AutoModelForMaskedLM
    from bioreason.models.dna_vllm import DNALLMModel
    from bioreason.models.dl.processing_dl import DLProcessor
    from bioreason.models.dl.chat_template_dl import CHAT_TEMPLATE

    dev = "cuda"
    examples = load_examples(args)
    lex = Lexicon(train_labels(args))
    tok = AutoTokenizer.from_pretrained(args.ckpt_dir, trust_remote_code=True)
    tok.chat_template = CHAT_TEMPLATE
    tok.pad_token = tok.eos_token
    tok.add_special_tokens({"additional_special_tokens": ["<|dna_start|>", "<|dna_pad|>", "<|dna_end|>", "<|dna_summary_pad|>"]})
    dna_id = tok.convert_tokens_to_ids("<|dna_pad|>")
    lm = AutoModelForCausalLM.from_pretrained(args.ckpt_dir, torch_dtype=torch.bfloat16).to(dev).eval()
    emb = lm.get_input_embeddings()

    shim = _DNAShim()
    from evo2 import Evo2
    from bioreason.models.evo2_tokenizer import Evo2Tokenizer
    shim.dtype, shim.dna_is_evo2, shim.dna_fusion_mode = torch.bfloat16, True, "concat"
    shim.dna_embedding_layer = EVO2_LAYER
    shim.dna_model = Evo2("evo2_1b_base")
    shim.dna_model.model = shim.dna_model.model.to(dtype=torch.bfloat16).eval()
    dna_tok = Evo2Tokenizer(shim.dna_model.tokenizer)
    H = lm.config.hidden_size
    shim.text_hidden_size = H
    shim.dna_projection = torch.nn.Linear(shim.dna_model.model.config.hidden_size, H).to(torch.bfloat16)
    shim.dna_proj_norm = torch.nn.LayerNorm(H).to(torch.bfloat16)
    has_proj = os.path.exists(os.path.join(args.ckpt_dir, "dna_projection.pt"))
    if args.model_type == "dna-llm":
        DNALLMModel.load_custom_components(shim, args.ckpt_dir)
    shim.dna_projection.to(dev).eval()
    shim.dna_proj_norm.to(dev).eval()
    processor = DLProcessor(tokenizer=tok, dna_tokenizer=dna_tok)
    ptexts = [prompt_text(e, processor) for e in examples]

    cands = [lex.raw[l] for l in lex.labels]
    cand_ids = [tok.encode(" " + c, add_special_tokens=False) for c in cands]
    Lc = max(map(len, cand_ids))
    cid = torch.full((len(cands), Lc), tok.pad_token_id, dtype=torch.long)
    cmask = torch.zeros((len(cands), Lc), dtype=torch.long)
    for k, ids in enumerate(cand_ids):
        cid[k, :len(ids)] = torch.tensor(ids)
        cmask[k, :len(ids)] = 1
    cid, cmask = cid.to(dev), cmask.to(dev)
    print(f"[score] {len(cands)} candidates, max {Lc} tokens; has dna_projection.pt={has_proj}", flush=True)

    checked = []

    @torch.no_grad()
    def score(text, ex_idx):
        prep = processor(text=[text], batch_dna_sequences=[examples[ex_idx]["dna_sequences"]], return_tensors="pt",
                         padding=True, padding_side="left", add_special_tokens=False,
                         max_length_text=MAX_TEXT_PREFILL, max_length_dna=MAX_DNA)
        ids = prep["input_ids"].to(dev)
        assert ids.shape[1] < MAX_TEXT_PREFILL + 2 * MAX_DNA, "prefill prompt truncated"
        e = emb(ids)
        if prep.get("dna_tokenized") is not None:
            dt = {k: v.to(dev) for k, v in prep["dna_tokenized"].items()}
            de = torch.cat(DNALLMModel.process_dna_embeddings(shim, dt, prep["batch_idx_map"], 1), 0)
            m = ids == dna_id
            assert int(m.sum()) == de.shape[0], (int(m.sum()), de.shape)
            e[m] = de.to(e.dtype)
        out = lm(inputs_embeds=e, use_cache=True)
        lp0 = torch.log_softmax(out.logits[0, -1].float(), -1)
        cache = out.past_key_values
        cache.batch_repeat_interleave(len(cands))
        P = ids.shape[1]
        am = torch.cat([torch.ones((len(cands), P), dtype=torch.long, device=dev), cmask], 1)
        lg = lm(input_ids=cid, past_key_values=cache, attention_mask=am, use_cache=False).logits.float()
        lp = torch.log_softmax(lg, -1)
        s = lp0[cid[:, 0]].clone()
        if Lc > 1:
            tok_lp = lp[:, :-1].gather(-1, cid[:, 1:, None])[..., 0] * cmask[:, 1:]
            s += tok_lp.sum(1)
        if not checked:  # one-time: KV-cached candidate scores == full-sequence forward, per candidate
            checked.append(1)
            for k in (0, len(cands) // 2, len(cands) - 1):
                n = int(cmask[k].sum())
                full = torch.cat([e, emb(cid[k:k + 1, :n])], 1)
                lpf = torch.log_softmax(lm(inputs_embeds=full).logits[0, P - 1:P + n - 1].float(), -1)
                ref = float(lpf.gather(-1, cid[k, :n, None]).sum())
                print(f"[score check] cand {k} cached={float(s[k]):.3f} full={ref:.3f}", flush=True)
                assert abs(ref - float(s[k])) < 0.05 * max(1.0, abs(ref)), "KV-cached scoring mismatch"
        return s.cpu()

    conds = pd.read_parquet(os.path.join(args.output_dir, "conds.parquet"))
    own = pd.read_csv(os.path.join(args.output_dir, "own_traces.csv"), keep_default_na=False)
    forced = {}
    for c, sub in conds.groupby("cond", sort=False):
        f = os.path.join(args.output_dir, f"forced_{c}.csv")
        if not os.path.exists(f):
            rows = []
            for n, (i, t) in enumerate(zip(sub.idx, sub.trace)):
                s = score(ptexts[i] + prefill(t), i)
                top = torch.topk(s, 2)
                rows.append(dict(idx=i, forced_pred=lex.labels[int(top.indices[0])],
                                 forced_margin=float(top.values[0] - top.values[1]),
                                 logp_gt=float(s[lex.labels.index(gt_i)]) if (gt_i := clean(examples[i]["answer"])) in lex.labels
                                 else float("nan")))
                if n % 50 == 0:
                    print(f"  [score] {c} {n}/{len(sub)}", flush=True)
            pd.DataFrame(rows).to_csv(f, index=False)
        forced[c] = pd.read_csv(f)

    # ------------------------------------------------------------------ assemble + summary
    own_forced = forced["trunc_1"].set_index("idx").forced_pred
    rows = []
    for c, sub in conds.groupby("cond", sort=False):
        fr = pd.read_csv(os.path.join(args.output_dir, f"free_{c}.csv"), keep_default_na=False).set_index("idx")
        fo = forced[c].set_index("idx")
        for _, r in sub.iterrows():
            gt = own.loc[r.idx, "ground_truth"]
            free = str(fr.loc[r.idx, "free_raw"])
            free_labels = lex.answer_labels(free)
            fp = fo.loc[r.idx, "forced_pred"]
            row = dict(cond=c, idx=r.idx, ground_truth=gt, donor_idx=r.donor_idx, donor_label=r.donor_label,
                       own_forced=own_forced[r.idx], own_free_labels=own.loc[r.idx, "own_labels"],
                       forced_pred=fp, forced_margin=fo.loc[r.idx, "forced_margin"], free_raw=free,
                       free_labels="|".join(sorted(free_labels)), trace_chars=len(r.trace),
                       correct=fp == gt, correct_free=gt in clean(free),
                       agrees_full=fp == own_forced[r.idx])
            if c in SWAPS:
                row.update(follows_inserted=fp == r.donor_label, keeps_own=fp == own_forced[r.idx],
                           follows_inserted_free=r.donor_label in clean(free),
                           keeps_own_free=bool(set(own.loc[r.idx, "own_labels"].split("|")) & free_labels - {""}),
                           trace_names_donor=r.donor_label in lex.mentions(r.trace))
                row["neither"] = not (row["follows_inserted"] or row["keeps_own"])
            rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(args.output_dir, "interventions.csv"), index=False)
    summ = {}
    for c, g in df.groupby("cond", sort=False):
        d = {"n": len(g), "acc_forced": g.correct.mean(), "acc_free_loose": g.correct_free.mean(),
             "agrees_full": g.agrees_full.mean(), "mean_trace_chars": g.trace_chars.mean()}
        if c in SWAPS:
            d.update({k: g[k].mean() for k in ["follows_inserted", "keeps_own", "neither", "follows_inserted_free",
                                               "keeps_own_free", "trace_names_donor"]})
        summ[c] = {k: round(float(v), 4) for k, v in d.items()}
        print(c, summ[c], flush=True)
    json.dump(summ, open(os.path.join(args.output_dir, "summary.json"), "w"), indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", required=True, choices=["gen", "score"])
    ap.add_argument("--ckpt_dir", required=True)
    ap.add_argument("--cache_dir", required=True)
    ap.add_argument("--kegg_data_dir", required=True)
    ap.add_argument("--output_dir", required=True)
    ap.add_argument("--text_model_name", required=True)
    ap.add_argument("--model_type", default="dna-llm", choices=["dna-llm", "llm"])
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--gpu_mem", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    phase_gen(args) if args.phase == "gen" else phase_score(args)


if __name__ == "__main__":
    main()
