"""Per-variant class scores of the ClinVar models without reasoning (Fig. 3e).
The assistant turn is prefilled with "<think>\nAnswer:" (the models' own greedy
output starts this way), one token is generated greedily with the top-20 log probabilities, and
P(pathogenic) is the softmax over the log probabilities of the first tokens of " benign" and
" pathogenic". The vocabulary is not restricted, so the argmax label should equal the greedy label.
"""

import os

BIOREASON_CODE = os.environ.get("BIOREASON_CODE", ".")

import argparse, math, os, sys
A = f"{BIOREASON_CODE}"
sys.path.insert(0, f"{A}/clinvar"); sys.path.append(A)
import pandas as pd
from tqdm import tqdm
import bioreason.models.dna_vllm as dv
_SP = dv.SamplingParams
dv.SamplingParams = lambda **kw: _SP(**{**kw, "logprobs": 20})
from eval_clinvar_independent_vllm import initialize_model, load_parquet_dataset
from bioreason.models.dl.processing_dl import DLProcessor
from trl.data_utils import maybe_apply_chat_template


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt_dir", required=True); ap.add_argument("--cache_dir", required=True)
    ap.add_argument("--data", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--batch_size", type=int, default=32); ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    ex = load_parquet_dataset(a.data, truncate_dna_per_side=1024)
    if a.limit: ex = ex[:a.limit]
    model = initialize_model(ckpt_dir=a.ckpt_dir, cache_dir=a.cache_dir, text_model_name="Qwen/Qwen3-1.7B",
        dna_model_name="InstaDeepAI/nucleotide-transformer-v2-500m-multi-species", max_length_dna=2048,
        max_length_text=1024, gpu_memory_utilization=0.4, max_model_len=8192, dna_is_evo2=False,
        dna_embedding_layer=None, ablate_dna="none", dna_fusion_mode="delta_full")
    cap = {}
    _gen = model.text_model.generate
    def gen(*args, **kw):
        o = _gen(*args, **kw); cap["o"] = o; return o
    model.text_model.generate = gen
    tok = model.text_tokenizer
    tid = {l: tok.encode(" " + l, add_special_tokens=False)[0] for l in ("benign", "pathogenic")}
    print("token ids", tid, {l: tok.decode([i]) for l, i in tid.items()}, flush=True)
    proc = DLProcessor(tokenizer=tok, dna_tokenizer=model.dna_tokenizer)
    rows = []
    for i in tqdm(range(0, len(ex), a.batch_size)):
        b = ex[i:i + a.batch_size]
        texts = [maybe_apply_chat_template({**e, "prompt": [m for m in e["prompt"] if m["role"] != "assistant"]}, proc)["prompt"]
                 + "<think>\nAnswer:" for e in b]
        pr = proc(text=texts, batch_dna_sequences=[e["dna_sequences"] for e in b], return_tensors="pt", padding=True,
                  padding_side="left", add_special_tokens=False, max_length_text=model.max_length_text,
                  max_length_dna=model.max_length_dna, dna_fusion_mode=model.dna_fusion_mode)
        outs = model.generate(input_ids=pr["input_ids"], attention_mask=pr["attention_mask"],
                              dna_tokenized=pr.get("dna_tokenized"), batch_idx_map=pr.get("batch_idx_map"),
                              temperature=0.0, top_p=1.0, max_new_tokens=1, stop=["<|im_end|>"])
        for e, txt, vo in zip(b, outs, cap["o"]):
            lp = vo.outputs[0].logprobs[0]
            g = {l: (lp[t].logprob if t in lp else float("-inf")) for l, t in tid.items()}
            m = max(g.values())
            z = sum(math.exp(v - m) for v in g.values()) if m > float("-inf") else float("nan")
            p = math.exp(g["pathogenic"] - m) / z if z == z else float("nan")
            mass = sum(math.exp(v) for v in g.values())
            rows.append({"variation_id": e["variation_id"], "label": e["answer"].strip().lower().strip(".,!?\"'"),
                         "lp_benign": g["benign"], "lp_pathogenic": g["pathogenic"], "p_pathogenic": p,
                         "label_mass": mass, "top_token": txt})
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    d = pd.DataFrame(rows); d.to_csv(a.out, index=False)
    print(f"n={len(d)} acc={((d.p_pathogenic > .5).map({True: 'pathogenic', False: 'benign'}) == d.label).mean():.4f} "
          f"median label mass={d.label_mass.median():.4f} min={d.label_mass.min():.4f}", flush=True)


if __name__ == "__main__":
    main()
