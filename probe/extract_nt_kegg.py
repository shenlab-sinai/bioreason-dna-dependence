"""Frozen NT-500M embeddings for the KEGG variants (ref + variant), for linear-probe baselines.

Per variant saves, for each split: mean-pooled ref, mean-pooled var, and a local-delta vector
(mean of var-ref hidden states over a +/-20 token window around the token with the largest
change). No position assumption: the window is found from the embeddings themselves.
Output: <out>/kegg_nt_{split}.npz with ref, var, local, answer, question.
"""

import os

BIOREASON_WORK = os.environ.get("BIOREASON_WORK", "work")

import argparse, glob, os
import numpy as np, pandas as pd, torch
from transformers import AutoModelForMaskedLM, AutoTokenizer

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--cache-dir", default=f"{BIOREASON_WORK}/cache")
ap.add_argument("--bs", type=int, default=16)
ap.add_argument("--max-length", type=int, default=2048)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
NAME = "InstaDeepAI/nucleotide-transformer-v2-500m-multi-species"
tok = AutoTokenizer.from_pretrained(NAME, trust_remote_code=True, cache_dir=a.cache_dir)
model = AutoModelForMaskedLM.from_pretrained(NAME, trust_remote_code=True, cache_dir=a.cache_dir).cuda().eval()
base = glob.glob(os.path.expanduser("~/.cache/huggingface/hub/datasets--wanglab--kegg/snapshots/*/data/"))[0]


@torch.no_grad()
def embed(seqs):
    outs = []
    for i in range(0, len(seqs), a.bs):
        enc = tok(seqs[i:i + a.bs], return_tensors="pt", padding=True, truncation=True, max_length=a.max_length)
        enc = {k: v.cuda() for k, v in enc.items()}
        h = model(**enc, output_hidden_states=True).hidden_states[-1].float()
        m = enc["attention_mask"].unsqueeze(-1).float()
        for j in range(h.shape[0]):
            n = int(m[j].sum())
            outs.append(h[j, :n].cpu())
    return outs


for split in ("train", "val", "test"):
    df = pd.read_parquet(f"{base}{split}-00000-of-00001.parquet")
    ref = embed(df.reference_sequence.tolist())
    var = embed(df.variant_sequence.tolist())
    R, V, L = [], [], []
    for r, v in zip(ref, var):
        n = min(len(r), len(v))
        d = (v[:n] - r[:n]).norm(dim=-1)
        c = int(d.argmax())
        lo, hi = max(0, c - 20), min(n, c + 21)
        R.append(r.mean(0).numpy()); V.append(v.mean(0).numpy()); L.append((v[lo:hi] - r[lo:hi]).mean(0).numpy())
    np.savez(f"{a.out}/kegg_nt_{split}.npz", ref=np.stack(R), var=np.stack(V), local=np.stack(L),
             answer=df.answer.values, question=df.question.values)
    print(split, len(df), np.stack(R).shape, flush=True)
