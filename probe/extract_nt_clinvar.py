"""Frozen NT-500M embeddings for the gene-holdout ClinVar variants (ref + variant), for the
"DNA + linear classifier" baseline.

Uses the same centered 2,048 bp window the DNA-LLMs see (truncate_dna_per_side=1024 on the
4,096 bp parquet sequences; the variant sits at position 2,048). Per variant saves mean-pooled
ref, mean-pooled var, and a local-delta vector (mean of var-ref hidden states over a +/-20 token
window around the token with the largest change), mirroring probe/extract_nt_kegg.py.
Output: <out>/clinvar_nt_{split}.npz with ref, var, local, variation_id, label (1=pathogenic).
"""

import os

BIOREASON_WORK = os.environ.get("BIOREASON_WORK", "work")

import argparse, os
import numpy as np, pandas as pd, torch
from transformers import AutoModelForMaskedLM, AutoTokenizer

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--cache-dir", default=f"{BIOREASON_WORK}/cache")
ap.add_argument("--bs", type=int, default=32)
ap.add_argument("--half-window", type=int, default=1024)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
NAME = "InstaDeepAI/nucleotide-transformer-v2-500m-multi-species"
tok = AutoTokenizer.from_pretrained(NAME, trust_remote_code=True, cache_dir=a.cache_dir)
model = AutoModelForMaskedLM.from_pretrained(NAME, trust_remote_code=True, cache_dir=a.cache_dir).cuda().eval()
GH = f"{BIOREASON_WORK}/outputs/clinvar_labels/dna_llm_dataset_gene_holdout"
SPLITS = {"train": "train_motif_evidence_json_v1.parquet", "val": "val_motif_evidence_json_v1.parquet",
          "test": "test_motif_evidence_json_v1.parquet"}


def center(s):
    c = len(s) // 2
    return s[max(0, c - a.half_window): c + a.half_window]


@torch.no_grad()
def embed_pairs(refs, vars_):
    R, V, L = [], [], []
    for i in range(0, len(refs), a.bs):
        both = [center(s) for s in refs[i:i + a.bs]] + [center(s) for s in vars_[i:i + a.bs]]
        enc = tok(both, return_tensors="pt", padding=True, truncation=True, max_length=1000)
        enc = {k: v.cuda() for k, v in enc.items()}
        with torch.autocast("cuda", dtype=torch.bfloat16):
            h = model(**enc, output_hidden_states=True).hidden_states[-1]
        h = h.float(); m = enc["attention_mask"]; b = len(both) // 2
        for j in range(b):
            n = int(min(m[j].sum(), m[j + b].sum()))
            r, v = h[j, :n], h[j + b, :n]
            c = int((v - r).norm(dim=-1).argmax())
            lo, hi = max(0, c - 20), min(n, c + 21)
            R.append(r.mean(0).cpu().numpy()); V.append(v.mean(0).cpu().numpy())
            L.append((v[lo:hi] - r[lo:hi]).mean(0).cpu().numpy())
        if i % (a.bs * 100) == 0:
            print(f"  {i}/{len(refs)}", flush=True)
    return np.stack(R), np.stack(V), np.stack(L)


for split, f in SPLITS.items():
    df = pd.read_parquet(f"{GH}/{f}", columns=["variation_id", "reference_sequence", "variant_sequence", "answer"])
    R, V, L = embed_pairs(df.reference_sequence.tolist(), df.variant_sequence.tolist())
    np.savez(f"{a.out}/clinvar_nt_{split}.npz", ref=R, var=V, local=L,
             variation_id=df.variation_id.astype(str).values.astype("U"),
             label=(df.answer.str.strip().str.lower() == "pathogenic").astype(int).values)
    print(split, len(df), R.shape, flush=True)
