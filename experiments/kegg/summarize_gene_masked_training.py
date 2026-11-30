"""Paired DNA-contribution table for the KEGG models evaluated on the full DNA window and for the models
trained with the gene name masked. Accuracy = substring match after the last "Answer:", matched on
example_id (row in concat(test, val), identical across conditions of one split). Exact McNemar's test,
Wilson 95% CI, and the DNA follow rate under swap from the perturbation manifest.
  python summarize_gene_masked_training.py -> kegg_gene_masking_results.txt / kegg_gene_masking_results.csv
"""

import os

BIOREASON_DATA = os.environ.get("BIOREASON_DATA", "data")
BIOREASON_WORK = os.environ.get("BIOREASON_WORK", "work")

import glob, os
import numpy as np
import pandas as pd
from scipy.stats import binomtest

A = f"{BIOREASON_DATA}"
O = f"{A}/kegg_gene_masked_evals"
OLD = f"{BIOREASON_WORK}/outputs"
HERE = os.path.join(os.environ.get("BIOREASON_ANALYSIS", "analysis"), "kegg_gene_masking")   # output folder
os.makedirs(HERE, exist_ok=True)
SPLIT = {"rel": "data", "q": "heldout_question", "g": "heldout_gene"}


def load(d):
    fs = sorted(glob.glob(f"{d}/*results*.csv"))
    if not fs:
        return None
    df = pd.read_csv(fs[-1])
    return df.set_index("example_id").sort_index()


def truthy(s):
    return s.astype(str).str.lower().isin(["true", "1", "1.0"])


def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return 100 * (c - h), 100 * (c + h)


def norm(x):
    return "".join(ch for ch in str(x).lower() if ch.isalnum())


rows = []


def contrast(block, model, split, intact_dir, pert_dir, cond):
    a, b = load(intact_dir), load(pert_dir)
    if a is None or b is None:
        rows.append(dict(block=block, model=model, split=split, cond=cond, note="missing"))
        return
    idx = a.index.intersection(b.index)
    ca, cb = truthy(a.loc[idx, "is_correct"]).values, truthy(b.loc[idx, "is_correct"]).values
    w, l = int((ca & ~cb).sum()), int((~ca & cb).sum())
    r = dict(block=block, model=model, split=split, cond=cond, n=len(idx), acc_intact=100 * ca.mean(), acc_pert=100 * cb.mean(),
             contribution=100 * (ca.mean() - cb.mean()), W=w, L=l, mcnemar_p=binomtest(w, w + l).pvalue if w + l else 1.0)
    if cond == "swap":
        man = pd.read_csv(f"{A}/kegg_data/perturbations/{SPLIT[split]}/manifest.csv").set_index("example_id")
        sel = [i for i in idx if ca[list(idx).index(i)] and man.loc[i, "partner_label"] != man.loc[i, "label"]]
        pred = b.loc[sel, "predicted_answer"].map(norm)
        r["swap_n"] = len(sel)
        r["swap_follows_partner"] = 100 * np.mean([norm(man.loc[i, "partner_label"]) in p for i, p in zip(sel, pred)]) if sel else np.nan
        r["swap_keeps_own"] = 100 * np.mean([norm(man.loc[i, "label"]) in p for i, p in zip(sel, pred)]) if sel else np.nan
    rows.append(r)


def acc_row(block, model, split, d, cond):
    a = load(d)
    if a is None:
        rows.append(dict(block=block, model=model, split=split, cond=cond, note="missing")); return
    c = truthy(a["is_correct"]).values
    lo, hi = wilson(c.sum(), len(c))
    rows.append(dict(block=block, model=model, split=split, cond=cond, n=len(c), acc_intact=100 * c.mean(), acc_lo=lo, acc_hi=hi))


for tag, model in (("rel_dna_1p7b", "1.7B"), ("rel_dna_4b", "4B"), ("q_dna_1p7b", "1.7B"), ("g_dna_1p7b", "1.7B")):
    sp = tag.split("_")[0]
    base = f"{O}/eval_kegg_{tag}_none_t0"
    for c in (["embshuf"] if tag == "rel_dna_1p7b" else []) + ["nucshuf", "swap"]:
        contrast("full_window", model, sp, base, f"{O}/eval_kegg_{tag}_{c}_t0", c)
    contrast("full_vs_central_window", model, sp, f"{OLD}/eval_kegg_{tag}_none", base, "window(t1024 minus t0)")

for sp in ("rel", "q"):
    for arm, model in (("concat", "1.7B DNA concat"), ("delta", "1.7B DNA delta_full")):
        base = f"{O}/eval_kegg_genemask_{sp}_{arm}_none"
        acc_row("gene_masked_training", model, sp, base, "none")
        for c in ("nucshuf", "swap"):
            contrast("gene_masked_training", model, sp, base, f"{O}/eval_kegg_genemask_{sp}_{arm}_{c}", c)
        contrast("gene_masked_dna_vs_text", model + " vs text-only", sp, base, f"{O}/eval_kegg_genemask_{sp}_txt_none", "dna(minus)txt")
    acc_row("gene_masked_training", "1.7B text-only", sp, f"{O}/eval_kegg_genemask_{sp}_txt_none", "none")
    acc_row("ref_unmasked_train_masked_eval", "1.7B DNA concat", sp, f"{OLD}/eval_kegg_{sp}_dna_1p7b_genemask", "genemask(t1024)")
    acc_row("ref_unmasked_train_masked_eval", "1.7B text-only", sp, f"{OLD}/eval_kegg_{sp}_txt_1p7b_genemask", "genemask(t1024)")

df = pd.DataFrame(rows)
df.to_csv(f"{HERE}/kegg_gene_masking_results.csv", index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30); pd.set_option("display.max_rows", 200)
txt = df.round(3).to_string(index=False)
open(f"{HERE}/kegg_gene_masking_results.txt", "w").write(txt + "\n")
print(txt)
