"""Why sequence shuffle lowers KEGG exact-match accuracy but not substring-match accuracy: categorize
the answer (text after the last "Answer:") of every question that was an exact match with intact DNA.
"""

import os

BIOREASON_CODE = os.environ.get("BIOREASON_CODE", ".")
BIOREASON_DATA = os.environ.get("BIOREASON_DATA", "data")
BIOREASON_ANALYSIS = os.environ.get("BIOREASON_ANALYSIS", "analysis")

import glob, re, sys, os
import pandas as pd
sys.path.insert(0, f"{BIOREASON_CODE}/experiments/statistics")
S = f"{BIOREASON_DATA}/clinvar_evals_archive"
def ld(d):
    return pd.read_csv(sorted(glob.glob(f"{S}/{d}/dna_vllm_kegg_eval_results_*.csv"))[-1])
def ans(t):
    t = str(t).split("</think>")[-1]
    t = t.split("Answer:")[-1] if "Answer:" in t else t
    return re.sub(r"[^\w\s]", " ", t.lower()).split()
out = []
for sp, m in (("rel", "1p7b"), ("q", "1p7b"), ("rel", "4b"), ("g", "1p7b")):
    a, b = ld(f"eval_kegg_{sp}_dna_{m}_none"), ld(f"eval_kegg_{sp}_dna_{m}_nucshuf")
    if sp == "rel" and m == "1p7b": print(a.columns.tolist())
    assert len(a) == len(b)
    tc = [c for c in a.columns if "generated" in c or "response" in c][0]
    gc = [c for c in a.columns if c in ("ground_truth", "answer", "gold")][0]
    na = a[tc].map(ans).map(len); nb = b[tc].map(ans).map(len)
    xs, ys = a.is_correct_strict.astype(bool), b.is_correct_strict.astype(bool)
    xl, yl = a.is_correct.astype(bool), b.is_correct.astype(bool)
    lost = xs & ~ys; gained = ~xs & ys
    r = dict(split=sp, model=m, n=len(a), strict_intact=xs.sum(), strict_shuf=ys.sum(), lost=lost.sum(), gained=gained.sum(),
             lost_still_loose_correct=(lost & yl).sum(), lost_loose_wrong=(lost & ~yl).sum(),
             gained_was_loose_correct=(gained & xl).sum(),
             ans_words_intact_median=na.median(), ans_words_shuf_median=nb.median(),
             ans_words_intact_mean=round(na.mean(), 2), ans_words_shuf_mean=round(nb.mean(), 2),
             frac_loose_nonexact_intact=round(((xl & ~xs).mean()) * 100, 1), frac_loose_nonexact_shuf=round(((yl & ~ys).mean()) * 100, 1))
    out.append(r)
    if sp == "rel" and m == "1p7b":
        ex = a[lost].index[:6]
        for i in ex:
            print("GOLD:", a.loc[i, gc], "\n INTACT:", " ".join(ans(a.loc[i, tc]))[:200], "\n SHUF:", " ".join(ans(b.loc[i, tc]))[:300], "\n")
R = pd.DataFrame(out); print(R.T)
R.to_csv(f"{BIOREASON_ANALYSIS}/clinvar_supplementary/exact_match_answers.csv", index=False)
