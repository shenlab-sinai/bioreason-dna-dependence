"""Paired statistics for the released BioReason (Evo 2) SFT and RL checkpoints under the test-time
perturbations: exact McNemar's test of substring-match correctness against intact inputs, Wilson 95% CI
on accuracy. -> summarize_released_checkpoints.csv/txt
"""

import os

BIOREASON_DATA = os.environ.get("BIOREASON_DATA", "data")

import glob
import pandas as pd
from scipy.stats import binomtest


def proportion_confint(k, n, method="wilson", z=1.959964):
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / d
    return c - h, c + h
O = f"{BIOREASON_DATA}/released_checkpoint_evals"
rows = []
for m in ("sft", "rl"):
    load = lambda c: pd.read_csv(glob.glob(f"{O}/eval_{m}_data_{c}/*results*.csv")[0]).set_index("example_id").is_correct.astype(bool)
    base = load("none")
    lo, hi = proportion_confint(base.sum(), len(base), method="wilson")
    rows.append(dict(model=m, cond="none", n=len(base), acc=100 * base.mean(), lo=100 * lo, hi=100 * hi))
    for c in ("embshuf", "nucshuf", "swap", "genemask"):
        p = load(c).reindex(base.index)
        w, l = int((base & ~p).sum()), int((~base & p).sum())
        lo, hi = proportion_confint(p.sum(), len(p), method="wilson")
        rows.append(dict(model=m, cond=c, n=len(p), acc=100 * p.mean(), lo=100 * lo, hi=100 * hi,
                         d_vs_none=100 * (base.mean() - p.mean()), lost=w, gained=l,
                         mcnemar_p=binomtest(w, w + l).pvalue if w + l else 1.0))
R = pd.DataFrame(rows).round(3)
R.to_csv("summarize_released_checkpoints.csv", index=False); open("summarize_released_checkpoints.txt", "w").write(R.to_string(index=False)); print(R.to_string(index=False))
