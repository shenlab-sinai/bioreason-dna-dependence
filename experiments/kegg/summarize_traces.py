"""KEGG trace-intervention summary. Reads <run>/interventions.csv (eval_kegg_trace_interventions.py
--phase score) and reports, per model and condition:
  forced-choice accuracy (Wilson CI), free-answer substring-match accuracy, agreement with the forced answer
  after the full own trace, exact McNemar's test of forced correctness against the full own trace;
  trace swap: follows_inserted / keeps_own / neither (forced and free), with iid bootstrap CIs, over all rows
  and over rows whose full-own-trace forced answer was correct (the trace follow rate).
  python summarize_traces.py   -> trace_results.csv, trace_results.txt
"""

import os

BIOREASON_DATA = os.environ.get("BIOREASON_DATA", "data")

import glob, os, sys
import numpy as np
import pandas as pd
from scipy.stats import binomtest

R = f"{BIOREASON_DATA}/kegg_trace_evals"
HERE = os.path.join(os.environ.get("BIOREASON_ANALYSIS", "analysis"), "kegg_traces")   # output folder
os.makedirs(HERE, exist_ok=True)
B = 2000
rng = np.random.default_rng(0)
COND_ORDER = ["trunc_0", "trunc_0.25", "trunc_0.5", "trunc_0.75", "trunc_1", "swap_raw", "swap_label", "swap_hard"]


def wilson(k, n, z=1.96):
    if n == 0:
        return np.nan, np.nan
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return 100 * (c - h), 100 * (c + h)


def boot(x):
    x = np.asarray(x, float)
    if len(x) == 0:
        return np.nan, np.nan
    m = x[rng.integers(0, len(x), (B, len(x)))].mean(1)
    return 100 * np.percentile(m, 2.5), 100 * np.percentile(m, 97.5)


def mcnemar(a, b):
    w, l = int((a & ~b).sum()), int((~a & b).sum())
    return w, l, (binomtest(w, w + l).pvalue if w + l else 1.0)


def b(s):
    return s.astype(str).str.lower().eq("true")


rows = []
smoke = "--smoke" in sys.argv
for f in sorted(glob.glob(f"{R}/*/interventions.csv")):
    run = os.path.basename(os.path.dirname(f))
    if run.startswith("smoke") != smoke:
        continue
    df = pd.read_csv(f)
    for c in ["correct", "correct_free", "agrees_full", "follows_inserted", "keeps_own", "neither",
              "follows_inserted_free", "keeps_own_free", "trace_names_donor"]:
        df[c] = b(df[c])
    full = df[df.cond == "trunc_1"].set_index("idx")
    own_ok = (full.own_forced == full.ground_truth)
    for cond in [c for c in COND_ORDER if c in set(df.cond)]:
        g = df[df.cond == cond].set_index("idx")
        n, k = len(g), int(g.correct.sum())
        lo, hi = wilson(k, n)
        common = g.index.intersection(full.index)
        w, l, p = mcnemar(g.loc[common, "correct"].values, full.loc[common, "correct"].values)
        r = dict(run=run, cond=cond, n=n, acc_forced=100 * k / n, acc_lo=lo, acc_hi=hi,
                 acc_free=100 * g.correct_free.mean(), agrees_full=100 * g.agrees_full.mean(),
                 vs_full_W=w, vs_full_L=l, vs_full_p=p, mean_trace_chars=g.trace_chars.mean())
        if cond.startswith("swap"):
            ok = g.index.intersection(own_ok[own_ok].index)
            for sub, idx in (("", g.index), ("_ownok", ok)):
                h = g.loc[idx]
                r[f"n{sub}"] = len(h)
                for m in ["follows_inserted", "keeps_own", "neither", "follows_inserted_free", "keeps_own_free"]:
                    r[f"{m}{sub}"] = 100 * h[m].mean() if len(h) else np.nan
                r[f"follows_lo{sub}"], r[f"follows_hi{sub}"] = boot(h.follows_inserted)
            r["trace_names_donor"] = 100 * g.trace_names_donor.mean()
        rows.append(r)

out = pd.DataFrame(rows)
tag = "_smoke" if smoke else ""
out.to_csv(f"{HERE}/trace_results{tag}.csv", index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
with open(f"{HERE}/trace_results{tag}.txt", "w") as fh:
    fh.write("KEGG trace interventions -- forced choice over training-set disease names after 'Answer:'; real target DNA.\n")
    fh.write("vs_full = exact McNemar of forced correctness vs trunc_1 (full own trace). _ownok = rows whose full-trace answer was correct.\n\n")
    if len(out):
        fh.write("== Truncation / forced accuracy ==\n")
        fh.write(out[["run", "cond", "n", "acc_forced", "acc_lo", "acc_hi", "acc_free", "agrees_full", "vs_full_W", "vs_full_L",
                      "vs_full_p", "mean_trace_chars"]].round(3).to_string(index=False) + "\n\n")
        s = out[out.cond.str.startswith("swap")]
        if len(s):
            fh.write("== Swap: does the answer follow the inserted donor trace? ==\n")
            fh.write(s[["run", "cond", "n", "follows_inserted", "follows_lo", "follows_hi", "keeps_own", "neither",
                        "follows_inserted_free", "n_ownok", "follows_inserted_ownok", "follows_lo_ownok", "follows_hi_ownok",
                        "keeps_own_ownok", "trace_names_donor"]].round(2).to_string(index=False) + "\n")
print(open(f"{HERE}/trace_results{tag}.txt").read())
