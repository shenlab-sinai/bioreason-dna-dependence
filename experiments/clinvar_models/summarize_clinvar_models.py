"""Summarize the ClinVar DNA-only, DNA+evidence, warm-start and mismatched-evidence models: macro-F1,
exact McNemar's test, gene-level bootstrap CIs, and DNA follow rates (among variants answered correctly
with intact inputs, the percentage that move to the swap donor's label). Perturbation contrasts use the
1,000-variant test subset.
  python summarize_clinvar_models.py  -> clinvar_model_results.csv, clinvar_follow_rates.csv, clinvar_model_pairs.csv, clinvar_model_results.txt
"""

import os

BIOREASON_DATA = os.environ.get("BIOREASON_DATA", "data")
BIOREASON_WORK = os.environ.get("BIOREASON_WORK", "work")
BIOREASON_ANALYSIS = os.environ.get("BIOREASON_ANALYSIS", "analysis")

import glob, io, os, sys, json
import numpy as np, pandas as pd
from sklearn.metrics import f1_score
from scipy.stats import binomtest
sys.path.insert(0, os.path.expanduser(f"{BIOREASON_ANALYSIS}/clinvar_perturbations"))
from eval_loader import load

DATA_ROOT = f"{BIOREASON_DATA}"
NEW = f"{DATA_ROOT}/clinvar_evals"
BK = f"{DATA_ROOT}/clinvar_evals_archive"
E = f"{DATA_ROOT}/clinvar_eval_data"
HERE = os.path.join(os.environ.get("BIOREASON_ANALYSIS", "analysis"), "clinvar_models")   # output folder
os.makedirs(HERE, exist_ok=True)
SP = pd.read_csv(f"{E}/perturbations/swap_partners.csv", dtype={"variation_id": str, "partner_id": str})
G = SP.set_index("variation_id").gene
T1K = set(pd.read_parquet(f"{E}/greedy_trace_subset/test_1k.parquet", columns=["variation_id"]).variation_id.astype(str))
rng = np.random.default_rng(0)


def f1(y, p):
    return 100 * f1_score(y, p, labels=["benign", "pathogenic"], average="macro", zero_division=0)


def path(d):
    for root in (f"{BIOREASON_WORK}/outputs", BK, NEW):
        if glob.glob(f"{root}/{d}/eval_test_*.csv") or os.path.exists(f"{root}/{d}/partial_test.jsonl"):
            return f"{root}/{d}"
    return None


def get(d):
    p = path(d)
    if p is None:
        return None
    df, _ = load(p)
    df = df[["variation_id", "ground_truth", "predicted_label"]].drop_duplicates("variation_id").copy()
    for c in ("ground_truth", "predicted_label"):
        df[c] = df[c].astype(str).str.lower()
    return df.set_index("variation_id")


def gene_ci(y, pa, pb, ids, B=10000):
    g = pd.Series(ids).map(G).fillna("NA").values
    ug, inv = np.unique(g, return_inverse=True)
    idx = [np.where(inv == k)[0] for k in range(len(ug))]
    ds = []
    for _ in range(B):
        ii = np.concatenate([idx[k] for k in rng.integers(0, len(ug), len(ug))])
        ds.append(f1(y[ii], pa[ii]) - f1(y[ii], pb[ii]))
    return np.percentile(ds, [2.5, 97.5])


def paired(A, Bdf):
    ix = A.index.intersection(Bdf.index)
    y, pa, pb = A.loc[ix, "ground_truth"].values, A.loc[ix, "predicted_label"].values, Bdf.loc[ix, "predicted_label"].values
    w, l = int(((pa == y) & (pb != y)).sum()), int(((pa != y) & (pb == y)).sum())
    lo, hi = gene_ci(y, pa, pb, ix)
    return dict(n=len(ix), f1a=f1(y, pa), f1b=f1(y, pb), d=f1(y, pa) - f1(y, pb), lo=lo, hi=hi, W=w, L=l,
                p=binomtest(w, w + l).pvalue if w + l else 1.0)


# Every model is evaluated at the final checkpoint ("ep4", epoch 5 of 5). Models selected by the lowest validation
# loss ("lowest_val_loss") are also summarized; they are not reported in the paper. The confidence intervals printed in
# the paper are computed by clinvar_model_comparisons.py, main_model_stats.py and replicate_a_stats.py.
REPLICATE_A = "eval_clinvar_"   # replicate A (seed 23) runs were evaluated in the perturbation batch
MODELS = {
    ("DNA-only", 23, "ep4"): dict(intact=REPLICATE_A + "dna4_none_full", nucshuf=REPLICATE_A + "dna4_nucshuf_full",
                                  swap=REPLICATE_A + "dna4_swap_full"),
    ("DNA-only", 23, "lowest_val_loss"): dict(intact=REPLICATE_A + "dna1_none_full"),
    ("DNA+evidence", 23, "lowest_val_loss"): dict(intact=REPLICATE_A + "nr_none_full", nucshuf=REPLICATE_A + "nr_nucshuf_full",
                                                  swap=REPLICATE_A + "nr_swap_full"),
}
for arm, a in (("DNA-only", "dna"), ("DNA+evidence", "fus")):
    for s in (24, 25):
        MODELS[(arm, s, "ep4")] = dict(intact=f"eval_clinvar_{a}_s{s}_ep4_none_full", nucshuf=f"eval_clinvar_{a}_s{s}_ep4_nucshuf_1k",
                                       swap=f"eval_clinvar_{a}_s{s}_ep4_swap_1k")
        b = sorted(glob.glob(f"{NEW}/eval_clinvar_{a}_s{s}_best_*_none_full"))
        MODELS[(arm, s, "lowest_val_loss")] = dict(intact=os.path.basename(b[0]) if b else f"eval_clinvar_{a}_s{s}_best_none_full")
MODELS[("DNA+evidence, warm start", 23, "ep4")] = dict(intact="eval_clinvar_fus_warm_ep4_none_full",
                                                       nucshuf="eval_clinvar_fus_warm_ep4_nucshuf_1k",
                                                       swap="eval_clinvar_fus_warm_ep4_swap_1k")
b = sorted(glob.glob(f"{NEW}/eval_clinvar_fus_warm_best_*_none_full"))
MODELS[("DNA+evidence, warm start", 23, "lowest_val_loss")] = dict(intact=os.path.basename(b[0]) if b else "eval_clinvar_fus_warm_best_none_full")
for selection, run_name in (("ep4", "ep4"), ("lowest_val_loss", "best")):
    MODELS[("DNA+evidence, mismatched evidence", 23, selection)] = dict(
        intact=f"eval_clinvar_c3_{run_name}_none_full", nucshuf=f"eval_clinvar_c3_{run_name}_nucshuf_1k",
        swap=f"eval_clinvar_c3_{run_name}_swap_1k")

rows, conf, D = [], [], {}
for (arm, seed, sel), runs in MODELS.items():
    I = get(runs["intact"])
    if I is None:
        rows.append(dict(arm=arm, seed=seed, ckpt=sel, cond="intact", n=0, note=f"missing {runs['intact']}"))
        continue
    D[(arm, seed, sel)] = I
    rows.append(dict(arm=arm, seed=seed, ckpt=sel, cond="intact_full", n=len(I), f1=f1(I.ground_truth, I.predicted_label),
                     acc=100 * (I.ground_truth == I.predicted_label).mean()))
    I1 = I[I.index.isin(T1K)]
    for c in ("nucshuf", "swap"):
        if c not in runs:
            continue
        Pt = get(runs[c])
        if Pt is None:
            rows.append(dict(arm=arm, seed=seed, ckpt=sel, cond=c, n=0, note=f"missing {runs[c]}"))
            continue
        r = paired(I1, Pt)
        rows.append(dict(arm=arm, seed=seed, ckpt=sel, cond=c, n=r["n"], f1=r["f1b"], intact_f1_1k=r["f1a"], contribution=r["d"],
                         ci_lo=r["lo"], ci_hi=r["hi"], W=r["W"], L=r["L"], p=r["p"]))
        if c == "swap":
            ix = I1.index.intersection(Pt.index)
            m = pd.DataFrame({"truth": I1.loc[ix, "ground_truth"], "pi": I1.loc[ix, "predicted_label"], "ps": Pt.loc[ix, "predicted_label"]})
            m = m.join(SP.set_index("variation_id").partner_label)
            m = m[m.pi == m.truth]
            conf.append(dict(arm=arm, seed=seed, ckpt=sel, n_correct_intact=len(m),
                             follows_own=100 * (m.ps == m.truth).mean(), follows_swapped_DNA=100 * (m.ps == m.partner_label).mean()))

R = pd.DataFrame(rows); C = pd.DataFrame(conf)
# seed summaries (mean +- SD over available seeds)
summ = []
for (arm, sel), g in R[R.cond == "intact_full"].groupby(["arm", "ckpt"]):
    summ.append(dict(arm=arm, ckpt=sel, cond="intact_full F1", seeds=",".join(map(str, g.seed)), mean=g.f1.mean(), sd=g.f1.std(ddof=1) if len(g) > 1 else np.nan))
for (arm, sel, c), g in R[R.cond.isin(["nucshuf", "swap"]) & R.contribution.notna()].groupby(["arm", "ckpt", "cond"]):
    summ.append(dict(arm=arm, ckpt=sel, cond=f"{c} DNA contribution (1k)", seeds=",".join(map(str, g.seed)), mean=g.contribution.mean(),
                     sd=g.contribution.std(ddof=1) if len(g) > 1 else np.nan))
if len(C):
    for (arm, sel), g in C.groupby(["arm", "ckpt"]):
        summ.append(dict(arm=arm, ckpt=sel, cond="swap: % follow swapped DNA", seeds=",".join(map(str, g.seed)), mean=g.follows_swapped_DNA.mean(),
                         sd=g.follows_swapped_DNA.std(ddof=1) if len(g) > 1 else np.nan))
S = pd.DataFrame(summ)
pairs = []
for sel in ("lowest_val_loss", "ep4"):
    for s in (23, 24, 25):
        a, b = ("DNA+evidence", s, sel), ("DNA-only", s, sel)
        if a in D and b in D:
            pairs.append(dict(a=f"DNA+evidence s{s} {sel}", b=f"DNA-only s{s} {sel}", **paired(D[a], D[b])))
for x in [("DNA+evidence, warm start", 23, "ep4"), ("DNA+evidence, warm start", 23, "lowest_val_loss"),
          ("DNA+evidence, mismatched evidence", 23, "lowest_val_loss"), ("DNA+evidence, mismatched evidence", 23, "ep4")]:
    for ref in [("DNA+evidence", 23, "lowest_val_loss"), ("DNA-only", 23, "ep4"), ("DNA-only", 23, "lowest_val_loss")]:
        if x in D and ref in D:
            pairs.append(dict(a=" ".join(map(str, x)), b=" ".join(map(str, ref)), **paired(D[x], D[ref])))
PR = pd.DataFrame(pairs)
for df, n in ((R, "clinvar_model_results"), (C, "clinvar_follow_rates"), (PR, "clinvar_model_pairs"), (S, "clinvar_run_summary")):
    df.to_csv(f"{HERE}/{n}.csv", index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30); pd.set_option("display.max_rows", 200)
buf = io.StringIO()
for t, df in (("Per-run", R), ("Swap conflict (intact-correct rows)", C), ("Seed summary (mean, SD)", S),
              ("Paired comparisons (exact McNemar, gene-clustered 95% CI on F1 diff)", PR)):
    buf.write(f"== {t} ==\n{df.round(3).to_string(index=False) if len(df) else '(none)'}\n\n")
open(f"{HERE}/clinvar_model_results.txt", "w").write(buf.getvalue()); print(buf.getvalue())
