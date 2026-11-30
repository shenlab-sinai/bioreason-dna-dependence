"""Score the ClinVar perturbation evaluations (sequence shuffle, DNA swap, gene-name masking, embedding
shuffle). Incomplete runs are scored on the rows that exist (partial_test.jsonl).
"""

import os

BIOREASON_WORK = os.environ.get("BIOREASON_WORK", "work")
BIOREASON_ANALYSIS = os.environ.get("BIOREASON_ANALYSIS", "analysis")

import os, numpy as np, pandas as pd
from eval_loader import load
from sklearn.metrics import f1_score
from scipy.stats import binomtest
O = f"{BIOREASON_WORK}/outputs"
SP = pd.read_csv(f"{O}/clinvar_labels/perturbations/swap_partners.csv", dtype={"variation_id": str, "partner_id": str})
T1K = set(pd.read_parquet(f"{O}/clinvar_labels/greedy_trace_subset/test_1k.parquet", columns=["variation_id"]).variation_id.astype(str)) \
    if False else None
import polars as pl
T1K = set(pl.read_parquet(f"{O}/clinvar_labels/greedy_trace_subset/test_1k.parquet", columns=["variation_id"])["variation_id"].cast(str))
G = SP.set_index("variation_id").gene
R = "eval_clinvar_json_evidence_gptoss_reasoning_delta_full_nt"
# Models at the lowest validation loss are also scored; they are not reported in the paper.
ARMS = {
  "DNA-only 1.7B, replicate A": dict(intact="eval_clinvar_dna4_none_full", embshuf="eval_clinvar_dna4_embshuf_full",
                              nucshuf="eval_clinvar_dna4_nucshuf_full", swap="eval_clinvar_dna4_swap_full"),
  "DNA-only 1.7B, replicate A, lowest validation loss": dict(intact="eval_clinvar_dna1_none_full", embshuf="eval_clinvar_dna1_embshuf_full"),
  "DNA+evidence 1.7B, replicate A, lowest validation loss": dict(intact="eval_clinvar_nr_none_full", embshuf="eval_clinvar_nr_embshuf_full",
                                                                 nucshuf="eval_clinvar_nr_nucshuf_full", swap="eval_clinvar_nr_swap_full",
                                                                 genemask="eval_clinvar_nr_genemask_full"),
  "Reasoning model 1.7B": dict(intact=f"{R}_1p7b_greedy1k_none_latestckpt", embshuf=f"{R}_1p7b_greedy1k_shuffle_latestckpt",
                        nucshuf="eval_clinvar_r17_nucshuf_1k", swap="eval_clinvar_r17_swap_1k", genemask="eval_clinvar_r17_genemask_1k"),
  "Reasoning model 4B": dict(intact=f"{R}_4b_greedy1k_none_latestckpt", embshuf=f"{R}_4b_greedy1k_shuffle_latestckpt",
                      nucshuf="eval_clinvar_r4_nucshuf_1k", swap="eval_clinvar_r4_swap_1k", genemask="eval_clinvar_r4_genemask_1k"),
}
rng = np.random.default_rng(0)
def f1(y, p): return 100 * f1_score(y, p, labels=["benign", "pathogenic"], average="macro", zero_division=0)
def gene_ci(m, a, b, B=10000):
    g = m.variation_id.map(G).values; ug, inv = np.unique(g, return_inverse=True)
    idx = [np.where(inv == k)[0] for k in range(len(ug))]; ds = []
    y, pa, pb = m.ground_truth.values, m[a].values, m[b].values
    for _ in range(B):
        ii = np.concatenate([idx[k] for k in rng.integers(0, len(ug), len(ug))])
        ds.append(f1(y[ii], pa[ii]) - f1(y[ii], pb[ii]))
    return np.percentile(ds, [2.5, 97.5])
def get(d):
    if not os.path.isdir(f"{O}/{d}"): return None
    df, src = load(d)
    if df is None: return None
    df = df[["variation_id", "ground_truth", "predicted_label"]].copy()
    df["predicted_label"] = df.predicted_label.astype(str).str.lower()
    return df
rows, conf = [], []
for arm, runs in ARMS.items():
    I = get(runs["intact"])
    if I is None: print(arm, "intact missing"); continue
    for scope in (["full", "1k"] if len(I) > 1000 else ["1k"]):
        Is = I if scope == "full" else I[I.variation_id.isin(T1K)]
        rows.append(dict(arm=arm, scope=scope, cond="intact", n=len(Is), f1=round(f1(Is.ground_truth, Is.predicted_label), 2)))
        for c in ("embshuf", "nucshuf", "swap", "genemask"):
            if c not in runs: continue
            P = get(runs[c])
            if P is None: continue
            m = Is.merge(P[["variation_id", "predicted_label"]], on="variation_id", suffixes=("", "_p"))
            if len(m) == 0: continue
            ca, cb = m.predicted_label == m.ground_truth, m.predicted_label_p == m.ground_truth
            w, l = int((ca & ~cb).sum()), int((~ca & cb).sum())
            fi, fp = f1(m.ground_truth, m.predicted_label), f1(m.ground_truth, m.predicted_label_p)
            lo, hi = gene_ci(m, "predicted_label", "predicted_label_p")
            rows.append(dict(arm=arm, scope=scope, cond=c, n=len(m), f1=round(fp, 2), intact_f1_matched=round(fi, 2),
                             contribution=round(fi - fp, 2), gene_ci=f"[{lo:+.1f},{hi:+.1f}]",
                             flip_pct=round(100 * (m.predicted_label != m.predicted_label_p).mean(), 1),
                             p=f"{binomtest(w, w + l).pvalue:.2g}" if w + l else "1"))
            if c == "swap":
                mm = m.merge(SP[["variation_id", "partner_label"]], on="variation_id")
                mm = mm[mm.predicted_label == mm.ground_truth]  # follow-rate denominator: correct with intact inputs
                conf.append(dict(arm=arm, scope=scope, n_correct_intact=len(mm),
                                 follows_text_or_own=round(100 * (mm.predicted_label_p == mm.ground_truth).mean(), 1),
                                 follows_swapped_DNA=round(100 * (mm.predicted_label_p == mm.partner_label).mean(), 1),
                                 neither=round(100 * (~mm.predicted_label_p.isin(["benign", "pathogenic"])).mean(), 1)))
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 20)
R_ = pd.DataFrame(rows); print(R_.to_string(index=False)); print()
print(pd.DataFrame(conf).to_string(index=False))
R_.to_csv(os.path.expanduser(f"{BIOREASON_ANALYSIS}/clinvar_perturbations/perturbation_results.csv"), index=False)
pd.DataFrame(conf).to_csv(os.path.expanduser(f"{BIOREASON_ANALYSIS}/clinvar_perturbations/perturbation_follow_rates.csv"), index=False)
