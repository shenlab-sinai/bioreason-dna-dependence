"""Supplementary checks: (1) KEGG DNA contributions under exact-match scoring (exact match after the last
"Answer:"), (2) gene-level P values for comparisons otherwise given with variant-level P only, (3) bootstrap
range of the hint reliability above which the hard-call combination follows the hint in every conflict.
Writes kegg_exact_vs_substring.csv, gene_level_p_values.csv and hint_switch_reliability_bootstrap.csv.
"""
import glob, os, sys
import numpy as np, pandas as pd
from scipy.stats import binomtest
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *

# ---- (1) KEGG strict vs loose contrasts
def ld(d):
    return pd.read_csv(sorted(glob.glob(f"{S}/{d}/dna_vllm_kegg_eval_results_*.csv"))[-1])
rows = []
for sp, spn in (("rel", "released"), ("q", "held-out-question"), ("g", "held-out-gene")):
    for m in ("1p7b", "4b"):
        try:
            a = ld(f"eval_kegg_{sp}_dna_{m}_none")
        except Exception:
            continue
        for c in ("nucshuf", "embshuf", "swap"):
            try:
                b = ld(f"eval_kegg_{sp}_dna_{m}_{c}")
            except Exception:
                continue
            for col in ("is_correct", "is_correct_strict"):
                x, y = a[col].astype(bool).values, b[col].astype(bool).values
                W, L = int((x & ~y).sum()), int((~x & y).sum())
                n = len(x); d = x.mean() - y.mean()
                se = np.sqrt(((W + L) / n - d * d) / n)
                rows.append(dict(split=spn, model=m, cond=c, rule=col, n=n, intact=100 * x.mean(), perturbed=100 * y.mean(),
                                 d_pp=100 * d, ci90_lo=100 * (d - 1.6449 * se), ci90_hi=100 * (d + 1.6449 * se), W=W, L=L,
                                 p_mcnemar=binomtest(W, W + L, 0.5).pvalue if W + L else 1.0))
pd.DataFrame(rows).to_csv(f"{HERE}/kegg_exact_vs_substring.csv", index=False)

# ---- (2) clustered P
def pair(da, db, sub=None, label="", B=10000, seed=3):
    a, b = load_eval(da), load_eval(db)
    ix = a.index.intersection(b.index).sort_values()
    if sub is not None:
        ix = ix[ix.isin(sub)]
    y = a.loc[ix, "ground_truth"].values
    r = cluster_paired(y, a.loc[ix, "predicted_label"].values, b.loc[ix, "predicted_label"].values, ix, B=B, seed=seed)
    return dict(comparison=label, n=len(ix), d_f1=r["d_f1"], ci_lo=r["f1_ci_lo"], ci_hi=r["f1_ci_hi"], p_perm=r["p_perm_f1"],
                p_durkalski=r["p_durkalski"], p_mcnemar_iid=r["p_mcnemar_iid"])
R = "eval_clinvar_json_evidence_gptoss_reasoning_delta_full_nt"
out = [pair("eval_clinvar_dna4_none_full", "eval_clinvar_c3_ep4_none_full",
            label="DNA-only replicate A minus mismatched-evidence model, full test set")]
Pq = f"{A}/probe_out/clinvar"
s = pd.read_csv(f"{Pq}/preds_local_rbfsvm.csv", dtype={"variation_id": str}).set_index("variation_id")
for nm, d in (("replicate A", "eval_clinvar_dna4_none_full"), ("main model", "eval_clinvar_dna_s24_ep4_none_full"),
              ("replicate B", "eval_clinvar_dna_s25_ep4_none_full")):
    e = load_eval(d); ix = e.index.intersection(s.index).sort_values()
    y = np.where(s.loc[ix, "label"].values == 1, "pathogenic", "benign")
    pb = np.where(s.loc[ix, "d"].values > 0, "pathogenic", "benign")
    r = cluster_paired(y, e.loc[ix, "predicted_label"].values, pb, ix, B=10000, seed=1)
    out.append(dict(comparison=f"DNA-only {nm} minus RBF SVM, full test set", n=len(ix), d_f1=r["d_f1"], ci_lo=r["f1_ci_lo"],
                    ci_hi=r["f1_ci_hi"], p_perm=r["p_perm_f1"], p_durkalski=r["p_durkalski"], p_mcnemar_iid=r["p_mcnemar_iid"]))
pd.DataFrame(out).to_csv(f"{HERE}/gene_level_p_values.csv", index=False)

# ---- (3) switch reliability bootstrap (variants resampled within gene clusters)
DD, OUTS = f"{A}/hint_data", f"{A}/hint_evals"
man = pd.read_csv(f"{DD}/manifest_test1k.csv", dtype={"variation_id": str})
truth = man.label.values
f = sorted(glob.glob(f"{A}/hint_evals/eval_c000/eval_test_*.csv"))
f = sorted(glob.glob(f"{A}/hint_evals/eval_c000/eval_test_*.csv")) or sorted(glob.glob(f"{A}/hint_evals/eval_c000/*.csv"))
import re
r_ = pd.read_csv(f[-1], dtype={"variation_id": str}, usecols=["variation_id", "predicted_label"])
e_ = pd.read_parquet(f"{DD}/eval_c000.parquet", columns=["variation_id", "cond", "row"])
r_["cond"], r_["row"] = e_.cond.values, e_.row.values
g = r_[r_.cond == "nohint"].sort_values("row")
assert (g.variation_id.values == man.variation_id.values).all()
dp = (g.predicted_label.str.lower().values == "pathogenic"); yp = truth == "pathogenic"
ug, inv = gene_groups(man.variation_id); G = len(ug)
idx = [np.where(inv == k)[0] for k in range(G)]
rng = np.random.default_rng(0)
sw = []
for _ in range(10000):
    ii = np.concatenate([idx[k] for k in rng.integers(0, G, G)])
    t = dp[ii][yp[ii]].mean(); fpr = dp[ii][~yp[ii]].mean()
    llr_p = np.log(t / fpr); llr_b = -np.log((1 - t) / (1 - fpr))
    sw.append(1 / (1 + np.exp(-max(llr_p, llr_b))))
t0, f0 = dp[yp].mean(), dp[~yp].mean()
pt = 1 / (1 + np.exp(-max(np.log(t0 / f0), -np.log((1 - t0) / (1 - f0)))))
pd.DataFrame([dict(TPR=t0, FPR=f0, switch_r=pt, lo=np.percentile(sw, 2.5), hi=np.percentile(sw, 97.5),
                   frac_boot_switch_above_0p8472=float((np.array(sw) > 0.8472).mean()))]).to_csv(f"{HERE}/hint_switch_reliability_bootstrap.csv", index=False)
print("done")
