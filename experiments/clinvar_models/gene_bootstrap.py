"""Gene-level bootstrap for paired model comparisons (genes resampled with replacement).
Usage: python gene_bootstrap.py A:B [A:B ...]   (evaluation output directories)
"""

import os

BIOREASON_WORK = os.environ.get("BIOREASON_WORK", "work")

import sys, numpy as np, pandas as pd
from eval_loader import load
from sklearn.metrics import f1_score
from scipy.stats import binomtest
G = pd.read_csv(f"{BIOREASON_WORK}/outputs/clinvar_labels/perturbations/swap_partners.csv",
                dtype={"variation_id": str})[["variation_id", "gene"]]
B = 2000
rng = np.random.default_rng(0)

def f1(y, p):
    # binary macro-F1 with unparsed counted as wrong (labels restricted to benign/pathogenic)
    return 100 * f1_score(y, p, labels=[0, 1], average="macro", zero_division=0)

def enc(s):
    s = s.astype(str).str.lower()
    return np.where(s == "pathogenic", 1, np.where(s == "benign", 0, -1))

for spec in sys.argv[1:]:
    a, b = spec.split(":")
    A, _ = load(a); Bd, _ = load(b)
    m = A[["variation_id", "ground_truth", "predicted_label"]].merge(
        Bd[["variation_id", "predicted_label"]], on="variation_id", suffixes=("_a", "_b")).merge(G, on="variation_id")
    y, pa, pb = enc(m.ground_truth), enc(m.predicted_label_a), enc(m.predicted_label_b)
    genes = m.gene.values
    ug, inv = np.unique(genes, return_inverse=True)
    idx_by_g = [np.where(inv == g)[0] for g in range(len(ug))]
    d0 = f1(y, pa) - f1(y, pb)
    ds, dsi = [], []
    for _ in range(B):
        gs = rng.integers(0, len(ug), len(ug))
        ii = np.concatenate([idx_by_g[g] for g in gs])
        ds.append(f1(y[ii], pa[ii]) - f1(y[ii], pb[ii]))
        jj = rng.integers(0, len(y), len(y))
        dsi.append(f1(y[jj], pa[jj]) - f1(y[jj], pb[jj]))
    lo, hi = np.percentile(ds, [2.5, 97.5]); li, hii = np.percentile(dsi, [2.5, 97.5])
    ca, cb = pa == y, pb == y
    w, l = int((ca & ~cb).sum()), int((~ca & cb).sum())
    print(f"{a[:60]:60s} vs {b[:60]:60s} n={len(m)} genes={len(ug)} F1 {f1(y,pa):.2f} vs {f1(y,pb):.2f} "
          f"d={d0:+.2f} geneCI[{lo:+.2f},{hi:+.2f}] iidCI[{li:+.2f},{hii:+.2f}] W/L {w}/{l} p={binomtest(w,w+l).pvalue:.2g}", flush=True)
