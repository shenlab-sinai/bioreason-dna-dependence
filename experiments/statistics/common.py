"""Shared helpers for the statistics scripts in this folder (data loading, gene-level bootstrap and
permutation tests, McNemar's and Durkalski tests).
"""

import os

BIOREASON_DATA = os.environ.get("BIOREASON_DATA", "data")
BIOREASON_WORK = os.environ.get("BIOREASON_WORK", "work")
BIOREASON_ANALYSIS = os.environ.get("BIOREASON_ANALYSIS", "analysis")

import glob
import os
import json

import numpy as np
import pandas as pd
from scipy.stats import binomtest, chi2, norm

A = f"{BIOREASON_DATA}"
S = f"{BIOREASON_WORK}/outputs"
BK = f"{A}/clinvar_evals_archive"
NEW = f"{A}/clinvar_evals"
E = f"{A}/clinvar_eval_data"
CL = f"{S}/clinvar_labels"
P = f"{BIOREASON_ANALYSIS}"
HERE = f"{BIOREASON_ANALYSIS}/reanalysis"

SP = pd.read_csv(f"{E}/perturbations/swap_partners.csv", dtype={"variation_id": str, "partner_id": str})
GENE = SP.set_index("variation_id").gene
T1K = set(pd.read_parquet(f"{E}/greedy_trace_subset/test_1k.parquet", columns=["variation_id"]).variation_id.astype(str))


def wilson(k, n, z=1.959964):
    if n == 0:
        return (np.nan, np.nan)
    ph = k / n
    d = 1 + z * z / n
    c = (ph + z * z / (2 * n)) / d
    h = z * np.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / d
    return max(0.0, 100 * (c - h)), min(100.0, 100 * (c + h))


def mcnemar_exact(ca, cb):
    w, l = int((ca & ~cb).sum()), int((~ca & cb).sum())
    return w, l, (binomtest(w, w + l).pvalue if w + l else 1.0)


def eval_dir(d):
    """Locate an evaluation output directory by its name."""
    if d.startswith("/"):
        return d
    for root in (S, BK, NEW):
        if glob.glob(f"{root}/{d}/eval_test_*.csv") or os.path.exists(f"{root}/{d}/partial_test.jsonl"):
            return f"{root}/{d}"
    return None


def load_eval(d):
    """Per-example ClinVar LLM eval -> DataFrame indexed by variation_id with truth/pred (lower-case)."""
    p = eval_dir(d)
    if p is None:
        return None
    cs = sorted(glob.glob(f"{p}/eval_test_*.csv"))
    if cs:
        df = pd.read_csv(cs[-1], dtype={"variation_id": str}, usecols=lambda c: c != "generated_text")
        src = cs[-1]
    else:
        src = f"{p}/partial_test.jsonl"
        rows = []
        with open(src) as f:
            for line in f:
                r = json.loads(line)
                r.pop("generated_text", None)
                rows.append(r)
        df = pd.DataFrame(rows)
        df["variation_id"] = df.variation_id.astype(str)
    df = df[["variation_id", "ground_truth", "predicted_label"]].drop_duplicates("variation_id").copy()
    for c in ("ground_truth", "predicted_label"):
        df[c] = df[c].astype(str).str.lower().str.strip()
    df = df.set_index("variation_id")
    df.attrs["src"] = src
    return df


# ---------------------------------------------------------------- fast, cluster-aware macro-F1 machinery
def conf_counts(y, p):
    """Per-row one-hot of (TP_path, FP_path, FN_path, TN_path); 'unclear' predictions count as wrong for both classes.
    Macro-F1 over {benign, pathogenic}: F1_path from (TPp, FPp, FNp); F1_ben from (TPb, FPb, FNb) where
    TPb = y=b & p=b, FPb = y!=b & p=b, FNb = y=b & p!=b."""
    yp, pp = (y == "pathogenic"), (p == "pathogenic")
    yb, pb = (y == "benign"), (p == "benign")
    return np.stack([yp & pp, ~yp & pp, yp & ~pp, yb & pb, ~yb & pb, yb & ~pb, (y == p)], 1).astype(float)


def f1_from(C):
    """C[..., 7] summed counts -> macro-F1 (%) and accuracy numerator. Works on stacked arrays."""
    tpp, fpp, fnp, tpb, fpb, fnb = (C[..., i] for i in range(6))
    with np.errstate(invalid="ignore", divide="ignore"):
        fp_ = np.where(2 * tpp + fpp + fnp > 0, 2 * tpp / (2 * tpp + fpp + fnp), 0)
        fb_ = np.where(2 * tpb + fpb + fnb > 0, 2 * tpb / (2 * tpb + fpb + fnb), 0)
    return 50 * (fp_ + fb_)


def macro_f1(y, p):
    return float(f1_from(conf_counts(np.asarray(y), np.asarray(p)).sum(0)))


def gene_groups(ids):
    g = pd.Series(list(ids)).map(GENE).fillna("NA").values
    ug, inv = np.unique(g, return_inverse=True)
    return ug, inv


def per_gene(M, inv, G):
    out = np.zeros((G, M.shape[1]))
    np.add.at(out, inv, M)
    return out


def cluster_paired(y, pa, pb, ids, B=10000, seed=0, runs=None):
    """Gene-clustered inference for macro-F1 and accuracy differences (a - b).
    Returns dict with point estimates, cluster-bootstrap percentile CI (B gene resamples), gene-level sign-flip
    permutation p (B random flips; a and b swapped for all variants of a gene), iid exact McNemar, Durkalski and
    Obuchowski cluster-adjusted McNemar for accuracy."""
    rng = np.random.default_rng(seed)
    y, pa, pb = map(np.asarray, (y, pa, pb))
    ug, inv = gene_groups(ids)
    G = len(ug)
    Ca, Cb = per_gene(conf_counts(y, pa), inv, G), per_gene(conf_counts(y, pb), inv, G)
    n = len(y)
    nk = np.bincount(inv, minlength=G).astype(float)
    f1a, f1b = f1_from(Ca.sum(0)), f1_from(Cb.sum(0))
    acca, accb = 100 * Ca[:, 6].sum() / n, 100 * Cb[:, 6].sum() / n
    dF, dA = f1a - f1b, acca - accb
    # bootstrap
    W = rng.multinomial(G, np.ones(G) / G, size=B).astype(float)  # B x G gene weights
    SA, SB, NN = W @ Ca, W @ Cb, W @ nk
    bF = f1_from(SA) - f1_from(SB)
    bA = 100 * (SA[:, 6] - SB[:, 6]) / NN
    # sign-flip permutation
    Fl = rng.integers(0, 2, size=(B, G)).astype(float)
    D = Cb - Ca
    PA = Ca.sum(0) + Fl @ D
    PB = Cb.sum(0) - Fl @ D
    pF = f1_from(PA) - f1_from(PB)
    pA = 100 * (PA[:, 6] - PB[:, 6]) / n
    perm_pF = (1 + (np.abs(pF) >= abs(dF) - 1e-12).sum()) / (B + 1)
    perm_pA = (1 + (np.abs(pA) >= abs(dA) - 1e-12).sum()) / (B + 1)
    # McNemar iid
    ca, cb = (pa == y), (pb == y)
    w, l, p_iid = mcnemar_exact(ca, cb)
    # Durkalski (2003): X2 = (sum_k (b_k - c_k))^2 / sum_k (b_k - c_k)^2
    bk = np.bincount(inv, weights=(ca & ~cb).astype(float), minlength=G)
    ck = np.bincount(inv, weights=(~ca & cb).astype(float), minlength=G)
    den = ((bk - ck) ** 2).sum()
    X2d = ((bk - ck).sum()) ** 2 / den if den > 0 else 0.0
    p_durk = float(chi2.sf(X2d, 1))
    # Obuchowski (1998) clustered paired proportions
    xa, xb = Ca[:, 6], Cb[:, 6]
    p1, p2 = xa.sum() / n, xb.sum() / n
    f = G / ((G - 1) * n * n)
    v1 = f * ((xa - nk * p1) ** 2).sum()
    v2 = f * ((xb - nk * p2) ** 2).sum()
    cv = f * ((xa - nk * p1) * (xb - nk * p2)).sum()
    se = np.sqrt(max(v1 + v2 - 2 * cv, 1e-300))
    z = (p1 - p2) / se
    p_obu = float(2 * norm.sf(abs(z)))
    return dict(n=n, n_genes=G, f1_a=f1a, f1_b=f1b, d_f1=dF, f1_ci_lo=np.percentile(bF, 2.5), f1_ci_hi=np.percentile(bF, 97.5),
                p_perm_f1=perm_pF, acc_a=acca, acc_b=accb, d_acc=dA, acc_ci_lo=np.percentile(bA, 2.5),
                acc_ci_hi=np.percentile(bA, 97.5), p_perm_acc=perm_pA, W=w, L=l, p_mcnemar_iid=p_iid,
                p_durkalski=p_durk, X2_durkalski=X2d, p_obuchowski=p_obu, z_obuchowski=z,
                obu_ci_lo=100 * (p1 - p2 - 1.959964 * se), obu_ci_hi=100 * (p1 - p2 + 1.959964 * se))


def fmt_p(p):
    if p is None or (isinstance(p, float) and np.isnan(p)):
        return "NA"
    return f"{p:.2g}"
