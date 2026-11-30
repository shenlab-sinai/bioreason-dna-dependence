"""Macro-F1 of DNA+evidence replicate A (final checkpoint) and its paired difference from DNA-only
replicate A. Recomputes replicate B first as a check.
"""

import os

BIOREASON_CODE = os.environ.get("BIOREASON_CODE", ".")
BIOREASON_DATA = os.environ.get("BIOREASON_DATA", "data")
BIOREASON_ANALYSIS = os.environ.get("BIOREASON_ANALYSIS", "analysis")

import sys; sys.path.insert(0, f"{BIOREASON_CODE}/experiments/statistics")
from common import *
from scipy.stats import binomtest
from sklearn.metrics import f1_score
f1 = lambda y, p: 100*f1_score(y, p, labels=["benign","pathogenic"], average="macro", zero_division=0)
A = f"{BIOREASON_DATA}"
SP = pd.read_csv(f"{A}/clinvar_eval_data/perturbations/swap_partners.csv", dtype={"variation_id":str,"partner_id":str}).set_index("variation_id")
def row(nf, ns, sw):
    a = load_eval(nf); y = a.ground_truth.str.lower(); p = a.predicted_label.astype(str).str.lower()
    out = {"F1_full": round(f1(y, p), 2), "n_full": len(a)}
    ix = a.index[a.index.isin(T1K)]
    for c, d in (("nuc", ns), ("swap", sw)):
        b = load_eval(d); j = ix.intersection(b.index); t = y[j]; x = p[j]; z = b.loc[j].predicted_label.astype(str).str.lower()
        out[c+"_contrib"] = round(f1(t, x) - f1(t, z), 2); out[c+"_n"] = len(j)
        if c == "swap":
            ok = x == t; pl = SP.loc[j, "partner_label"].str.lower()
            out["follow"] = round(100*(z[ok] == pl[ok]).mean(), 1); out["n_ok"] = int(ok.sum())
    return out
def pair(da, db):
    a, b = load_eval(da), load_eval(db); ix = a.index.intersection(b.index).sort_values()
    r = cluster_paired(a.loc[ix,"ground_truth"].values, a.loc[ix,"predicted_label"].values, b.loc[ix,"predicted_label"].values, ix, B=10000, seed=1)
    return {k: r[k] for k in ("n","f1_a","f1_b","d_f1","f1_ci_lo","f1_ci_hi","p_perm_f1","W","L","p_mcnemar_iid")}
print("repB check", row("eval_clinvar_fus_s25_ep4_none_full","eval_clinvar_fus_s25_ep4_nucshuf_1k","eval_clinvar_fus_s25_ep4_swap_1k"))
print("repB pair", pair("eval_clinvar_fus_s25_ep4_none_full","eval_clinvar_dna_s25_ep4_none_full"))
print("replicate A row", row("eval_clinvar_fus_s23_ep4_none_full","eval_clinvar_fus_s23_ep4_nucshuf_1k","eval_clinvar_fus_s23_ep4_swap_1k"))
print("replicate A pair", pair("eval_clinvar_fus_s23_ep4_none_full","eval_clinvar_dna4_none_full"))
def pooled(pairs, seed=1):
    Y, PA, PB, I = [], [], [], []
    for da, db in pairs:
        a, b = load_eval(da), load_eval(db); ix = a.index.intersection(b.index).sort_values()
        Y += list(a.loc[ix,"ground_truth"]); PA += list(a.loc[ix,"predicted_label"]); PB += list(b.loc[ix,"predicted_label"]); I += list(ix)
    r = cluster_paired(np.array(Y), np.array(PA), np.array(PB), I, B=10000, seed=seed)
    return {k: round(float(r[k]), 3) for k in ("d_f1","f1_ci_lo","f1_ci_hi","p_perm_f1","p_durkalski")}
MAIN = ("eval_clinvar_fus_s24_ep4_none_full","eval_clinvar_dna_s24_ep4_none_full")
RB = ("eval_clinvar_fus_s25_ep4_none_full","eval_clinvar_dna_s25_ep4_none_full")
RA = ("eval_clinvar_fus_s23_ep4_none_full","eval_clinvar_dna4_none_full")
a, b = load_eval(RA[0]), load_eval(RA[1]); ix = a.index.intersection(b.index).sort_values()
r = cluster_paired(a.loc[ix,"ground_truth"].values, a.loc[ix,"predicted_label"].values, b.loc[ix,"predicted_label"].values, ix, B=10000, seed=3)
print("replicate A durkalski", r["p_durkalski"], "perm", r["p_perm_f1"])
print("pooled main+B", pooled([MAIN, RB]))
print("pooled all3", pooled([MAIN, RA, RB]))
def pooled_mean(pairs, B=10000, seed=1):
    """Methods definition: mean of per-run differences; same gene resample/flip for every run."""
    allg = set(); data = []
    for da, db in pairs:
        a, b = load_eval(da), load_eval(db); ix = a.index.intersection(b.index).sort_values()
        y = a.loc[ix,"ground_truth"].values; data.append((y, a.loc[ix,"predicted_label"].values, b.loc[ix,"predicted_label"].values, ix))
        allg |= set(pd.Series(list(ix)).map(GENE).fillna("NA"))
    ug = np.array(sorted(allg)); G = len(ug); gi = {g: i for i, g in enumerate(ug)}
    rng = np.random.default_rng(seed); W = rng.multinomial(G, np.ones(G)/G, size=B).astype(float); Fl = rng.integers(0, 2, size=(B, G)).astype(float)
    d0, bd, pd_ = [], [], []
    for y, pa, pb, ix in data:
        inv = np.array([gi[g] for g in pd.Series(list(ix)).map(GENE).fillna("NA")])
        Ca, Cb = per_gene(conf_counts(y, pa), inv, G), per_gene(conf_counts(y, pb), inv, G)
        d0.append(f1_from(Ca.sum(0)) - f1_from(Cb.sum(0)))
        bd.append(f1_from(W @ Ca) - f1_from(W @ Cb))
        D = Cb - Ca; pd_.append(f1_from(Ca.sum(0) + Fl @ D) - f1_from(Cb.sum(0) - Fl @ D))
    d = np.mean(d0); bm = np.mean(bd, 0); pm = np.mean(pd_, 0)
    return dict(d=round(d,3), lo=round(np.percentile(bm,2.5),3), hi=round(np.percentile(bm,97.5),3), p=round((1+(np.abs(pm)>=abs(d)-1e-12).sum())/(B+1),3))
print("pooledmean main+B", pooled_mean([MAIN, RB]))
print("pooledmean all3", pooled_mean([MAIN, RA, RB]))
