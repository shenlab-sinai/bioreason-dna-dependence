"""KEGG classical baselines: XGBoost and logistic regression on frozen NT-500M DNA features, text features,
and both.

Same features as probe/fit_kegg.py (TF-IDF of the network string and gene symbols, chromosome one-hot;
NT reference, variant-minus-reference and local-window embeddings), fit on training, scored on the
evaluation set (val + test). Writes per-example predictions keyed by (orig_split, orig_idx) so they can be
paired with the LLM evaluations (which list TEST rows then VAL rows).

  python fit_kegg_xgb.py --split released|question|gene --out DIR
"""

import os

BIOREASON_DATA = os.environ.get("BIOREASON_DATA", "data")
BIOREASON_ANALYSIS = os.environ.get("BIOREASON_ANALYSIS", "analysis")

import argparse, json, re, time
import numpy as np
import pandas as pd
from scipy.sparse import hstack, csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

EMB = f"{BIOREASON_DATA}/probe_out"
SPLITS_CSV = f"{BIOREASON_ANALYSIS}/kegg_heldout_splits.csv"
ap = argparse.ArgumentParser()
ap.add_argument("--split", choices=["released", "question", "gene"], required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--nthread", type=int, default=8)
a = ap.parse_args()

# allow_pickle only for the object-dtype string columns written by probe/extract_nt_kegg.py (our own files)
src = {s: np.load(f"{EMB}/kegg_nt_{s}.npz", allow_pickle=True) for s in ("train", "val", "test")}
KEYS = ("ref", "var", "local", "answer", "question")
h = pd.read_csv(SPLITS_CSV)
rows = {k: (np.stack if k in ("ref", "var", "local") else lambda x: np.array(x, dtype=object))(
    [src[s][k][i] for s, i in zip(h.orig_split, h.orig_idx)]) for k in KEYS}
assert (rows["question"] == h.question.values).all(), "npz row order != heldout csv orig_idx"
if a.split == "released":
    m_tr = (h.orig_split == "train").values
else:
    m_tr = (h[f"split_{a.split}"] == "train").values
tr = {k: v[m_tr] for k, v in rows.items()}
ev = {k: v[~m_tr] for k, v in rows.items()}
ev_keys = h.loc[~m_tr, ["orig_split", "orig_idx"]].reset_index(drop=True)


def parse(q):
    chrom = re.search(r"Chromosome Number:\s*(\S+)", q)
    net = re.search(r"Network Definition of the pathway:(.*?)\nGenes in the pathway:", q, re.S)
    genes = re.search(r"Genes in the pathway:(.*)", q, re.S)
    g = genes.group(1).strip() if genes else ""
    syms = " ".join(x.split(";")[0].strip() for x in g.split(" | "))
    return (chrom.group(1) if chrom else "NA"), (net.group(1).strip() if net else ""), syms


def text_blocks(d):
    p = [parse(q) for q in d["question"]]
    return [c for c, _, _ in p], [n + " " + s for _, n, s in p]


chrom_tr, txt_tr = text_blocks(tr)
chrom_ev, txt_ev = text_blocks(ev)
chroms = sorted(set(chrom_tr))
onehot = lambda cs: csr_matrix(np.array([[c == k for k in chroms] for c in cs], dtype=float))
tfidf = TfidfVectorizer(token_pattern=r"[A-Za-z0-9\-]+", min_df=2, sublinear_tf=True).fit(txt_tr)
T_tr = hstack([tfidf.transform(txt_tr), onehot(chrom_tr)]).tocsr()
T_ev = hstack([tfidf.transform(txt_ev), onehot(chrom_ev)]).tocsr()
ytr, yev = tr["answer"], ev["answer"]
cls = np.array(sorted(set(ytr)))
y_int = np.searchsorted(cls, ytr)


def dna(d, kind):
    return {"ref": lambda: d["ref"], "delta": lambda: d["var"] - d["ref"], "local": lambda: d["local"],
            "ref+delta": lambda: np.hstack([d["ref"], d["var"] - d["ref"]])}[kind]()


def fit(Xtr, Xev, clf):
    if clf == "logreg":
        gs = GridSearchCV(LogisticRegression(max_iter=2000), {"C": [0.01, 0.1, 1, 10]}, cv=5,
                          scoring="accuracy", n_jobs=a.nthread).fit(Xtr, ytr)
        return gs.predict(Xev), {"best_C": gs.best_params_["C"], "cv_acc": float(gs.best_score_)}
    # fixed hparams (no CV: within-train CV is itself leaky on KEGG, and the grid would dominate runtime)
    m = XGBClassifier(n_estimators=400, max_depth=4, learning_rate=0.1, subsample=0.8, colsample_bytree=0.5,
                      tree_method="hist", n_jobs=a.nthread, random_state=0)
    m.fit(Xtr, y_int)
    return cls[m.predict(Xev)], {}


preds, res = {}, {"split": a.split, "n_train": int(m_tr.sum()), "n_eval": int((~m_tr).sum())}
feats = []
for f in ("ref", "delta", "local"):
    sc = StandardScaler().fit(dna(tr, f))
    feats.append((f"dna[{f}]", sc.transform(dna(tr, f)), sc.transform(dna(ev, f))))
feats.append(("text", T_tr, T_ev))
for f in ("ref", "ref+delta"):
    sc = StandardScaler().fit(dna(tr, f))
    w = 1.0 / np.sqrt(dna(tr, f).shape[1])  # same block scaling as fit_kegg.py
    feats.append((f"text+dna[{f}]", hstack([T_tr, csr_matrix(sc.transform(dna(tr, f)) * w)]).tocsr(),
                  hstack([T_ev, csr_matrix(sc.transform(dna(ev, f)) * w)]).tocsr()))
for name, Xtr, Xev in feats:
    for clf in ("logreg", "xgb"):
        t0 = time.time()
        p, info = fit(Xtr, Xev, clf)
        k = f"{name}/{clf}"
        preds[k] = p
        res[k] = {"acc": float(np.mean(p == yev)), **info, "sec": round(time.time() - t0, 1)}
        print(k, res[k], flush=True)

out = ev_keys.copy()
out["truth"] = yev
out["question"] = ev["question"]
for k, v in preds.items():
    out[k] = v
out.to_csv(f"{a.out}/classical_preds_{a.split}.csv", index=False)
json.dump(res, open(f"{a.out}/classical_results_{a.split}.json", "w"), indent=2)
