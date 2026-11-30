"""Linear probes on frozen NT-500M embeddings (+ text) for KEGG disease prediction.

Train on `train` (1,159); hyperparameters chosen by 5-fold CV on train only; evaluated on val+test
(290, the same set BioReason is scored on). Reports exact-match accuracy and macro-F1 over all
classes, plus the train/eval overlap of reference sequences and network strings.
"""

import os

BIOREASON_ANALYSIS = os.environ.get("BIOREASON_ANALYSIS", "analysis")

import argparse, json, re
import numpy as np
from scipy.sparse import hstack, csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

ap = argparse.ArgumentParser()
ap.add_argument("--emb", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--heldout", choices=["question", "gene"], default=None,
                help="Use a held-out split (question or gene) from splits/kegg/kegg_splits.csv; evaluation = its val + test rows. Logistic regression only.")
a = ap.parse_args()

# allow_pickle is needed only for the object-dtype string columns (answer, question) of .npz files
# written by probe/extract_nt_kegg.py in this same project; never point --emb at untrusted files.
load = lambda s: np.load(f"{a.emb}/kegg_nt_{s}.npz", allow_pickle=True)
tr, va, te = load("train"), load("val"), load("test")
KEYS = ("ref", "var", "local", "answer", "question")
ev = {k: np.concatenate([va[k], te[k]]) for k in KEYS}
if a.heldout:
    import pandas as pd
    h = pd.read_csv(f"{BIOREASON_ANALYSIS}/kegg_heldout_splits.csv")
    src = {"train": tr, "val": va, "test": te}
    rows = {k: np.stack([src[s][k][i] for s, i in zip(h.orig_split, h.orig_idx)]) if k in ("ref", "var", "local")
            else np.array([src[s][k][i] for s, i in zip(h.orig_split, h.orig_idx)], dtype=object) for k in KEYS}
    assert (rows["question"] == h.question.values).all(), "npz row order != heldout csv orig_idx"
    m_tr = (h[f"split_{a.heldout}"] == "train").values
    tr = {k: v[m_tr] for k, v in rows.items()}
    ev = {k: v[~m_tr] for k, v in rows.items()}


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
labels = sorted(set(ytr) | set(yev))


def dna(d, kind):
    if kind == "ref":
        return d["ref"]
    if kind == "var":
        return d["var"]
    if kind == "delta":
        return d["var"] - d["ref"]
    if kind == "local":
        return d["local"]
    if kind == "ref+delta":
        return np.hstack([d["ref"], d["var"] - d["ref"]])
    if kind == "ref+local":
        return np.hstack([d["ref"], d["local"]])
    raise ValueError(kind)


def fit_eval(Xtr, Xev, clf_name):
    if clf_name == "logreg":
        est = LogisticRegression(max_iter=2000)
        grid = {"C": [0.01, 0.1, 1, 10]}
    else:
        est = LinearSVC(max_iter=5000)
        grid = {"C": [0.001, 0.01, 0.1, 1]}
    gs = GridSearchCV(est, grid, cv=5, scoring="accuracy", n_jobs=-1).fit(Xtr, ytr)
    pred = gs.predict(Xev)
    return {"acc": float(accuracy_score(yev, pred)), "macro_f1": float(f1_score(yev, pred, average="macro", labels=labels)),
            "best_C": gs.best_params_["C"], "cv_acc": float(gs.best_score_)}, pred


res = {"overlap": {
    "eval_ref_seq_in_train": float(np.mean([any(np.array_equal(r, x) for x in tr["ref"]) for r in ev["ref"]])),
    "eval_network_in_train": float(np.mean([t in set(txt_tr) for t in txt_ev])),
}, "n_train": len(ytr), "n_eval": len(yev), "n_classes": len(labels)}

preds = {}
print(res, flush=True)
for feat in (("ref", "delta", "local") if a.heldout else ("ref", "var", "delta", "local", "ref+delta", "ref+local")):
    sc = StandardScaler().fit(dna(tr, feat))
    Xtr, Xev = sc.transform(dna(tr, feat)), sc.transform(dna(ev, feat))
    for clf in (("logreg",) if a.heldout else ("logreg", "svm")):
        r, p = fit_eval(Xtr, Xev, clf)
        res[f"dna[{feat}]/{clf}"] = r
        preds[f"dna[{feat}]/{clf}"] = p
        print(f"dna[{feat}]/{clf}", r, flush=True)
for clf in (("logreg",) if a.heldout else ("logreg", "svm")):
    r, p = fit_eval(T_tr, T_ev, clf)
    res[f"text/{clf}"] = r; preds[f"text/{clf}"] = p
    print(f"text/{clf}", r, flush=True)
for feat in (("ref", "ref+delta") if a.heldout else ("ref", "ref+delta", "ref+local")):
    sc = StandardScaler().fit(dna(tr, feat))
    w = 1.0 / np.sqrt(dna(tr, feat).shape[1])  # keep DNA block comparable in scale to the TF-IDF block
    Xtr = hstack([T_tr, csr_matrix(sc.transform(dna(tr, feat)) * w)]).tocsr()
    Xev = hstack([T_ev, csr_matrix(sc.transform(dna(ev, feat)) * w)]).tocsr()
    for clf in (("logreg",) if a.heldout else ("logreg", "svm")):
        r, p = fit_eval(Xtr, Xev, clf)
        res[f"text+dna[{feat}]/{clf}"] = r; preds[f"text+dna[{feat}]/{clf}"] = p
        print(f"text+dna[{feat}]/{clf}", r, flush=True)

json.dump(res, open(f"{a.out}/kegg_probe_results{'_heldout_' + a.heldout if a.heldout else ''}.json", "w"), indent=2)
np.savez(f"{a.out}/kegg_probe_preds{'_heldout_' + a.heldout if a.heldout else ''}.npz", question=ev["question"], truth=yev, **{k.replace("/", "__"): v for k, v in preds.items()})
for k, v in res.items():
    print(k, v if not isinstance(v, dict) else {x: (round(y, 4) if isinstance(y, float) else y) for x, y in v.items()})
