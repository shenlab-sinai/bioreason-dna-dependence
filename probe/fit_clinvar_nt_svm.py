"""ClinVar gene-disjoint split: SVMs on frozen NT-500M embeddings, same
features, splits and selection protocol as probe/fit_clinvar_nt.py (logreg / XGBoost).

Per feature set: standardise on train, then
  linear SVM (LinearSVC, primal) -- C picked on val;
  RBF SVM (SVC, gamma="scale") -- C picked on val using a 15k-row train subsample (RBF SVC is
  O(n^2) in rows), then the chosen C refit on the full 49,988-row train set.
Scored once on test (n=9,998); per-variant decision values saved for paired comparisons.
"""

import os

BIOREASON_DATA = os.environ.get("BIOREASON_DATA", "data")

import time
import numpy as np, pandas as pd
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC, SVC

D = f"{BIOREASON_DATA}/probe_out/clinvar"
# allow_pickle: our own npz files from probe/extract_nt_clinvar.py (variation_id may be an object array)
S = {s: np.load(f"{D}/clinvar_nt_{s}.npz", allow_pickle=True) for s in ("train", "val", "test")}
FEATS = {
    "local (var-ref, variant window)": lambda z: z["local"],
    "var-ref (mean-pooled)": lambda z: z["var"] - z["ref"],
    "ref+var+local": lambda z: np.hstack([z["ref"], z["var"], z["local"]]),
}


def score(y, d):
    pred = (d > 0).astype(int)
    return accuracy_score(y, pred), f1_score(y, pred, average="macro")


ytr, yva, yte = S["train"]["label"], S["val"]["label"], S["test"]["label"]
sub = np.random.RandomState(0).choice(len(ytr), 15000, replace=False)
print(f"train={len(ytr)} (rbf C-search subsample {len(sub)}) val={len(yva)} test={len(yte)}", flush=True)
for name, fn in FEATS.items():
    sc = StandardScaler().fit(fn(S["train"]).astype(np.float32))
    Xtr, Xva, Xte = (sc.transform(fn(S[s]).astype(np.float32)) for s in ("train", "val", "test"))
    safe = name.split(" ")[0].replace("+", "_")

    best = None
    for C in (1e-3, 1e-2, 1e-1):
        m = LinearSVC(C=C, dual=False, max_iter=5000).fit(Xtr, ytr)
        f = score(yva, m.decision_function(Xva))[1]
        if best is None or f > best[0]:
            best = (f, C, m)
    d_lin = best[2].decision_function(Xte)
    acc, f1 = score(yte, d_lin)
    print(f"{name:35s} linearSVM test acc={100*acc:.2f} macroF1={100*f1:.2f}  (C={best[1]:g}, val F1={100*best[0]:.2f})", flush=True)
    pd.DataFrame({"variation_id": S["test"]["variation_id"], "label": yte, "d": d_lin}).to_csv(f"{D}/preds_{safe}_linsvm.csv", index=False)

    best = None
    for C in (1.0, 10.0):
        t = time.time()
        m = SVC(C=C, kernel="rbf", gamma="scale", cache_size=8000).fit(Xtr[sub], ytr[sub])
        f = score(yva, m.decision_function(Xva))[1]
        print(f"  rbf C={C:g} on 15k subsample: val macroF1={100*f:.2f} ({time.time()-t:.0f}s)", flush=True)
        if best is None or f > best[0]:
            best = (f, C)
    t = time.time()
    m = SVC(C=best[1], kernel="rbf", gamma="scale", cache_size=8000).fit(Xtr, ytr)
    d_rbf = m.decision_function(Xte)
    acc, f1 = score(yte, d_rbf)
    print(f"{name:35s} rbfSVM    test acc={100*acc:.2f} macroF1={100*f1:.2f}  (C={best[1]:g}, full-train fit {time.time()-t:.0f}s)", flush=True)
    pd.DataFrame({"variation_id": S["test"]["variation_id"], "label": yte, "d": d_rbf}).to_csv(f"{D}/preds_{safe}_rbfsvm.csv", index=False)
