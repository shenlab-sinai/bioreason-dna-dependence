"""ClinVar gene-holdout: classical classifiers on FROZEN NT-500M embeddings (no LLM).

Answers "is the LLM better than XGBoost / a linear classifier on the same DNA representation?"
Features from probe/extract_nt_clinvar.py. Hyperparameters picked on val, fit on train, scored
once on test (n=9,998, same rows as every LLM eval). Writes per-variant test probabilities to
<probe_out>/clinvar/preds_<name>.csv for paired comparisons against the LLM evals.
"""

import os

BIOREASON_DATA = os.environ.get("BIOREASON_DATA", "data")

import os
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

D = f"{BIOREASON_DATA}/probe_out/clinvar"
S = {s: np.load(f"{D}/clinvar_nt_{s}.npz", allow_pickle=True) for s in ("train", "val", "test")}
FEATS = {
    "local (var-ref, variant window)": lambda z: z["local"],
    "var-ref (mean-pooled)": lambda z: z["var"] - z["ref"],
    "ref+var+local": lambda z: np.hstack([z["ref"], z["var"], z["local"]]),
}


def score(y, p):
    pred = (p > 0.5).astype(int)
    return accuracy_score(y, pred), f1_score(y, pred, average="macro")


ytr, yva, yte = S["train"]["label"], S["val"]["label"], S["test"]["label"]
print(f"train={len(ytr)} val={len(yva)} test={len(yte)} test pathogenic frac={yte.mean():.3f}", flush=True)
for name, fn in FEATS.items():
    Xtr, Xva, Xte = (fn(S[s]).astype(np.float32) for s in ("train", "val", "test"))
    sc = StandardScaler().fit(Xtr)
    best = None
    for C in (1e-4, 1e-3, 1e-2, 1e-1):
        m = LogisticRegression(C=C, max_iter=2000).fit(sc.transform(Xtr), ytr)
        f = score(yva, m.predict_proba(sc.transform(Xva))[:, 1])[1]
        if best is None or f > best[0]:
            best = (f, C, m)
    p_lr = best[2].predict_proba(sc.transform(Xte))[:, 1]
    xgb = XGBClassifier(n_estimators=2000, max_depth=6, learning_rate=0.05, subsample=0.8, colsample_bytree=0.5,
                        tree_method="hist", early_stopping_rounds=50, eval_metric="logloss", n_jobs=8)
    xgb.fit(Xtr, ytr, eval_set=[(Xva, yva)], verbose=False)
    p_xgb = xgb.predict_proba(Xte)[:, 1]
    for tag, p in (("logreg", p_lr), ("xgboost", p_xgb)):
        acc, f1 = score(yte, p)
        print(f"{name:35s} {tag:8s} test acc={100*acc:.2f} macroF1={100*f1:.2f}", flush=True)
        safe = name.split(" ")[0].replace("+", "_")
        pd.DataFrame({"variation_id": S["test"]["variation_id"], "label": yte, "p": p}).to_csv(f"{D}/preds_{safe}_{tag}.csv", index=False)
    print(f"  (logreg C={best[1]:g}, xgb best_iter={xgb.best_iteration})", flush=True)
