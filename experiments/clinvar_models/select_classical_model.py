"""Select the classical frozen-NT model on validation. Refits the 12 models of probe/fit_clinvar_nt.py and
probe/fit_clinvar_nt_svm.py (3 poolings x {logistic regression, XGBoost, linear SVM, RBF SVM}) with the same
code and hyperparameter search, records validation and test macro-F1, and checks that the test scores
reproduce the saved preds_*.csv. Writes select_classical_model.csv and preds_val_*.csv.
"""

import os

BIOREASON_DATA = os.environ.get("BIOREASON_DATA", "data")
BIOREASON_ANALYSIS = os.environ.get("BIOREASON_ANALYSIS", "analysis")

import time, numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC, SVC
from xgboost import XGBClassifier
D = f"{BIOREASON_DATA}/probe_out/clinvar"
OUT = f"{BIOREASON_ANALYSIS}/clinvar_supplementary"
S = {s: np.load(f"{D}/clinvar_nt_{s}.npz", allow_pickle=True) for s in ("train", "val", "test")}
FEATS = {"local": lambda z: z["local"], "var-ref": lambda z: z["var"] - z["ref"],
         "ref_var_local": lambda z: np.hstack([z["ref"], z["var"], z["local"]])}
f1 = lambda y, s, t: 100 * f1_score(y, (s > t).astype(int), average="macro")
ytr, yva, yte = S["train"]["label"], S["val"]["label"], S["test"]["label"]
sub = np.random.RandomState(0).choice(len(ytr), 15000, replace=False)
rows = []
def rec(feat, fam, sva, ste, thr, hp):
    saved = pd.read_csv(f"{D}/preds_{feat}_{fam}.csv")
    col = "d" if "d" in saved.columns else "p"
    r = dict(pooling=feat, model=fam, val_f1=f1(yva, sva, thr), test_f1=f1(yte, ste, thr),
             saved_test_f1=f1(saved.label.values, saved[col].values, thr), hp=hp)
    rows.append(r); print(r, flush=True)
    pd.DataFrame({"variation_id": S["val"]["variation_id"], "label": yva, "s": sva}).to_csv(f"{OUT}/cls_val/preds_val_{feat}_{fam}.csv", index=False)
import os; os.makedirs(f"{OUT}/cls_val", exist_ok=True)
for feat, fn in FEATS.items():
    Xtr, Xva, Xte = (fn(S[s]).astype(np.float32) for s in ("train", "val", "test"))
    sc = StandardScaler().fit(Xtr); Ztr, Zva, Zte = sc.transform(Xtr), sc.transform(Xva), sc.transform(Xte)
    best = None
    for C in (1e-4, 1e-3, 1e-2, 1e-1):
        m = LogisticRegression(C=C, max_iter=2000).fit(Ztr, ytr); f = f1(yva, m.predict_proba(Zva)[:, 1], .5)
        if best is None or f > best[0]: best = (f, C, m)
    rec(feat, "logreg", best[2].predict_proba(Zva)[:, 1], best[2].predict_proba(Zte)[:, 1], .5, f"C={best[1]}")
    x = XGBClassifier(n_estimators=2000, max_depth=6, learning_rate=0.05, subsample=0.8, colsample_bytree=0.5,
                      tree_method="hist", early_stopping_rounds=50, eval_metric="logloss", n_jobs=8).fit(Xtr, ytr, eval_set=[(Xva, yva)], verbose=False)
    rec(feat, "xgboost", x.predict_proba(Xva)[:, 1], x.predict_proba(Xte)[:, 1], .5, f"best_iter={x.best_iteration} (val used for early stopping)")
    # SVMs: standardise on train (identical to fit_clinvar_nt_svm.py)
    best = None
    for C in (1e-3, 1e-2, 1e-1):
        m = LinearSVC(C=C, dual=False, max_iter=5000).fit(Ztr, ytr); f = f1(yva, m.decision_function(Zva), 0)
        if best is None or f > best[0]: best = (f, C, m)
    rec(feat, "linsvm", best[2].decision_function(Zva), best[2].decision_function(Zte), 0, f"C={best[1]}")
    best = None
    for C in (1.0, 10.0):
        m = SVC(C=C, kernel="rbf", gamma="scale", cache_size=8000).fit(Ztr[sub], ytr[sub]); f = f1(yva, m.decision_function(Zva), 0)
        if best is None or f > best[0]: best = (f, C)
    t = time.time(); m = SVC(C=best[1], kernel="rbf", gamma="scale", cache_size=8000).fit(Ztr, ytr)
    rec(feat, "rbfsvm", m.decision_function(Zva), m.decision_function(Zte), 0, f"C={best[1]} (C on 15k subsample), fit {time.time()-t:.0f}s")
    pd.DataFrame(rows).to_csv(f"{OUT}/select_classical_model.csv", index=False)
R = pd.DataFrame(rows); R.to_csv(f"{OUT}/select_classical_model.csv", index=False)
print(R.sort_values("val_f1", ascending=False).round(2).to_string(index=False))
