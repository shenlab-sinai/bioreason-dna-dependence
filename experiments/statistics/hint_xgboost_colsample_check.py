"""Sensitivity check for the XGBoost hint reference: is its retained DNA skill at high r caused by column
subsampling (colsample_bytree = 0.5 lets half the trees grow without the hint feature)? Refit r = 0.95 and 1
with colsample_bytree = 1.0, otherwise identical to hint_xgboost_missing_hint.py (orig encoding); report no-hint
accuracy under the logit-average and h = 0 encodings.
Output: hint_xgboost_colsample_check.csv
"""
import os, re, sys
import numpy as np, pandas as pd
from xgboost import XGBClassifier
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import A, HERE
DD, PR = f"{A}/hint_data_extra", f"{A}/probe_out/clinvar"
HRE = re.compile(r"classified this variant as (benign|pathogenic)\.")
hv = lambda qs: np.array([0.0 if not (m := HRE.search(q)) else (1.0 if m.group(1) == "pathogenic" else -1.0) for q in qs])
def load(s):
    z = np.load(f"{PR}/clinvar_nt_{s}.npz", allow_pickle=True)
    return {v: i for i, v in enumerate(z["variation_id"].astype(str))}, z["local"]
(tri, trX), (vai, vaX), (tei, teX) = load("train"), load("val"), load("test")
man = pd.read_csv(f"{DD}/manifest_test1k.csv", dtype={"variation_id": str})
X = teX[[tei[v] for v in man.variation_id]]; y = (man.label == "pathogenic").astype(int).values
lab = lambda a: a.str.split(";").str[0].str.strip().str.lower().eq("pathogenic").astype(int).values
lg = lambda p: np.log(np.clip(p, 1e-7, 1 - 1e-7) / (1 - np.clip(p, 1e-7, 1 - 1e-7)))
rows = []
for arm in ("r095", "r100"):
    for cs in (0.5, 1.0):
        tr = pd.read_parquet(f"{DD}/train_{arm}.parquet"); va = pd.read_parquet(f"{DD}/val_{arm}.parquet")
        m = XGBClassifier(n_estimators=2000, max_depth=6, learning_rate=0.05, subsample=0.8, colsample_bytree=cs, tree_method="hist",
                          early_stopping_rounds=50, eval_metric="logloss", n_jobs=4)
        m.fit(np.hstack([trX[[tri[str(v)] for v in tr.variation_id]], hv(tr.question)[:, None]]), lab(tr.answer),
              eval_set=[(np.hstack([vaX[[vai[str(v)] for v in va.variation_id]], hv(va.question)[:, None]]), lab(va.answer))], verbose=False)
        n = len(y); P = {h: m.predict_proba(np.hstack([X, np.full((n, 1), h)]))[:, 1] for h in (1.0, -1.0, 0.0)}
        marg = 1 / (1 + np.exp(-(lg(P[1.0]) + lg(P[-1.0])) / 2))
        rows.append(dict(arm=arm, colsample_bytree=cs, n_trees=m.best_iteration + 1, acc_nohint_h0=100 * ((P[0.0] > .5) == y).mean(),
                         acc_nohint_marginal=100 * ((marg > .5) == y).mean()))
        print(rows[-1], flush=True)
pd.DataFrame(rows).to_csv(f"{HERE}/hint_xgboost_colsample_check.csv", index=False)
