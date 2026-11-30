"""XGBoost reference for r = 0.98 and 0.99 (same as xgboost_hint_reference.py, on the data of build_hint_data_extra.py;
c000 is refit as the Bayes-optimal input and as a reproducibility check).

Frozen NT-500M local features (variant minus reference, variant window) plus a hint feature
(+1 pathogenic / -1 benign / 0 absent); XGBoost with the settings of probe/fit_clinvar_nt.py, on the same
training and validation rows and hints as each hint model; evaluated on the 1,000-variant subset under the
same 5 conditions as the LLM:
  hint / nohint / flip (same hints as the LLM test files), swap (the donor's NT features),
  nucshuf analogue = NT features permuted across test rows.
Also the Bayes-optimal combination logit(p_dna) + h * logit(r), with p_dna from the no-hint (c000) XGBoost
and r the model's hint reliability (coverage models: r = 1, capped at 0.999).
Writes xgboost_hint_extra_preds.csv and xgboost_hint_extra_summary.csv, and xgboost_hint_summary_all.csv (all models).
"""

import os

BIOREASON_DATA = os.environ.get("BIOREASON_DATA", "data")
BIOREASON_ANALYSIS = os.environ.get("BIOREASON_ANALYSIS", "analysis")

import re
import numpy as np
import pandas as pd
from xgboost import XGBClassifier

A = f"{BIOREASON_DATA}"
DD = f"{A}/hint_data_extra"
P = f"{A}/probe_out/clinvar"
OUT = f"{BIOREASON_ANALYSIS}/hint_reliability"
ARMS = {"r098": 0.98, "r099": 0.99, "c000": None}
HRE = re.compile(r"classified this variant as (benign|pathogenic)\.")


def hint_vec(qs):
    out = []
    for q in qs:
        m = HRE.search(q)
        out.append(0.0 if not m else (1.0 if m.group(1) == "pathogenic" else -1.0))
    return np.array(out)


def load(split):
    # allow_pickle: our own probe/extract_nt_clinvar.py output (string variation_id array), not external data
    z = np.load(f"{P}/clinvar_nt_{split}.npz", allow_pickle=True)
    return {v: i for i, v in enumerate(z["variation_id"].astype(str))}, z["local"], z["label"]


tr_idx, tr_X, tr_y = load("train")
va_idx, va_X, va_y = load("val")
te_idx, te_X, te_y = load("test")
man = pd.read_csv(f"{DD}/manifest_test1k.csv", dtype={"variation_id": str, "partner_id": str})
ti = np.array([te_idx[v] for v in man.variation_id])
pi = np.array([te_idx[v] for v in man.partner_id])
y_te = (man.label == "pathogenic").astype(int).values
assert (te_y[ti] == y_te).all()
rng = np.random.default_rng(0)
perm = rng.permutation(len(ti))

rows, summ = [], []
p_dna = None
for arm, r in ARMS.items():
    tr = pd.read_parquet(f"{DD}/train_{arm}.parquet", columns=["variation_id", "question", "answer"])
    va = pd.read_parquet(f"{DD}/val_{arm}.parquet", columns=["variation_id", "question", "answer"])
    ev = pd.read_parquet(f"{DD}/eval_{arm}.parquet", columns=["variation_id", "question", "cond", "row"])
    Xtr = np.hstack([tr_X[[tr_idx[str(v)] for v in tr.variation_id]], hint_vec(tr.question)[:, None]])
    ytr = tr.answer.str.split(";").str[0].str.strip().str.lower().eq("pathogenic").astype(int).values
    Xva = np.hstack([va_X[[va_idx[str(v)] for v in va.variation_id]], hint_vec(va.question)[:, None]])
    yva = va.answer.str.split(";").str[0].str.strip().str.lower().eq("pathogenic").astype(int).values
    m = XGBClassifier(n_estimators=2000, max_depth=6, learning_rate=0.05, subsample=0.8, colsample_bytree=0.5,
                      tree_method="hist", early_stopping_rounds=50, eval_metric="logloss", n_jobs=8)
    m.fit(Xtr, ytr, eval_set=[(Xva, yva)], verbose=False)
    H = {c: hint_vec(ev[ev.cond == c].sort_values("row").question) for c in ("hint", "nohint", "flip", "swap", "nucshuf")}
    feats = {"hint": te_X[ti], "nohint": te_X[ti], "flip": te_X[ti], "swap": te_X[pi], "nucshuf": te_X[ti][perm]}
    probs = {}
    for c in feats:
        p = m.predict_proba(np.hstack([feats[c], H[c][:, None]]))[:, 1]
        probs[c] = p
        rows.append(pd.DataFrame(dict(arm=arm, model="xgb", cond=c, variation_id=man.variation_id, label=y_te,
                                      pred=(p > 0.5).astype(int))))
    if arm == "c000":
        p_dna = probs
    acc = {c: 100 * ((probs[c] > 0.5).astype(int) == y_te).mean() for c in probs}
    summ.append(dict(arm=arm, model="xgb", best_iter=m.best_iteration, **{f"acc_{c}": v for c, v in acc.items()}))
    print(arm, m.best_iteration, {k: round(v, 2) for k, v in acc.items()}, flush=True)

# Bayes-optimal fuser on the no-hint DNA classifier
eps = 1e-6
for arm, r in ARMS.items():
    if r is None:
        continue
    ev = pd.read_parquet(f"{DD}/eval_{arm}.parquet", columns=["question", "cond", "row"])
    lr = np.log(min(r, 0.999) / (1 - min(r, 0.999))) if r > 0.5 else 0.0
    acc = {}
    for c in ("hint", "nohint", "flip", "swap", "nucshuf"):
        h = hint_vec(ev[ev.cond == c].sort_values("row").question)
        pd_ = np.clip(p_dna[c if c in ("swap", "nucshuf") else "hint"], eps, 1 - eps)
        z = np.log(pd_ / (1 - pd_)) + h * lr
        pred = (z > 0).astype(int)
        acc[c] = 100 * (pred == y_te).mean()
        rows.append(pd.DataFrame(dict(arm=arm, model="bayes_opt", cond=c, variation_id=man.variation_id, label=y_te, pred=pred)))
    summ.append(dict(arm=arm, model="bayes_opt", best_iter=np.nan, **{f"acc_{c}": v for c, v in acc.items()}))
pd.concat(rows).to_csv(f"{OUT}/xgboost_hint_extra_preds.csv", index=False)
s = pd.DataFrame(summ)
s.to_csv(f"{OUT}/xgboost_hint_extra_summary.csv", index=False)
print(s.round(2).to_string(index=False))

old = pd.read_csv(f"{OUT}/xgboost_hint_summary.csv")
oc, nc = old[(old.arm == "c000") & (old.model == "xgb")].iloc[0], s[(s.arm == "c000") & (s.model == "xgb")].iloc[0]
acc_cols = [c for c in s.columns if c.startswith("acc_")]
print("c000 reproduces 10-27 XGB:", bool(np.allclose(oc[acc_cols].astype(float), nc[acc_cols].astype(float))),
      dict(old=oc[acc_cols].round(2).tolist(), new=nc[acc_cols].round(2).tolist()))
new = s[s.arm.isin(["r098", "r099"])]
pd.concat([old, new]).to_csv(f"{OUT}/xgboost_hint_summary_all.csv", index=False)
print("-> xgboost_hint_summary_all.csv")
