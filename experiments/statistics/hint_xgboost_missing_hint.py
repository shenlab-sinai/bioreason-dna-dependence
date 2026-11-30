"""XGBoost reference for the hint-reliability models with explicit encodings of a missing hint.

In experiments/hint_reliability/xgboost_hint_reference.py the hint feature is +1 (pathogenic) / -1 (benign) / 0 (absent).
In the reliability models every training row has a hint, so 0 never occurs in training, and at test the
no-hint rows (0) are routed by split thresholds between -1 and +1, i.e. treated as one of the two hint values.

Encodings refit here (same features, hyperparameters, rows, test conditions and seeds as xgboost_hint_reference.py):
  orig      : exact refit of xgboost_hint_reference.py (reproducibility check) + routing diagnostics for h = 0.
  nan_test  : same model as orig, with hint = NaN for no-hint rows at test (XGBoost's default direction).
              This is the reference used in Fig. 4.
  marginal  : same model; no-hint prediction = average of the logits at h = +1 and h = -1. Under the symmetric
              hint the training data were generated with, logit P(y|x,h) = logit P(y|x) + h*logit(r), so the
              average recovers the DNA-only log odds.
  miss20    : refit with hint = NaN plus a hint-present indicator on a random 20% of training and validation rows
              (seed 0); no-hint rows at test = NaN / indicator 0 (sensitivity analysis).
Outputs: hint_xgboost_missing_hint_summary.csv, hint_xgboost_missing_hint_preds.csv, hint_xgboost_routing.csv
"""
import os
import re
import sys

import numpy as np
import pandas as pd
from xgboost import XGBClassifier

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import A, HERE

DD = f"{A}/hint_data_extra"
PR = f"{A}/probe_out/clinvar"
ARMS = {"r050": 0.5, "r075": 0.75, "r085": 0.85, "r090": 0.9, "r095": 0.95, "r098": 0.98, "r099": 0.99, "r100": 1.0,
        "c025": 1.0, "c050": 1.0, "c080": 1.0, "c000": None}
HRE = re.compile(r"classified this variant as (benign|pathogenic)\.")
CONDS = ("hint", "nohint", "flip", "swap", "nucshuf")


def hint_vec(qs):
    out = []
    for q in qs:
        m = HRE.search(q)
        out.append(0.0 if not m else (1.0 if m.group(1) == "pathogenic" else -1.0))
    return np.array(out)


def load(split):
    z = np.load(f"{PR}/clinvar_nt_{split}.npz", allow_pickle=True)  # our own extract_nt_clinvar.py output
    return {v: i for i, v in enumerate(z["variation_id"].astype(str))}, z["local"], z["label"]


tr_idx, tr_X, _ = load("train")
va_idx, va_X, _ = load("val")
te_idx, te_X, te_y = load("test")
man = pd.read_csv(f"{DD}/manifest_test1k.csv", dtype={"variation_id": str, "partner_id": str})
ti = np.array([te_idx[v] for v in man.variation_id])
pi = np.array([te_idx[v] for v in man.partner_id])
y_te = (man.label == "pathogenic").astype(int).values
assert (te_y[ti] == y_te).all()
perm = np.random.default_rng(0).permutation(len(ti))
FEATS = {"hint": te_X[ti], "nohint": te_X[ti], "flip": te_X[ti], "swap": te_X[pi], "nucshuf": te_X[ti][perm]}


def mk():
    return XGBClassifier(n_estimators=2000, max_depth=6, learning_rate=0.05, subsample=0.8, colsample_bytree=0.5,
                         tree_method="hist", early_stopping_rounds=50, eval_metric="logloss", n_jobs=4)


def lab(ans):
    return ans.str.split(";").str[0].str.strip().str.lower().eq("pathogenic").astype(int).values


def logit(p):
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return np.log(p / (1 - p))


rows, summ, routing = [], [], []
old = pd.read_csv(f"{HERE}/../../hint_reliability/xgboost_hint_summary_all.csv")
for arm, r in ARMS.items():
    tr = pd.read_parquet(f"{DD}/train_{arm}.parquet", columns=["variation_id", "question", "answer"])
    va = pd.read_parquet(f"{DD}/val_{arm}.parquet", columns=["variation_id", "question", "answer"])
    ev = pd.read_parquet(f"{DD}/eval_{arm}.parquet", columns=["variation_id", "question", "cond", "row"])
    Xtr0 = tr_X[[tr_idx[str(v)] for v in tr.variation_id]]
    Xva0 = va_X[[va_idx[str(v)] for v in va.variation_id]]
    htr, hva = hint_vec(tr.question), hint_vec(va.question)
    ytr, yva = lab(tr.answer), lab(va.answer)
    H = {c: hint_vec(ev[ev.cond == c].sort_values("row").question) for c in CONDS}

    def record(enc, c, p):
        rows.append(pd.DataFrame(dict(arm=arm, enc=enc, cond=c, variation_id=man.variation_id, label=y_te, p=p)))

    # ---- orig (+ nan_test, marginal)
    m = mk()
    m.fit(np.hstack([Xtr0, htr[:, None]]), ytr, eval_set=[(np.hstack([Xva0, hva[:, None]]), yva)], verbose=False)
    P = {}
    for c in CONDS:
        P[("orig", c)] = m.predict_proba(np.hstack([FEATS[c], H[c][:, None]]))[:, 1]
    n0 = len(y_te)
    pp = m.predict_proba(np.hstack([FEATS["nohint"], np.ones((n0, 1))]))[:, 1]
    pm = m.predict_proba(np.hstack([FEATS["nohint"], -np.ones((n0, 1))]))[:, 1]
    pn = m.predict_proba(np.hstack([FEATS["nohint"], np.full((n0, 1), np.nan)]))[:, 1]
    for c in CONDS:
        P[("nan_test", c)] = pn if c == "nohint" else P[("orig", c)]
        P[("marginal", c)] = 1 / (1 + np.exp(-(logit(pp) + logit(pm)) / 2)) if c == "nohint" else P[("orig", c)]
    # routing diagnostics: where does h = 0 go?
    td = m.get_booster().trees_to_dataframe()
    hs = td[td.Feature == f"f{Xtr0.shape[1]}"]
    p0 = P[("orig", "nohint")]
    routing.append(dict(arm=arm, n_trees=m.best_iteration + 1, n_hint_splits=len(hs),
                        hint_split_thresholds=";".join(f"{v:g}" for v in sorted(hs.Split.unique())) if len(hs) else "",
                        h0_equals_hminus1=float(np.allclose(p0, pm)), h0_equals_hplus1=float(np.allclose(p0, pp)),
                        frac_pred_same_as_hminus1=float(((p0 > .5) == (pm > .5)).mean()),
                        frac_pred_same_as_hplus1=float(((p0 > .5) == (pp > .5)).mean()),
                        pred_path_rate_h0=float((p0 > .5).mean()), pred_path_rate_marginal=float((P[("marginal", "nohint")] > .5).mean())))
    # ---- miss20
    rng = np.random.default_rng(0)
    mtr, mva = rng.random(len(tr)) < 0.2, rng.random(len(va)) < 0.2

    def enc_m(X, h, miss):
        hh = h.copy(); hh[miss] = np.nan
        ind = (~miss & (h != 0)).astype(float)
        hh[ind == 0] = np.nan
        return np.hstack([X, hh[:, None], ind[:, None]])

    m2 = mk()
    m2.fit(enc_m(Xtr0, htr, mtr), ytr, eval_set=[(enc_m(Xva0, hva, mva), yva)], verbose=False)
    for c in CONDS:
        P[("miss20", c)] = m2.predict_proba(enc_m(FEATS[c], H[c], np.zeros(n0, bool)))[:, 1]
    for enc in ("orig", "nan_test", "marginal", "miss20"):
        acc = {}
        for c in CONDS:
            record(enc, c, P[(enc, c)])
            acc[f"acc_{c}"] = 100 * ((P[(enc, c)] > .5).astype(int) == y_te).mean()
        # follow-the-partner under swap (all rows / intact-correct with hint as trained)
        partner = (man.partner_label == "pathogenic").astype(int).values
        okh = (P[(enc, "hint")] > .5).astype(int) == y_te
        fs = (P[(enc, "swap")] > .5).astype(int) == partner
        summ.append(dict(arm=arm, r=r, enc=enc, best_iter=(m2 if enc == "miss20" else m).best_iteration, **acc,
                         contrib_swap=acc["acc_hint"] - acc["acc_swap"], contrib_nucshuf=acc["acc_hint"] - acc["acc_nucshuf"],
                         follow_hint_conflict=100 - acc["acc_flip"], follow_dna_swap_intactcorrect=100 * fs[okh].mean(),
                         n_intact_correct=int(okh.sum())))
    if True:
        o = old[(old.arm == arm) & (old.model == "xgb")]
        s0 = summ[-4]
        if len(o):
            o = o.iloc[0]
            ok = all(abs(s0[f"acc_{c}"] - o[f"acc_{c}"]) < 1e-6 for c in CONDS)
            print(f"{arm}: orig refit reproduces 10-27/11-01 XGB summary: {ok}", flush=True)
    print(arm, {e["enc"]: round(e["acc_nohint"], 1) for e in summ[-4:]}, routing[-1]["hint_split_thresholds"],
          "frac same as h=-1:", round(routing[-1]["frac_pred_same_as_hminus1"], 3), flush=True)

pd.concat(rows).to_csv(f"{HERE}/hint_xgboost_missing_hint_preds.csv", index=False)
S = pd.DataFrame(summ)
S.to_csv(f"{HERE}/hint_xgboost_missing_hint_summary.csv", index=False)
pd.DataFrame(routing).to_csv(f"{HERE}/hint_xgboost_routing.csv", index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
print(S.round(2).to_string(index=False))
print(pd.DataFrame(routing).round(3).to_string(index=False))
