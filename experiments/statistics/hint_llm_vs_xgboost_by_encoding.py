"""Same as hint_llm_vs_xgboost.py against one chosen XGBoost encoding (argv[1], e.g. nan_test).
LLM vs XGBoost accuracy with the hint removed, per hint reliability, paired on the 1,000-variant subset;
gene-level bootstrap CI (B = 10,000) and exact McNemar's test for LLM minus XGBoost.
Inputs: hint_xgboost_missing_hint_preds.csv / _summary.csv, the LLM's per-example hint-model evaluations.
Output: hint_llm_vs_xgboost_by_encoding_{ENC}.csv
"""
import glob
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import A, HERE, gene_groups, mcnemar_exact

DD, DO = f"{A}/hint_data", f"{A}/hint_evals"
man = pd.read_csv(f"{DD}/manifest_test1k.csv", dtype={"variation_id": str})
y = man.label.values
Xp = pd.read_csv(f"{HERE}/hint_xgboost_missing_hint_preds.csv", dtype={"variation_id": str})
Xs = pd.read_csv(f"{HERE}/hint_xgboost_missing_hint_summary.csv")
ug, inv = gene_groups(man.variation_id)
G = len(ug)
rng = np.random.default_rng(0)
Wb = rng.multinomial(G, np.ones(G) / G, size=10000).astype(float)
nk = np.bincount(inv, minlength=G).astype(float)
ENC = sys.argv[1]
rows = []
for arm in ["r050", "r075", "r085", "r090", "r095", "r098", "r099", "r100", "c025", "c050", "c080", "c000"]:
    d = dict(arm=arm)
    f = sorted(glob.glob(f"{DO}/eval_{arm}/eval_test_*.csv"))
    okL = None
    if f:
        r = pd.read_csv(f[-1], dtype={"variation_id": str}, usecols=["variation_id", "predicted_label"])
        src = DD if os.path.exists(f"{DD}/eval_{arm}.parquet") else f"{A}/hint_data_extra"  # r098/r099
        e = pd.read_parquet(f"{src}/eval_{arm}.parquet", columns=["cond", "row"])
        r["cond"], r["row"] = e.cond.values, e.row.values
        g = r[r.cond == "nohint"].sort_values("row")
        assert (g.variation_id.values == man.variation_id.values).all()
        okL = g.predicted_label.str.lower().values == y
        d["llm_acc_nohint"] = 100 * okL.mean()
    for enc in ("orig", "nan_test", "marginal", "miss20"):
        s = Xs[(Xs.arm == arm) & (Xs.enc == enc)].iloc[0]
        d[f"xgb_{enc}_acc_nohint"] = s.acc_nohint
        if enc in ("orig", "miss20"):
            d[f"xgb_{enc}_contrib_swap"] = s.contrib_swap
    if okL is not None:
        q = Xp[(Xp.arm == arm) & (Xp.enc == ENC) & (Xp.cond == "nohint")]
        assert (q.variation_id.values == man.variation_id.values).all()
        okX = (q.p.values > 0.5) == (y == "pathogenic")
        v = okL.astype(float) - okX
        b = 100 * (Wb @ np.bincount(inv, weights=v, minlength=G)) / (Wb @ nk)
        w, l, p = mcnemar_exact(okL, okX)
        d.update(**{f"llm_minus_xgb_{ENC}":0}, llm_minus=100 * v.mean(), ci_lo=np.percentile(b, 2.5), ci_hi=np.percentile(b, 97.5), W=w, L=l, p_mcnemar=p)
    rows.append(d)
R = pd.DataFrame(rows)
R.to_csv(f"{HERE}/hint_llm_vs_xgboost_by_encoding_" + ENC + ".csv", index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
print(R.round(2).to_string(index=False))
