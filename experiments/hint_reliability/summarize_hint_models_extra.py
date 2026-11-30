"""Metrics of the hint-reliability models including r = 0.98 and 0.99 (same as summarize_hint_models.py,
reading the data of build_hint_data_extra.py).

Per model (1,000-variant subset, greedy decoding): accuracy per test condition (unparseable answers count
as wrong), macro-F1, DNA contribution = accuracy(hint as in training) - accuracy(swap or sequence shuffle)
with exact McNemar's test, percentage of answers following the hint when it names the wrong label (flip),
and percentage following the donor DNA's label under swap. Compared with XGBoost and the Bayes-optimal
combination of the DNA-only prediction and the hint.
Writes hint_model_results_extra.csv, hint_model_results_extra.txt, hint_model_figure_extra.png.
"""

import os

BIOREASON_DATA = os.environ.get("BIOREASON_DATA", "data")
BIOREASON_ANALYSIS = os.environ.get("BIOREASON_ANALYSIS", "analysis")

import glob
import os
import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import f1_score

A = f"{BIOREASON_DATA}"
DD, OUTS = f"{A}/hint_data_extra", f"{A}/hint_evals"
HERE = f"{BIOREASON_ANALYSIS}/hint_reliability"
REL = {"r050": 0.5, "r075": 0.75, "r085": 0.85, "r090": 0.9, "r095": 0.95, "r098": 0.98, "r099": 0.99, "r100": 1.0}
COV = {"c000": 0.0, "c025": 0.25, "c050": 0.5, "c080": 0.8, "r100": 1.0}
CONDS = ["hint", "nohint", "flip", "swap", "nucshuf"]
man = pd.read_csv(f"{DD}/manifest_test1k.csv", dtype={"variation_id": str})


def mcnemar(a, b):
    w, l = int((a & ~b).sum()), int((~a & b).sum())
    return w, l, (binomtest(w, w + l).pvalue if w + l else 1.0)


rows = []
for arm in list(REL) + [a for a in COV if a not in REL]:
    f = sorted(glob.glob(f"{OUTS}/eval_{arm}/eval_test_*.csv"))
    if not f:
        print(f"[skip] {arm}: no eval csv"); continue
    r = pd.read_csv(f[-1], dtype={"variation_id": str})
    e = pd.read_parquet(f"{DD}/eval_{arm}.parquet", columns=["variation_id", "cond", "row", "question"])
    assert len(r) == len(e) == 5000 and (r.variation_id.values == e.variation_id.astype(str).values).all(), arm
    r["cond"], r["row"] = e.cond.values, e.row.values
    g = {c: r[r.cond == c].sort_values("row").reset_index(drop=True) for c in CONDS}
    ok = {c: g[c].is_correct.astype(bool).values for c in CONDS}
    truth = g["hint"].ground_truth.str.lower().values
    d = dict(arm=arm, kind="rel" if arm in REL else "cov", r=REL.get(arm, 1.0), c=COV.get(arm, 1.0))
    for c in CONDS:
        pred = g[c].predicted_label.values
        d[f"acc_{c}"] = 100 * ok[c].mean()
        d[f"f1_{c}"] = 100 * f1_score(truth, np.where(pred == "unclear", "x", pred), labels=["benign", "pathogenic"], average="macro")
        d[f"unclear_{c}"] = 100 * (pred == "unclear").mean()
    for c in ("swap", "nucshuf"):
        w, l, p = mcnemar(ok["hint"], ok[c])
        d[f"contrib_{c}"] = d["acc_hint"] - d[f"acc_{c}"]
        d[f"contrib_{c}_W"], d[f"contrib_{c}_L"], d[f"contrib_{c}_p"] = w, l, p
    flip_lab = np.where(truth == "pathogenic", "benign", "pathogenic")
    d["follow_hint_conflict"] = 100 * (g["flip"].predicted_label.values == flip_lab).mean()
    d["follow_dna_swap"] = 100 * (g["swap"].predicted_label.values == man.partner_label.values).mean()
    rows.append(d)
L = pd.DataFrame(rows)
X = pd.read_csv(f"{HERE}/xgboost_hint_summary_all.csv")
for m in ("xgb", "bayes_opt"):
    x = X[X.model == m].set_index("arm")
    for c in ("hint", "nohint", "flip", "swap", "nucshuf"):
        L[f"{m}_acc_{c}"] = L.arm.map(x[f"acc_{c}"])
    L[f"{m}_contrib_swap"] = L[f"{m}_acc_hint"] - L[f"{m}_acc_swap"]
    L[f"{m}_contrib_nucshuf"] = L[f"{m}_acc_hint"] - L[f"{m}_acc_nucshuf"]
L.to_csv(f"{HERE}/hint_model_results_extra.csv", index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 60)
cols = ["arm", "r", "c", "acc_hint", "acc_nohint", "acc_flip", "acc_swap", "acc_nucshuf", "contrib_swap", "contrib_swap_p",
        "contrib_nucshuf", "contrib_nucshuf_p", "follow_hint_conflict", "follow_dna_swap", "unclear_nohint",
        "xgb_acc_hint", "xgb_acc_nohint", "xgb_contrib_swap", "xgb_contrib_nucshuf", "bayes_opt_contrib_swap"]
txt = L[cols].round(3).to_string(index=False)
open(f"{HERE}/hint_model_results_extra.txt", "w").write(
    "ClinVar hint-reliability models (1.7B delta_full, 10k train rows, 3 epochs, greedy, test_1k). acc = loose, unclear counted wrong.\n"
    "contrib_X = acc(hint as trained) - acc(X), exact McNemar p. follow_* in %. xgb = frozen-NT XGB + hint feature;\n"
    "bayes_opt = calibrated no-hint XGB log-odds + hint log-odds logit(r).\n\n" + txt + "\n")
print(txt)

# ---------- figure ----------
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
C_LLM, C_XGB, C_OPT, C_REF = "#0072B2", "#E69F00", "#009E73", "#7f7f7f"   # Okabe-Ito, colorblind-safe
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
fig, ax = plt.subplots(1, 3, figsize=(13, 3.9))
R = L[L.kind.eq("rel") | L.arm.eq("r100")].sort_values("r")
R = R[R.arm.isin(REL)]
a = ax[0]
a.plot(R.r, R.contrib_swap, "o-", color=C_LLM, label="DNA-LLM (1.7B)")
a.plot(R.r, R.xgb_contrib_swap, "s--", color=C_XGB, label="XGBoost (frozen NT + hint)")
a.plot(R.r, R.bayes_opt_contrib_swap, "^:", color=C_OPT, label="Bayes-optimal fuser")
a.set_xlabel("Hint reliability r (training & test)"); a.set_ylabel("DNA contribution, pp\n(acc intact - acc DNA-swap)")
a.set_title("A. DNA reliance vs hint reliability", loc="left", fontsize=10); a.axhline(0, color=C_REF, lw=0.8); a.legend(frameon=False, fontsize=8)
a = ax[1]
c000 = L[L.arm.eq("c000")]
a.plot(R.r, R.acc_nohint, "o-", color=C_LLM, label="DNA-LLM, hint removed")
a.plot(R.r, R.xgb_acc_nohint, "s--", color=C_XGB, label="XGBoost, hint removed")
if len(c000):
    a.axhline(float(c000.acc_nohint.iloc[0]), color=C_LLM, lw=0.8, ls="-.", label="DNA-LLM trained without hint")
a.axhline(50, color=C_REF, lw=0.8, ls=":", label="chance")
a.set_xlabel("Hint reliability r (training)"); a.set_ylabel("Accuracy without hint, %")
a.set_title("B. DNA skill retained under the hint", loc="left", fontsize=10); a.legend(frameon=False, fontsize=8)
a = ax[2]
Cv = L[L.arm.isin(COV)].assign(cc=lambda t: t.arm.map(COV)).sort_values("cc")
a.plot(Cv.cc, Cv.acc_nohint, "o-", color=C_LLM, label="DNA-LLM, hint removed")
a.plot(Cv.cc, Cv.xgb_acc_nohint, "s--", color=C_XGB, label="XGBoost, hint removed")
a.plot(Cv.cc, Cv.follow_hint_conflict, "d-", color="#CC79A7", label="DNA-LLM follows wrong hint, %")
a.set_xlabel("Fraction of training rows with a (perfect) hint"); a.set_ylabel("%")
a.set_title("C. Hint coverage", loc="left", fontsize=10); a.legend(frameon=False, fontsize=8)
fig.tight_layout()
fig.savefig(f"{HERE}/hint_model_figure_extra.png", dpi=200)
print("figure ->", f"{HERE}/hint_model_figure_extra.png")
