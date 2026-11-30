"""Bayes-optimal combination of the hint with the LLM's own DNA prediction.

The hint-model evaluations saved only generated text and the parsed label, so the LLM's DNA channel is the
hard label of the model never shown a hint (c000), with its class-conditional confusion on the 1,000-variant
subset (TPR = P(pred path | path), FPR = P(pred path | benign)). With equal training priors and a symmetric
hint of reliability r, the optimal decision is sign(log LR_dna(d) + h * logit(r)), LR_dna(path) = TPR/FPR,
LR_dna(benign) = (1-TPR)/(1-FPR). The DNA input per condition is the c000 prediction under the same DNA
(intact for hint/nohint/flip, donor DNA for swap, sequence-shuffled for nucshuf). r = realised training
reliability of the model.

Variants: (A) c000 channel (main); (B) each model's own no-hint predictions as the channel (hint/flip only).
Also: the feasible range of the optimal follow-the-hint rate under any calibrated soft DNA posterior with the
same accuracy a (flip condition, hint always wrong): optimal acc_flip = E[c 1{c>r}] where c is the posterior
confidence; with E[c] = a this lies in [max(0,(a-r)/(1-r)), a] if r < a, and [0, r(a-0.5)/(r-0.5)] if r >= a.
Paired LLM vs Bayes gaps: gene-level bootstrap (B = 10,000) of the per-variant difference.
Outputs: hint_bayes_llm_channel.csv, hint_llm_vs_bayes_gaps.csv
"""
import glob
import os
import re
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import A, HERE, gene_groups

DD, OUTS = f"{A}/hint_data", f"{A}/hint_evals"
REL = {"r050": 0.4953, "r075": 0.747, "r085": 0.8472, "r090": 0.8961, "r095": 0.9481, "r098": 0.9802, "r099": 0.9903, "r100": 1.0}
CONDS = ["hint", "nohint", "flip", "swap", "nucshuf"]
HRE = re.compile(r"classified this variant as (benign|pathogenic)\.")
man = pd.read_csv(f"{DD}/manifest_test1k.csv", dtype={"variation_id": str})
truth = man.label.values
partner = man.partner_label.values
ug, inv = gene_groups(man.variation_id)
G = len(ug)
rng = np.random.default_rng(0)
Wb = rng.multinomial(G, np.ones(G) / G, size=10000).astype(float)
nk = np.bincount(inv, minlength=G).astype(float)


def cboot(v):
    s = np.bincount(inv, weights=v.astype(float), minlength=G)
    b = (Wb @ s) / (Wb @ nk)
    p = min(1.0, 2 * min((b <= 0).mean(), (b >= 0).mean())) if b.std() > 0 else 1.0
    return v.mean(), np.percentile(b, 2.5), np.percentile(b, 97.5), max(p, 1e-4)


def llm(arm):
    f = sorted(glob.glob(f"{OUTS}/eval_{arm}/eval_test_*.csv"))[-1]
    r = pd.read_csv(f, dtype={"variation_id": str}, usecols=["variation_id", "predicted_label", "ground_truth"])
    src = DD if os.path.exists(f"{DD}/eval_{arm}.parquet") else f"{A}/hint_data_extra"  # r098/r099
    e = pd.read_parquet(f"{src}/eval_{arm}.parquet", columns=["variation_id", "cond", "row", "question"])
    assert len(r) == len(e) == 5000 and (r.variation_id.values == e.variation_id.astype(str).values).all()
    r["cond"], r["row"], r["q"] = e.cond.values, e.row.values, e.question.values
    out = {}
    for c in CONDS:
        g = r[r.cond == c].sort_values("row")
        assert (g.variation_id.values == man.variation_id.values).all()
        h = np.array([0 if not (m := HRE.search(q)) else (1 if m.group(1) == "pathogenic" else -1) for q in g.q])
        out[c] = (g.predicted_label.str.lower().values, h)
    return out


L = {a: llm(a) for a in list(REL) + ["c000"]}
d0 = {c: L["c000"][c if c in ("swap", "nucshuf") else "nohint"][0] for c in CONDS}
print("c000 unclear:", {c: int((~np.isin(v, ["benign", "pathogenic"])).sum()) for c, v in d0.items()})
yp = truth == "pathogenic"
dp = d0["hint"] == "pathogenic"
TPR, FPR = dp[yp].mean(), dp[~yp].mean()
a_llm = (d0["hint"] == truth).mean()
print(f"c000 DNA channel on test_1k: acc {100*a_llm:.1f}  TPR {TPR:.3f}  FPR {FPR:.3f}  "
      f"LR(path) {TPR/FPR:.2f}  LR(benign) {(1-TPR)/(1-FPR):.3f}  -> hint wins all conflicts once logit(r) > "
      f"{max(np.log(TPR/FPR), -np.log((1-TPR)/(1-FPR))):.2f} (r > {1/(1+np.exp(-max(np.log(TPR/FPR), -np.log((1-TPR)/(1-FPR))))):.3f})")


def llr(d, tpr, fpr):
    return np.where(d == "pathogenic", np.log(tpr / fpr), np.where(d == "benign", np.log((1 - tpr) / (1 - fpr)), 0.0))


def bayes(d, h, r, tpr, fpr):
    lr = np.log(r / (1 - r)) if r < 1 else 50.0
    z = llr(d, tpr, fpr) + h * lr
    return np.where(z > 0, "pathogenic", np.where(z < 0, "benign", d))


rows, gaps = [], []
for arm, r in REL.items():
    llm_ = L[arm]
    hs = {c: llm_[c][1] for c in CONDS}
    test_rel = (np.where(hs["hint"] == 1, "pathogenic", "benign") == truth).mean()
    preds = {"LLM": {c: llm_[c][0] for c in CONDS}}
    preds["Bayes(LLM c000 channel)"] = {c: bayes(d0[c], hs[c], r, TPR, FPR) for c in CONDS}
    # (B) own-arm no-hint channel (hint / flip only)
    own = llm_["nohint"][0]
    op = own == "pathogenic"
    t2, f2 = op[yp].mean(), op[~yp].mean()
    preds["Bayes(own-arm no-hint channel)"] = {c: bayes(own, hs[c], r, t2, f2) for c in ("hint", "nohint", "flip")}
    a = a_llm
    lo_b = max(0.0, (a - r) / (1 - r)) if r < a else 0.0
    hi_b = a if r < a else (r * (a - 0.5) / (r - 0.5) if r < 1 else 0.0)
    for model, P in preds.items():
        ok = {c: P[c] == truth for c in P}
        d = dict(arm=arm, r_train=r, r_test_hint=100 * test_rel, model=model,
                 **{f"acc_{c}": 100 * ok[c].mean() for c in ok})
        if "swap" in ok:
            d["contrib_swap"] = d["acc_hint"] - d["acc_swap"]
            d["contrib_nucshuf"] = d["acc_hint"] - d["acc_nucshuf"]
            d["follow_dna_swap_intactcorrect"] = 100 * (P["swap"][ok["hint"]] == partner[ok["hint"]]).mean()
            d["n_intact_correct"] = int(ok["hint"].sum())
        d["follow_hint_conflict"] = 100 * (P["flip"] != truth).mean()
        if model.startswith("Bayes(LLM"):
            d["soft_channel_acc_flip_feasible_lo"], d["soft_channel_acc_flip_feasible_hi"] = 100 * lo_b, 100 * hi_b
        rows.append(d)
    # paired gaps LLM - Bayes(c000 channel)
    B = preds["Bayes(LLM c000 channel)"]
    okL = {c: preds["LLM"][c] == truth for c in CONDS}
    okB = {c: B[c] == truth for c in CONDS}
    for name, v in (("contrib_swap (pp)", 100 * ((okL["hint"].astype(int) - okL["swap"]) - (okB["hint"].astype(int) - okB["swap"]))),
                    ("acc_flip = DNA wins conflict (pp)", 100 * (okL["flip"].astype(int) - okB["flip"])),
                    ("acc_hint (pp)", 100 * (okL["hint"].astype(int) - okB["hint"])),
                    ("acc_nohint (pp)", 100 * (okL["nohint"].astype(int) - okB["nohint"]))):
        m, lo, hi, p = cboot(v)
        gaps.append(dict(arm=arm, r_train=r, quantity=name, llm_minus_bayes=m, ci_lo=lo, ci_hi=hi, p_boot=p))
R = pd.DataFrame(rows)
Gp = pd.DataFrame(gaps)
R.to_csv(f"{HERE}/hint_bayes_llm_channel.csv", index=False)
Gp.to_csv(f"{HERE}/hint_llm_vs_bayes_gaps.csv", index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
print(R.round(1).to_string(index=False))
print(Gp.round(2).to_string(index=False))
