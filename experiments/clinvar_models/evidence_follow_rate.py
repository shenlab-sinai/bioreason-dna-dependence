"""Evidence follow rate (test-time evidence swap) of the DNA+evidence model and the mismatched-evidence
model, with the same donors and denominator as the DNA follow rate.
"""

import os

BIOREASON_CODE = os.environ.get("BIOREASON_CODE", ".")
BIOREASON_ANALYSIS = os.environ.get("BIOREASON_ANALYSIS", "analysis")

import sys; sys.path.insert(0, f"{BIOREASON_CODE}/experiments/statistics")
from common import *
don = pd.read_csv(f"{E}/clinvar_supplementary/evidence_swap_donors.csv", dtype={"variation_id": str}).set_index("variation_id")
rows = []
for name, intact, sw in (("DNA+evidence main model", "eval_clinvar_fus_s24_ep4_none_full", "eval_clinvar_fus_s24_ep4_evswap_1k"),
                         ("mismatched evidence", "eval_clinvar_c3_ep4_none_full", "eval_clinvar_c3_ep4_evswap_1k")):
    a, b = load_eval(intact), load_eval(sw)
    ix = a.index[a.index.isin(T1K)].intersection(b.index).sort_values()
    ok = ix[(a.loc[ix, "predicted_label"] == a.loc[ix, "ground_truth"]).values]
    k = int((b.loc[ok, "predicted_label"].values == don.loc[ok, "donor_label"].values).sum())
    allk = int((b.loc[ix, "predicted_label"].values == don.loc[ix, "donor_label"].values).sum())
    r = cluster_paired(a.loc[ix, "ground_truth"].values, a.loc[ix, "predicted_label"].values, b.loc[ix, "predicted_label"].values, ix, B=10000, seed=5)
    lo, hi = wilson(k, len(ok))
    rows.append(dict(model=name, n=len(ix), n_correct=len(ok), follow=100 * k / len(ok), lo=lo, hi=hi, follow_all=100 * allk / len(ix),
                     f1_intact=r["f1_a"], f1_evswap=r["f1_b"], contrib=r["d_f1"], c_lo=r["f1_ci_lo"], c_hi=r["f1_ci_hi"],
                     p_perm=r["p_perm_f1"], W=r["W"], L=r["L"], p_mcnemar=r["p_mcnemar_iid"]))
d = pd.DataFrame(rows); d.to_csv(f"{BIOREASON_ANALYSIS}/clinvar_supplementary/evidence_follow_rate.csv", index=False); print(d.round(3).T)
