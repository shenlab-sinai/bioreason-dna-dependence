"""ClinVar reasoning-model trace truncation (forced choice, 1,000-variant subset, greedy): accuracy and
macro-F1 per truncation level for the 1.7B and 4B reasoning models, plus the pathogenic prediction rate.
CIs: Wilson for accuracy and pathogenic rate; gene-level bootstrap (B = 10,000) for macro-F1; vs the full
trace (100%): exact McNemar's test and gene sign-flip permutation P for the macro-F1 difference.
Source: interventions_{empty,truncate_*}_forced.csv from probe/eval_clinvar_trace_interventions.py.
Output: clinvar_truncation_curve.csv
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import BK, HERE, wilson, macro_f1, cluster_paired, gene_groups, conf_counts, per_gene, f1_from

LEV = [("0", "empty"), ("25", "truncate_0.25"), ("50", "truncate_0.5"), ("75", "truncate_0.75"), ("100", "truncate_1")]
rows = []
for m, name in (("1p7b", "1.7B reasoning model"), ("4b", "4B reasoning model")):
    d = f"{BK}/trace_interventions_clinvar_json_evidence_gptoss_reasoning_delta_full_nt_{m}"
    X = {}
    for lv, fn in LEV:
        x = pd.read_csv(f"{d}/interventions_{fn}_forced.csv", dtype={"variation_id": str}).drop_duplicates("variation_id")
        x = x.set_index("variation_id").sort_index()
        X[lv] = x
    ix = X["100"].index
    y = X["100"].loc[ix, "ground_truth"].str.lower().values
    full = X["100"].loc[ix, "pred"].astype(str).str.strip().str.lower().values
    ug, inv = gene_groups(ix)
    rng = np.random.default_rng(0)
    Wb = rng.multinomial(len(ug), np.ones(len(ug)) / len(ug), size=10000).astype(float)
    for lv, _ in LEV:
        x = X[lv].loc[ix]
        assert (x.ground_truth.str.lower().values == y).all()
        p = x.pred.astype(str).str.strip().str.lower().values
        n = len(p)
        k = int((p == y).sum())
        kp = int((p == "pathogenic").sum())
        fb = f1_from(Wb @ per_gene(conf_counts(y, p), inv, len(ug)))
        r = cluster_paired(y, p, full, ix, B=10000, seed=1) if lv != "100" else {}
        rows.append(dict(model=name, trace_kept_pct=int(lv), n=n, accuracy=100 * k / n, acc_lo=wilson(k, n)[0], acc_hi=wilson(k, n)[1],
                         macro_f1=macro_f1(y, p), f1_lo=np.percentile(fb, 2.5), f1_hi=np.percentile(fb, 97.5),
                         pred_pathogenic_pct=100 * kp / n, path_lo=wilson(kp, n)[0], path_hi=wilson(kp, n)[1],
                         unparsed=int((~np.isin(p, ["benign", "pathogenic"])).sum()),
                         agree_with_full_pct=100 * (p == full).mean(),
                         vs_full_W=r.get("W"), vs_full_L=r.get("L"), vs_full_p_mcnemar=r.get("p_mcnemar_iid"),
                         vs_full_d_f1=r.get("d_f1"), vs_full_f1_ci_lo=r.get("f1_ci_lo"), vs_full_f1_ci_hi=r.get("f1_ci_hi"),
                         vs_full_p_perm_f1=r.get("p_perm_f1"), vs_full_p_durkalski=r.get("p_durkalski")))
    print(name, "true pathogenic fraction:", round(100 * (y == "pathogenic").mean(), 1))
R = pd.DataFrame(rows)
R.to_csv(f"{HERE}/clinvar_truncation_curve.csv", index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
print(R.round(2).to_string(index=False))
