"""ClinVar trace truncation: forced one-token answer after the first X% of the model's own greedy trace
(1,000-variant subset). source_pred = answer after the full trace. acc = pred == ground_truth;
agree = pred == source_pred; McNemar's test of each prefix against the full trace.
Writes clinvar_truncation.csv / clinvar_truncation.txt.
"""

import os

BIOREASON_DATA = os.environ.get("BIOREASON_DATA", "data")
BIOREASON_ANALYSIS = os.environ.get("BIOREASON_ANALYSIS", "analysis")

import pandas as pd
from scipy.stats import binomtest

B = (f"{BIOREASON_DATA}/"
     "clinvar_evals_archive/trace_interventions_clinvar_json_evidence_gptoss_reasoning_delta_full_nt_{m}")
HERE = f"{BIOREASON_ANALYSIS}/statistics"
FR = [("empty", 0.0), ("truncate_0.25", 0.25), ("truncate_0.5", 0.5), ("truncate_0.75", 0.75), ("truncate_1", 1.0)]

rows = []
for m in ("1p7b", "4b"):
    d = {f: pd.read_csv(f"{B.format(m=m)}/interventions_{k}_forced.csv", dtype={"variation_id": str}) for k, f in FR}
    full = d[1.0].set_index("variation_id")
    full_ok = full.pred.str.lower() == full.ground_truth.str.lower()
    for f, r in d.items():
        r = r.set_index("variation_id").loc[full.index]
        ok = r.pred.str.lower() == r.ground_truth.str.lower()
        w, l = int((ok & ~full_ok).sum()), int((~ok & full_ok).sum())
        rows.append(dict(model=m, frac=f, n=len(r), acc=100 * ok.mean(),
                         agree_with_full_trace_answer=100 * (r.pred.str.lower() == r.source_pred.str.lower()).mean(),
                         pred_pathogenic=100 * (r.pred.str.lower() == "pathogenic").mean(),
                         vs_full_W=w, vs_full_L=l, vs_full_p=binomtest(w, w + l).pvalue if w + l else 1.0))
T = pd.DataFrame(rows)
T.to_csv(f"{HERE}/clinvar_truncation.csv", index=False)
txt = T.round(4).to_string(index=False)
open(f"{HERE}/clinvar_truncation.txt", "w").write(
    "ClinVar trace truncation (forced 1-token answer after first frac of own greedy trace; test_1k)\n\n" + txt + "\n")
print(txt)
