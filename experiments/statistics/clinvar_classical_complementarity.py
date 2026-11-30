"""Classical models and complementarity on the full ClinVar test set (n = 9,998; 1,111 genes).
(a) NT XGBoost vs NT+evidence XGBoost and the AlphaGenome / motif decomposition: macro-F1 and accuracy,
    gene-level bootstrap CIs (B = 10,000), gene sign-flip permutation P, exact McNemar's, Durkalski and
    Obuchowski tests.
(b) Strata of DNA-only LLM wrong/right x evidence-only XGBoost wrong/right: DNA+evidence LLM vs NT+evidence
    XGBoost, % correct per stratum, with gene-level bootstrap CIs of the within-stratum difference; for each
    training run and, as a sensitivity analysis, earlier checkpoints.
Sources: preds_fused_decomp.csv (p_nt, p_ag+nt, p_motif+nt, p_text+nt, p_text, p_ag, p_motif) and
preds_fused_study.csv (p_fused, p_text) from probe/fit_clinvar_fused*.py; LLM evaluations as in
experiments/clinvar_models/summarize_clinvar_models.py. Outputs: clinvar_classical_pairs.csv, clinvar_evidence_strata.csv
"""
import glob
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import A, NEW, HERE, load_eval, cluster_paired, gene_groups

PR = f"{A}/probe_out/clinvar"
Dc = pd.read_csv(f"{PR}/preds_fused_decomp.csv", dtype={"variation_id": str}).set_index("variation_id")
St = pd.read_csv(f"{PR}/preds_fused_study.csv", dtype={"variation_id": str}).set_index("variation_id")
assert len(Dc) == len(St) == 9998 and (Dc.index == St.index).all()
assert np.allclose(Dc["p_text+nt"], St.p_fused), "p_text+nt != p_fused"
ix = Dc.index
y = np.where(Dc.label.values == 1, "pathogenic", "benign")
lab = lambda p: np.where(p > 0.5, "pathogenic", "benign")
M = {k: lab(Dc[k].values) for k in ("p_nt", "p_ag+nt", "p_motif+nt", "p_text+nt", "p_text", "p_ag", "p_motif")}
NAME = {"p_nt": "NT XGBoost", "p_ag+nt": "NT+AlphaGenome XGBoost", "p_motif+nt": "NT+motif XGBoost",
        "p_text+nt": "NT+evidence XGBoost", "p_text": "evidence-only XGBoost", "p_ag": "AlphaGenome-only XGBoost",
        "p_motif": "motif-only XGBoost"}
rows = []
for a, b in [("p_text+nt", "p_nt"), ("p_ag+nt", "p_nt"), ("p_motif+nt", "p_nt"), ("p_text+nt", "p_ag+nt"),
             ("p_text+nt", "p_motif+nt"), ("p_ag", "p_motif")]:
    r = cluster_paired(y, M[a], M[b], ix, B=10000, seed=1)
    rows.append(dict(a=NAME[a], b=NAME[b], **r))
singles = {NAME[k]: (100 * (v == y).mean()) for k, v in M.items()}
R = pd.DataFrame(rows)
R.to_csv(f"{HERE}/clinvar_classical_pairs.csv", index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
print("accuracy of each classical model:", {k: round(v, 2) for k, v in singles.items()})
print(R[["a", "b", "f1_a", "f1_b", "d_f1", "f1_ci_lo", "f1_ci_hi", "p_perm_f1", "d_acc", "acc_ci_lo", "acc_ci_hi", "W", "L",
         "p_mcnemar_iid", "p_durkalski", "p_obuchowski"]].round(4).to_string(index=False))

# ---------------- strata
PAIRS = {   # (DNA-only, DNA+evidence), final checkpoints
    "main models": ("eval_clinvar_dna_s24_ep4_none_full", "eval_clinvar_fus_s24_ep4_none_full"),
    "replicate B": ("eval_clinvar_dna_s25_ep4_none_full", "eval_clinvar_fus_s25_ep4_none_full"),
}
ug, inv = gene_groups(ix)
G = len(ug)
rng = np.random.default_rng(2)
Wb = rng.multinomial(G, np.ones(G) / G, size=10000).astype(float)
txt = M["p_text"] == y
xgbf = M["p_text+nt"] == y
srows = []
for pname, (dd, fd) in PAIRS.items():
    d = load_eval(dd).loc[ix]
    f = load_eval(fd).loc[ix]
    assert (d.ground_truth.values == y).all() and (f.ground_truth.values == y).all()
    dok, fok = d.predicted_label.values == y, f.predicted_label.values == y
    for sname, m in [("DNA-only wrong, evidence right", ~dok & txt), ("DNA-only wrong, evidence wrong", ~dok & ~txt),
                     ("DNA-only right, evidence wrong", dok & ~txt), ("DNA-only right, evidence right", dok & txt)]:
        diff = np.where(m, fok.astype(float) - xgbf, 0.0)
        s_d = np.bincount(inv, weights=diff, minlength=G)
        s_n = np.bincount(inv, weights=m.astype(float), minlength=G)
        b = 100 * (Wb @ s_d) / (Wb @ s_n)
        srows.append(dict(pairing=pname, stratum=sname, n=int(m.sum()), pct=100 * m.mean(), llm_fusion_correct=100 * fok[m].mean(),
                          xgb_nt_evidence_correct=100 * xgbf[m].mean(), diff=100 * (fok[m].mean() - xgbf[m].mean()),
                          ci_lo=np.percentile(b, 2.5), ci_hi=np.percentile(b, 97.5)))
S = pd.DataFrame(srows)
S.to_csv(f"{HERE}/clinvar_evidence_strata.csv", index=False)
print(S.round(1).to_string(index=False))
