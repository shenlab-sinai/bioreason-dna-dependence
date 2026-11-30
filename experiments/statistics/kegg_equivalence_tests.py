"""KEGG DNA-contribution equivalence tests (TOST) with Holm correction. Input: kegg_dna_contribution.csv from
experiments/kegg/summarize_kegg.py (discordant counts W = intact right and perturbed wrong, L = the reverse,
on n matched rows), main models and replicates. Paired accuracy difference d = (W-L)/n,
SE = sqrt(((W+L)/n - d^2)/n). TOST at margin m: equivalent if the 90% CI lies inside (-m, +m).
min_margin = smallest m that passes (= max |90% CI bound|). Holm correction over the DNA perturbations
(gene-name masking excluded).
"""

import os

BIOREASON_ANALYSIS = os.environ.get("BIOREASON_ANALYSIS", "analysis")

import numpy as np
import pandas as pd
from scipy.stats import norm

C = f"{BIOREASON_ANALYSIS}/kegg_stats/kegg_dna_contribution.csv"
d = pd.read_csv(C)
d = d[d.intact.str.match(r"^(A|D)_")].copy()
d["d_pp"] = 100 * (d.W - d.L) / d.n
se = np.sqrt(((d.W + d.L) / d.n - ((d.W - d.L) / d.n) ** 2) / d.n) * 100
z90 = norm.ppf(0.95)
d["ci90_lo"], d["ci90_hi"] = d.d_pp - z90 * se, d.d_pp + z90 * se
d["min_margin_pp"] = np.maximum(d.ci90_lo.abs(), d.ci90_hi.abs())
for m in (3, 5):
    d[f"equiv_{m}pp"] = (d.ci90_lo > -m) & (d.ci90_hi < m)
fam = d.cond != "genemask"
p = d.loc[fam, "mcnemar_p"].values
order = np.argsort(p)
holm = np.empty_like(p)
running = 0.0
for rank, i in enumerate(order):
    running = max(running, min(1.0, (len(p) - rank) * p[i]))
    holm[i] = running
d.loc[fam, "holm_p"] = holm
cols = ["split", "model", "cond", "n", "acc_intact", "acc_pert", "d_pp", "ci90_lo", "ci90_hi", "min_margin_pp",
        "equiv_3pp", "equiv_5pp", "mcnemar_p", "holm_p"]
out = d[cols].round(3)
out.to_csv(f"{BIOREASON_ANALYSIS}/statistics/kegg_equivalence_tests.csv", index=False)
pd.set_option("display.width", 250)
print(out.to_string(index=False))
f = out[out.cond != "genemask"]
print(f"\nDNA-perturbation family: {len(f)} contrasts; equivalent at +-3pp: {f.equiv_3pp.sum()}, at +-5pp: {f.equiv_5pp.sum()}; "
      f"median min-margin {f.min_margin_pp.median():.2f}pp, max {f.min_margin_pp.max():.2f}pp; min Holm p {f.holm_p.min():.3f}")
