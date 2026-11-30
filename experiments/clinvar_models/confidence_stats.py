"""Does adding the evidence record make the model more confident? Paired per-variant comparison of
P(true class) and of confidence max(p, 1-p) between the DNA-only and DNA+evidence models, by true class.
Wilcoxon signed-rank test (two-sided); median paired difference with gene-level bootstrap 95% CI (B = 2,000).
"""

import os

BIOREASON_CODE = os.environ.get("BIOREASON_CODE", ".")
BIOREASON_ANALYSIS = os.environ.get("BIOREASON_ANALYSIS", "analysis")

import sys; sys.path.insert(0, f"{BIOREASON_CODE}/experiments/statistics")
from common import *
from scipy.stats import wilcoxon
O = f"{NEW}/class_scores"
a = pd.read_csv(f"{O}/probs_dna_s24_ep4.csv", dtype={"variation_id": str}).set_index("variation_id")
b = pd.read_csv(f"{O}/probs_fus_s24_ep4.csv", dtype={"variation_id": str}).set_index("variation_id")
ix = a.index.intersection(b.index); a, b = a.loc[ix], b.loc[ix]
print("n", len(ix), "label mass min", a.label_mass.min(), b.label_mass.min())
rng = np.random.default_rng(0); rows = []
for cls in ("benign", "pathogenic", "all"):
    m = (a.label == cls).values if cls != "all" else np.ones(len(a), bool)
    pa, pb = a.p_pathogenic.values[m], b.p_pathogenic.values[m]
    y = (a.label.values[m] == "pathogenic")
    for metric, fa, fb in (("P(true class)", np.where(y, pa, 1 - pa), np.where(y, pb, 1 - pb)),
                           ("confidence", np.maximum(pa, 1 - pa), np.maximum(pb, 1 - pb))):
        d = fb - fa
        g = pd.Series(ix[m]).map(GENE).fillna("NA").values
        ug, inv = np.unique(g, return_inverse=True)
        idx = [np.where(inv == k)[0] for k in range(len(ug))]
        bs = []
        for _ in range(2000):
            s = rng.integers(0, len(ug), len(ug)); bs.append(np.median(d[np.concatenate([idx[k] for k in s])]))
        rows.append(dict(cls=cls, metric=metric, n=int(m.sum()), med_dna=np.median(fa), med_fus=np.median(fb),
                         mean_dna=fa.mean(), mean_fus=fb.mean(), med_diff=np.median(d), lo=np.percentile(bs, 2.5),
                         hi=np.percentile(bs, 97.5), p_wilcoxon=wilcoxon(fb, fa).pvalue,
                         frac_fus_higher=(d > 0).mean(), frac_conf_gt_0p99_dna=(np.maximum(pa,1-pa) > .99).mean(),
                         frac_conf_gt_0p99_fus=(np.maximum(pb,1-pb) > .99).mean()))
r = pd.DataFrame(rows); r.to_csv(f"{BIOREASON_ANALYSIS}/clinvar_supplementary/confidence_stats.csv", index=False)
pd.set_option("display.width", 250); print(r.round(4).to_string())
