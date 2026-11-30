"""ClinVar results stratified by molecular consequence.

Annotation: molecular_consequence.tsv (ClinVar GRCh38 VCF MC field, most severe SO term per VariationID,
from clinvar/fetch_molecular_consequence.py). Variants without an MC entry form their own class.
Classes: missense, synonymous, nonsense (stop gained), splice site (acceptor/donor), intronic, UTR (3'/5'),
other (stop lost, non-coding transcript, upstream), unannotated.

(a) Per class, full test set (n = 9,998): % pathogenic, and per model accuracy, macro-F1 and predicted-
    pathogenic rate.
(b) Consequence-only classifier = majority label of the class in the training set (49,988 variants),
    compared with each model overall, on annotated variants, and within missense (gene-level tests).
(c) DNA follow rate under DNA swap (intact-correct denominator) by the variant's own class and by the
    donor's class.
Outputs: consequence_counts.csv, consequence_accuracy.csv, consequence_vs_model.csv, follow_rate_by_consequence.csv
"""
import os
import sys

import numpy as np
import pandas as pd
import polars as pl

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import A, CL, HERE, SP, T1K, load_eval, macro_f1, cluster_paired, wilson

MCF = f"{A}/BioReason/data/clinvar_pipeline_snapshot/molecular_consequence.tsv"
DS = f"{CL}/dna_llm_dataset_gene_holdout"
GROUP = {"missense_variant": "missense", "synonymous_variant": "synonymous", "nonsense": "nonsense",
         "splice_acceptor_variant": "splice site", "splice_donor_variant": "splice site", "intron_variant": "intronic",
         "3_prime_UTR_variant": "UTR", "5_prime_UTR_variant": "UTR"}


def labels(split):
    t = pd.read_parquet(f"{DS}/{split}_minimal.parquet", columns=["variation_id", "answer"])
    t["variation_id"] = t.variation_id.astype(str)
    t["y"] = t.answer.str.split(";").str[0].str.strip().str.lower()
    return t[["variation_id", "y"]]


tr, te = labels("train"), labels("test")
ids = set(tr.variation_id) | set(te.variation_id)
mc = (pl.scan_csv(MCF, separator="\t", schema_overrides={"variation_id": pl.Utf8})
      .filter(pl.col("variation_id").is_in(list(ids))).collect().to_pandas())


def cls(df):
    df = df.merge(mc[["variation_id", "most_severe_consequence", "mc_found"]], on="variation_id", how="left")
    c = df.most_severe_consequence.fillna(".")
    df["cq"] = np.where(c == ".", "unannotated", c.map(GROUP).fillna("other"))
    return df


tr, te = cls(tr), cls(te)
te = te.set_index("variation_id")
maj = tr.groupby("cq").y.agg(lambda s: s.value_counts().idxmax())
print("train class majority:", maj.to_dict())
print("train coverage (annotated):", round(100 * (tr.cq != "unannotated").mean(), 1), " test:", round(100 * (te.cq != "unannotated").mean(), 1))
cnt = pd.concat([tr.groupby("cq").y.value_counts().unstack(fill_value=0).add_prefix("train_"),
                 te.groupby("cq").y.value_counts().unstack(fill_value=0).add_prefix("test_")], axis=1).fillna(0).astype(int)
cnt.to_csv(f"{HERE}/consequence_counts.csv")
print(cnt)

MODELS = {"DNA-only, replicate A": "eval_clinvar_dna4_none_full", "DNA-only, main model": "eval_clinvar_dna_s24_ep4_none_full",
          "DNA-only, replicate B": "eval_clinvar_dna_s25_ep4_none_full",
          "DNA+evidence, main model": "eval_clinvar_fus_s24_ep4_none_full", "DNA+evidence, replicate B": "eval_clinvar_fus_s25_ep4_none_full"}
SWAP = {"DNA-only, replicate A": ("eval_clinvar_dna4_swap_full", "full"), "DNA-only, main model": ("eval_clinvar_dna_s24_ep4_swap_1k", "1k"),
        "DNA-only, replicate B": ("eval_clinvar_dna_s25_ep4_swap_1k", "1k"),
        "DNA+evidence, main model": ("eval_clinvar_fus_s24_ep4_swap_1k", "1k"), "DNA+evidence, replicate B": ("eval_clinvar_fus_s25_ep4_swap_1k", "1k")}
ix = te.index.sort_values()
y = te.loc[ix, "y"].values
cq = te.loc[ix, "cq"].values
cpred = te.loc[ix, "cq"].map(maj).values
ORDER = ["missense", "synonymous", "nonsense", "splice site", "intronic", "UTR", "other", "unannotated"]
arows, vrows = [], []
# consequence-only classifier rows
for c in ORDER + ["ALL annotated", "ALL"]:
    m = (cq == c) if c in ORDER else ((cq != "unannotated") if c == "ALL annotated" else np.ones(len(y), bool))
    arows.append(dict(model="consequence-only (train majority)", cq=c, n=int(m.sum()), pct_pathogenic=100 * (y[m] == "pathogenic").mean(),
                      acc=100 * (cpred[m] == y[m]).mean(), macro_f1=macro_f1(y[m], cpred[m]), pred_path=100 * (cpred[m] == "pathogenic").mean()))
P = {}
for name, d in MODELS.items():
    e = load_eval(d).loc[ix]
    assert (e.ground_truth.values == y).all()
    p = e.predicted_label.values
    P[name] = p
    for c in ORDER + ["ALL annotated", "ALL"]:
        m = (cq == c) if c in ORDER else ((cq != "unannotated") if c == "ALL annotated" else np.ones(len(y), bool))
        k = int((p[m] == y[m]).sum())
        arows.append(dict(model=name, cq=c, n=int(m.sum()), pct_pathogenic=100 * (y[m] == "pathogenic").mean(), acc=100 * k / m.sum(),
                          acc_lo=wilson(k, m.sum())[0], acc_hi=wilson(k, m.sum())[1], macro_f1=macro_f1(y[m], p[m]),
                          pred_path=100 * (p[m] == "pathogenic").mean()))
    for sub, m in (("ALL", np.ones(len(y), bool)), ("ALL annotated", cq != "unannotated"), ("missense", cq == "missense"),
                   ("synonymous", cq == "synonymous"), ("intronic", cq == "intronic"), ("unannotated", cq == "unannotated")):
        r = cluster_paired(y[m], p[m], cpred[m], ix[m], B=10000, seed=3)
        vrows.append(dict(model=name, subset=sub, n=r["n"], n_genes=r["n_genes"], acc_model=r["acc_a"], acc_consequence_only=r["acc_b"],
                          d_acc=r["d_acc"], acc_ci_lo=r["acc_ci_lo"], acc_ci_hi=r["acc_ci_hi"], f1_model=r["f1_a"],
                          f1_consequence_only=r["f1_b"], d_f1=r["d_f1"], f1_ci_lo=r["f1_ci_lo"], f1_ci_hi=r["f1_ci_hi"],
                          p_perm_f1=r["p_perm_f1"], p_durkalski=r["p_durkalski"], W=r["W"], L=r["L"]))
AR, VR = pd.DataFrame(arows), pd.DataFrame(vrows)
AR.to_csv(f"{HERE}/consequence_accuracy.csv", index=False)
VR.to_csv(f"{HERE}/consequence_vs_model.csv", index=False)

# (c) follow rate by own and donor consequence
sp = SP.set_index("variation_id")
frows = []
for name, (d, scope) in SWAP.items():
    s = load_eval(d)
    jj = ix[np.isin(ix, s.index)] if scope == "full" else ix[np.isin(ix, list(T1K))]
    pi = pd.Series(P[name], index=ix).loc[jj].values
    ps = s.loc[jj, "predicted_label"].values
    yy = te.loc[jj, "y"].values
    ok = pi == yy
    plab = sp.loc[jj, "partner_label"].str.lower().values
    assert (plab != yy).all()
    own = te.loc[jj, "cq"].values
    donor = te.reindex(sp.loc[jj, "partner_id"].astype(str)).cq.fillna("unannotated").values
    fol = ps == plab
    for kind, grp in (("own class", own), ("donor class", donor)):
        for c in ORDER + ["ALL"]:
            m = ok & ((grp == c) if c != "ALL" else True)
            k, n = int(fol[m].sum()), int(m.sum())
            if n == 0:
                continue
            lo, hi = wilson(k, n)
            frows.append(dict(model=name, scope=scope, by=kind, cq=c, n_intact_correct=n, follow_rate=100 * k / n, ci_lo=lo, ci_hi=hi))
FR = pd.DataFrame(frows)
FR.to_csv(f"{HERE}/follow_rate_by_consequence.csv", index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40); pd.set_option("display.max_rows", 500)
print(AR.round(1).to_string(index=False))
print(VR.round(3).to_string(index=False))
print(FR[FR.scope == "full"].round(1).to_string(index=False))
print(FR[(FR.scope == "1k") & (FR.cq == "ALL")].round(1).to_string(index=False))

# (d) agreement of each model with the consequence-only label on annotated variants
ag = []
ann = cq != "unannotated"
for name, p in P.items():
    ag.append(dict(model=name, n_annotated=int(ann.sum()), agree_with_consequence_only=100 * (p[ann] == cpred[ann]).mean(),
                   agree_excl_missense=100 * (p[ann & (cq != "missense")] == cpred[ann & (cq != "missense")]).mean(),
                   acc_where_agree=100 * (p[ann & (p == cpred)] == y[ann & (p == cpred)]).mean(),
                   acc_where_disagree=100 * (p[ann & (p != cpred)] == y[ann & (p != cpred)]).mean(),
                   n_disagree=int((ann & (p != cpred)).sum())))
AG = pd.DataFrame(ag)
AG.to_csv(f"{HERE}/agreement_with_consequence.csv", index=False)
print(AG.round(1).to_string(index=False))
