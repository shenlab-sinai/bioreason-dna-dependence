#!/usr/bin/env python3
"""Compare consequence-matched DNA swap against the random-donor DNA swap on the ClinVar 1,000-variant subset.

Scoring matches experiments/clinvar_models/summarize_clinvar_models.py:
  - macro-F1 over {benign, pathogenic}
  - DNA contribution = macro-F1(intact, test_1k) - macro-F1(perturbed)
  - gene-clustered bootstrap 95% CI on the difference (B = 10,000 gene resamples, seed 0)
  - exact McNemar's test (two-sided binomial test on discordant pairs W, L)
  - DNA follow rate = % of intact-correct variants whose perturbed prediction equals the donor's label

Every contrast is computed on the same row sets so matched and random donors are directly comparable:
  ALL         all 1,000 test_1k variants
  annotated   the 628 variants with a ClinVar molecular consequence annotation
  per class   each consequence class with >= 5 variants in test_1k

Outputs into --out_dir: cq_results.csv, cq_follow.csv, cq_by_class.csv, cq_results.txt.
"""
import argparse
import glob
import io
import os

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import f1_score

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_DIR = os.environ.get("BIOREASON_CODE", os.path.abspath(os.path.join(HERE, "..", "..")))
DATA_DIR = os.environ.get("BIOREASON_DATA", "data")
WORK_DIR = os.environ.get("BIOREASON_WORK", "work")
ANALYSIS_DIR = os.environ.get("BIOREASON_ANALYSIS", "analysis")
B = 10000
ORDER = ["missense", "synonymous", "nonsense", "splice site", "intronic", "UTR", "other", "unannotated"]


def f1(y, p):
    return 100 * f1_score(y, p, labels=["benign", "pathogenic"], average="macro", zero_division=0)


def wilson(k, n, z=1.959964):
    if n == 0:
        return (np.nan, np.nan)
    ph = k / n
    d = 1 + z * z / n
    c = (ph + z * z / (2 * n)) / d
    h = z * np.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / d
    return max(0.0, 100 * (c - h)), min(100.0, 100 * (c + h))


def load_eval(eval_name, search_roots):
    for root in search_roots:
        p = os.path.join(root, eval_name)
        cs = sorted(glob.glob(f"{p}/eval_test_*.csv"))
        if cs:
            df = pd.read_csv(cs[-1], dtype={"variation_id": str}, usecols=lambda c: c != "generated_text")
            df = df[["variation_id", "ground_truth", "predicted_label"]].drop_duplicates("variation_id").copy()
            for c in ("ground_truth", "predicted_label"):
                df[c] = df[c].astype(str).str.lower().str.strip()
            df = df.set_index("variation_id")
            df.attrs["src"] = cs[-1]
            return df
    raise FileNotFoundError(f"{eval_name} not found under {search_roots}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--conseq_donors", default=f"{REPO_DIR}/splits/clinvar/clinvar_test_conseq_swap_donors.csv")
    ap.add_argument("--random_donors", default=f"{REPO_DIR}/splits/clinvar/clinvar_test_swap_donors.csv")
    ap.add_argument("--matchability", default=f"{HERE}/results/conseq_matchability.csv")
    ap.add_argument("--eval_roots", nargs="+",
                    default=[f"{DATA_DIR}/clinvar_evals", f"{DATA_DIR}/clinvar_evals_archive", f"{WORK_DIR}/outputs"])
    ap.add_argument("--out_dir", default=f"{ANALYSIS_DIR}/conseq_swap")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    cq = pd.read_csv(args.conseq_donors, dtype={"variation_id": str, "partner_id": str})
    rnd = pd.read_csv(args.random_donors, dtype={"variation_id": str})
    if "partner_label" not in rnd.columns and "donor_label" in rnd.columns:
        rnd = rnd.rename(columns={"dna_swap_donor_id": "partner_id", "donor_label": "partner_label"})
    rnd["partner_id"] = rnd["partner_id"].astype(str)

    gene_map = cq.set_index("variation_id").gene
    class_map = cq.set_index("variation_id").cq
    t1k = list(cq.loc[cq.in_test_1k, "variation_id"])
    rng = np.random.default_rng(0)

    def boot_rows(ids, b=B):
        g = pd.Series(list(ids)).map(gene_map).fillna("NA").values
        ug, inv = np.unique(g, return_inverse=True)
        idx = [np.where(inv == k)[0] for k in range(len(ug))]
        for k in rng.integers(0, len(ug), size=(b, len(ug))):
            yield np.concatenate([idx[j] for j in k])

    def contribution(I, Pt, ids):
        ids = list(ids)
        y = I.loc[ids, "ground_truth"].values
        pa = I.loc[ids, "predicted_label"].values
        pb = Pt.loc[ids, "predicted_label"].values
        dF = f1(y, pa) - f1(y, pb)
        dA = 100 * ((pa == y).mean() - (pb == y).mean())
        bF, bA = [], []
        for ii in boot_rows(ids):
            bF.append(f1(y[ii], pa[ii]) - f1(y[ii], pb[ii]))
            bA.append(100 * ((pa[ii] == y[ii]).mean() - (pb[ii] == y[ii]).mean()))
        w = int(((pa == y) & (pb != y)).sum())
        l = int(((pa != y) & (pb == y)).sum())
        return dict(
            n=len(ids), f1_intact=f1(y, pa), f1_perturbed=f1(y, pb), d_f1=dF,
            d_f1_lo=np.percentile(bF, 2.5), d_f1_hi=np.percentile(bF, 97.5),
            acc_intact=100 * (pa == y).mean(), acc_perturbed=100 * (pb == y).mean(), d_acc=dA,
            d_acc_lo=np.percentile(bA, 2.5), d_acc_hi=np.percentile(bA, 97.5),
            W=w, L=l, p_mcnemar=binomtest(w, w + l).pvalue if w + l else 1.0,
        )

    def follow(I, Pt, SPT, ids):
        ids = list(ids)
        sp = SPT.set_index("variation_id")
        y = I.loc[ids, "ground_truth"].values
        pi = I.loc[ids, "predicted_label"].values
        ps = Pt.loc[ids, "predicted_label"].values
        pl = sp.loc[ids, "partner_label"].astype(str).str.lower().values
        keep = (pi == y) & (pl != y)
        kid = [v for v, k in zip(ids, keep) if k]
        fol = (ps == pl)[keep]
        own = (ps == y)[keep]
        k, n = int(fol.sum()), int(keep.sum())
        if n == 0:
            return dict(n_intact_correct=0, follow_rate=np.nan, wilson_lo=np.nan, wilson_hi=np.nan,
                        gene_ci_lo=np.nan, gene_ci_hi=np.nan, keeps_own=np.nan)
        bs = [100 * fol[ii].mean() for ii in boot_rows(kid)]
        lo, hi = wilson(k, n)
        return dict(
            n_intact_correct=n, follow_rate=100 * k / n, wilson_lo=lo, wilson_hi=hi,
            gene_ci_lo=float(np.percentile(bs, 2.5)), gene_ci_hi=float(np.percentile(bs, 97.5)),
            keeps_own=100 * own.mean(),
        )

    def follow_diff(I, Pm, Pr, ids):
        ids = list(ids)
        y = I.loc[ids, "ground_truth"].values
        pi = I.loc[ids, "predicted_label"].values
        plm = cq.set_index("variation_id").loc[ids, "partner_label"].astype(str).str.lower().values
        plr = rnd.set_index("variation_id").loc[ids, "partner_label"].astype(str).str.lower().values
        keep = (pi == y) & (plm != y) & (plr != y)
        kid = [v for v, k in zip(ids, keep) if k]
        fm = (Pm.loc[ids, "predicted_label"].values == plm)[keep]
        fr = (Pr.loc[ids, "predicted_label"].values == plr)[keep]
        d = 100 * (fm.mean() - fr.mean())
        bs = [100 * (fm[ii].mean() - fr[ii].mean()) for ii in boot_rows(kid)]
        w, l = int((fm & ~fr).sum()), int((~fm & fr).sum())
        return dict(
            n=int(keep.sum()), follow_matched=100 * fm.mean(), follow_random=100 * fr.mean(), d_follow=d,
            d_lo=float(np.percentile(bs, 2.5)), d_hi=float(np.percentile(bs, 97.5)),
            W=w, L=l, p_mcnemar=binomtest(w, w + l).pvalue if w + l else 1.0,
        )

    models = {
        "DNA-only (main model, seed 24, final epoch)": dict(
            intact="eval_clinvar_dna_s24_ep4_none_full",
            random="eval_clinvar_dna_s24_ep4_swap_1k",
            matched="eval_clinvar_dna_s24_ep4_cqswap_1k",
        ),
        "DNA+evidence (main model, seed 24, final epoch)": dict(
            intact="eval_clinvar_fus_s24_ep4_none_full",
            random="eval_clinvar_fus_s24_ep4_swap_1k",
            matched="eval_clinvar_fus_s24_ep4_cqswap_1k",
        ),
    }
    subsets = [("ALL", t1k), ("annotated", [v for v in t1k if class_map[v] != "unannotated"])]

    res, fol, cls_rows = [], [], []
    for name, runs in models.items():
        I = load_eval(runs["intact"], args.eval_roots)
        Pr = load_eval(runs["random"], args.eval_roots)
        Pm = load_eval(runs["matched"], args.eval_roots)
        print(f"{name}\n  intact   {I.attrs['src']}\n  random   {Pr.attrs['src']}\n  matched  {Pm.attrs['src']}")
        assert set(t1k) <= set(I.index) and set(t1k) <= set(Pr.index) and set(t1k) <= set(Pm.index)
        assert (I.loc[t1k, "ground_truth"].values == Pm.loc[t1k, "ground_truth"].values).all()
        for sub, ids in subsets:
            for donor, Pt, SPT in (("random", Pr, rnd), ("consequence-matched", Pm, cq)):
                res.append(dict(model=name, subset=sub, donor=donor, **contribution(I, Pt, ids)))
                fol.append(dict(model=name, subset=sub, donor=donor, **follow(I, Pt, SPT, ids)))
            fol.append(dict(model=name, subset=sub, donor="matched - random (paired)",
                            **follow_diff(I, Pm, Pr, ids)))
        for c in ORDER:
            ids = [v for v in t1k if class_map[v] == c]
            if len(ids) < 5:
                continue
            row = dict(model=name, cq=c, n=len(ids))
            for donor, Pt, SPT in (("random", Pr, rnd), ("consequence-matched", Pm, cq)):
                f = follow(I, Pt, SPT, ids)
                row[f"n_ok_{donor}"] = f["n_intact_correct"]
                row[f"follow_{donor}"] = f["follow_rate"]
                row[f"follow_{donor}_lo"] = f["wilson_lo"]
                row[f"follow_{donor}_hi"] = f["wilson_hi"]
                row[f"dF1_{donor}"] = contribution(I, Pt, ids)["d_f1"]
            cls_rows.append(row)

    R, F, C = pd.DataFrame(res), pd.DataFrame(fol), pd.DataFrame(cls_rows)
    for df, n in ((R, "cq_results"), (F, "cq_follow"), (C, "cq_by_class")):
        df.to_csv(f"{args.out_dir}/{n}.csv", index=False)

    buf = io.StringIO()
    if os.path.exists(args.matchability):
        mt = pd.read_csv(args.matchability)
        buf.write(f"== Matchability on test_1k ==\n{mt.to_string(index=False)}\n\n")
    for title, df in (
        (f"DNA contribution, intact minus swapped (gene-clustered bootstrap 95% CI, B={B})", R),
        ("Swap follow rate over intact-correct rows", F),
        ("Follow rate and F1 contribution by consequence class", C),
    ):
        buf.write(f"== {title} ==\n{df.round(2).to_string(index=False) if len(df) else '(none)'}\n\n")
    with open(f"{args.out_dir}/cq_results.txt", "w") as fh:
        fh.write(buf.getvalue())
    print(buf.getvalue())


if __name__ == "__main__":
    main()
