#!/usr/bin/env python3
"""Direct DNA-window sequence-similarity audit of ClinVar and KEGG splits using minimap2 (Note S15, Table S18).

Aligns the exact DNA windows supplied to the models using minimap2 v2.24 (-x asm20 -f 2000 -c --eqx -N 50),
searching both strands and requiring >= 90% query alignment coverage ((qend - qstart) / qlen >= 0.90) with
base-level CIGAR identity.

Windows evaluated:
  - ClinVar (primary): central 2,048 bp of the 4,096-bp reference_sequence (train and test), matching model input.
  - ClinVar (full-window check): full 4,096-bp reference_sequence.
  - KEGG (primary): central 1,953-bp evaluation reference_sequence against full 4,001-bp training reference_sequence.
  - KEGG (full-window check): full 4,001-bp evaluation against 4,001-bp train.

Also checks exact variant_sequence matches, recomputes ClinVar macro-F1 (gene-level bootstrap 95% CIs, B = 10,000,
seed = 0) after excluding similar test variants, and verifies ClinVar random and consequence-matched DNA swaps.

Use --rescore_only to reproduce the ClinVar full-test macro-F1 sensitivity check locally from the released
results/clinvar_2048_hits.csv and figures/data/clinvar_per_variant.csv without cluster data or minimap2.
"""
import argparse
import glob
import os
import subprocess

os.environ.setdefault("POLARS_MAX_THREADS", "4")

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import f1_score

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_DIR = os.environ.get("BIOREASON_CODE", os.path.abspath(os.path.join(HERE, "..", "..")))
DATA_DIR = os.environ.get("BIOREASON_DATA", "data")
WORK_DIR = os.environ.get("BIOREASON_WORK", "work")
ANALYSIS_DIR = os.environ.get("BIOREASON_ANALYSIS", "analysis")

THRESHOLDS = [90.0, 95.0, 99.0, 100.0]
COV_MIN = 0.90
B = 10000


def center_slice(seq, length):
    if length is None or len(seq) <= length:
        return seq
    start = (len(seq) - length) // 2
    return seq[start:start + length]


def read_parquet_cols(path, cols):
    import polars as pl
    return pl.read_parquet(path, columns=cols).to_pandas()


def write_dedup_fasta(seqs, fasta_path, prefix):
    seq_to_id = {}
    with open(fasta_path, "w") as fh:
        for s in seqs:
            if s not in seq_to_id:
                sid = f"{prefix}_{len(seq_to_id)}"
                seq_to_id[s] = sid
                fh.write(f">{sid}\n{s.upper()}\n")
    return seq_to_id


def run_minimap2(train_seqs, test_seqs, tag, tmp_dir, threads=8):
    tr_fa = os.path.join(tmp_dir, f"{tag}_train.fa")
    te_fa = os.path.join(tmp_dir, f"{tag}_test.fa")
    out_paf = os.path.join(tmp_dir, f"{tag}_mm2.paf")

    tr_map = write_dedup_fasta(train_seqs, tr_fa, "tr")
    te_map = write_dedup_fasta(test_seqs, te_fa, "te")

    subprocess.run(
        [
            "minimap2",
            "-x", "asm20",
            "-f", "2000",
            "-c", "--eqx",
            "-t", str(threads),
            "-N", "50",
            tr_fa,
            te_fa,
            "-o", out_paf,
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )

    best = {}
    if os.path.getsize(out_paf) > 0:
        with open(out_paf) as fh:
            for line in fh:
                parts = line.rstrip("\n").split("\t")
                qseqid = parts[0]
                qlen = int(parts[1])
                qstart = int(parts[2])
                qend = int(parts[3])
                strand = parts[4]
                sseqid = parts[5]
                slen = int(parts[6])
                nmatch = int(parts[9])
                alen = int(parts[10])
                qcov = (qend - qstart) / qlen
                if qcov < COV_MIN or alen <= 0:
                    continue
                pident = 100.0 * nmatch / alen
                if pident < 90.0:
                    continue
                cand = (pident, qcov, nmatch)
                prev = best.get(qseqid)
                if prev is None or cand > (prev["pident"], prev["qcov"], prev["nmatch"]):
                    best[qseqid] = {
                        "sseqid": sseqid,
                        "pident": float(pident),
                        "qcov": float(qcov),
                        "aln_len": int(alen),
                        "nmatch": int(nmatch),
                        "qlen": qlen,
                        "slen": slen,
                        "strand": strand,
                    }
    return te_map, tr_map, best


def macro_f1_pct(y_true, y_pred):
    return 100.0 * f1_score(y_true, y_pred, labels=["benign", "pathogenic"], average="macro", zero_division=0)


def gene_boot_ci(df, pred_col, true_col="true_label", n_boot=B, seed=0):
    rng = np.random.default_rng(seed)
    genes, inv = np.unique(df["gene"].values, return_inverse=True)
    n_genes = len(genes)
    y = (df[true_col].values == "pathogenic").astype(np.int8)
    p = (df[pred_col].values == "pathogenic").astype(np.int8)
    tp = np.bincount(inv, weights=(y == 1) & (p == 1), minlength=n_genes)
    fp = np.bincount(inv, weights=(y == 0) & (p == 1), minlength=n_genes)
    fn = np.bincount(inv, weights=(y == 1) & (p == 0), minlength=n_genes)
    tn = np.bincount(inv, weights=(y == 0) & (p == 0), minlength=n_genes)
    vals = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = rng.integers(0, n_genes, size=n_genes)
        TP, FP, FN, TN = tp[idx].sum(), fp[idx].sum(), fn[idx].sum(), tn[idx].sum()
        f1_pos = 2 * TP / (2 * TP + FP + FN) if (2 * TP + FP + FN) else 0.0
        f1_neg = 2 * TN / (2 * TN + FN + FP) if (2 * TN + FN + FP) else 0.0
        vals[b] = 50.0 * (f1_pos + f1_neg)
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def load_eval(name, search_roots):
    for root in search_roots:
        p = os.path.join(root, name)
        cs = sorted(glob.glob(f"{p}/eval_test_*.csv"))
        if cs:
            df = pd.read_csv(cs[-1], dtype={"variation_id": str}, usecols=lambda c: c != "generated_text")
            df = df[["variation_id", "ground_truth", "predicted_label"]].drop_duplicates("variation_id").copy()
            for c in ("ground_truth", "predicted_label"):
                df[c] = df[c].astype(str).str.lower().str.strip()
            return df.set_index("variation_id")
    raise FileNotFoundError(f"{name} not found under {search_roots}")


def rescore_clinvar_macro_f1(per_variant_csv, hits_df, out_csv=None):
    pv = pd.read_csv(per_variant_csv, dtype={"variation_id": str})
    pv = pv.merge(hits_df[["variation_id", "max_pident"]], on="variation_id", how="left")
    rescore_rows = []
    for label, filt in [
        ("Full test", pv["max_pident"] >= 0),
        ("Excl. >=90% id", pv["max_pident"] < 90.0),
        ("Excl. >=95% id", pv["max_pident"] < 95.0),
        ("Excl. >=99% id", pv["max_pident"] < 99.0),
        ("Excl. 100% id", pv["max_pident"] < 100.0),
    ]:
        sub = pv[filt].copy()
        n_v = len(sub)
        n_g = sub["gene"].nunique()
        p_frac = 100.0 * (sub["true_label"] == "pathogenic").mean()
        row = {"subset": label, "n_variants": n_v, "n_genes": n_g, "pct_pathogenic": p_frac}
        for model_name, col in [("DNA-only", "dna_only_pred"), ("DNA+evidence", "dna_evidence_pred")]:
            f1 = macro_f1_pct(sub["true_label"], sub[col])
            lo, hi = gene_boot_ci(sub, col)
            row[f"{model_name}_f1"] = f1
            row[f"{model_name}_ci_lo"] = lo
            row[f"{model_name}_ci_hi"] = hi
        rescore_rows.append(row)
        print(
            f"  {label:16s} n={n_v:4d} ({n_g:4d} g, {p_frac:.1f}% P) | "
            f"DNA-only={row['DNA-only_f1']:.2f} ({row['DNA-only_ci_lo']:.2f}-{row['DNA-only_ci_hi']:.2f}) | "
            f"DNA+ev={row['DNA+evidence_f1']:.2f} ({row['DNA+evidence_ci_lo']:.2f}-{row['DNA+evidence_ci_hi']:.2f})"
        )
    out_df = pd.DataFrame(rescore_rows)
    if out_csv:
        out_df.to_csv(out_csv, index=False)
    return out_df


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--rescore_only", action="store_true",
                    help="Reproduce the ClinVar full-test macro-F1 rescoring locally from results/clinvar_2048_hits.csv "
                         "and figures/data/clinvar_per_variant.csv without cluster data or minimap2.")
    ap.add_argument("--hits_csv", default=f"{HERE}/results/clinvar_2048_hits.csv")
    ap.add_argument("--per_variant", default=f"{REPO_DIR}/figures/data/clinvar_per_variant.csv")
    ap.add_argument("--clinvar_splits", default=f"{REPO_DIR}/splits/clinvar/clinvar_splits.csv")
    ap.add_argument("--conseq_donors", default=f"{REPO_DIR}/splits/clinvar/clinvar_test_conseq_swap_donors.csv")
    ap.add_argument("--random_donors", default=f"{REPO_DIR}/splits/clinvar/clinvar_test_swap_donors.csv")
    ap.add_argument("--clinvar_train", default=f"{DATA_DIR}/clinvar_data/train_motif_evidence_json_v1.parquet")
    ap.add_argument("--clinvar_test", default=f"{DATA_DIR}/clinvar_eval_data/test_motif_evidence_json_v1.parquet")
    ap.add_argument("--kegg_dir", default=f"{DATA_DIR}/kegg_data")
    ap.add_argument("--eval_roots", nargs="+",
                    default=[f"{DATA_DIR}/clinvar_evals", f"{DATA_DIR}/clinvar_evals_archive", f"{WORK_DIR}/outputs"])
    ap.add_argument("--out_dir", default=f"{ANALYSIS_DIR}/seqsim")
    ap.add_argument("--threads", type=int, default=8)
    args = ap.parse_args()

    if args.rescore_only:
        print("=== ClinVar macro-F1 after excluding similar 2,048-bp test sequences (from released hits) ===")
        hits = pd.read_csv(args.hits_csv, dtype={"variation_id": str})
        rescore_clinvar_macro_f1(args.per_variant, hits)
        return

    os.makedirs(args.out_dir, exist_ok=True)
    tmp_dir = os.path.join(args.out_dir, "work")
    os.makedirs(tmp_dir, exist_ok=True)

    print("=== 1. ClinVar minimap2 (-x asm20 -f 2000) on 2,048-bp (model input) and 4,096-bp ===")
    cv_tr = read_parquet_cols(args.clinvar_train, ["variation_id", "reference_sequence", "variant_sequence"])
    cv_te = read_parquet_cols(args.clinvar_test, ["variation_id", "reference_sequence", "variant_sequence"])
    cv_tr["variation_id"] = cv_tr["variation_id"].astype(str)
    cv_te["variation_id"] = cv_te["variation_id"].astype(str)

    sp = pd.read_csv(args.clinvar_splits, dtype={"variation_id": str})
    id2gene = sp.set_index("variation_id")["gene"].to_dict()

    cv_sim_primary = None
    summary_rows = []
    for wlen, wlabel in [(2048, "2048bp_model_input"), (4096, "4096bp_full_window")]:
        tr_ref = [center_slice(s, wlen) for s in cv_tr["reference_sequence"]]
        te_ref = [center_slice(s, wlen) for s in cv_te["reference_sequence"]]
        tr_var = {center_slice(s, wlen) for s in cv_tr["variant_sequence"]}
        te_var = [center_slice(s, wlen) for s in cv_te["variant_sequence"]]
        exact_var = sum(1 for s in te_var if s in tr_var)

        te_map, tr_map, best = run_minimap2(tr_ref, te_ref, f"clinvar_{wlen}", tmp_dir, threads=args.threads)

        tr_seqid_genes = {}
        for vid, seq in zip(cv_tr["variation_id"], tr_ref):
            tr_seqid_genes.setdefault(tr_map[seq], set()).add(id2gene.get(vid, "?"))

        rows = []
        for vid, seq in zip(cv_te["variation_id"], te_ref):
            h = best.get(te_map[seq])
            if h is None:
                rows.append({
                    "variation_id": vid, "gene": id2gene.get(vid, "?"),
                    "max_pident": 0.0, "qcov": 0.0, "aln_len": 0, "strand": "",
                    "hit_train_genes": "",
                })
            else:
                rows.append({
                    "variation_id": vid, "gene": id2gene.get(vid, "?"),
                    "max_pident": h["pident"], "qcov": h["qcov"], "aln_len": h["aln_len"],
                    "strand": h["strand"],
                    "hit_train_genes": "|".join(sorted(tr_seqid_genes.get(h["sseqid"], set()))),
                })
        cv_sim = pd.DataFrame(rows)
        cv_sim.to_csv(os.path.join(args.out_dir, f"clinvar_{wlen}_hits.csv"), index=False)
        if wlen == 2048:
            cv_sim_primary = cv_sim

        n_te = len(cv_sim)
        counts = {t: int((cv_sim["max_pident"] >= t).sum()) for t in THRESHOLDS}
        genes_ge90 = int(cv_sim.loc[cv_sim["max_pident"] >= 90.0, "gene"].nunique())
        print(
            f"ClinVar {wlabel} (n={n_te}, exact_var={exact_var}): "
            f">=90%:{counts[90.0]} ({100 * counts[90.0] / n_te:.2f}%), "
            f">=95%:{counts[95.0]} ({100 * counts[95.0] / n_te:.2f}%), "
            f">=99%:{counts[99.0]} ({100 * counts[99.0] / n_te:.2f}%), "
            f"100%:{counts[100.0]} ({100 * counts[100.0] / n_te:.2f}%), genes={genes_ge90}"
        )
        summary_rows.append({
            "dataset": "ClinVar", "split": "gene-disjoint", "window": wlabel, "subset": "Test",
            "n_train": len(cv_tr), "n_eval": n_te,
            "ge90": counts[90.0], "ge95": counts[95.0], "ge99": counts[99.0], "eq100": counts[100.0],
            "exact_var": exact_var, "genes_ge90": genes_ge90,
        })

        hits = cv_sim[cv_sim["max_pident"] >= 90.0].copy()
        if not hits.empty:
            pairs = hits.groupby(["gene", "hit_train_genes"]).agg(
                n_var=("variation_id", "count"),
                max_pident=("max_pident", "max"),
                min_pident=("max_pident", "min"),
                strand=("strand", lambda x: ",".join(sorted(set(x)))),
            ).reset_index().sort_values(["min_pident", "n_var"], ascending=[True, False])
            pairs.to_csv(os.path.join(args.out_dir, f"clinvar_{wlen}_hit_gene_pairs.csv"), index=False)

    print("\n=== 2. ClinVar macro-F1 after excluding similar 2,048-bp test sequences ===")
    rescore_clinvar_macro_f1(args.per_variant, cv_sim_primary, os.path.join(args.out_dir, "clinvar_seqsim_rescore.csv"))

    print("\n=== 3. ClinVar DNA-swap check on test_1k after excluding >=90% id (2,048 bp) ===")
    cq = pd.read_csv(args.conseq_donors, dtype={"variation_id": str, "partner_id": str})
    rnd = pd.read_csv(args.random_donors, dtype={"variation_id": str})
    if "partner_label" not in rnd.columns and "donor_label" in rnd.columns:
        rnd = rnd.rename(columns={"dna_swap_donor_id": "partner_id", "donor_label": "partner_label"})
    t1k_ids = list(cq.loc[cq["in_test_1k"], "variation_id"])
    sim_map = cv_sim_primary.set_index("variation_id")["max_pident"].to_dict()
    cq_lbl = cq.set_index("variation_id")["partner_label"].str.lower().str.strip()
    rnd_lbl = rnd.set_index("variation_id")["partner_label"].str.lower().str.strip()

    arms = [
        ("DNA-only", "random", "eval_clinvar_dna_s24_ep4_none_full", "eval_clinvar_dna_s24_ep4_swap_1k", rnd_lbl),
        ("DNA-only", "conseq-matched", "eval_clinvar_dna_s24_ep4_none_full", "eval_clinvar_dna_s24_ep4_cqswap_1k", cq_lbl),
        ("DNA+evidence", "random", "eval_clinvar_fus_s24_ep4_none_full", "eval_clinvar_fus_s24_ep4_swap_1k", rnd_lbl),
        ("DNA+evidence", "conseq-matched", "eval_clinvar_fus_s24_ep4_none_full", "eval_clinvar_fus_s24_ep4_cqswap_1k", cq_lbl),
    ]
    swap_rows = []
    for model, swap_type, intact_d, swap_d, plbl in arms:
        I = load_eval(intact_d, args.eval_roots)
        P = load_eval(swap_d, args.eval_roots)
        for sname, thr in [("All test_1k", 999.0), ("Excl. >=90% id", 90.0)]:
            ids = [v for v in t1k_ids if sim_map.get(v, 0.0) < thr]
            y = I.loc[ids, "ground_truth"].values
            pi = I.loc[ids, "predicted_label"].values
            ps = P.loc[ids, "predicted_label"].values
            pl_arr = plbl.loc[ids].values
            f_int = macro_f1_pct(y, pi)
            f_sw = macro_f1_pct(y, ps)
            delta = f_int - f_sw
            ic = (pi == y)
            follow = 100.0 * (ps[ic] == pl_arr[ic]).mean()
            w = int((~ic & (ps == y)).sum())
            l = int((ic & (ps != y)).sum())
            pval = float(binomtest(w, w + l, 0.5).pvalue) if (w + l) > 0 else 1.0
            swap_rows.append({
                "model": model, "swap_type": swap_type, "subset": sname, "n": len(ids),
                "f1_intact": f_int, "f1_swap": f_sw, "delta_pp": delta,
                "n_intact_correct": int(ic.sum()), "follow_pct": follow,
                "W": w, "L": l, "mcnemar_p": pval,
            })
            print(
                f"  {model:12s} | {swap_type:14s} | {sname:14s} n={len(ids):4d} | "
                f"int={f_int:.2f} sw={f_sw:.2f} d={delta:.2f} pp | follow={follow:.1f}% | W={w} L={l} p={pval:.2e}"
            )
    pd.DataFrame(swap_rows).to_csv(os.path.join(args.out_dir, "clinvar_seqsim_swaps.csv"), index=False)

    print("\n=== 4. KEGG minimap2 (-x asm20 -f 2000) across all splits ===")
    kegg_rows = []
    for klabel, folder in [
        ("Released", "data"),
        ("Held-out question", "heldout_question"),
        ("Held-out gene", "heldout_gene"),
    ]:
        tr = read_parquet_cols(f"{args.kegg_dir}/{folder}/train-00000-of-00001.parquet",
                               ["reference_sequence", "variant_sequence"])
        va = read_parquet_cols(f"{args.kegg_dir}/{folder}/val-00000-of-00001.parquet",
                               ["reference_sequence", "variant_sequence"])
        te = read_parquet_cols(f"{args.kegg_dir}/{folder}/test-00000-of-00001.parquet",
                               ["reference_sequence", "variant_sequence"])
        ev = pd.concat([va, te], ignore_index=True)

        for wlabel, ev_wlen in [("1953bp_eval_vs_4001bp_train", 1953), ("4001bp_full_window", None)]:
            tr_ref = list(tr["reference_sequence"])
            tr_var_set = set(tr["variant_sequence"])
            for sub_label, df in [("Val + test (eval)", ev), ("Test only", te)]:
                ev_ref = [center_slice(s, ev_wlen) for s in df["reference_sequence"]]
                if ev_wlen is None:
                    exact_var = int(df["variant_sequence"].isin(tr_var_set).sum())
                else:
                    ev_var_sl = [center_slice(s, ev_wlen) for s in df["variant_sequence"]]
                    tr_var_list = list(tr_var_set)
                    exact_var = sum(1 for v in ev_var_sl if any(v in tv for tv in tr_var_list))

                k_te_map, _, k_best = run_minimap2(
                    tr_ref, ev_ref, f"kegg_{folder}_{wlabel[:4]}_{sub_label[:4]}", tmp_dir, threads=args.threads
                )
                pidents = np.array([k_best[k_te_map[s]]["pident"] if k_te_map[s] in k_best else 0.0 for s in ev_ref])
                n_k = len(df)
                c90 = int((pidents >= 90.0).sum())
                c95 = int((pidents >= 95.0).sum())
                c99 = int((pidents >= 99.0).sum())
                c100 = int((pidents >= 100.0).sum())
                r = {
                    "dataset": "KEGG", "split": klabel, "window": wlabel, "subset": sub_label,
                    "n_train": len(tr), "n_eval": n_k,
                    "ge90": c90, "ge95": c95, "ge99": c99, "eq100": c100,
                    "exact_var": exact_var, "genes_ge90": -1,
                }
                kegg_rows.append(r)
                summary_rows.append(r)
                print(
                    f"  {klabel:18s} | {wlabel:27s} | {sub_label:17s} (n={n_k:3d}) | "
                    f">=90%:{c90:3d} ({100 * c90 / n_k:5.1f}%) 100%:{c100:3d} | "
                    f"exact_var:{exact_var:3d} ({100 * exact_var / n_k:5.1f}%)"
                )

    pd.DataFrame(summary_rows).to_csv(os.path.join(args.out_dir, "seqsim_summary.csv"), index=False)
    pd.DataFrame(kegg_rows).to_csv(os.path.join(args.out_dir, "kegg_seqsim_table.csv"), index=False)


if __name__ == "__main__":
    main()
