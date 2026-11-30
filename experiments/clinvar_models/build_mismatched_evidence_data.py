"""Build the mismatched-evidence data. Each row keeps its own DNA and label, but its gene, chromosome
and evidence record (`question`) are replaced by those of another row of the same split, drawn by a
fixed-seed permutation and repaired so the donor gene differs from the row's own gene. Test donors are
keyed by variation_id and reused for the perturbed (sequence shuffle, DNA swap) test copies, so only
the DNA differs between test conditions.
"""

import os

BIOREASON_DATA = os.environ.get("BIOREASON_DATA", "data")
BIOREASON_WORK = os.environ.get("BIOREASON_WORK", "work")

import re, sys, numpy as np, polars as pl
DS = f"{BIOREASON_WORK}/outputs/clinvar_labels/dna_llm_dataset_gene_holdout"
PP = f"{BIOREASON_WORK}/outputs/clinvar_labels/perturbations"
OUT = f"{BIOREASON_DATA}/clinvar_mismatched_evidence_data"
GENE = re.compile(r'"gene":\s*"([^"]*)"')
gene = lambda q: (GENE.search(q) or [None, ""])[1]

def donors(d, seed):
    g = np.array([gene(q) for q in d["question"]]); n = len(g)
    rng = np.random.default_rng(seed); p = rng.permutation(n)
    for _ in range(50):  # repair self / same-gene donors by swapping with random positions
        bad = np.where((p == np.arange(n)) | (g[p] == g))[0]
        if len(bad) == 0: break
        j = rng.integers(0, n, len(bad)); p[bad], p[j] = p[j], p[bad].copy()
    bad = int(((p == np.arange(n)) | (g[p] == g)).sum())
    print(f"  n={n} residual same-gene/self donors={bad}")
    return p

def mismatch(d, seed):
    p = donors(d, seed)
    return d.with_columns(pl.Series("question", d["question"].to_numpy()[p]),
                          pl.Series("donor_variation_id", d["variation_id"].to_numpy()[p]),
                          pl.Series("donor_answer", d["answer"].to_numpy()[p]))

import os; os.makedirs(OUT, exist_ok=True)
for split, seed in [("train", 23), ("val", 24), ("test", 25)]:
    print(split)
    d = pl.read_parquet(f"{DS}/{split}_motif_evidence_json_v1.parquet")
    m = mismatch(d, seed)
    print("  donor label == own label:", round(float((m["donor_answer"] == m["answer"]).mean()), 4))
    m.write_parquet(f"{OUT}/{split}_motif_evidence_json_v1_mismatch.parquet")
    if split == "test":
        q = dict(zip(m["variation_id"], m["question"]))
        for f in ["test_full_json_nucshuf", "test_full_json_swap", "test_1k_json_nucshuf", "test_1k_json_swap"]:
            x = pl.read_parquet(f"{PP}/{f}.parquet")
            miss = sum(v not in q for v in x["variation_id"])
            x = x.with_columns(pl.Series("question", [q.get(v, qq) for v, qq in zip(x["variation_id"], x["question"])]))
            x.write_parquet(f"{OUT}/{f}_mismatch.parquet"); print(f"  {f}: n={len(x)} missing_donor={miss}")
        t1k = pl.read_parquet(f"{BIOREASON_WORK}/outputs/clinvar_labels/greedy_trace_subset/test_1k.parquet")
        m.filter(pl.col("variation_id").is_in(t1k["variation_id"])).write_parquet(f"{OUT}/test_1k_json_mismatch.parquet")
