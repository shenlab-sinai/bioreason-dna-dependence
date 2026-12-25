#!/usr/bin/env python3
"""Build consequence-matched DNA swap evaluation parquets on the ClinVar 1,000-variant test subset.

Same construction as probe/build_clinvar_perturbations.py 'swap' (reference and variant DNA sequences replaced by
a donor test variant's sequences while prompt text and scored label stay untouched), with one extra constraint:
the donor must share the original variant's most-severe molecular consequence class. Donor pool per variant =
test variants with the opposite label, a different gene, and the same consequence class.

Consequence annotation comes from molecular_consequence.tsv (the ClinVar GRCh38 VCF MC field reduced to the most
severe Sequence Ontology term per VariationID by clinvar/fetch_molecular_consequence.py). Classes: missense,
synonymous, nonsense, splice site, intronic, UTR, other, unannotated. Variants with no MC entry are matched within
the "unannotated" pool, which is not a molecular consequence; analysis therefore reports the 628 annotated variants
alongside all 1,000 variants (Supplementary Table S11, Note S16).

Writes into --out_dir:
  test_1k_minimal_conseqswap.parquet   DNA-only prompt view
  test_1k_json_conseqswap.parquet      DNA+evidence prompt view
  conseq_swap_partners.csv             donor table (matches splits/clinvar/clinvar_test_conseq_swap_donors.csv)
  conseq_matchability.csv              per-class matchable counts and donor pool sizes
"""
import argparse
import os
import random

import pandas as pd
import polars as pl

DATA_DIR = os.environ.get("BIOREASON_DATA", "data")
ANALYSIS_DIR = os.environ.get("BIOREASON_ANALYSIS", "analysis")

GROUP = {
    "missense_variant": "missense",
    "synonymous_variant": "synonymous",
    "nonsense": "nonsense",
    "splice_acceptor_variant": "splice site",
    "splice_donor_variant": "splice site",
    "intron_variant": "intronic",
    "3_prime_UTR_variant": "UTR",
    "5_prime_UTR_variant": "UTR",
}
ORDER = ["missense", "synonymous", "nonsense", "splice site", "intronic", "UTR", "other", "unannotated"]


def json_str_field(question: str, field: str) -> str:
    key = f'"{field}": "'
    i = question.find(key)
    if i < 0:
        return ""
    j = question.find('"', i + len(key))
    return question[i + len(key):j]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--eval_data_dir", default=f"{DATA_DIR}/clinvar_eval_data",
                    help="Directory containing test_motif_evidence_json_v1.parquet, test_minimal.parquet, "
                         "and greedy_trace_subset/test_1k.parquet")
    ap.add_argument("--mc_file", default=f"{DATA_DIR}/clinvar_data/molecular_consequence.tsv",
                    help="Tab-separated file with variation_id and most_severe_consequence")
    ap.add_argument("--out_dir", default=f"{ANALYSIS_DIR}/conseq_swap/data")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    js = pl.read_parquet(f"{args.eval_data_dir}/test_motif_evidence_json_v1.parquet")
    mn = pl.read_parquet(f"{args.eval_data_dir}/test_minimal.parquet")
    t1k = pl.read_parquet(f"{args.eval_data_dir}/greedy_trace_subset/test_1k.parquet")
    assert js["variation_id"].to_list() == mn["variation_id"].to_list(), "json/minimal row order differs"
    assert (js["reference_sequence"] == mn["reference_sequence"]).all()
    assert set(t1k["variation_id"]) <= set(js["variation_id"])

    rows = js.to_dicts()
    ids = [str(r["variation_id"]) for r in rows]
    genes = [json_str_field(r["question"], "gene") for r in rows]
    assert all(genes), "gene missing from some json prompts"
    labels = [r["answer"].strip().lower() for r in rows]
    assert set(labels) == {"benign", "pathogenic"}

    mc = (pl.scan_csv(args.mc_file, separator="\t", schema_overrides={"variation_id": pl.Utf8})
          .filter(pl.col("variation_id").is_in(ids))
          .select(["variation_id", "most_severe_consequence"]).collect().to_pandas())
    mcmap = dict(zip(mc.variation_id, mc.most_severe_consequence))
    cq = []
    for v in ids:
        c = mcmap.get(v, ".")
        c = "." if (c is None or str(c) == ".") else str(c)
        cq.append("unannotated" if c == "." else GROUP.get(c, "other"))

    rng = random.Random(args.seed)
    pools = {}
    for i, (lab, cls) in enumerate(zip(labels, cq)):
        pools.setdefault((cls, lab), []).append(i)
    ids_1k = t1k["variation_id"].cast(pl.Utf8).to_list()
    pos = {v: i for i, v in enumerate(ids)}

    partner = list(range(len(rows)))
    matched = [False] * len(rows)
    sel_1k = [pos[v] for v in ids_1k]
    for i in sel_1k:
        opp = "pathogenic" if labels[i] == "benign" else "benign"
        pool = [j for j in pools.get((cq[i], opp), []) if genes[j] != genes[i]]
        if not pool:
            continue
        partner[i] = pool[rng.randrange(len(pool))]
        matched[i] = True

    rep = []
    for cls in ORDER:
        sub = [i for i in sel_1k if cq[i] == cls]
        if not sub:
            continue
        nb = sum(1 for i in sub if labels[i] == "benign")
        rep.append(dict(
            cq=cls, n_1k=len(sub), n_1k_benign=nb, n_1k_pathogenic=len(sub) - nb,
            n_matchable=sum(1 for i in sub if matched[i]),
            pool_benign_test=len(pools.get((cls, "benign"), [])),
            pool_pathogenic_test=len(pools.get((cls, "pathogenic"), [])),
        ))
    rep_df = pd.DataFrame(rep)
    rep_df.loc[len(rep_df)] = dict(
        cq="TOTAL", n_1k=len(sel_1k),
        n_1k_benign=sum(1 for i in sel_1k if labels[i] == "benign"),
        n_1k_pathogenic=sum(1 for i in sel_1k if labels[i] == "pathogenic"),
        n_matchable=sum(1 for i in sel_1k if matched[i]),
        pool_benign_test=sum(len(v) for (_, lab), v in pools.items() if lab == "benign"),
        pool_pathogenic_test=sum(len(v) for (_, lab), v in pools.items() if lab == "pathogenic"),
    )
    rep_df.to_csv(f"{args.out_dir}/conseq_matchability.csv", index=False)
    print(rep_df.to_string(index=False))

    def view(df: pl.DataFrame) -> pl.DataFrame:
        return df.with_columns(
            pl.Series("reference_sequence", [rows[j]["reference_sequence"] for j in partner]),
            pl.Series("variant_sequence", [rows[j]["variant_sequence"] for j in partner]),
        )

    sel = pl.DataFrame({"variation_id": ids_1k})
    for name, df in (("minimal", mn), ("json", js)):
        v = view(df).with_columns(pl.col("variation_id").cast(pl.Utf8))
        sub = sel.join(v, on="variation_id", how="left")
        assert sub.height == 1000 and sub["question"].null_count() == 0
        sub.write_parquet(f"{args.out_dir}/test_1k_{name}_conseqswap.parquet")

    partners_df = pd.DataFrame({
        "variation_id": ids, "label": labels, "gene": genes, "cq": cq,
        "in_test_1k": [i in set(sel_1k) for i in range(len(rows))],
        "matched": matched,
        "partner_id": [ids[j] for j in partner],
        "partner_label": [labels[j] for j in partner],
        "partner_gene": [genes[j] for j in partner],
        "partner_cq": [cq[j] for j in partner],
    })
    partners_df.to_csv(f"{args.out_dir}/conseq_swap_partners.csv", index=False)

    m = partners_df[partners_df.in_test_1k & partners_df.matched]
    assert (m.label != m.partner_label).all(), "donor label must be opposite"
    assert (m.cq == m.partner_cq).all(), "donor consequence class must match"
    assert (m.gene != m.partner_gene).all(), "donor gene must differ"
    assert (m.variation_id != m.partner_id).all()
    sw = pl.read_parquet(f"{args.out_dir}/test_1k_json_conseqswap.parquet")
    t1kj = sel.join(js.with_columns(pl.col("variation_id").cast(pl.Utf8)), on="variation_id", how="left")
    assert (sw["question"] == t1kj["question"]).all(), "text must be untouched"
    chg = int((sw["reference_sequence"] != t1kj["reference_sequence"]).sum())
    print(f"DNA replaced in {chg}/1000 rows")
    print("wrote", sorted(os.listdir(args.out_dir)))


if __name__ == "__main__":
    main()
