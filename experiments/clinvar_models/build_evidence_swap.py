"""Build the evidence-swap test set: keep each variant's own DNA (1,000-variant subset) and replace its
whole text field (gene, chromosome, evidence record = `question`) with that of its DNA-swap donor
(swap_partners.csv: different gene, opposite label). The scored label stays the original variant's.
"""

import os

BIOREASON_DATA = os.environ.get("BIOREASON_DATA", "data")

import pandas as pd, sys
A = f"{BIOREASON_DATA}"
D = f"{A}/clinvar_data"
t1 = pd.read_parquet(f"{D}/greedy_trace_subset/test_1k.parquet")
full = pd.read_parquet(f"{D}/dna_llm_dataset_gene_holdout/test_motif_evidence_json_v1.parquet")
sp = pd.read_csv(f"{A}/clinvar_eval_data/perturbations/swap_partners.csv")
for d in (t1, full, sp): d["variation_id"] = d["variation_id"].astype(str)
sp["partner_id"] = sp["partner_id"].astype(str)
q = dict(zip(full.variation_id, full.question))
lab = dict(zip(full.variation_id, full.answer.str.strip().str.lower()))
sp = sp.set_index("variation_id")
assert t1.variation_id.isin(sp.index).all()
out = t1.copy()
out["question"] = [q[sp.loc[v, "partner_id"]] for v in t1.variation_id]
pl = [lab[sp.loc[v, "partner_id"]] for v in t1.variation_id]
own = t1.answer.str.strip().str.lower().tolist()
assert all(a != b for a, b in zip(pl, own)), "donor label must differ"
assert all(sp.loc[v, "partner_gene"] != sp.loc[v, "gene"] for v in t1.variation_id)
assert (out.reference_sequence == t1.reference_sequence).all()
assert (out.question != t1.question).all()
out["variation_id"] = t1["variation_id"].astype(type(pd.read_parquet(f"{D}/greedy_trace_subset/test_1k.parquet").variation_id.iloc[0]))
dst = f"{A}/clinvar_eval_data/evidence_swap/test_1k_json_evidence_swap.parquet"
out.to_parquet(dst, index=False)
pd.DataFrame({"variation_id": t1.variation_id, "label": own, "donor_id": [sp.loc[v, "partner_id"] for v in t1.variation_id],
              "donor_label": pl}).to_csv(f"{A}/clinvar_eval_data/evidence_swap/evidence_swap_donors.csv", index=False)
print("wrote", dst, out.shape)
