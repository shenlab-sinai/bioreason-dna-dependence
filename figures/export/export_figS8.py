"""Write the plotted values of Fig. S8 (trace claim audit) to figures/data/figS8_*.csv. Needs the evaluation outputs ($BIOREASON_DATA, $BIOREASON_ANALYSIS).

a-d: KEGG reasoning models (final checkpoints), own traces under intact DNA, embedding shuffle, sequence shuffle, DNA swap,
and the text-only model; parsed from the claim-audit table written by experiments/kegg/kegg_trace_claim_audit.py. The number
of traces behind each percentage is the claim rate times the evaluation set size (questions for indels, SNVs for
alleles; evaluation set = test + val).
e: ClinVar DNA+evidence reasoning models, intact DNA, 1,000-variant subset (experiments/clinvar_models/trace_claim_audit.py).
"""
import ast
import re

import pandas as pd

import paths
from style import wilson

# (block title in the claim-audit table, model, split directory)
KEGG_MODELS = [("released split (10-27 ep4 retrains)", "Released split, 1.7B", "data"),
               ("released split, 4B (10-27 ep4 retrain)", "Released split, 4B", "data"),
               ("heldout question (10-27 ep4 retrains)", "Held-out-question split, 1.7B", "heldout_question"),
               ("heldout gene (10-27 ep4 retrains)", "Held-out-gene split, 1.7B", "heldout_gene")]
# (column-name suffix in the claim-audit table, condition)
CONDITIONS = [("none", "Intact DNA"), ("embshuf", "Embedding shuffle"), ("nucshuf", "Sequence shuffle"), ("swap", "DNA swap"),
              ("txt", "Text-only model")]
KEGG_CLAIMS = [("pos_matches_true|claimed", "position correct"), ("pos_seen_in_train|claimed", "position in training traces"),
               ("snv_allele_correct|claimed", "SNV allele correct"), ("indel_claims_snv_allele", "indel described as SNV")]
CLINVAR_CLAIMS = [("splice", "splice effect"), ("cpg", "CpG context"), ("homopol", "homopolymer"),
                  ("tf_named_right", "TF motif named"), ("num_in_json", "numeric value")]


def parse_claim_table(path):
    """{block title: (column names, {claim: [value per column]})} from the claim-audit text table."""
    blocks = {}
    for block in open(path).read().split("### ")[1:]:
        title, *lines = block.strip().splitlines()
        columns = lines[1].split()[1:]
        values = {line.split()[0]: [float(x) for x in line.split()[1:]] for line in lines[2:]}
        blocks[title] = (columns, values)
    return blocks


def evaluation_counts(split_dir):
    """(questions, SNVs, indels and multi-nucleotide variants) in the KEGG evaluation set (test + val)."""
    evaluation = pd.concat([pd.read_parquet(f"{paths.KEGG_DATA_DIR}/{split_dir}/{part}-00000-of-00001.parquet",
                                            columns=["reference_sequence", "variant_sequence"]) for part in ("test", "val")])
    n_snv = sum(len(ref) == len(var) and sum(a != b for a, b in zip(ref, var)) == 1
                for ref, var in zip(evaluation.reference_sequence, evaluation.variant_sequence))
    return len(evaluation), n_snv, len(evaluation) - n_snv


counts = {split_dir: evaluation_counts(split_dir) for split_dir in ("data", "heldout_question", "heldout_gene")}
print("evaluation counts (questions, SNVs, indels)", counts)


def denominator(values, column_index, claim, split_dir):
    n_questions, n_snv, n_indel = counts[split_dir]
    if claim == "indel_claims_snv_allele":
        return n_indel
    if claim == "snv_allele_correct|claimed":
        return round(values["snv_allele_claimed"][column_index] * n_snv)
    return round(values["pos_claimed"][column_index] * n_questions)


claim_table = parse_claim_table(f"{paths.KEGG_TRACE_DIR}/kegg_trace_claims.txt")
kegg_rows, chance_rows = [], []
for block_title, model, split_dir in KEGG_MODELS:
    columns, values = claim_table[block_title]
    for suffix, condition in CONDITIONS:
        matching = [i for i, column in enumerate(columns) if column.endswith(suffix) or (suffix == "txt" and column.startswith("txt"))]
        if not matching:    # no text-only 4B model on the released split
            continue
        column_index = matching[0]
        for claim, claim_name in KEGG_CLAIMS:
            fraction = values[claim][column_index]
            n_traces = denominator(values, column_index, claim, split_dir)
            n_true = round(fraction * n_traces)
            kegg_rows.append((claim_name, model, condition, 100 * fraction, n_true, n_traces, *wilson(n_true, n_traces)))
        if suffix == "none":
            chance_rows.append((model, 100 * values["snv_allele_chance"][column_index]))
paths.write(pd.DataFrame(kegg_rows, columns=["claim", "model", "condition", "pct", "k", "n", "lo", "hi"]), "figS8_ad_kegg_claims.csv")
paths.write(pd.DataFrame(chance_rows, columns=["model", "snv_allele_chance_pct"]), "figS8_c_allele_chance.csv")

clinvar_claims = {}
for line in open(f"{paths.CLINVAR_REASONING_DIR}/trace_claim_audit.txt"):
    name, claims = line.split(" ", 1)
    clinvar_claims[name] = ast.literal_eval(claims.strip())
clinvar_rows = []
for model_key, model in (("1p7b_greedy1k_none_latestckpt", "1.7B"), ("4b_greedy1k_none_latestckpt", "4B")):
    for claim, claim_name in CLINVAR_CLAIMS:
        pct, n = re.match(r"([\d.]+)% \(n=(\d+)\)", clinvar_claims[model_key][claim]).groups()
        pct, n = float(pct), int(n)
        n_true = round(pct * n / 100)
        clinvar_rows.append((claim_name, model, pct, n_true, n, *wilson(n_true, n)))
paths.write(pd.DataFrame(clinvar_rows, columns=["claim", "model", "pct", "k", "n", "lo", "hi"]), "figS8_e_clinvar_claims.csv")
