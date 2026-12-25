"""Write the plotted values of Fig. S4 (reasoning traces) to figures/data/figS4_*.csv. Needs the evaluation outputs ($BIOREASON_DATA, $BIOREASON_ANALYSIS)."""
import pandas as pd

import paths
from style import wilson

KEGG_MODELS = [("rel_dna_1p7b_b", "KEGG released split, 1.7B"), ("rel_dna_4b", "KEGG released split, 4B"),
               ("g_dna_1p7b", "KEGG held-out-gene split, 1.7B")]


def clinvar_trace_swap_rows():
    """Trace follow rate of the ClinVar reasoning models (forced choice), among variants correct with their own trace."""
    rows = []
    for size_tag, model in (("1p7b", "ClinVar, 1.7B"), ("4b", "ClinVar, 4B")):
        for condition_file, donor_trace in (("swap", "full"), ("swap_stripped", "stripped")):
            interventions = pd.read_csv(f"{paths.CLINVAR_EVAL_ARCHIVE}/trace_interventions_v2_clinvar_json_evidence_gptoss_reasoning_"
                                        f"delta_full_nt_{size_tag}/interventions_{condition_file}_forced.csv")
            correct_with_own_trace = interventions[interventions.source_pred == interventions.ground_truth]
            n_follow = int((correct_with_own_trace.pred == correct_with_own_trace.trace_verdict).sum())
            rows.append((model, donor_trace, n_follow, len(correct_with_own_trace)))
    return rows


def kegg_trace_swap_rows(trace_results):
    rows = []
    for run, model in KEGG_MODELS:
        for condition, donor_trace in (("swap_raw", "full"), ("swap_label", "stripped")):
            result = trace_results[(trace_results.run == run) & (trace_results.cond == condition)].iloc[0]
            n_correct = int(result.n_ownok)
            rows.append((model, donor_trace, int(round(result.follows_inserted_ownok * n_correct / 100)), n_correct))
    return rows


def kegg_evaluation_size(split_dir):
    """Number of KEGG evaluation questions (test + val) of a split."""
    return sum(len(pd.read_parquet(f"{paths.KEGG_DATA_DIR}/{split_dir}/{part}-00000-of-00001.parquet", columns=["answer"]))
               for part in ("test", "val"))


def parse_claim_table(path):
    """Parse the claim-audit text table into {block title: {claim: value of the first column (intact DNA)}}."""
    blocks = {}
    for block in open(path).read().split("### ")[1:]:
        title, *lines = block.strip().splitlines()
        blocks[title] = {line.split()[0]: float(line.split()[1]) for line in lines[2:]}
    return blocks


trace_results = pd.read_csv(f"{paths.KEGG_TRACE_DIR}/trace_results.csv")

# a: trace swap
trace_swap = pd.DataFrame(clinvar_trace_swap_rows() + kegg_trace_swap_rows(trace_results), columns=["label", "cond", "k", "n"])
trace_swap["pct"] = 100 * trace_swap.k / trace_swap.n
paths.write(trace_swap, "figS4_a_trace_swap.csv")

# b: trace truncation. ClinVar from the per-example reanalysis; KEGG from trace_results.csv
clinvar_truncation = pd.read_csv(paths.find_reanalysis("clinvar_truncation_curve.csv"))
paths.write(clinvar_truncation[["model", "trace_kept_pct", "n", "accuracy", "acc_lo", "acc_hi", "macro_f1", "f1_lo", "f1_hi"]],
            "figS4_b_clinvar_truncation.csv")
kegg_truncation = trace_results[trace_results.run.isin([run for run, _ in KEGG_MODELS])
                                & trace_results.cond.str.startswith("trunc_")].copy()
kegg_truncation.insert(0, "model", kegg_truncation.run.map(dict(KEGG_MODELS)))
kegg_truncation["trace_kept_pct"] = 100 * kegg_truncation.cond.str.replace("trunc_", "").astype(float)
paths.write(kegg_truncation[["model", "trace_kept_pct", "n", "acc_forced", "acc_lo", "acc_hi"]], "figS4_b_kegg_truncation.csv")

# c: KEGG claim audit, own traces with intact DNA. Denominator = position claim rate x evaluation set size.
claim_table = parse_claim_table(f"{paths.KEGG_TRACE_DIR}/kegg_trace_claims.txt")
CLAIM_BLOCKS = [("released split (10-27 ep4 retrains)", "data", "Released split, 1.7B"),
                ("released split, 4B (10-27 ep4 retrain)", "data", "Released split, 4B"),
                ("heldout gene (10-27 ep4 retrains)", "heldout_gene", "Held-out-gene split, 1.7B")]
evaluation_size = {split_dir: kegg_evaluation_size(split_dir) for split_dir in ("data", "heldout_gene")}
claim_rows = []
for claim in ("pos_matches_true|claimed", "pos_seen_in_train|claimed"):
    for block_title, split_dir, model in CLAIM_BLOCKS:
        values = claim_table[block_title]
        n_traces = round(values["pos_claimed"] * evaluation_size[split_dir])
        n_true = round(values[claim] * n_traces)
        claim_rows.append((model, claim, 100 * values[claim], n_true, n_traces, *wilson(n_true, n_traces)))
paths.write(pd.DataFrame(claim_rows, columns=["model", "claim", "pct", "k", "n", "lo", "hi"]), "figS4_c_kegg_claims.csv")
