"""DNA follow rate for every model (Fig. S10).
Definition: among examples the model answers correctly with intact DNA (and whose swap donor has a different
label), the percentage whose answer under DNA swap moves to the donor's label. KEGG answers are free text and
sometimes list several diseases; there an answer follows the swap only if it names the donor's label and not
the example's own label (follow_rate); the lenient rate (names the donor's label) is in follow_rate_lenient.
Wilson 95% CIs. All values recomputed from per-example files (KEGG: substring match of the normalized donor
label in the normalized answer; ClinVar: parsed label == donor label).
Hint models: the swap condition keeps the training-style hint; only the model never shown a hint was evaluated
under swap without a hint (flagged in column `note`).
Output: follow_rates.csv
"""
import glob
import os
import re
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import A, S, HERE, SP, T1K, load_eval, wilson

KO, FO = f"{A}/kegg_gene_masked_evals", f"{A}/released_checkpoint_evals"
SPLIT = {"rel": "data", "q": "heldout_question", "g": "heldout_gene"}
SPLITNAME = {"rel": "released", "q": "held-out-question", "g": "held-out-gene"}
rows = []


def add(setting, model, split, k, n, src, note="", k_lenient=None):
    lo, hi = wilson(k, n)
    rows.append(dict(setting=setting, model=model, split=split, n_intact_correct=n, n_follow=k, follow_rate=100 * k / n if n else np.nan,
                     ci_lo=lo, ci_hi=hi, source_file=src, note=note,
                     follow_rate_lenient=(100 * k_lenient / n if (k_lenient is not None and n) else np.nan)))


def norm(x):
    return "".join(ch for ch in str(x).lower() if ch.isalnum())


def kload(d):
    f = [x for x in sorted(glob.glob(f"{d}/*results*.csv")) if "smoke" not in x]
    return pd.read_csv(f[-1]).set_index("example_id").sort_index(), f[-1]


def kegg(setting, model, sp, intact_dir, swap_dir, man_path, note=""):
    a, fa = kload(intact_dir)
    b, fb = kload(swap_dir)
    man = pd.read_csv(man_path).set_index("example_id")
    idx = a.index.intersection(b.index)
    ok = a.loc[idx, "is_correct"].astype(str).str.lower().isin(["true", "1", "1.0"])
    sel = [i for i in idx if ok[i] and man.loc[i, "partner_label"] != man.loc[i, "label"]]
    # primary: answer names the donor's label and not the model's own (correct) label; lenient: names the donor's label
    # (lenient counts list answers such as "colorectal cancer breast cancer and melanoma" that also name the own label)
    kl = sum(norm(man.loc[i, "partner_label"]) in norm(b.loc[i, "predicted_answer"]) for i in sel)
    k = sum(norm(man.loc[i, "partner_label"]) in norm(b.loc[i, "predicted_answer"])
            and norm(man.loc[i, "label"]) not in norm(b.loc[i, "predicted_answer"]) for i in sel)
    add(setting, model, sp, int(k), len(sel), f"{fa} ; {fb}", note, k_lenient=int(kl))


# ---- KEGG DNA-LLMs, gene name in prompt, central DNA window (main analysis)
for tag, model in (("rel_dna_1p7b", "1.7B"), ("rel_dna_4b", "4B"), ("q_dna_1p7b", "1.7B"), ("g_dna_1p7b", "1.7B")):
    sp = tag.split("_")[0]
    kegg("KEGG DNA-LLM, gene in prompt (1,024 bp eval window)", model, SPLITNAME[sp], f"{S}/eval_kegg_{tag}_none",
         f"{S}/eval_kegg_{tag}_swap", f"{A}/kegg_data/perturbations/{SPLIT[sp]}/manifest.csv",
         note="held-out-question split: supplement only" if sp == "q" else "")
# ---- KEGG full window
for tag, model in (("rel_dna_1p7b", "1.7B"), ("rel_dna_4b", "4B"), ("q_dna_1p7b", "1.7B"), ("g_dna_1p7b", "1.7B")):
    sp = tag.split("_")[0]
    kegg("KEGG DNA-LLM, gene in prompt (full eval window)", model, SPLITNAME[sp], f"{KO}/eval_kegg_{tag}_none_t0",
         f"{KO}/eval_kegg_{tag}_swap_t0", f"{A}/kegg_data/perturbations/{SPLIT[sp]}/manifest.csv", note="supplement")
# ---- KEGG gene-masked training
for sp in ("rel", "q"):
    for arm, lay in (("concat", "two-block input"), ("delta", "three-block input")):
        kegg("KEGG gene-masked training", f"1.7B, {lay}", SPLITNAME[sp], f"{KO}/eval_kegg_genemask_{sp}_{arm}_none",
             f"{KO}/eval_kegg_genemask_{sp}_{arm}_swap", f"{A}/kegg_data/perturbations/{SPLIT[sp]}/manifest.csv")
# ---- released BioReason (Evo 2) checkpoints, held-out (network) split
for m in ("sft", "rl"):
    kegg("Released BioReason (Evo 2) checkpoint", m.upper(), "held-out pathway-network split",
         f"{FO}/eval_{m}_pathway_split_none", f"{FO}/eval_{m}_pathway_split_swap", f"{A}/kegg_data/perturbations/pathway_split/manifest.csv")

PL = SP.set_index("variation_id").partner_label.str.lower()


def clin(setting, model, split, intact, swap, scope="1k", note=""):
    I, Pt = load_eval(intact), load_eval(swap)
    ix = I.index.intersection(Pt.index)
    if scope == "1k":
        ix = ix[ix.isin(list(T1K))]
    ok = I.loc[ix, "predicted_label"] == I.loc[ix, "ground_truth"]
    ix = ix[ok.values]
    assert (PL.loc[ix] != I.loc[ix, "ground_truth"]).all()
    k = int((Pt.loc[ix, "predicted_label"] == PL.loc[ix]).sum())
    add(setting, model, split, k, len(ix), f"{I.attrs['src']} ; {Pt.attrs['src']}", note)


CS = "ClinVar 1,000-variant test subset"
clin("ClinVar DNA-only model", "1.7B replicate A", CS, "eval_clinvar_dna4_none_full", "eval_clinvar_dna4_swap_full")
clin("ClinVar DNA-only model", "1.7B main model", CS, "eval_clinvar_dna_s24_ep4_none_full", "eval_clinvar_dna_s24_ep4_swap_1k")
clin("ClinVar DNA-only model", "1.7B replicate B", CS, "eval_clinvar_dna_s25_ep4_none_full", "eval_clinvar_dna_s25_ep4_swap_1k")
clin("ClinVar DNA-only model", "1.7B replicate A", "ClinVar full test set", "eval_clinvar_dna4_none_full", "eval_clinvar_dna4_swap_full", scope="full",
     note="full-test sensitivity row")
clin("ClinVar DNA+evidence model", "1.7B main model", CS, "eval_clinvar_fus_s24_ep4_none_full", "eval_clinvar_fus_s24_ep4_swap_1k")
clin("ClinVar DNA+evidence model", "1.7B replicate B", CS, "eval_clinvar_fus_s25_ep4_none_full", "eval_clinvar_fus_s25_ep4_swap_1k")
clin("ClinVar mismatched-evidence model", "1.7B replicate A", CS, "eval_clinvar_c3_ep4_none_full", "eval_clinvar_c3_ep4_swap_1k")
clin("ClinVar DNA+evidence model, warm start from DNA-only", "1.7B replicate A", CS, "eval_clinvar_fus_warm_ep4_none_full",
     "eval_clinvar_fus_warm_ep4_swap_1k")
R = "eval_clinvar_json_evidence_gptoss_reasoning_delta_full_nt"
clin("ClinVar reasoning model (DNA+evidence prompt)", "1.7B", CS, f"{R}_1p7b_greedy1k_none_latestckpt", "eval_clinvar_r17_swap_1k",
     note="free generation with the model's own trace under swapped DNA")
clin("ClinVar reasoning model (DNA+evidence prompt)", "4B", CS, f"{R}_4b_greedy1k_none_latestckpt", "eval_clinvar_r4_swap_1k",
     note="free generation with the model's own trace under swapped DNA")

DD, DO = f"{A}/hint_data", f"{A}/hint_evals"
man = pd.read_csv(f"{DD}/manifest_test1k.csv", dtype={"variation_id": str})
ARMS = [("c000", "no hint in training (c = 0)", "no hint at evaluation")] + \
       [(f"r{x}", f"hint reliability r = {v}", "hint present at evaluation (as in training); no-hint swap condition not run")
        for x, v in (("050", "0.50"), ("075", "0.75"), ("085", "0.85"), ("090", "0.90"), ("095", "0.95"), ("098", "0.98"), ("099", "0.99"), ("100", "1.00"))] + \
       [(f"c{x}", f"always-correct hint on {v}% of training rows", "correct hint present at evaluation; no-hint swap condition not run")
        for x, v in (("025", "25"), ("050", "50"), ("080", "80"))]
for arm, model, note in ARMS:
    f = sorted(glob.glob(f"{DO}/eval_{arm}/eval_test_*.csv"))[-1]
    r = pd.read_csv(f, dtype={"variation_id": str}, usecols=["variation_id", "predicted_label", "ground_truth"])
    src = DD if os.path.exists(f"{DD}/eval_{arm}.parquet") else f"{A}/hint_data_extra"
    e = pd.read_parquet(f"{src}/eval_{arm}.parquet", columns=["variation_id", "cond", "row"])
    assert len(r) == len(e) == 5000 and (r.variation_id.values == e.variation_id.astype(str).values).all()
    r["cond"], r["row"] = e.cond.values, e.row.values
    intact_cond = "nohint" if arm == "c000" else "hint"
    h = r[r.cond == intact_cond].sort_values("row")
    s = r[r.cond == "swap"].sort_values("row")
    assert (h.variation_id.values == man.variation_id.values).all() and (s.variation_id.values == man.variation_id.values).all()
    ok = h.predicted_label.str.lower().values == man.label.values
    k = int((s.predicted_label.str.lower().values[ok] == man.partner_label.values[ok]).sum())
    add("ClinVar hint-reliability model", f"1.7B, {model}", CS, k, int(ok.sum()), f"{f} ; {src}/eval_{arm}.parquet", note)

T = pd.DataFrame(rows)
T.to_csv(f"{HERE}/follow_rates.csv", index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 20); pd.set_option("display.max_colwidth", 60)
print(T.drop(columns=["source_file"]).round(2).to_string(index=False))
