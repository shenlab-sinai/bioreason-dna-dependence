"""ClinVar trace claim audit: do the reasoning traces state the evidence record correctly?
Deterministic string checks of the <think> text against the variant's prompt JSON
(1,000-variant subset, greedy decoding).
"""

import os

BIOREASON_WORK = os.environ.get("BIOREASON_WORK", "work")

import re, json, glob, sys
import pandas as pd, numpy as np
O = f"{BIOREASON_WORK}/outputs"
Q = pd.read_parquet if False else None
import polars as pl
t1k = pl.read_parquet(f"{O}/clinvar_labels/greedy_trace_subset/test_1k.parquet").to_pandas()
t1k["variation_id"] = t1k.variation_id.astype(str)
J = {v: json.loads(q[:q.rfind('}') + 1]) for v, q in zip(t1k.variation_id, t1k.question)}
QS = dict(zip(t1k.variation_id, t1k.question))
NEG = re.compile(r"\b(not|no|neither|nor|without|lacks?|absent|none|outside|unchanged|intact|unaltered|preserv\w*)\b|n't", re.I)

def clauses(t):
    """Split into clauses; list continuations ("or a homopolymer run", "nor a CpG") inherit the
    negation of the clause they continue."""
    out, prev_neg = [], False
    for c in re.split(r"[.;:]|,| but | and | while | whereas ", t):
        c = c.strip()
        if not c:
            continue
        cont = bool(re.match(r"(or|nor|and)?\s*(a|an|any)?\s*(splice|CpG|homopolymer)", c, re.I)) or re.match(r"(or|nor)\b", c, re.I)
        neg = bool(NEG.search(c)) or (bool(cont) and prev_neg)
        out.append((c, neg))
        prev_neg = neg
    return out

def first_clause(t, kw):
    for c, neg in clauses(t):
        if re.search(kw, c, re.I):
            return c, neg
    return None

def audit(d):
    df = pd.read_csv(glob.glob(f"{O}/{d}/eval_test_*.csv")[0], dtype=str)
    rows = []
    for v, g in zip(df.variation_id, df.generated_text.fillna("")):
        th = g.split("</think>")[0]
        m = J[v]["local_sequence_motif"]; r = {"vid": v}
        for key, kw, field in [("splice", r"splice", "splice_site_gt_ag_dinucleotide_change"),
                               ("cpg", r"\bCpG", "cpg_dinucleotide_change"),
                               ("homopol", r"homopolymer", "homopolymer_repeat_context")]:
            fc = first_clause(th, kw)
            truth_change = not str(m[field]).startswith(("no ", "not "))
            if fc is None:
                r[key] = np.nan
            else:
                c, neg = fc
                said_change = not neg
                r[key] = float(said_change == truth_change)
                if key != "homopol" and truth_change and said_change:
                    tc = "creat" in str(m[field]); sc = bool(re.search(r"creat|introduc|generat|gain", c, re.I))
                    sd = bool(re.search(r"disrupt|destroy|abolish|los|remov|eliminat", c, re.I))
                    r[key + "_dir"] = float((tc and sc and not sd) or ((not tc) and sd and not sc)) if (sc or sd) else np.nan
        tf = m["transcription_factor_binding_disruption"]
        names = set(re.findall(r"transcription factor ([A-Z0-9][A-Za-z0-9\-]{1,12})", th))
        if tf:
            r["tf_named_right"] = float(tf["transcription_factor"].upper() in th.upper())
            r["tf_wrong_name"] = float(any(n.upper() != tf["transcription_factor"].upper() for n in names))
        else:
            r["tf_hallucinated"] = float(bool(names))
        nums = re.findall(r"(?<![\w.])-?\d+\.\d+", th)
        if nums:
            r["n_nums"] = len(nums)
            r["num_in_json"] = np.mean([n in QS[v] for n in nums])
        gene = J[v]["gene"]; r["gene_mentioned"] = float(gene in th)
        rows.append(r)
    R = pd.DataFrame(rows)
    out = {"n": len(R)}
    for c in ["splice", "splice_dir", "cpg", "cpg_dir", "homopol", "tf_named_right", "tf_wrong_name", "tf_hallucinated", "num_in_json", "gene_mentioned"]:
        if c in R:
            out[c] = f"{100*R[c].mean():.1f}% (n={R[c].notna().sum()})"
    out["traces_with_numbers"] = f"{100*R.n_nums.notna().mean():.1f}%" if "n_nums" in R else "0"
    return out

for d in sys.argv[1:]:
    print(d.replace("eval_clinvar_json_evidence_gptoss_reasoning_delta_full_nt_", ""), audit(d), flush=True)
