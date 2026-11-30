"""KEGG trace claim audit. For each greedy trace, check concrete statements against what the model could know:
the prompt (chromosome, network genes), the DNA (reference vs variant), the teacher reasoning of the same
example (true genomic position), and the whole training reasoning corpus (verbatim occurrence).
Usage: python kegg_trace_claim_audit.py <split data dir> <name>=<csv with generated_text, in eval order> ...
       (csv may be an eval_kegg_dna_vllm results csv or an own_traces.csv)
"""
import re, sys, collections
import pandas as pd, polars as pl

def load(d, s):
    return pl.read_parquet(f"{d}/{s}-00000-of-00001.parquet").to_pandas()

def true_variant(ref, var):
    if len(ref) == len(var):
        diff = [i for i, (a, b) in enumerate(zip(ref, var)) if a != b]
        if len(diff) == 1:
            return "snv", f"{ref[diff[0]]}>{var[diff[0]]}"
        return "mnv", None
    return ("del" if len(var) < len(ref) else "ins"), None

POS = re.compile(r"position\s+(\d{4,})")
ALLELE = re.compile(r"\b([ACGT])\s*>\s*([ACGT])\b")
CHR = re.compile(r"chromosome\s+(\w+)", re.I)
INGENE = re.compile(r"(?:in|within) the ([A-Z][A-Z0-9-]{1,12}) gene")
SYM = re.compile(r"\b[A-Z][A-Z0-9]{1,9}\b")
NOT_GENE = {"DNA", "RNA", "ATP", "ADP", "GTP", "GDP", "AMP", "ROS", "ER", "CAG", "TDP", "II", "III", "IV", "MAPK", "KEGG", "NADH"}

def main():
    d = sys.argv[1]
    ev = pd.concat([load(d, "test"), load(d, "val")], ignore_index=True)
    train_pos = set(m for t in load(d, "train").reasoning for m in POS.findall(t))
    out = []
    for spec in sys.argv[2:]:
        name, f = spec.split("=", 1)
        x = pd.read_csv(f, keep_default_na=False)
        assert len(x) == len(ev), (name, len(x), len(ev))
        if "question" in x.columns:  # eval csv: verify alignment
            assert all(q.split("\nQuestion: ", 1)[-1].strip() == e.strip() for q, e in zip(x.question, ev.question)), f"{name}: order mismatch"
        c = collections.Counter()
        claims, truths = [], []
        for g, (_, e) in zip(x.generated_text, ev.iterrows()):
            t = str(g).split("</think>")[0]
            kind, allele = true_variant(e.reference_sequence, e.variant_sequence)
            chrom = re.search(r"Chromosome Number:\s*(\w+)", e.question).group(1)
            net = re.search(r"Network Definition of the pathway:(.*)", e.question).group(1)
            star = set(re.findall(r"([A-Za-z0-9-]+)\*", net))
            prompt_syms = set(SYM.findall(e.question))
            true_pos = set(POS.findall(e.reasoning))
            c["n"] += 1
            p = POS.findall(t)
            if p:
                c["pos_claimed"] += 1
                c["pos_matches_true"] += bool(set(p) & true_pos)
                c["pos_in_train_reasoning"] += bool(set(p) & train_pos)
            a = ALLELE.findall(t)
            if kind == "snv":
                c["snv"] += 1
                if a:
                    c["snv_allele_claimed"] += 1
                    c["snv_allele_correct"] += f"{a[0][0]}>{a[0][1]}" == allele
                    claims.append(f"{a[0][0]}>{a[0][1]}"); truths.append(allele)
            else:
                c["indel"] += 1
                c["indel_claims_snv_allele"] += bool(a)
            ch = CHR.findall(t)
            if ch:
                c["chr_claimed"] += 1
                c["chr_correct"] += ch[0].upper() == chrom.upper()
            ig = INGENE.findall(t)
            if ig and star:
                c["gene_claimed"] += 1
                c["gene_is_starred"] += ig[0] in star
            syms = [s for s in SYM.findall(t) if s not in NOT_GENE]
            c["sym_mentions"] += len(syms)
            c["sym_in_prompt"] += sum(s in prompt_syms for s in syms)
            c["kegg_id_claimed"] += bool(re.search(r"KEGG_\d+", t))
        r = dict(run=name, n=c["n"])
        r["pos_claimed"] = c["pos_claimed"] / c["n"]
        r["pos_matches_true|claimed"] = c["pos_matches_true"] / max(c["pos_claimed"], 1)
        r["pos_seen_in_train|claimed"] = c["pos_in_train_reasoning"] / max(c["pos_claimed"], 1)
        r["snv_allele_claimed"] = c["snv_allele_claimed"] / max(c["snv"], 1)
        r["snv_allele_correct|claimed"] = c["snv_allele_correct"] / max(c["snv_allele_claimed"], 1)
        # chance = agreement expected from the claim/truth marginals alone (claims matched to random examples)
        pc, pt = collections.Counter(claims), collections.Counter(truths)
        r["snv_allele_chance"] = sum(pc[k] * pt[k] for k in pc) / max(len(claims), 1) ** 2
        r["indel_claims_snv_allele"] = c["indel_claims_snv_allele"] / max(c["indel"], 1)
        r["chr_correct|claimed"] = c["chr_correct"] / max(c["chr_claimed"], 1)
        r["gene_is_starred|claimed"] = c["gene_is_starred"] / max(c["gene_claimed"], 1)
        r["sym_in_prompt_frac"] = c["sym_in_prompt"] / max(c["sym_mentions"], 1)
        r["kegg_id_claimed"] = c["kegg_id_claimed"] / c["n"]
        out.append(r)
    df = pd.DataFrame(out).round(3)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    print(df.T.to_string())
    return df

if __name__ == "__main__":
    main()
