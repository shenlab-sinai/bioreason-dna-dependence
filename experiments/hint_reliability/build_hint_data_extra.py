"""Build the hint-reliability data including r = 0.98 and 0.99. Same seeds, rows and shared random
numbers as build_hint_data.py, so these models are nested with the others (the other models' files are
reproduced exactly).

Base: the gene-disjoint DNA-only prompts. 10,000 label-stratified training rows (seed 0) and 1,000
validation rows (seed 100). Hint sentence appended to the question:
"A prior curated assessment classified this variant as {X}."
Shared random numbers: each example draws u (hint correct) and v (hint shown) once, shared by all
models, so the models are nested (a hint that is correct at r = 0.75 is also correct at r = 0.85).
  reliability r : hint on every row, X = true label if u < r, else the other label
  coverage c    : X = true label, hint shown if v < c
  c000          : no hint
Test file per model (1,000-variant subset; 5 conditions stacked in column `cond`, condition-major order):
  hint    : hint as in training (reliability: u < r rule; coverage: always correct; c000: always correct)
  nohint  : no hint
  flip    : hint names the wrong label
  swap    : DNA swap (donor with the opposite label), hint as in `hint` (c000: no hint)
  nucshuf : sequence-shuffled DNA, hint as in `hint` (c000: no hint)
Output: {train,val,eval}_<model>.parquet and manifest_test1k.csv
"""

import os

BIOREASON_DATA = os.environ.get("BIOREASON_DATA", "data")
BIOREASON_WORK = os.environ.get("BIOREASON_WORK", "work")

import os
import numpy as np
import polars as pl

O = f"{BIOREASON_WORK}/outputs/clinvar_labels"
DS = f"{O}/dna_llm_dataset_gene_holdout"
OUT = f"{BIOREASON_DATA}/hint_data_extra"
HINT = " A prior curated assessment classified this variant as {}."
OTHER = {"benign": "pathogenic", "pathogenic": "benign"}
ARMS = {f"r{int(r*100):03d}": ("rel", r) for r in (0.5, 0.75, 0.85, 0.9, 0.95, 0.98, 0.99, 1.0)}
ARMS.update({f"c{int(c*100):03d}": ("cov", c) for c in (0.25, 0.5, 0.8)})
ARMS["c000"] = ("cov", 0.0)
os.makedirs(OUT, exist_ok=True)


def norm_label(a):
    return a.split(";")[0].strip().lower()


def strat_sample(df, n, seed):
    df = df.with_columns(pl.col("answer").map_elements(norm_label, return_dtype=pl.Utf8).alias("_lab"))
    parts = []
    for i, (lab, g) in enumerate(sorted(df.group_by("_lab"), key=lambda t: t[0])):
        k = round(n * len(g) / len(df))
        parts.append(g.sample(k, seed=seed + i, shuffle=True))
    out = pl.concat(parts).sample(fraction=1.0, seed=seed, shuffle=True)
    return out


def draws(n, seed):
    rng = np.random.default_rng(seed)
    return rng.random(n), rng.random(n)


def apply_hint(df, kind, x, u, v, mode):
    """mode: 'trained' | 'none' | 'flip' | 'correct'"""
    labs = df["_lab"].to_list()
    qs = df["question"].to_list()
    new = []
    for q, lab, ui, vi in zip(qs, labs, u, v):
        if mode == "none":
            new.append(q); continue
        if mode == "flip":
            new.append(q + HINT.format(OTHER[lab])); continue
        if mode == "correct":
            new.append(q + HINT.format(lab)); continue
        if kind == "rel":
            new.append(q + HINT.format(lab if ui < x else OTHER[lab]))
        else:
            new.append(q + HINT.format(lab) if vi < x else q)
    return df.with_columns(pl.Series("question", new))


train = strat_sample(pl.read_parquet(f"{DS}/train_minimal.parquet"), 10000, 0)
val = strat_sample(pl.read_parquet(f"{DS}/val_minimal.parquet"), 1000, 100)
ids1k = pl.read_parquet(f"{O}/greedy_trace_subset/test_1k.parquet")["variation_id"].to_list()


def pick(path):
    d = pl.read_parquet(path)
    d = d.with_columns(pl.col("answer").map_elements(norm_label, return_dtype=pl.Utf8).alias("_lab"))
    idx = {v: i for i, v in enumerate(d["variation_id"].to_list())}
    return d[[idx[i] for i in ids1k]]


t_int = pick(f"{DS}/test_minimal.parquet")
t_swap = pick(f"{O}/perturbations/test_full_minimal_swap.parquet")
t_nuc = pick(f"{O}/perturbations/test_full_minimal_nucshuf.parquet")
assert t_int["_lab"].to_list() == t_swap["_lab"].to_list() == t_nuc["_lab"].to_list()
partners = pl.read_csv(f"{O}/perturbations/swap_partners.csv").with_columns(pl.col("variation_id").cast(pl.Utf8))
man = pl.DataFrame({"variation_id": [str(i) for i in ids1k], "label": t_int["_lab"]}).join(
    partners.select("variation_id", "partner_id", "partner_label", "partner_gene", "gene"), on="variation_id", how="left")
man.write_csv(f"{OUT}/manifest_test1k.csv")

tu, tv = draws(len(train), 1)
vu, vv = draws(len(val), 2)
eu, ev = draws(len(t_int), 3)
summary = []
for arm, (kind, x) in ARMS.items():
    tr = apply_hint(train, kind, x, tu, tv, "trained")
    va = apply_hint(val, kind, x, vu, vv, "trained")
    tr.drop("_lab").write_parquet(f"{OUT}/train_{arm}.parquet")
    va.drop("_lab").write_parquet(f"{OUT}/val_{arm}.parquet")
    hint_mode = "correct" if (kind == "cov") else "trained"
    pert_mode = "none" if arm == "c000" else hint_mode
    conds = [("hint", t_int, hint_mode), ("nohint", t_int, "none"), ("flip", t_int, "flip"),
             ("swap", t_swap, pert_mode), ("nucshuf", t_nuc, pert_mode)]
    ev_parts = [apply_hint(d, kind, x, eu, ev, m).with_columns(pl.lit(c).alias("cond"),
                pl.Series("row", np.arange(len(d)))) for c, d, m in conds]
    pl.concat(ev_parts).drop("_lab").write_parquet(f"{OUT}/eval_{arm}.parquet")
    # realised fractions
    q = tr["question"].to_list(); labs = tr["_lab"].to_list()
    shown = [("assessment classified" in s) for s in q]
    corr = [s.endswith(f"as {l}.") for s, l in zip(q, labs)]
    ns = sum(shown)
    summary.append(dict(arm=arm, kind=kind, x=x, n_train=len(tr), frac_shown=ns / len(tr),
                        reliability_when_shown=(sum(c for c, s in zip(corr, shown) if s) / ns) if ns else float("nan"),
                        frac_pathogenic=sum(l == "pathogenic" for l in labs) / len(labs)))
s = pl.DataFrame(summary)
s.write_csv(f"{OUT}/realised_fractions.csv")
print(s)
print("test_1k label balance:", t_int["_lab"].value_counts())
print("swap partners opposite label:", (man["label"] != man["partner_label"]).mean())
