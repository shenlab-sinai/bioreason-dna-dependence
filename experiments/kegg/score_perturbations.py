#!/usr/bin/env python
"""Per-model scoring of the KEGG perturbation evaluations and DNA follow rates.

Reads arms.tsv (tag split model cond outdir partner_csv), the newest *_kegg_eval_results_*.csv in each
outdir, and for swap evaluations the manifest (example_id, label, partner_label). Answer parsing as in
summarize_kegg.py: text after the last "Answer:", normalized, mapped to the longest class name it contains
(else "other"). Swap metrics on rows the same model answered correctly with intact DNA:
  follows_partner = % whose swap answer is the donor's label; keeps_own = % still the true label.
Outputs: a_results.csv (per evaluation), a_swap.csv (per swap evaluation), a_swap_rows.csv (per row).
"""

import os

BIOREASON_ANALYSIS = os.environ.get("BIOREASON_ANALYSIS", "analysis")

import glob
import os
import re

import polars as pl

HERE = os.path.join(os.environ.get("BIOREASON_ANALYSIS", "analysis"), "kegg_main")   # output folder
os.makedirs(HERE, exist_ok=True)
norm = lambda s: re.sub(r"[^a-z0-9]", "", str(s).lower())
H = pl.read_csv(f"{BIOREASON_ANALYSIS}/kegg_heldout_splits.csv")
CLASSES = sorted({norm(a) for a in H["answer"]})


def map_class(text):
    tail = norm(str(text).split("Answer:")[-1]) if "Answer:" in str(text) else ""
    hits = [c for c in CLASSES if c and c in tail]
    return max(hits, key=len) if hits else "other"


def load(outdir):
    fs = sorted(glob.glob(f"{outdir}/*_kegg_eval_results_*.csv"))
    if not fs:
        return None
    df = pl.read_csv(fs[-1], infer_schema_length=0)
    return df.select(
        pl.col("example_id").cast(pl.Int64),
        pl.col("ground_truth").map_elements(norm, return_dtype=pl.Utf8).alias("truth"),
        pl.col("generated_text").map_elements(map_class, return_dtype=pl.Utf8).alias("pred"),
        (pl.col("is_correct_strict") == "True").alias("strict"),
    )


arms = pl.read_csv(f"{HERE}/arms.tsv", separator="\t", infer_schema_length=0)
data, rows = {}, []
for a in arms.iter_rows(named=True):
    d = load(a["outdir"])
    if d is None:
        rows.append(dict(tag=a["tag"], split=a["split"], model=a["model"], cond=a["cond"], n=0))
        continue
    data[a["tag"]] = (a, d)
    rows.append(dict(tag=a["tag"], split=a["split"], model=a["model"], cond=a["cond"], n=d.height,
                     acc=round(100 * (d["pred"] == d["truth"]).mean(), 2),
                     acc_strict=round(100 * d["strict"].mean(), 2)))
pl.DataFrame(rows).write_csv(f"{HERE}/a_results.csv")

sw, swrows = [], []
for tag, (a, d) in data.items():
    if a["cond"] != "swap":
        continue
    intact = [v for v in data.values() if v[0]["model"] == a["model"] and v[0]["split"] == a["split"]
              and v[0]["cond"] == "none"]
    m = pl.read_csv(a["partner_csv"]).select(pl.col("example_id").cast(pl.Int64),
                                             pl.col("partner_label").map_elements(norm, return_dtype=pl.Utf8))
    j = d.join(m, on="example_id")
    if intact:
        j = j.join(intact[0][1].select("example_id", pl.col("pred").alias("pred_intact")), on="example_id")
        base = j.filter(pl.col("pred_intact") == pl.col("truth"))
    else:
        base = j
    base = base.filter(pl.col("partner_label") != pl.col("truth"))
    n = base.height
    sw.append(dict(tag=tag, split=a["split"], model=a["model"], n_all=j.height, n_intact_correct=n,
                   intact_found=bool(intact),
                   follows_partner=round(100 * (base["pred"] == base["partner_label"]).mean(), 2) if n else None,
                   keeps_own=round(100 * (base["pred"] == base["truth"]).mean(), 2) if n else None,
                   other=round(100 * ((base["pred"] != base["partner_label"]) & (base["pred"] != base["truth"])).mean(), 2) if n else None,
                   follows_partner_all=round(100 * (j["pred"] == j["partner_label"]).mean(), 2)))
    swrows.append(j.with_columns(pl.lit(tag).alias("tag")))
if sw:
    pl.DataFrame(sw).write_csv(f"{HERE}/a_swap.csv")
    pl.concat(swrows, how="diagonal").write_csv(f"{HERE}/a_swap_rows.csv")
print(pl.DataFrame(rows))
print(pl.DataFrame(sw) if sw else "no swap arms finished yet")
