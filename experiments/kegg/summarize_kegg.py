"""KEGG summary tables and paired statistics for every model and test condition.

Every evaluation row is keyed by (orig_split, orig_idx), the row's position in wanglab/kegg
(splits/kegg/kegg_splits.csv):
  * LLM evaluations (eval_kegg_dna_vllm.py) list TEST rows then VAL rows, each in split order.
  * classical predictions (fit_kegg_xgb.py) already carry orig_split/orig_idx.
Scoring:
  substring match ("loose") = upstream is_correct (gold name in the text after the last "Answer:");
  exact match ("strict") = is_correct_strict.
  Class prediction for macro-F1: the true class if substring-correct, else the KEGG class whose normalized
  name the answer contains (longest match), else "other". Macro-F1 averages over the classes present in the
  evaluation set.
Statistics: Wilson 95% CI; exact McNemar's test on discordant pairs; paired bootstrap (iid, gene-clustered,
question-clustered) for accuracy differences; DNA contribution = intact - perturbed on matched rows;
DNA follow rate: % of intact-correct rows whose answer moves to the swap donor's label.

Models are listed in arms.tsv files (tag, split, model, cond, outdir [, partner_csv]); see
models_main.tsv and models_replicates.tsv.

  python summarize_kegg.py            -> kegg_results.csv, kegg_pairs.csv, kegg_results.txt
"""

import os

BIOREASON_WORK = os.environ.get("BIOREASON_WORK", "work")
BIOREASON_ANALYSIS = os.environ.get("BIOREASON_ANALYSIS", "analysis")

import glob, os, re, sys, io
import numpy as np
import polars as pl
from scipy.stats import binomtest

O = f"{BIOREASON_WORK}/outputs"
V = f"{BIOREASON_ANALYSIS}/kegg_validation"
HERE = f"{V}/C_stats"
B = int(os.environ.get("KEGG_BOOT", 1000))
rng = np.random.default_rng(0)
norm = lambda s: re.sub(r"[^a-z0-9]", "", str(s).lower())

H = pl.read_csv(f"{BIOREASON_ANALYSIS}/kegg_heldout_splits.csv").with_columns(
    pl.col("answer").map_elements(norm, return_dtype=pl.Utf8).alias("truth_n"),
    pl.col("question").map_elements(norm, return_dtype=pl.Utf8).alias("q_n"))
CLASSES = sorted(set(H["truth_n"]))
META = {(r["orig_split"], r["orig_idx"]): r for r in H.select("orig_split", "orig_idx", "gene", "q_n", "truth_n").iter_rows(named=True)}


def eval_keys(split):
    """Row order of an LLM eval on this split: test rows then val rows (csv order)."""
    if split == "released":
        col = pl.col("orig_split")
    else:
        col = pl.col(f"split_{split}")
    return [(r["orig_split"], r["orig_idx"]) for s in ("test", "val")
            for r in H.filter(col == s).select("orig_split", "orig_idx").iter_rows(named=True)]


KEYS = {s: eval_keys(s) for s in ("released", "question", "gene")}


def map_class(pred_n):
    best = [c for c in CLASSES if c and c in pred_n]
    return max(best, key=len) if best else "other"


def latest_csv(d):
    d = d if d.startswith("/") else f"{O}/{d}"
    fs = sorted(glob.glob(f"{d}/*results*.csv")) or sorted(glob.glob(f"{d}/*.csv"))
    return fs[-1] if fs else None


def truthy(col):
    return col.cast(pl.Utf8).str.to_lowercase().is_in(["true", "1", "1.0"])


def load_llm(outdir, split):
    f = latest_csv(outdir)
    if f is None:
        return None, f"no csv in {outdir}"
    df = pl.read_csv(f, infer_schema_length=0)
    keys = KEYS[split]
    if "example_id" not in df.columns or "ground_truth" not in df.columns:
        return None, f"{f}: missing example_id/ground_truth"
    eid = df["example_id"].cast(pl.Int64).to_list()
    if max(eid) >= len(keys):
        return None, f"{f}: example_id {max(eid)} >= eval size {len(keys)} for split {split}"
    k = [keys[i] for i in eid]
    gt = [norm(x) for x in df["ground_truth"]]
    mism = np.mean([META[kk]["truth_n"] != g for kk, g in zip(k, gt)])
    if mism > 0:
        return None, f"{f}: {100*mism:.1f}% ground_truth mismatch vs split csv -> row order differs, not scored"
    pa = [norm(x) for x in df["predicted_answer"]] if "predicted_answer" in df.columns else [""] * len(df)
    loose = truthy(df["is_correct"]).to_numpy() if "is_correct" in df.columns else \
        np.array([g in p for g, p in zip(gt, pa)])
    strict = truthy(df["is_correct_strict"]).to_numpy() if "is_correct_strict" in df.columns else np.full(len(df), np.nan)
    pred = np.array([g if c else map_class(p) for g, c, p in zip(gt, loose, pa)], dtype=object)
    extra = {c: truthy(df[c]).to_numpy() for c in df.columns if re.match(r"(follows|agree|keeps)", c)}
    return dict(key=k, truth=np.array(gt, dtype=object), pred=pred, loose=loose.astype(bool), strict=strict,
                extra=extra, src=f), None


def load_classical(split):
    f = f"{HERE}/classical_preds_{split}.csv"
    if not os.path.exists(f):
        return {}
    df = pl.read_csv(f, infer_schema_length=0)
    k = list(zip(df["orig_split"], df["orig_idx"].cast(pl.Int64)))
    gt = np.array([norm(x) for x in df["truth"]], dtype=object)
    out = {}
    for c in df.columns:
        if "/" in c:
            p = np.array([norm(x) for x in df[c]], dtype=object)
            out[f"classical:{c}"] = dict(key=k, truth=gt, pred=p, loose=(p == gt), strict=(p == gt).astype(float),
                                         extra={}, src=f)
    return out


def macro_f1(y, p):
    labs = np.unique(y)
    f = []
    for c in labs:
        tp = np.sum((p == c) & (y == c)); fp = np.sum((p == c) & (y != c)); fn = np.sum((p != c) & (y == c))
        f.append(0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn))
    return 100 * float(np.mean(f))


def wilson(k, n, z=1.96):
    if n == 0:
        return (np.nan, np.nan)
    ph = k / n; d = 1 + z * z / n
    c = (ph + z * z / (2 * n)) / d; h = z * np.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / d
    return 100 * (c - h), 100 * (c + h)


# ---------------- arm registry ----------------
ARMS = []  # dict(tag, split, model, cond, outdir, partner_csv)


def add(tag, split, model, cond, outdir, partner_csv=None, ws="existing"):
    ARMS.append(dict(tag=tag, split=split, model=model, cond=cond, outdir=outdir, partner_csv=partner_csv, ws=ws))


add("r17_released_none", "released", "1.7B DNA-LLM", "none", "eval_kegg_track1_ablate_none")
add("r17_released_shuffle", "released", "1.7B DNA-LLM", "shuffle", "eval_kegg_track1_ablate_shuffle")
for s in range(269782031, 269782035):
    add(f"r17_released_shuffle_{s}", "released", "1.7B DNA-LLM", f"shuffle_draw{s - 269782030}",
        f"eval_kegg_track1_ablate_shuffle_seed{s}")
add("r17_released_textonly", "released", "1.7B text-only", "textonly", "eval_kegg_track1_textonly")
for sd in (1, 2, 3):
    add(f"r4s{sd}_released_none", "released", f"4B DNA-LLM s{sd}", "none", f"eval_kegg4b_dna_seed{sd}_none")
    add(f"r4s{sd}_released_shuffle", "released", f"4B DNA-LLM s{sd}", "shuffle", f"eval_kegg4b_dna_seed{sd}_shuffle")
    add(f"r4t{sd}_released_textonly", "released", f"4B text-only s{sd}", "textonly", f"eval_kegg4b_textonly_seed{sd}_textonly")
for sp in ("question", "gene"):
    add(f"r17_{sp}_none", sp, "1.7B DNA-LLM", "none", f"eval_kegg_heldout_{sp}_dna_none")
    add(f"r17_{sp}_shuffle", sp, "1.7B DNA-LLM", "shuffle", f"eval_kegg_heldout_{sp}_dna_shuffle")
    add(f"r17_{sp}_textonly", sp, "1.7B text-only", "textonly", f"eval_kegg_heldout_{sp}_textonly_textonly")

COND_TOK = ["nucshuf", "swap", "genemask", "textonly", "shuffle", "embshuf", "none", "empty", "trunc", "stripswap"]


def register_ws(ws):
    d = f"{V}/{ws}"
    pc = (glob.glob(f"{d}/*swap*partner*.csv") or [None])[0]
    if os.path.exists(f"{d}/arms.tsv"):
        df = pl.read_csv(f"{d}/arms.tsv", separator="\t", infer_schema_length=0)
        for r in df.iter_rows(named=True):
            add(r["tag"], r["split"], r["model"], r["cond"], r["outdir"], r.get("partner_csv") or pc, ws)
        return f"{ws}: {len(df)} arms from arms.tsv"
    if not os.path.exists(f"{d}/jobs.tsv"):
        return f"{ws}: no arms.tsv/jobs.tsv yet"
    n = 0
    for line in open(f"{d}/jobs.tsv"):
        p = line.rstrip("\n").split("\t")
        if len(p) < 2 or not p[0].isdigit():
            continue
        tag = p[1]
        hits = [h for h in glob.glob(f"{O}/*{tag}*") if os.path.isdir(h)]
        if len(hits) != 1:
            continue
        split = next((s for s in ("released", "question", "gene") if s in tag), None)
        cond = next((c for c in COND_TOK if c in tag), "none")
        if split is None:
            continue
        add(tag, split, tag.split("_")[0], cond, hits[0], pc, ws); n += 1
    return f"{ws}: {n} arms auto-discovered from jobs.tsv"


WS_NOTES = [register_ws(w) for w in ("A_perturb", "B_trace", "D_seeds")]

# ---------------- load ----------------
DATA, NOTES = {}, []
for a in ARMS:
    r, err = load_llm(a["outdir"], a["split"])
    if r is None:
        NOTES.append(f"[skip] {a['tag']}: {err}"); continue
    DATA[a["tag"]] = r
CLASSICAL = {s: load_classical(s) for s in ("released", "question", "gene")}


def match(x, y):
    iy = {k: i for i, k in enumerate(y["key"])}
    ix = [i for i, k in enumerate(x["key"]) if k in iy]
    return np.array(ix, dtype=int), np.array([iy[x["key"][i]] for i in ix], dtype=int)


def boot_ci(ca, cb, keys, kind):
    """95% CI of accuracy difference (pp) under iid / gene- / question-clustered resampling."""
    d = ca.astype(float) - cb.astype(float)
    if kind == "iid":
        idx = rng.integers(0, len(d), (B, len(d)))
        s = d[idx].mean(1)
    else:
        g = np.array([META[k]["gene" if kind == "gene" else "q_n"] for k in keys])
        ug, inv = np.unique(g, return_inverse=True)
        sums = np.bincount(inv, weights=d); cnts = np.bincount(inv)
        pick = rng.integers(0, len(ug), (B, len(ug)))
        s = sums[pick].sum(1) / cnts[pick].sum(1)
    return np.percentile(100 * s, [2.5, 97.5])


def compare(x, y):
    i, j = match(x, y)
    if len(i) == 0:
        return None
    ca, cb = x["loose"][i], y["loose"][j]
    w, l = int((ca & ~cb).sum()), int((~ca & cb).sum())
    keys = [x["key"][t] for t in i]
    yt = x["truth"][i]
    ci = {k: boot_ci(ca, cb, keys, k) for k in ("iid", "gene", "question")}
    return dict(n=len(i), acc_a=100 * ca.mean(), acc_b=100 * cb.mean(), d_acc=100 * (ca.mean() - cb.mean()),
                f1_a=macro_f1(yt, x["pred"][i]), f1_b=macro_f1(yt, y["pred"][j]),
                W=w, L=l, p=binomtest(w, w + l).pvalue if w + l else 1.0,
                ci_iid=ci["iid"], ci_gene=ci["gene"], ci_q=ci["question"], i=i, j=j)


fmt_ci = lambda c: f"[{c[0]:+.1f},{c[1]:+.1f}]"

# ---------------- per-arm table ----------------
rows = []
meta_by_tag = {a["tag"]: a for a in ARMS}
for tag, r in DATA.items():
    a = meta_by_tag[tag]
    n = len(r["loose"]); k = int(r["loose"].sum())
    lo, hi = wilson(k, n)
    tr_major = H.filter((pl.col("orig_split") == "train") if a["split"] == "released" else
                        (pl.col(f"split_{a['split']}") == "train"))["truth_n"].mode()[0]
    ev_vals, ev_cnt = np.unique(r["truth"], return_counts=True)
    rows.append(dict(split=a["split"], model=a["model"], cond=a["cond"], tag=tag, ws=a["ws"], n=n,
                     acc_loose=round(100 * k / n, 2), wilson=f"[{lo:.1f},{hi:.1f}]",
                     acc_strict=round(100 * np.nanmean(r["strict"]), 2) if not np.all(np.isnan(r["strict"].astype(float))) else None,
                     macro_f1_loose=round(macro_f1(r["truth"], r["pred"]), 2),
                     n_classes_present=len(ev_vals), eval_majority_acc=round(100 * ev_cnt.max() / n, 2),
                     train_majority_acc=round(100 * np.mean(r["truth"] == tr_major), 2),
                     **{f"rate_{c}": round(100 * v.mean(), 1) for c, v in r["extra"].items()}, src=r["src"]))
for sp, cl in CLASSICAL.items():
    for name, r in cl.items():
        n = len(r["loose"]); k = int(r["loose"].sum()); lo, hi = wilson(k, n)
        ev_vals, ev_cnt = np.unique(r["truth"], return_counts=True)
        rows.append(dict(split=sp, model=name, cond="classical", tag=f"{sp}:{name}", ws="C", n=n,
                         acc_loose=round(100 * k / n, 2), wilson=f"[{lo:.1f},{hi:.1f}]", acc_strict=round(100 * k / n, 2),
                         macro_f1_loose=round(macro_f1(r["truth"], r["pred"]), 2), n_classes_present=len(ev_vals),
                         eval_majority_acc=round(100 * ev_cnt.max() / n, 2), src=r["src"]))
RES = pl.DataFrame(rows, infer_schema_length=None)

# ---------------- paired comparisons ----------------
pairs, contrib, swaps = [], [], []
for sp in ("released", "question", "gene"):
    llm = [t for t in DATA if meta_by_tag[t]["split"] == sp]
    refs = {t: DATA[t] for t in llm if meta_by_tag[t]["cond"] in ("none", "textonly")}
    refs.update(CLASSICAL[sp])
    for t in llm:
        for rn, rr in refs.items():
            if rn == t:
                continue
            c = compare(DATA[t], rr)
            if c is None:
                continue
            pairs.append(dict(split=sp, arm=t, ref=rn, n=c["n"], acc_arm=round(c["acc_a"], 2), acc_ref=round(c["acc_b"], 2),
                              d_acc=round(c["d_acc"], 2), f1_arm=round(c["f1_a"], 2), f1_ref=round(c["f1_b"], 2),
                              d_f1=round(c["f1_a"] - c["f1_b"], 2), W=c["W"], L=c["L"], mcnemar_p=float(f"{c['p']:.3g}"),
                              ci_iid=fmt_ci(c["ci_iid"]), ci_gene=fmt_ci(c["ci_gene"]), ci_question=fmt_ci(c["ci_q"])))
    # DNA contribution: intact (cond none) vs every perturbed arm of the same model
    for t in llm:
        a = meta_by_tag[t]
        if a["cond"] in ("none", "textonly"):
            continue
        base = [u for u in llm if meta_by_tag[u]["model"] == a["model"] and meta_by_tag[u]["cond"] == "none"]
        if not base:
            continue
        I, P = DATA[base[0]], DATA[t]
        c = compare(I, P)
        if c is None:
            continue
        flip = 100 * np.mean(I["pred"][c["i"]] != P["pred"][c["j"]])
        contrib.append(dict(split=sp, model=a["model"], cond=a["cond"], intact=base[0], perturbed=t, n=c["n"],
                            acc_intact=round(c["acc_a"], 2), acc_pert=round(c["acc_b"], 2),
                            contribution_acc=round(c["d_acc"], 2), contribution_f1=round(c["f1_a"] - c["f1_b"], 2),
                            flip_pct=round(flip, 1), W=c["W"], L=c["L"], mcnemar_p=float(f"{c['p']:.3g}"),
                            ci_gene=fmt_ci(c["ci_gene"]), ci_question=fmt_ci(c["ci_q"])))
        pcsv = a.get("partner_csv")
        if a["cond"] == "swap" and pcsv and os.path.exists(pcsv):
            pdf = pl.read_csv(pcsv, infer_schema_length=0)
            if "split" in pdf.columns:
                pdf = pdf.filter(pl.col("split") == sp)
            if "orig_split" in pdf.columns:
                pk = {(r["orig_split"], int(r["orig_idx"])): norm(r["partner_label"]) for r in pdf.iter_rows(named=True)}
            else:
                pk = {KEYS[sp][int(r["example_id"])]: norm(r["partner_label"]) for r in pdf.iter_rows(named=True)}
            ok = I["loose"][c["i"]]
            ks = [I["key"][q] for q in c["i"][ok]]
            pp = P["pred"][c["j"]][ok]
            plab = np.array([pk.get(k) for k in ks], dtype=object)
            has = plab != None  # noqa: E711
            own = I["truth"][c["i"]][ok]
            diff = has & (plab != own)
            swaps.append(dict(split=sp, model=a["model"], tag=t, n_correct_intact_diff_partner=int(diff.sum()),
                              keeps_own=round(100 * np.mean(pp[diff] == own[diff]), 1) if diff.any() else None,
                              follows_partner=round(100 * np.mean(pp[diff] == plab[diff]), 1) if diff.any() else None))

PAIRS, CONTRIB, SWAPS = (pl.DataFrame(x, infer_schema_length=None) for x in (pairs, contrib, swaps))

# ---------------- shuffle null (released split, 1.7B) ----------------
null_lines = []
if "r17_released_none" in DATA:
    I = DATA["r17_released_none"]
    draws = [t for t in DATA if t.startswith("r17_released_shuffle")]
    accs = []
    for t in draws:
        c = compare(I, DATA[t]); accs.append(c["acc_b"])
        null_lines.append(f"  {t:34s} n={c['n']} acc {c['acc_b']:.2f}  W/L {c['W']}/{c['L']} p={c['p']:.3g}")
    if accs:
        none_acc = 100 * I["loose"].mean()
        accs = np.array(accs)
        null_lines.insert(0, f"none acc {none_acc:.2f} vs {len(accs)} shuffle draws mean {accs.mean():.2f} "
                             f"sd {accs.std(ddof=1) if len(accs) > 1 else 0:.2f} range [{accs.min():.2f},{accs.max():.2f}]; "
                             f"none exceeds {int((accs < none_acc).sum())}/{len(accs)} draws; "
                             f"z={(none_acc - accs.mean()) / accs.std(ddof=1) if len(accs) > 1 and accs.std(ddof=1) > 0 else float('nan'):.2f}")

# ---------------- write ----------------
RES.write_csv(f"{HERE}/kegg_results.csv")
PAIRS.write_csv(f"{HERE}/kegg_pairs.csv")
CONTRIB.write_csv(f"{HERE}/kegg_dna_contribution.csv")
if len(SWAPS):
    SWAPS.write_csv(f"{HERE}/kegg_swap_conflict.csv")
pl.Config.set_tbl_rows(500); pl.Config.set_tbl_cols(30); pl.Config.set_tbl_width_chars(260); pl.Config.set_fmt_str_lengths(60)
buf = io.StringIO()
p = lambda *s, **kw: print(*s, file=buf, **kw)
p("KEGG summary. loose = upstream substring scoring; macro-F1 over eval-present classes.")
p("Registry:", *WS_NOTES, sep="\n  ")
p("\n".join(NOTES) or "(all registered arms loaded)")
p("\n== Per-arm results =="); p(RES.drop("src", "tag", "ws").sort("split", "cond", "model"))
key_refs = ("r17_", "classical:text/", "classical:dna[ref]/", "classical:text+dna[ref+delta]/")
p("\n== Paired vs references (subset: refs = 1.7B intact/text-only, text, DNA-ref, text+DNA; full list in kegg_pairs.csv) ==")
if len(PAIRS):
    p(PAIRS.filter(pl.col("ref").str.starts_with(key_refs[0]) | pl.col("ref").str.contains(r"^classical:(text|dna\[ref\]|text\+dna\[ref\+delta\])/"))
      .sort("split", "arm", "ref"))
p("\n== DNA contribution (intact minus perturbed, same model) =="); p(CONTRIB)
if len(SWAPS):
    p("\n== Swap conflict (intact-correct rows whose partner has a different label) =="); p(SWAPS)
p("\n== Shuffle null, released split, 1.7B =="); p("\n".join(null_lines) or "  (missing)")
open(f"{HERE}/kegg_results.txt", "w").write(buf.getvalue())
print(buf.getvalue())
