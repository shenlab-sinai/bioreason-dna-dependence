"""Decomposes the "text" side of probe/fit_clinvar_fused.py into its two JSON sections:
  motif = local_sequence_motif (3 motif one-hots, TF-name one-hot, TF binding-score change)
  ag    = alphagenome_local_regulatory_prediction (per category summary / n_tracks / top-3)
For each of motif, ag and text (= both): <set>_xgb, <set>+nt fused XGBoost, and late fusion
(LR on val logits) with nt_xgb; paired bootstrap CIs vs nt_xgb. Then the same sets late-fused
with the fine-tuned DNA-only LLM's hard test labels (2-fold x5 cross-fit on test, as in
probe/llm_text_late.py; that model has no val predictions). Same data, features and XGBoost
settings as fit_clinvar_fused.py.
"""

import os

BIOREASON_DATA = os.environ.get("BIOREASON_DATA", "data")
BIOREASON_WORK = os.environ.get("BIOREASON_WORK", "work")

import json
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from xgboost import XGBClassifier

GH = f"{BIOREASON_WORK}/outputs/clinvar_labels/dna_llm_dataset_gene_holdout"
D = f"{BIOREASON_DATA}/probe_out/clinvar"
LLM = (f"{BIOREASON_WORK}/outputs/eval_clinvar_gene_holdout_minimal_delta_full_nt_latest/"
       "eval_test_20261006_142036.csv")
FILES = {"train": "train_motif_evidence_json_v1.parquet", "val": "val_motif_evidence_json_v1.parquet",
         "test": "test_motif_evidence_json_v1.parquet"}
MOTIF = ["splice_site_gt_ag_dinucleotide_change", "cpg_dinucleotide_change", "homopolymer_repeat_context"]


def evidence_row(q):
    o, _ = json.JSONDecoder().raw_decode(q[q.index("{"):])
    m = o["local_sequence_motif"]; tf = m["transcription_factor_binding_disruption"]
    r = {k: m[k] for k in MOTIF}
    r["tf_name"] = tf["transcription_factor"] if tf else "none"
    r["tf_score"] = tf["binding_score_change"] if tf else np.nan
    for cat, a in o["alphagenome_local_regulatory_prediction"].items():
        if not isinstance(a, dict):
            continue
        r[f"{cat}_summary"] = a.get("summary_percentile", np.nan)
        r[f"{cat}_n"] = a.get("n_tracks_scored", np.nan)
        top = a.get("top_affected_biosamples") or []
        for i in range(3):
            r[f"{cat}_top{i+1}"] = top[i]["percentile_score"] if i < len(top) else np.nan
    return r


def text_frames():
    raw = {}
    for s, f in FILES.items():
        df = pd.read_parquet(f"{GH}/{f}", columns=["variation_id", "question", "answer"])
        x = pd.DataFrame([evidence_row(q) for q in df.question])
        x["variation_id"] = df.variation_id.astype(str).values
        raw[s] = x
    cats = MOTIF + ["tf_name"]
    allx = pd.get_dummies(pd.concat(raw.values(), keys=raw.keys()), columns=cats, dtype=np.float32)
    out = {}
    for s in raw:
        t = allx.loc[s].set_index("variation_id")
        out[s] = t[~t.index.duplicated(keep="first")]
    return out


def f1(y, p): return f1_score(y, (p > 0.5).astype(int), average="macro")


def report(name, y, p):
    print(f"{name:32s} acc={100*accuracy_score(y, (p > 0.5).astype(int)):.2f}  macroF1={100*f1(y, p):.2f}  "
          f"AUROC={100*roc_auc_score(y, p):.2f}", flush=True)


def xgb_fit(Xtr, ytr, Xva, yva):
    m = XGBClassifier(n_estimators=3000, max_depth=6, learning_rate=0.03, subsample=0.8, colsample_bytree=0.5,
                      tree_method="hist", early_stopping_rounds=100, eval_metric="logloss", n_jobs=8)
    m.fit(Xtr, ytr, eval_set=[(Xva, yva)], verbose=False)
    return m


def boot(y, pa, pb, n=2000, seed=0):
    rng = np.random.RandomState(seed); d = []
    for _ in range(n):
        i = rng.randint(0, len(y), len(y)); d.append(f1(y[i], pa[i]) - f1(y[i], pb[i]))
    return np.mean(d), np.percentile(d, 2.5), np.percentile(d, 97.5)


logit = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / np.clip(1 - p, 1e-6, 1))

T = text_frames()
cols = T["train"].columns
is_motif = np.array([c == "tf_score" or c.startswith("tf_name_") or any(c.startswith(m) for m in MOTIF) for c in cols])
print(f"motif cols={is_motif.sum()}  ag cols={(~is_motif).sum()}  total={len(cols)}", flush=True)

# allow_pickle: our own npz files from probe/extract_nt_clinvar.py (variation_id may be an object array)
NT = {s: np.load(f"{D}/clinvar_nt_{s}.npz", allow_pickle=True) for s in FILES}
X, Y, IDS = {}, {}, {}
for s in FILES:
    ids = NT[s]["variation_id"]; IDS[s] = ids; Y[s] = NT[s]["label"]
    t = T[s].loc[ids].values.astype(np.float32)
    assert len(t) == len(ids), f"{s}: text/NT row misalignment"
    dna = np.hstack([NT[s]["local"], NT[s]["var"] - NT[s]["ref"]]).astype(np.float32)
    X[s] = {"nt": dna, "motif": t[:, is_motif], "ag": t[:, ~is_motif], "text": t}
    for k in ("motif", "ag", "text"):
        X[s][f"{k}+nt"] = np.hstack([X[s][k], dna])

P = {}
for k in ("nt", "motif", "ag", "text", "motif+nt", "ag+nt", "text+nt"):
    m = xgb_fit(X["train"][k], Y["train"], X["val"][k], Y["val"])
    P[k] = {s: m.predict_proba(X[s][k])[:, 1] for s in ("val", "test")}
    report(f"{k}_xgb (iter {m.best_iteration})", Y["test"], P[k]["test"])

yt = Y["test"]
print("\n-- vs nt_xgb (paired bootstrap, macro-F1) --")
for k in ("motif", "ag", "text"):
    lf = LogisticRegression().fit(np.c_[logit(P[k]["val"]), logit(P["nt"]["val"])], Y["val"])
    P[f"{k}|late"] = {"test": lf.predict_proba(np.c_[logit(P[k]["test"]), logit(P["nt"]["test"])])[:, 1]}
    for name in (f"{k}+nt", f"{k}|late"):
        mu, lo, hi = boot(yt, P[name]["test"], P["nt"]["test"])
        print(f"  {name:12s} F1={100*f1(yt, P[name]['test']):.2f}  delta {100*mu:+.2f}  95% CI [{100*lo:+.2f}, {100*hi:+.2f}]")
    nt_wrong = (P["nt"]["test"] > 0.5).astype(int) != yt
    print(f"  {'':12s} NT wrong & {k} right: {100*(nt_wrong & ((P[k]['test'] > 0.5).astype(int) == yt)).mean():.2f}%")

print("\n-- + fine-tuned DNA-only LLM (hard label; 2-fold x5 cross-fit on test) --")
llm = pd.read_csv(LLM, usecols=["variation_id", "predicted_label"])
llm["variation_id"] = llm.variation_id.astype(str)
lab = llm.set_index("variation_id").predicted_label.astype(str).str.lower().str.startswith("path").astype(int)
lab = lab[~lab.index.duplicated(keep="first")]
base = lab.loc[pd.Index(IDS["test"]).astype(str)].values
print(f"  DNA-only LLM alone F1={100*f1_score(yt, base, average='macro'):.2f}")


def xfit(Z):
    votes = np.zeros(len(yt), int)
    for seed in range(5):
        for tr, te in StratifiedKFold(2, shuffle=True, random_state=seed).split(Z, yt):
            votes[te] += LogisticRegression(max_iter=1000).fit(Z[tr], yt[tr]).predict(Z[te])
    return (votes >= 3).astype(int)


rng = np.random.default_rng(0)
boot_idx = [rng.integers(0, len(yt), len(yt)) for _ in range(1000)]
for k in ("motif", "ag", "text"):
    p = xfit(np.c_[base * 2 - 1, logit(P[k]["test"])])
    d = [100 * (f1_score(yt[i], p[i], average="macro") - f1_score(yt[i], base[i], average="macro")) for i in boot_idx]
    print(f"  LLM+{k:6s} F1={100*f1_score(yt, p, average='macro'):.2f}  delta {np.mean(d):+.2f}  "
          f"95% CI [{np.percentile(d, 2.5):+.2f}, {np.percentile(d, 97.5):+.2f}]  "
          f"LLM wrong & {k} right {100*((base != yt) & ((P[k]['test'] > 0.5).astype(int) == yt)).mean():.2f}%")

pd.DataFrame({"variation_id": IDS["test"], "label": yt, **{f"p_{k}": P[k]["test"] for k in P}}).to_csv(
    f"{D}/preds_fused_decomp.csv", index=False)
print("saved", f"{D}/preds_fused_decomp.csv")
