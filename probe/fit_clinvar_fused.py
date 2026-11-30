"""Classical models on the evidence features, on NT embeddings, and on both (ClinVar gene-disjoint split).

Text features = the exact JSON evidence block the LLM reads in its prompt, flattened:
4 motif categoricals (one-hot), TF binding-score change, and per AlphaGenome category
summary_percentile / n_tracks_scored / top-3 percentile scores. Gene, chromosome and
biosample identities are excluded (gene-holdout leakage precaution, as in every tabular
baseline here). DNA features = frozen NT-500M embeddings from probe/extract_nt_clinvar.py.

Models (hyperparameters / early stopping on val, scored once on test):
  text_xgb, nt_xgb, fused_xgb (text + NT features in one model),
  late_fusion (logistic regression on the two models' val logits).
Paired bootstrap CIs for fused/late vs nt_xgb. Per-variant test probabilities saved for
comparison against the LLM evals.
"""

import os

BIOREASON_DATA = os.environ.get("BIOREASON_DATA", "data")
BIOREASON_WORK = os.environ.get("BIOREASON_WORK", "work")

import json
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from xgboost import XGBClassifier

GH = f"{BIOREASON_WORK}/outputs/clinvar_labels/dna_llm_dataset_gene_holdout"
D = f"{BIOREASON_DATA}/probe_out/clinvar"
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
        out[s] = t[~t.index.duplicated(keep="first")]  # duplicate variation_ids carry identical evidence
    return out


def f1(y, p): return f1_score(y, (p > 0.5).astype(int), average="macro")


def report(name, y, p):
    print(f"{name:28s} acc={100*accuracy_score(y, (p > 0.5).astype(int)):.2f}  macroF1={100*f1(y, p):.2f}  AUROC={100*roc_auc_score(y, p):.2f}", flush=True)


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


T = text_frames()
NT = {s: np.load(f"{D}/clinvar_nt_{s}.npz", allow_pickle=True) for s in FILES}
X, Y, IDS = {}, {}, {}
for s in FILES:
    ids = NT[s]["variation_id"]; IDS[s] = ids; Y[s] = NT[s]["label"]
    t = T[s].loc[ids].values.astype(np.float32)
    assert len(t) == len(ids), f"{s}: text/NT row misalignment"
    dna = np.hstack([NT[s]["local"], NT[s]["var"] - NT[s]["ref"]]).astype(np.float32)
    X[s] = {"text": t, "nt": dna, "fused": np.hstack([t, dna])}
print(f"text features={X['train']['text'].shape[1]}  NT features={X['train']['nt'].shape[1]}  "
      f"train={len(Y['train'])} val={len(Y['val'])} test={len(Y['test'])}", flush=True)

P = {}
for k in ("text", "nt", "fused"):
    m = xgb_fit(X["train"][k], Y["train"], X["val"][k], Y["val"])
    P[k] = {s: m.predict_proba(X[s][k])[:, 1] for s in ("val", "test")}
    report(f"{k}_xgb (iter {m.best_iteration})", Y["test"], P[k]["test"])

logit = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / np.clip(1 - p, 1e-6, 1))
Zva = np.c_[logit(P["text"]["val"]), logit(P["nt"]["val"])]
Zte = np.c_[logit(P["text"]["test"]), logit(P["nt"]["test"])]
lf = LogisticRegression().fit(Zva, Y["val"])
P["late"] = {"test": lf.predict_proba(Zte)[:, 1]}
report("late_fusion (LR on logits)", Y["test"], P["late"]["test"])
print(f"  late-fusion weights text={lf.coef_[0][0]:.3f} nt={lf.coef_[0][1]:.3f}")

yt = Y["test"]
for k in ("fused", "late"):
    mu, lo, hi = boot(yt, P[k]["test"], P["nt"]["test"])
    print(f"  {k} - nt_xgb macroF1: {100*mu:+.2f}  95% CI [{100*lo:+.2f}, {100*hi:+.2f}]")
nt_wrong = (P["nt"]["test"] > 0.5).astype(int) != yt
txt_right = (P["text"]["test"] > 0.5).astype(int) == yt
print(f"  NT wrong & text right: {100*(nt_wrong & txt_right).mean():.2f}%   oracle: {100*(~nt_wrong | txt_right).mean():.2f}%")
pd.DataFrame({"variation_id": IDS["test"], "label": yt, **{f"p_{k}": P[k]["test"] for k in P}}).to_csv(f"{D}/preds_fused_study.csv", index=False)
print("saved", f"{D}/preds_fused_study.csv")
