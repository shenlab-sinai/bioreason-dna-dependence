import os

BIOREASON_WORK = os.environ.get("BIOREASON_WORK", "work")

import sys, glob, os, json, hashlib
import pandas as pd, numpy as np
from sklearn.metrics import f1_score
O=f"{BIOREASON_WORK}/outputs"
def load(d):
    d = d if d.startswith("/") else f"{O}/{d}"
    cs = sorted(glob.glob(f"{d}/eval_test_*.csv"))
    if cs:
        src=cs[-1]; df=pd.read_csv(src, dtype={"variation_id":str}, usecols=lambda c: c!="generated_text")
    elif os.path.exists(f"{d}/partial_test.jsonl"):
        src=f"{d}/partial_test.jsonl"; rows=[]
        with open(src) as f:
            for l in f:
                r=json.loads(l); r.pop("generated_text",None); rows.append(r)
        df=pd.DataFrame(rows); df["variation_id"]=df.variation_id.astype(str)
    else: return None, None
    return df, src
def met(df):
    y=df.ground_truth.astype(str).str.lower(); p=df.predicted_label.astype(str).str.lower()
    ok=p.isin(["benign","pathogenic"])
    acc=100*(p==y).mean()
    f1=100*f1_score(y,p,labels=["benign","pathogenic"],average="macro")
    return dict(n=len(df), acc=round(acc,2), f1=round(f1,2), unparsed=int((~ok).sum()), frac_path=round(100*(y=="pathogenic").mean(),2), n_uniq_vid=df.variation_id.nunique(), vidhash=hashlib.md5(",".join(sorted(df.variation_id)).encode()).hexdigest()[:8])
if __name__=="__main__":
    for d in sys.argv[1:]:
        df,src=load(d)
        if df is None: print(f"{d}: NO FILE"); continue
        print(os.path.basename(d.rstrip('/')), os.path.basename(src), met(df), "csvs:",len(glob.glob(f"{O}/{d}/eval_test_*.csv")) if not d.startswith('/') else '')
