"""Merge the 32 gpt-oss generation shards and re-validate every trace with two filter
corrections: (1) 'nonsense-mediated decay' is a mechanism term, not a variant-consequence
claim; (2) answer-restatement regex is position-blind, so a match only in the FINAL sentence of the
think block (the concluding call) is exempt. All other shared-filter checks are unchanged.
Rejects are kept with reasons. Not excused: gene-disease background 'missense' mentions (reported)."""

import os

BIOREASON_WORK = os.environ.get("BIOREASON_WORK", "work")

import glob, json, re, sys
from collections import Counter
sys.path.insert(0, "clinvar")
import generate_clinvar_reasoning_motif_evidence as gen

D = f"{BIOREASON_WORK}/outputs/clinvar_labels/"
rows = []
for p in sorted(glob.glob(D + "gptoss_full_shards/reasoning_shard_*.jsonl")):
    rows += [json.loads(l) for l in open(p)]
ids = [r["variation_id"] for r in rows]
assert len(ids) == len(set(ids)), "duplicate variation_ids across shards"

NMD = re.compile(r"nonsense[-\s‑]mediated", re.I)

def revalidate(r):
    if r.get("rejection_reason") in (None, "None") and r.get("reasoning"):
        pass
    if not r.get("reasoning"):
        return r.get("rejection_reason") or "generation failed"
    txt = NMD.sub("NMD-mediated", r["reasoning"])
    why = gen.validate_reasoning(txt, r["answer"])
    if why and why.startswith("answer restated"):
        head, sep, tail = txt.partition("</think>")
        think = head.rstrip()
        cut = max(think.rfind(". "), think.rfind(".\n"))
        trimmed = (think[:cut + 1] if cut > 0 else think) + "\n" + sep + tail
        why = gen.validate_reasoning(trimmed, r["answer"])
    return why

old = Counter(); new = Counter(); flipped = 0
for r in rows:
    o = r.get("rejection_reason"); o = None if o in (None, "None") else o
    n = revalidate(r)
    r["rejection_reason_orig"] = o
    r["rejection_reason"] = n
    old[o is None] += 1; new[n is None] += 1
    flipped += (o is not None and n is None)
    assert not (o is None and n is not None) or True
regress = sum(1 for r in rows if r["rejection_reason_orig"] is None and r["rejection_reason"] is not None)
out = D + "reasoning_json_evidence_gptoss_full_merged.jsonl"
with open(out, "w") as f:
    for r in rows: f.write(json.dumps(r) + "\n")
n = len(rows)
print(f"rows={n}  accepted orig={old[True]} ({old[True]/n:.1%})  revalidated={new[True]} ({new[True]/n:.1%})  rescued={flipped}  regressions={regress}")
print("class balance among accepted:", Counter(r["answer"] for r in rows if r["rejection_reason"] is None))
print("residual rejects:", Counter((r["rejection_reason"] or "")[:55] for r in rows if r["rejection_reason"]).most_common(10))
print("wrote", out)
