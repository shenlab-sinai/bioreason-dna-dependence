"""
Shared helpers for the KEGG trace interventions:
label lexicon, verdict stripping, answer -> label mapping, trace parsing.

KEGG answers are disease names (37 train labels), so "stripping the verdict" from a trace means
deleting every sentence that names ANY candidate disease (full name, apostrophe/plural variants,
abbreviations, common synonyms). Gene symbols that coincide with a disease abbreviation (MEN1, VHL,
APRT, NAGS) are NOT stripped -- they are the trace's gene argument, not a verdict.
  strip_level="label": delete sentences naming a candidate label/synonym
  strip_level="hard":  additionally delete sentences with generic disease-class words
                       (cancer, carcinoma, leukemia, neurodegeneration, syndrome, disease, ...)
"""
import re


def clean(s):
    s = str(s).strip().lower()
    for ch in ".,!?\"'":
        s = s.replace(ch, "")
    return s


# extra surface forms per cleaned label (regex fragments, matched case-insensitively with \b)
SYNONYMS = {
    "alzheimers disease": [r"alzheimer"],
    "parkinsons disease": [r"parkinson"],
    "huntingtons disease": [r"huntington(?!in)"],
    "amyotrophic lateral sclerosis": [r"amyotrophic", r"@ALS", r"lou gehrig"],
    "spinocerebellar ataxia": [r"spinocerebellar", r"@SCA\d*"],
    "prion disease": [r"prion diseases?", r"transmissible spongiform", r"@TSEs?", r"kuru",
                      r"fatal familial insomnia", r"gerstmann"],
    "creutzfeldt-jakob disease": [r"creutzfeldt", r"@CJD", r"@vCJD"],
    "melanoma": [r"melanomas?"],
    "non-small cell lung cancer": [r"@NSCLC", r"non-?small[- ]cell", r"lung (?:cancer|adenocarcinoma|carcinoma)s?"],
    "colorectal cancer": [r"colorectal", r"@CRC", r"colon (?:cancer|carcinoma)", r"rectal cancer"],
    "acute myeloid leukemia": [r"@AML", r"acute myeloid", r"myeloid leuka?emia"],
    "chronic myeloid leukemia": [r"@CML", r"chronic myeloid", r"chronic myelogenous"],
    "cushing syndrome": [r"cushing'?s?"],
    "gaucher disease": [r"gaucher"],
    "urothelial carcinoma": [r"urothelial", r"bladder (?:cancer|carcinoma)"],
    "primary aldosteronism": [r"aldosteronism", r"hyperaldosteronism", r"conn'?s? syndrome"],
    "lesch-nyhan syndrome": [r"lesch"],
    "hepatocellular carcinoma": [r"hepatocellular", r"@HCC", r"liver cancer"],
    "pancreatic ductal adenocarcinoma": [r"@PDAC", r"pancreatic (?:ductal )?(?:adeno)?carcinoma", r"pancreatic cancer"],
    "thyroid dyshormonogenesis": [r"dyshormonogenesis", r"congenital hypothyroidism"],
    "pituitary adenoma": [r"pituitary adenomas?", r"pituitary tumou?rs?"],
    "glioblastoma multiforme": [r"glioblastoma", r"@GBM"],
    "renal cell carcinoma": [r"renal cell", r"@RCC", r"kidney cancer"],
    "papillary renal cell carcinoma": [r"papillary renal", r"@pRCC"],
    "clear cell renal cell carcinoma": [r"clear[- ]cell", r"@ccRCC"],
    "n-acetylglutamate synthase deficiency": [r"N-?acetylglutamate synthase deficiency", r"NAGS deficiency"],
    "von hippel-lindau syndrome": [r"von hippel", r"hippel-lindau (?:syndrome|disease)", r"VHL (?:syndrome|disease)"],
    "adenine phosphoribosyltransferase deficiency": [r"phosphoribosyltransferase deficiency", r"APRT deficiency",
                                                     r"2,8-dihydroxyadenine"],
    "multiple endocrine neoplasia type 1": [r"multiple endocrine neoplasia", r"MEN ?1 syndrome", r"MEN type"],
    "prostate cancer": [r"prostate (?:cancer|carcinoma|adenocarcinoma)"],
    "methylmalonic aciduria and homocystinuria": [r"methylmalonic", r"homocystinuria"],
    "papillary thyroid carcinoma": [r"papillary thyroid", r"@PTC"],
    "thyroid cancer": [r"thyroid (?:cancer|carcinoma)"],
    "basal cell carcinoma": [r"basal cell", r"@BCC"],
    "gastric cancer": [r"gastric (?:cancer|carcinoma|adenocarcinoma)", r"stomach cancer"],
    "sphingolipidoses": [r"sphingolipidos[ie]s", r"lysosomal storage"],
    "robinow syndrome": [r"robinow"],
}
# synonyms prefixed "@" are case-sensitive abbreviations (so "als" in "also" never matches)

GENERIC = re.compile(
    r"cancer|carcinoma|adenocarcinoma|tumou?r|leuka?emia|lymphoma|neoplas|malignan|oncogen|metasta|"
    r"neurodegenerat|dementia|ataxia|syndrome|deficiency|aciduria|disease|disorder|sclerosis|"
    r"aldosteron|adenoma|glioma|melanocyt",
    re.I,
)


def _compile(label):
    pats_ci, pats_cs = [re.escape(label).replace(r"\ ", r"[\s-]+")], []
    for p in SYNONYMS.get(label, []):
        if p.startswith("@"):
            pats_cs.append(p[1:])
        else:
            pats_ci.append(p)
    ci = re.compile(r"\b(?:" + "|".join(pats_ci) + r")", re.I)
    cs = re.compile(r"\b(?:" + "|".join(pats_cs) + r")\b") if pats_cs else None
    return ci, cs


class Lexicon:
    def __init__(self, raw_labels):
        """raw_labels: training-set answer strings (any case/punctuation)."""
        self.raw = {}
        for r in raw_labels:
            self.raw.setdefault(clean(r), str(r).strip())
        self.labels = sorted(self.raw)
        self.pats = {l: _compile(l) for l in self.labels}

    def mentions(self, text):
        """set of cleaned labels whose name/synonym appears in text."""
        out = set()
        for l, (ci, cs) in self.pats.items():
            if ci.search(text) or (cs is not None and cs.search(text)):
                out.add(l)
        return out

    def strip(self, trace, level="label"):
        """delete every sentence/line naming a candidate label (level='hard': or a generic disease word)."""
        # traces are "Step k: ..." lines plus a closing paragraph; split on lines AND sentences
        units = []
        for line in trace.strip().split("\n"):
            units.extend(re.split(r"(?<=[.!?])\s+", line.strip()))
        keep = [u for u in units if u and not self.mentions(u) and not (level == "hard" and GENERIC.search(u))]
        return "\n".join(keep)

    def answer_labels(self, answer):
        """labels named in a free-text answer; loose = upstream substring rule on cleaned text."""
        a = clean(answer)
        return {l for l in self.labels if l in a} | self.mentions(answer)


def split_trace(generated_text):
    """(think, answer_tail) from a raw generation."""
    g = str(generated_text or "")
    think = g.split("</think>")[0].replace("<think>", "").strip()
    tail = g.split("</think>")[-1] if "</think>" in g else ""
    if "Answer:" in tail:
        tail = tail.split("Answer:")[-1]
    return think, tail.strip()
