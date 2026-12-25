# Split assignments

Rows are identified by public keys only: KEGG rows by their split and row index in the Hugging Face dataset `wanglab/kegg`,
ClinVar rows by ClinVar variation ID. `build_split_tables.py` wrote these files from the parquets the models were trained
and evaluated on (located through $BIOREASON_DATA, see the main README), and checks them against those parquets.

## KEGG (`kegg/`)

`kegg_splits.csv`, one row per question of `wanglab/kegg` (n = 1,449):

| Column | Meaning |
|---|---|
| `orig_split`, `orig_idx` | Split (`train`, `val`, `test`) and 0-based row index in `wanglab/kegg` |
| `gene` | Gene named in the question |
| `split_released` | Released BioReason split (1,159 / 144 / 146) |
| `split_heldout_question` | Held-out-question split (1,155 / 148 / 146): no evaluation question text occurs in training |
| `split_heldout_gene` | Held-out-gene split (1,157 / 144 / 148): no evaluation gene occurs in training |
| `eval_idx_<split>` | Position in the evaluation set of that split (test rows, then validation rows); empty for training rows. KEGG results are reported on this evaluation set (n = 290, 294, 292). |

`kegg_perturbations_<split>.csv`, one row per evaluation question, the fixed test-time perturbations (random seed 0)
shared by all models:

| Column | Meaning |
|---|---|
| `eval_idx`, `orig_split_hf`, `orig_idx_hf` | The evaluation question (position in the evaluation set; `wanglab/kegg` key) |
| `gene` | Its gene |
| `nucshuf_kind` | How sequence shuffle was applied: `snv` (one permutation applied to reference and variant) or `indel` (indels and multi-nucleotide variants: only the shared flanks permuted) |
| `partner_idx`, `partner_gene`, `partner_orig_split_hf`, `partner_orig_idx_hf` | DNA swap donor: an evaluation question from a different gene with a different label |

The KEGG tables do not include the disease labels. They are the `answer` column of `wanglab/kegg` at the revision named
in the main README, which `python fetch_kegg_dataset.py` downloads, and can be joined by the row keys:

```python
import pandas as pd

kegg = pd.concat({part: pd.read_parquet(f"kegg_data/data/{part}-00000-of-00001.parquet")
                  for part in ("train", "val", "test")}, names=["orig_split", "orig_idx"]).reset_index()
splits = pd.read_csv("splits/kegg/kegg_splits.csv").merge(kegg[["orig_split", "orig_idx", "answer"]])
perturbations = pd.read_csv("splits/kegg/kegg_perturbations_released.csv")
label = kegg.set_index(["orig_split", "orig_idx"]).answer
perturbations["label"] = label.loc[list(zip(perturbations.orig_split_hf, perturbations.orig_idx_hf))].values
perturbations["partner_label"] = label.loc[list(zip(perturbations.partner_orig_split_hf, perturbations.partner_orig_idx_hf))].values
```

## ClinVar (`clinvar/`)

`clinvar_splits.csv`, one row per variant of the gene-disjoint split (n = 64,986):

| Column | Meaning |
|---|---|
| `variation_id` | ClinVar variation ID |
| `gene`, `chromosome` | As given in the evidence record of the DNA+evidence prompt |
| `label`, `clinvar_raw_label` | Binary label; ClinVar classification it came from (P, LP, B, LB) |
| `split` | `train` (49,988 variants, 4,538 genes), `val` (5,000, 567 genes), `test` (9,998, 1,111 genes); no gene is shared between sets |
| `in_test_1k` | 1,000-variant test subset used for perturbation tests, hint experiments and reasoning-model tests (509 pathogenic) |
| `in_test_1k_b` | Second, disjoint 1,000-variant test subset (subset 2 of the GRPO analysis; 476 pathogenic) |
| `hint_experiment` | `train` (10,000 variants from the training set) or `val` (1,000 from the validation set) for the hint-reliability models |

`clinvar_hint_training.csv`: training and validation rows of the hint-reliability models (`part`), with the hint shown in
each model's prompt: column `hint_<arm>` holds the label named by the hint, or is empty if the row had no hint. Arms
`r050` to `r100` are hint reliabilities r = 0.5 to 1 (hint on every row), `c000` the model never shown a hint, and
`c025`, `c050`, `c080` the models with a correct hint on part of the rows (supplementary note on hint coverage). Realised
reliabilities on the training rows: 0.4953, 0.747, 0.8472, 0.8961, 0.9481, 0.9802, 0.9903 and 1.0.

`clinvar_test_swap_donors.csv`, one row per test variant: `dna_swap_donor_id` is the donor of the DNA swap (a test variant
from a different gene with the opposite label; random seed 0), and `evidence_swap_donor_id` the donor of the evidence swap
(the same donor, defined for the 1,000-variant subset).

`clinvar_test_conseq_swap_donors.csv`, one row per test variant (`in_test_1k` marks the 1,000-variant test subset):
`cq` is the most severe ClinVar molecular consequence class (`missense`, `synonymous`, `nonsense`, `splice site`,
`intronic`, `UTR`, `other`, or `unannotated`), and `partner_id` (`partner_label`, `partner_gene`, `partner_cq`) is the
consequence-matched DNA-swap donor (different gene, opposite label, same `cq`; random seed 0; produced by
`experiments/conseq_swap/build_conseq_swap.py`).

`clinvar_mismatched_evidence_donors.csv`: the mismatched-evidence model. Each variant's DNA was paired with the gene,
chromosome and evidence record of `donor_variation_id`, a variant of the same set from a different gene (fixed random
permutation), in training (`set` = `train`, `val`) and testing (`test`, `test_1k_json`).
