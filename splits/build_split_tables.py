"""Write the split-assignment tables in splits/ from the parquets the models were trained and evaluated on.

Reads the training and evaluation parquets under $BIOREASON_DATA. The tables identify rows by public keys only:
KEGG rows by their split and row index in the Hugging Face dataset wanglab/kegg, ClinVar rows by ClinVar variation ID.
KEGG disease labels are not written; they are read from wanglab/kegg by these keys.
Every table is checked against the parquets it describes. Column definitions are in splits/README.md.
"""

import hashlib
import os
import re
from collections import defaultdict

import numpy as np
import pandas as pd

PROJECT_DIR = os.environ.get("BIOREASON_DATA", "data")          # training and evaluation data
OUTPUT_DIR = os.path.dirname(os.path.abspath(__file__))
KEGG_DATA_DIR = f"{PROJECT_DIR}/kegg_data"
KEGG_HELDOUT_ASSIGNMENT = os.path.join(os.environ.get("BIOREASON_ANALYSIS", "analysis"), "kegg_heldout_splits.csv")   # held-out split of each released row
CLINVAR_DATA_DIR = f"{PROJECT_DIR}/clinvar_data/dna_llm_dataset_gene_holdout"
CLINVAR_EVAL_DATA = f"{PROJECT_DIR}/clinvar_eval_data"
HINT_DATA_DIR = f"{PROJECT_DIR}/hint_data"
HINT_DATA_DIR_EXTRA = f"{PROJECT_DIR}/hint_data_extra"   # adds r = 0.98 and 0.99
KEGG_COLUMNS = ["question", "answer", "reasoning", "reference_sequence", "variant_sequence"]
SPLIT_PARTS = ("train", "val", "test")


def write(table, relative_path):
    table.to_csv(os.path.join(OUTPUT_DIR, relative_path), index=False)
    print(f"wrote splits/{relative_path}  ({len(table)} rows)")


# =============================================================================== KEGG
def row_hash(row):
    return hashlib.sha1("\x1f".join(str(row[column]) for column in KEGG_COLUMNS).encode()).hexdigest()


def read_kegg_part(split_dir, part):
    return pd.read_parquet(f"{KEGG_DATA_DIR}/{split_dir}/{part}-00000-of-00001.parquet", columns=KEGG_COLUMNS)


released = {part: read_kegg_part("data", part) for part in SPLIT_PARTS}
released_keys_by_hash = defaultdict(list)      # row hash -> [(orig_split, orig_idx), ...] in release order
for part, rows in released.items():
    for index, row in rows.iterrows():
        released_keys_by_hash[row_hash(row)].append((part, index))
n_shared = sum(len(keys) > 1 for keys in released_keys_by_hash.values())
print(f"KEGG: {sum(map(len, released_keys_by_hash.values()))} released rows, {len(released_keys_by_hash)} distinct, "
      f"{n_shared} hashes shared by identical rows")

heldout = pd.read_csv(KEGG_HELDOUT_ASSIGNMENT)
kegg_splits = heldout[["orig_split", "orig_idx", "gene", "answer", "split_question", "split_gene"]].rename(
    columns={"split_question": "split_heldout_question", "split_gene": "split_heldout_gene"})
kegg_splits.insert(4, "split_released", kegg_splits.orig_split)
for part, rows in released.items():   # the released split parquets are the Hugging Face splits in their original order
    in_part = kegg_splits.orig_split == part
    assert (kegg_splits.loc[in_part].sort_values("orig_idx").answer.values == rows.answer.values).all()


def released_key_of_each_row(split_dir):
    """{(part, row index in the split parquet): (orig_split, orig_idx)}. Identical duplicate rows are matched in release order."""
    used, keys = set(), {}
    for part in SPLIT_PARTS:
        for index, row in read_kegg_part(split_dir, part).iterrows():
            candidates = [key for key in released_keys_by_hash[row_hash(row)] if key not in used]
            assert candidates, (split_dir, part, index)
            used.add(candidates[0])
            keys[(part, index)] = candidates[0]
    return keys


for split_dir, split_name in (("data", "released"), ("heldout_question", "heldout_question"), ("heldout_gene", "heldout_gene")):
    keys = released_key_of_each_row(split_dir)
    part_of_released_row = pd.Series({key: part for (part, _), key in keys.items()})
    expected = kegg_splits.set_index(["orig_split", "orig_idx"])[f"split_{split_name}"]
    assert (expected.loc[part_of_released_row.index].values == part_of_released_row.values).all(), split_dir
    # evaluation set = test rows followed by validation rows (the eval_idx used by every KEGG evaluation)
    n_test = sum(1 for part, _ in keys if part == "test")
    n_val = sum(1 for part, _ in keys if part == "val")
    eval_index = {keys[("test", i)]: i for i in range(n_test)}
    eval_index.update({keys[("val", i)]: n_test + i for i in range(n_val)})
    column = f"eval_idx_{split_name}"
    kegg_splits[column] = [eval_index.get((part, index), np.nan) for part, index in zip(kegg_splits.orig_split, kegg_splits.orig_idx)]
    kegg_splits[column] = kegg_splits[column].astype("Int64")
part_order = {"train": 0, "val": 1, "test": 2}
kegg_splits = kegg_splits.sort_values(["orig_split", "orig_idx"],
                                      key=lambda values: values.map(part_order) if values.name == "orig_split" else values)
write(kegg_splits.drop(columns=["answer"]), "kegg/kegg_splits.csv")

# fixed test-time perturbations (seed 0): DNA swap donor and sequence-shuffle kind of each evaluation question
for split_dir, split_name in (("data", "released"), ("heldout_question", "heldout_question"), ("heldout_gene", "heldout_gene")):
    released_key = kegg_splits.dropna(subset=[f"eval_idx_{split_name}"]).set_index(f"eval_idx_{split_name}")[["orig_split", "orig_idx"]]
    manifest = pd.read_csv(f"{KEGG_DATA_DIR}/perturbations/{split_dir}/manifest.csv")
    manifest.insert(1, "orig_split_hf", released_key.loc[manifest.eval_idx].orig_split.values)
    manifest.insert(2, "orig_idx_hf", released_key.loc[manifest.eval_idx].orig_idx.values)
    manifest["partner_orig_split_hf"] = released_key.loc[manifest.partner_idx].orig_split.values
    manifest["partner_orig_idx_hf"] = released_key.loc[manifest.partner_idx].orig_idx.values
    labels = {(part, index): answer for part, rows in released.items() for index, answer in rows.answer.items()}
    assert (manifest.label.values == [labels[key] for key in zip(manifest.orig_split_hf, manifest.orig_idx_hf)]).all()
    assert (manifest.partner_label.values
            == [labels[key] for key in zip(manifest.partner_orig_split_hf, manifest.partner_orig_idx_hf)]).all()
    write(manifest.drop(columns=["example_id", "orig_part", "label", "partner_label"]), f"kegg/kegg_perturbations_{split_name}.csv")


# =============================================================================== ClinVar
def evidence_field(question, field):
    """Value of a string field of the JSON evidence record in a DNA+evidence prompt."""
    match = re.search(r'"%s"\s*:\s*"([^"]+)"' % field, question)
    return match.group(1) if match else None


parts = []
for part in SPLIT_PARTS:
    evidence_prompts = pd.read_parquet(f"{CLINVAR_DATA_DIR}/{part}_motif_evidence_json_v1.parquet",
                                       columns=["variation_id", "question", "answer", "clinvar_raw_label"])
    evidence_prompts["gene"] = evidence_prompts.question.map(lambda q: evidence_field(q, "gene"))
    evidence_prompts["chromosome"] = evidence_prompts.question.map(lambda q: evidence_field(q, "chromosome"))
    dna_only_prompts = pd.read_parquet(f"{CLINVAR_DATA_DIR}/{part}_minimal.parquet", columns=["variation_id", "answer"])
    assert (dna_only_prompts.variation_id.values == evidence_prompts.variation_id.values).all()
    assert (dna_only_prompts.answer.values == evidence_prompts.answer.values).all()
    evidence_prompts["split"] = part
    parts.append(evidence_prompts.drop(columns="question"))
clinvar = pd.concat(parts, ignore_index=True)
clinvar["variation_id"] = clinvar.variation_id.astype(str)
assert clinvar.variation_id.is_unique
genes_of = {part: set(clinvar[clinvar.split == part].gene) for part in SPLIT_PARTS}
assert not (genes_of["train"] & genes_of["val"]) and not (genes_of["train"] & genes_of["test"]) and not (genes_of["val"] & genes_of["test"])
test_ids = set(clinvar[clinvar.split == "test"].variation_id)
for subset in ("test_1k", "test_1k_b"):
    subset_ids = set(pd.read_parquet(f"{CLINVAR_EVAL_DATA}/greedy_trace_subset/{subset}.parquet", columns=["variation_id"])
                     .variation_id.astype(str))
    assert subset_ids <= test_ids
    clinvar[f"in_{subset}"] = clinvar.variation_id.isin(subset_ids)
# hint experiments: 10,000 variants from the ClinVar training set and 1,000 from the ClinVar validation set
# (stratified by label; seeds 0 and 100), evaluated on the 1,000-variant test subset
hint_train_ids = set(pd.read_parquet(f"{HINT_DATA_DIR}/train_r100.parquet", columns=["variation_id"]).variation_id.astype(str))
hint_val_ids = set(pd.read_parquet(f"{HINT_DATA_DIR}/val_r100.parquet", columns=["variation_id"]).variation_id.astype(str))
assert hint_train_ids <= set(clinvar[clinvar.split == "train"].variation_id)
assert hint_val_ids <= set(clinvar[clinvar.split == "val"].variation_id)
clinvar["hint_experiment"] = np.where(clinvar.variation_id.isin(hint_train_ids), "train",
                                      np.where(clinvar.variation_id.isin(hint_val_ids), "val", ""))
clinvar = clinvar.rename(columns={"answer": "label"})[["variation_id", "gene", "chromosome", "label", "clinvar_raw_label", "split",
                                                       "in_test_1k", "in_test_1k_b", "hint_experiment"]]
write(clinvar, "clinvar/clinvar_splits.csv")

# the hint shown in each training/validation row of each hint model (empty = no hint on that row)
HINT_SENTENCE = re.compile(r"A prior curated assessment classified this variant as (benign|pathogenic)\.")
HINT_MODELS = ("r050", "r075", "r085", "r090", "r095", "r098", "r099", "r100", "c000", "c025", "c050", "c080")
hint_rows = None
for model in HINT_MODELS:
    data_dir = HINT_DATA_DIR if os.path.exists(f"{HINT_DATA_DIR}/train_{model}.parquet") else HINT_DATA_DIR_EXTRA
    model_parts = []
    for part in ("train", "val"):
        rows = pd.read_parquet(f"{data_dir}/{part}_{model}.parquet", columns=["variation_id", "question", "answer"])
        rows["variation_id"] = rows.variation_id.astype(str)
        rows["part"] = part
        rows[f"hint_{model}"] = rows.question.str.extract(HINT_SENTENCE)[0].fillna("")
        model_parts.append(rows.drop(columns="question"))
    rows = pd.concat(model_parts, ignore_index=True)
    if hint_rows is None:
        hint_rows = rows.rename(columns={"answer": "label"})
    else:
        assert (hint_rows.variation_id.values == rows.variation_id.values).all()
        hint_rows[f"hint_{model}"] = rows[f"hint_{model}"].values
write(hint_rows, "clinvar/clinvar_hint_training.csv")
training_rows = hint_rows[hint_rows.part == "train"]
realised = {column: ((training_rows[column] == training_rows.label).mean(), (training_rows[column] != "").mean())
            for column in hint_rows.columns if column.startswith("hint_")}
print("realised (reliability, coverage) on training rows:",
      {column: tuple(round(value, 4) for value in values) for column, values in realised.items()})

# fixed test-time perturbations (seed 0) and evidence donors
swap_donors = pd.read_csv(f"{CLINVAR_EVAL_DATA}/perturbations/swap_partners.csv", dtype={"variation_id": str, "partner_id": str})
evidence_donors = pd.read_csv(f"{CLINVAR_EVAL_DATA}/clinvar_supplementary/evidence_swap_donors.csv", dtype={"variation_id": str, "donor_id": str})
swap_donors = swap_donors.merge(evidence_donors[["variation_id", "donor_id"]].rename(columns={"donor_id": "evidence_swap_donor_id"}),
                                on="variation_id", how="left")
write(swap_donors.rename(columns={"partner_id": "dna_swap_donor_id", "partner_label": "donor_label", "partner_gene": "donor_gene"}),
      "clinvar/clinvar_test_swap_donors.csv")
mismatched = pd.read_csv(f"{PROJECT_DIR}/clinvar_mismatched_evidence_data/donor_map.csv", dtype={"variation_id": str, "donor_variation_id": str})
mismatched["set"] = (mismatched.file.str.replace("_mismatch.parquet", "", regex=False)
                     .str.replace("_motif_evidence_json_v1", "", regex=False))
write(mismatched.drop(columns="file").rename(columns={"answer": "label", "donor_answer": "donor_label"}),
      "clinvar/clinvar_mismatched_evidence_donors.csv")
