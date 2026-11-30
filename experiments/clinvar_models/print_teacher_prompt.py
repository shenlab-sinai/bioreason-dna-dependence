import os

BIOREASON_CODE = os.environ.get("BIOREASON_CODE", ".")
BIOREASON_DATA = os.environ.get("BIOREASON_DATA", "data")

import sys; sys.path.insert(0, f"{BIOREASON_CODE}/clinvar")
import pandas as pd
import generate_clinvar_reasoning_motif_evidence as gen
import generate_clinvar_reasoning_json_evidence as jsonev
import generate_clinvar_reasoning_json_evidence_gptoss as g
jsonev._patch_system_prompt(); jsonev._patch_build_teacher_prompt(); g._patch_output_contract()
r = pd.read_parquet(f"{BIOREASON_DATA}/clinvar_data/dna_llm_dataset_gene_holdout/train_motif_evidence_json_v1.parquet").iloc[0]
open("teacher_developer_prompt.txt","w").write(gen.SYSTEM_PROMPT)
open("teacher_user_prompt_example.txt","w").write(gen.build_teacher_prompt(r["question"], r["answer"], r["reference_sequence"], r["variant_sequence"]))
