"""Runs BioReason/eval_kegg_dna_vllm.py unchanged, after evo2_compat's patch. Same CLI as that script."""

import os

BIOREASON_CODE = os.environ.get("BIOREASON_CODE", ".")

import os
import runpy
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import evo2_compat  # noqa: E402,F401

R = f"{BIOREASON_CODE}"
sys.argv[0] = f"{R}/eval_kegg_dna_vllm.py"
runpy.run_path(sys.argv[0], run_name="__main__")
