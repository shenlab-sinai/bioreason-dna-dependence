"""Locations of the evaluation outputs and analysis tables that the exporters read.

The exporters in this folder read per-example evaluation outputs and analysis tables and write the
plotted values to figures/data/. The plotting scripts in figures/ read only figures/data/.
"""

import glob
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
FIGURES_DIR = os.path.dirname(HERE)
OUTPUT_DIR = os.path.join(FIGURES_DIR, "data")
sys.path.insert(0, FIGURES_DIR)  # style.py (statistics helpers)

# Locations: set BIOREASON_DATA (evaluation outputs and data) and BIOREASON_ANALYSIS (analysis tables).
PROJECT_DIR = os.environ.get("BIOREASON_DATA", "data")
ANALYSIS_DIR = os.environ.get("BIOREASON_ANALYSIS", "analysis")
CLINVAR_EVAL_ARCHIVE = f"{PROJECT_DIR}/clinvar_evals_archive"   # ClinVar evaluation outputs
CLINVAR_EVAL_OUTPUTS = f"{PROJECT_DIR}/clinvar_evals"           # ClinVar evaluation outputs (main runs and replicates)
CLINVAR_EVAL_DATA = f"{PROJECT_DIR}/clinvar_eval_data"          # test subsets and perturbed test sets
CLINVAR_SUMMARY_DIR = f"{ANALYSIS_DIR}/clinvar_models"
CLASSICAL_PREDICTIONS_DIR = f"{PROJECT_DIR}/probe_out/clinvar"
HINT_DATA_DIR = f"{PROJECT_DIR}/hint_data"
HINT_DATA_DIR_EXTRA = f"{PROJECT_DIR}/hint_data_extra"          # adds r = 0.98 and 0.99
HINT_EVAL_OUTPUTS = f"{PROJECT_DIR}/hint_evals"
KEGG_DATA_DIR = f"{PROJECT_DIR}/kegg_data"
KEGG_STATS_DIR = f"{ANALYSIS_DIR}/kegg_stats"
KEGG_TRACE_DIR = f"{ANALYSIS_DIR}/kegg_traces"
KEGG_TOST_TABLE = f"{ANALYSIS_DIR}/statistics/kegg_equivalence_tests.csv"
KEGG_GENEMASK_TABLE = f"{ANALYSIS_DIR}/kegg_gene_masking/kegg_gene_masking_results.csv"
CLINVAR_REASONING_DIR = f"{ANALYSIS_DIR}/clinvar_perturbations"   # reasoning-model claim audit
REANALYSIS_DIR = f"{ANALYSIS_DIR}/reanalysis"
sys.path.insert(0, os.path.join(os.path.dirname(FIGURES_DIR), "experiments", "clinvar_models"))   # eval_loader.load()

def find_reanalysis(*patterns):
    """Last file in the reanalysis folder matching any of the glob patterns, or None."""
    for pattern in patterns:
        files = sorted(glob.glob(os.path.join(REANALYSIS_DIR, pattern)))
        if files:
            return files[-1]
    return None


def write(table, name, **to_csv_kwargs):
    """Write one plotted-value table to figures/data/."""
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    to_csv_kwargs.setdefault("index", False)
    table.to_csv(os.path.join(OUTPUT_DIR, name), **to_csv_kwargs)
    print(f"wrote data/{name}  ({len(table)} rows)")
