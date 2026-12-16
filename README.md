# Training text shapes DNA dependence in BioReason-style models

Code, data splits and figure data for the manuscript by Adarsh Ramamurthy and Li Shen.

The models follow the BioReason design (frozen Nucleotide Transformer v2 encoder, trained linear projection, Qwen3 with LoRA).
This repository contains the training and evaluation code used for the paper, the exact KEGG and ClinVar split assignments
(including the 1,000-variant ClinVar evaluation subsets and the fixed test-time perturbations), and the plotting scripts with
the data files they read.

## Regenerate a figure (no cluster access needed)

The plotting scripts read only the tables in `figures/data/`.

```bash
pip install -r figures/requirements.txt
python figures/fig3.py          # writes figures/output/fig3.pdf and fig3.png
```

Every figure works the same way. The script names follow an earlier version of the manuscript, so the mapping to the
figure numbers in the published paper is:

| Script | Paper figure |
| --- | --- |
| `fig1.py` | Fig. S1 (schematic; reads no data) |
| `fig2.py` | Fig. 1, and panel d is Fig. S2 |
| `fig3.py` | Fig. 2, and panels a, e and f are Fig. S3 |
| `fig4.py` | Fig. 3 |
| `fig5.py` | Fig. S4 |
| `figS7.py` | Fig. S5 |
| `figS8.py` | Fig. S6 |
| `figS9.py` | Fig. S7 |
| `figS10.py` | Fig. S8 |

Figs. S2 and S3 are drawn as panels of `fig2.py` and `fig3.py` here; the paper presents them as separate figures from
the same data. The paper figures use Nimbus Sans; if it is not installed, matplotlib falls back to another sans-serif
font and the layout shifts slightly.

## Layout

| Path | Contents |
|---|---|
| `figures/` | Plotting scripts (`figN.py`), shared style (`style.py`) and plotted values (`data/`, described in `figures/data/README.md`) |
| `figures/export/` | Scripts that write `figures/data/` from the evaluation outputs and analysis tables |
| `splits/` | KEGG and ClinVar split assignments, evaluation subsets and perturbation donors (`splits/README.md`) |
| `bioreason/`, `train_dna_qwen.py`, `train_grpo.py` | DNA-LLM model code, supervised fine-tuning and GRPO training |
| `eval_kegg_dna_vllm.py`, `clinvar/eval_clinvar_independent_vllm.py` | KEGG and ClinVar evaluation (vLLM, greedy decoding), including the DNA perturbations |
| `clinvar/` | ClinVar dataset construction (parsing, gene-disjoint split, DNA windows, sequence-motif and AlphaGenome evidence, prompts) and the gpt-oss-120b reasoning traces |
| `probe/` | Perturbation files, trace swap and truncation tests, NT embedding extraction and classical baselines |
| `jobs/` | LSF launchers for the training and evaluation runs |
| `experiments/` | Per-analysis scripts: hint-reliability models, ClinVar model runs, KEGG tests, released BioReason (Evo 2) checkpoints, statistics (`experiments/README.md`) |

`jobs/*.sh` and the launchers in `experiments/` show the exact arguments of each run; they were written for an LSF
cluster (`bsub`, environment modules) and use GPUs with CUDA 13. `requirements.txt` pins the training and evaluation
environment (Python 3.12).

## Running the code

Scripts and launchers find their inputs and outputs through four environment variables:

| Variable | Contents |
|---|---|
| `BIOREASON_CODE` | This repository |
| `BIOREASON_DATA` | Datasets, model checkpoints and evaluation outputs (e.g. `kegg_data/`, `clinvar_data/`, `clinvar_eval_data/`, `hint_data/`, `clinvar_evals/`, `probe_out/`, `venv_bioreason/`, `hf_cache_models/`) |
| `BIOREASON_WORK` | Working space: caches, logs and intermediate outputs (`cache/`, `outputs/`) |
| `BIOREASON_ANALYSIS` | Analysis tables written by `experiments/` (`clinvar_models/`, `hint_reliability/`, `kegg_stats/`, `statistics/`, `reanalysis/`, ...) and `kegg_heldout_splits.csv` |

The `#BSUB` header lines of the launchers name a placeholder project (`<project>`) and write logs to `logs/`; adjust them
to your cluster. The training and evaluation code is the code that produced the paper's results, with file and folder
names, labels and paths made descriptive for this release. Models selected by lowest validation loss are also scored in
`experiments/clinvar_models/summarize_*.py` but are not reported in the paper. The gene-masked KEGG models need the three-part DNA input to handle indels; that handling is in
`bioreason/models/dna_llm.py` and `dna_vllm.py`.

## Source datasets

| Data | Source |
|---|---|
| KEGG variant-to-disease questions | Hugging Face dataset [`wanglab/kegg`](https://huggingface.co/datasets/wanglab/kegg) released with BioReason, revision `9f0ef941a362f0e308e11861ed82c36338e23586`. `python fetch_kegg_dataset.py` lists and downloads the files of this revision. `splits/kegg/` identifies examples by split and row index in this revision, so another revision may point to different examples. The disease labels are not included here; `splits/README.md` shows how to join them from the pinned dataset. |
| ClinVar labels | NCBI ClinVar [`variant_summary.txt.gz`](https://ftp.ncbi.nlm.nih.gov/pub/clinvar/tab_delimited/variant_summary.txt.gz), downloaded in June 2026 (latest last-evaluated date 12 June 2026) and parsed with `clinvar/parse_clinvar.py`. We know only the download month, not the archived release file or its checksum, so a current or archived release will differ slightly. `splits/clinvar/clinvar_splits.csv` lists the exact variant IDs and labels we used. |
| DNA windows | GRCh38 primary assembly (GENCODE), 4,096 bp around each ClinVar variant (`clinvar/fetch_dna_sequences.py`) |
| AlphaGenome predictions | AlphaGenome API (requires an API key), 1 Mb interval around each variant (`clinvar/fetch_ag_local_full_biosample.py`) |
| Transcription-factor motifs | JASPAR 2024 CORE vertebrates non-redundant (`clinvar/fetch_local_motif_features.py`) |
| Models | `InstaDeepAI/nucleotide-transformer-v2-500m-multi-species`, `Qwen/Qwen3-1.7B`, `Qwen/Qwen3-4B`, `openai/gpt-oss-120b` (teacher traces); released BioReason (Evo 2) checkpoints `mims-harvard/bio-posttrain-qwen3-1.7b-dna-sft` and `-rl` |

## Rebuilding the data tables

With the environment variables set, `python splits/build_split_tables.py` rewrites `splits/`, and
`python figures/export/export_figN.py` rewrites `figures/data/figN_*.csv` from the per-example evaluation outputs and the
analysis tables. Both reproduce the files in this repository exactly, and every figure rendered from `figures/data/`
matches the corresponding paper figure in the table above.

## License

The code in this repository is released under the Apache License 2.0 (see `LICENSE`). Third-party data, including the
datasets, model weights and AlphaGenome predictions listed under Source datasets, remain subject to the terms of their
sources. The model code builds on BioReason (Fallahpour et al., 2025); its original README is in
`README_upstream_bowang_lab.md`.
