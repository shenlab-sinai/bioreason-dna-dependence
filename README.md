# Training text shapes DNA use in multimodal language models for variant interpretation

Code, data splits, analysis results and figure data for the manuscript by Adarsh Ramamurthy and Li Shen.

The models follow the BioReason design (frozen Nucleotide Transformer v2 encoder, trained linear projection, Qwen3 with LoRA).
This repository contains the training and evaluation code used for the paper, the exact KEGG and ClinVar split assignments
(including the 1,000-variant ClinVar evaluation subsets and the fixed test-time perturbations, both random and
consequence-matched), the code and results for the gene-homology (Ensembl paralogy) and direct DNA-window sequence
similarity (`minimap2`) audits, and the plotting scripts with the data files they read.

## Regenerate any figure (no cluster access needed)

The plotting scripts match the current manuscript directly: **3 main figures** (`fig1.py`–`fig3.py`) and **8 supplementary
figures** (`figS1.py`–`figS8.py`). Every script reads only the tables in `figures/data/`.

```bash
pip install -r figures/requirements.txt
python figures/fig1.py          # writes figures/output/fig1.pdf and fig1.png
```

| Script | Paper figure | Contents |
| --- | --- | --- |
| `figures/fig1.py` | Fig. 1 | KEGG schematic, DNA perturbations, gene-name masking and baselines |
| `figures/fig2.py` | Fig. 2 | ClinVar DNA contributions, full-test macro-F1 and evidence gain |
| `figures/fig3.py` | Fig. 3 | ClinVar hint-reliability sweep (DNA contribution, conflicts, hint removal) |
| `figures/figS1.py` | Fig. S1 | BioReason-style architecture, example prompts and perturbations (schematic; reads no data) |
| `figures/figS2.py` | Fig. S2 | KEGG models trained and tested with the gene name masked |
| `figures/figS3.py` | Fig. S3 | ClinVar follow rates, log odds and prediction changes (alluvial) |
| `figures/figS4.py` | Fig. S4 | Reasoning traces: trace swap, truncation and KEGG position claims |
| `figures/figS5.py` | Fig. S5 | GRPO on ClinVar reasoning models |
| `figures/figS6.py` | Fig. S6 | KEGG and ClinVar trace claim audits |
| `figures/figS7.py` | Fig. S7 | KEGG and ClinVar training replicates |
| `figures/figS8.py` | Fig. S8 | DNA follow rate across all models in the study |

The paper figures use Nimbus Sans; if it is not installed, matplotlib falls back to another sans-serif font and the
layout shifts slightly.

## Reproduce the consequence-swap, gene-homology and DNA-window similarity analyses

Each of the three additional analyses has its own folder under `experiments/` containing both the scripts and the
published result tables (`results/`), plus a local `README.md` with exact commands:

- **Consequence-matched DNA swap** (`experiments/conseq_swap/`, Supplementary Table S11 and Note S16):
  - Fixed matched donor assignments are in `splits/clinvar/clinvar_test_conseq_swap_donors.csv`; summary tables are in
    `experiments/conseq_swap/results/` (`conseq_matchability.csv`, `cq_results.csv`, `cq_follow.csv`, `cq_by_class.csv`).
  - Full reproduction: run `build_conseq_swap.py`, evaluate the main DNA-only and DNA+evidence checkpoints with
    `run_eval_conseq.bsub` / `sh_eval_conseq.sh`, and score with `analyze_conseq_swap.py`.
- **Gene-level homology / Ensembl paralogy** (`experiments/paralog/`, Methods and Note S15):
  - Archived Ensembl Compara REST responses for all 1,678 ClinVar validation and test genes are in
    `experiments/paralog/results/paralog_cache.tar.gz`, with text summaries in `paralog_overlap.txt` and
    `paralog_free_rescore.txt`.
  - No cluster access needed to verify the overlap and paralog-free rescoring (requires the HGNC complete set
    `hgnc_complete_set.txt`, reading `splits/clinvar/clinvar_splits.csv` and `figures/data/clinvar_per_variant.csv`):
    ```bash
    python experiments/paralog/summarize_paralogs.py --hgnc /path/to/hgnc_complete_set.txt
    python experiments/paralog/rescore_paralog_free.py --hgnc /path/to/hgnc_complete_set.txt
    ```
  - To re-query Ensembl Compara live, run `python experiments/paralog/paralogy.py` first.
- **Direct DNA-window sequence similarity** (`experiments/seqsim/`, Results, Methods, Note S15 and Table S18):
  - Full `minimap2` v2.24 (`-x asm20 -f 2000 -c --eqx -N 50`, >=90% query coverage) overlap tables and ClinVar
    sensitivity rescoring outputs are in `experiments/seqsim/results/` (`seqsim_summary.csv`, `kegg_seqsim_table.csv`,
    `clinvar_2048_hits.csv`, `clinvar_2048_hit_gene_pairs.csv`, `clinvar_4096_hit_gene_pairs.csv`,
    `clinvar_seqsim_rescore.csv`, `clinvar_seqsim_swaps.csv`).
  - Verify the ClinVar full-test macro-F1 sensitivity check locally (no cluster access or `minimap2` needed):
    ```bash
    python experiments/seqsim/run_seqsim.py --rescore_only
    ```
  - Full reproduction from source ClinVar and KEGG parquets (requires `minimap2` v2.24 on `PATH`):
    ```bash
    python experiments/seqsim/run_seqsim.py --threads 8
    ```

## Layout

| Path | Contents |
|---|---|
| `figures/` | Plotting scripts (`fig1.py`–`fig3.py`, `figS1.py`–`figS8.py`), shared style (`style.py`) and plotted values (`data/`, described in `figures/data/README.md`) |
| `figures/export/` | Scripts that write `figures/data/` from the evaluation outputs and analysis tables |
| `splits/` | KEGG and ClinVar split assignments, evaluation subsets and perturbation donors, including consequence-matched donors (`splits/README.md`) |
| `bioreason/`, `train_dna_qwen.py`, `train_grpo.py` | DNA-LLM model code, supervised fine-tuning and GRPO training |
| `eval_kegg_dna_vllm.py`, `clinvar/eval_clinvar_independent_vllm.py` | KEGG and ClinVar evaluation (vLLM, greedy decoding), including the DNA perturbations |
| `clinvar/` | ClinVar dataset construction (parsing, gene-disjoint split, DNA windows, sequence-motif and AlphaGenome evidence, prompts) and the gpt-oss-120b reasoning traces |
| `probe/` | Perturbation files, trace swap and truncation tests, NT embedding extraction and classical baselines |
| `jobs/` | LSF launchers for the training and evaluation runs |
| `experiments/` | Per-analysis scripts and results: KEGG tests, ClinVar models, hint reliability, released BioReason (Evo 2) checkpoints, consequence-matched swaps (`conseq_swap/`), gene homology (`paralog/`), DNA-window sequence similarity (`seqsim/`), and statistics (`experiments/README.md`) |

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
| `BIOREASON_ANALYSIS` | Analysis tables written by `experiments/` (`clinvar_models/`, `hint_reliability/`, `kegg_stats/`, `conseq_swap/`, `seqsim/`, `statistics/`, `reanalysis/`, ...) and `kegg_heldout_splits.csv` |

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
| Gene homology and sequence alignment | Ensembl Compara REST API (`/homology/symbol/human`, `type=paralogues`; archived responses in `experiments/paralog/results/paralog_cache.tar.gz`), HGNC complete set (`hgnc_complete_set.txt`), and `minimap2` v2.24 |
| Models | `InstaDeepAI/nucleotide-transformer-v2-500m-multi-species`, `Qwen/Qwen3-1.7B`, `Qwen/Qwen3-4B`, `openai/gpt-oss-120b` (teacher traces); released BioReason (Evo 2) checkpoints `mims-harvard/bio-posttrain-qwen3-1.7b-dna-sft` and `-rl` |

## Rebuilding the data tables

With the environment variables set, `python splits/build_split_tables.py` rewrites `splits/`, and
`python figures/export/export_figN.py` rewrites `figures/data/figN_*.csv` from the per-example evaluation outputs and the
analysis tables. Both reproduce the files in this repository exactly, and every figure rendered from `figures/data/`
matches the corresponding figure in the paper.

## License

The code in this repository is released under the Apache License 2.0 (see `LICENSE`). Third-party data, including the
datasets, model weights and AlphaGenome predictions listed under Source datasets, remain subject to the terms of their
sources. The model code builds on BioReason (Fallahpour et al., 2025); its original README is in
`README_upstream_bowang_lab.md`.
