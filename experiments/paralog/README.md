# Gene-level homology (Ensembl paralogy) audit (Methods, Note S15)

Checks how many ClinVar validation and test genes have human paralogs among the training genes using Ensembl Compara
(`/homology/symbol/human`, `type=paralogues`, restricted to *Homo sapiens*) and rescores the stored DNA-only and
DNA+evidence predictions on the 385 paralog-free test genes (2,590 variants).

## Released cache and results

- `results/paralog_cache.tar.gz`: archived Ensembl Compara REST JSON responses for all 1,678 ClinVar test and
  validation genes (queried December 2026).
- `results/paralog_overlap.txt`: overlap summary across the 1,111 test genes and 567 validation genes.
- `results/paralog_free_rescore.txt`: full-test vs paralog-free macro-F1 (gene-level bootstrap 95% CIs, `B = 10,000`).

## Reproducing

Download the HGNC complete set (`hgnc_complete_set.txt`, e.g. from https://www.genenames.org/download/archive/),
then run from the repository root:

1. **(Optional, live Ensembl REST query)** Re-fetch Ensembl paralog records into a local cache:
   ```bash
   python experiments/paralog/paralogy.py --out_dir paralog_cache
   ```
   Or skip this step to use the archived `experiments/paralog/results/paralog_cache.tar.gz` directly.

2. Summarize paralog overlap between validation/test and training genes:
   ```bash
   python experiments/paralog/summarize_paralogs.py \
       --hgnc /path/to/hgnc_complete_set.txt \
       --cache_tar experiments/paralog/results/paralog_cache.tar.gz
   ```

3. Rescore the stored full-test predictions (`figures/data/clinvar_per_variant.csv`, no cluster access needed):
   ```bash
   python experiments/paralog/rescore_paralog_free.py \
       --hgnc /path/to/hgnc_complete_set.txt \
       --cache_tar experiments/paralog/results/paralog_cache.tar.gz
   ```

4. *(Optional)* HGNC gene-group overlap check:
   ```bash
   python experiments/paralog/homology.py --hgnc /path/to/hgnc_complete_set.txt
   ```
