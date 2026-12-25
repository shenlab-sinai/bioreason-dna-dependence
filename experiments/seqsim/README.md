# Direct DNA-window sequence similarity audit (Methods, Note S15, Table S18)

Aligns the exact reference DNA windows supplied to the models against the corresponding training reference windows
on both strands using `minimap2` v2.24 (`-x asm20 -f 2000 -c --eqx -N 50`), requiring at least 90% query alignment
coverage and computing base-level CIGAR identity:

- **ClinVar (primary):** central 2,048 bp of the 4,096-bp test reference windows against 2,048-bp training windows
  (plus a 4,096-bp full-window check).
- **KEGG (primary):** central 1,953-bp evaluation reference windows against 4,001-bp training windows across the
  released, held-out-question, and held-out-gene splits (plus a 4,001-bp full-window check).

Also checks exact `variant_sequence` overlap and rescores ClinVar full-test macro-F1 and `test_1k` DNA swaps after
excluding evaluation variants meeting >= 90% (or >= 95%, >= 99%, 100%) identity to training DNA.

## Released results

- `results/seqsim_summary.csv`: overlap counts across ClinVar and KEGG splits and window lengths (Table S18 upper).
- `results/kegg_seqsim_table.csv`: KEGG-only overlap table.
- `results/clinvar_2048_hits.csv`: per-variant best `minimap2` hit on the 2,048-bp model-input windows (n = 9,998).
- `results/clinvar_2048_hit_gene_pairs.csv` and `results/clinvar_4096_hit_gene_pairs.csv`: gene-pair breakdown of
  test variants matching a training window at >= 90% identity.
- `results/clinvar_seqsim_rescore.csv`: full-test macro-F1 (gene-level bootstrap 95% CIs, `B = 10,000`) after
  excluding similar test variants (Table S18 lower).
- `results/clinvar_seqsim_swaps.csv`: random and consequence-matched DNA-swap metrics on `test_1k` (n = 1,000 vs
  n = 994 excluding the 6 variants matching training DNA at >= 90% identity).

## Reproducing

### Rescore ClinVar full-test macro-F1 locally (no cluster access or `minimap2` needed)

Uses the released `results/clinvar_2048_hits.csv` and `figures/data/clinvar_per_variant.csv`:

```bash
python experiments/seqsim/run_seqsim.py --rescore_only
```

### Full `minimap2` run from source parquets

Requires `minimap2` v2.24 on `PATH`, the ClinVar and KEGG training/evaluation parquets (`$BIOREASON_DATA`), and
the ClinVar swap evaluation outputs:

```bash
python experiments/seqsim/run_seqsim.py \
    --clinvar_train "$BIOREASON_DATA/clinvar_data/train_motif_evidence_json_v1.parquet" \
    --clinvar_test "$BIOREASON_DATA/clinvar_eval_data/test_motif_evidence_json_v1.parquet" \
    --kegg_dir "$BIOREASON_DATA/kegg_data" \
    --out_dir "$BIOREASON_ANALYSIS/seqsim" \
    --threads 8
```
