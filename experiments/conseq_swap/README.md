# Consequence-matched DNA swap (Supplementary Table S11, Note S16)

Repeats the ClinVar DNA swap on the 1,000-variant test subset while matching each donor variant on molecular
consequence class (as well as requiring a different gene and opposite label).

## Released donor table and results (no cluster access needed)

- `splits/clinvar/clinvar_test_conseq_swap_donors.csv`: consequence class (`cq`) and matched donor assignment
  (`partner_id`, `partner_label`, `partner_gene`, `partner_cq`) for the 1,000-variant test subset (`in_test_1k = True`).
- `results/conseq_matchability.csv`: per-class counts in `test_1k` and full-test opposite-label donor pool sizes.
- `results/cq_results.csv`: macro-F1, accuracy, DNA contributions, gene-clustered bootstrap 95% CIs (`B = 10,000`),
  and exact McNemar tests on all 1,000 variants and the 628 annotated variants.
- `results/cq_follow.csv`: DNA follow rates and paired matched-minus-random McNemar comparisons.
- `results/cq_by_class.csv`: per-class follow rates, Wilson 95% CIs, and DNA contributions (Table S11).

## Reproducing from scratch

Requires the ClinVar evaluation parquets (`$BIOREASON_DATA/clinvar_eval_data/`), the ClinVar molecular consequence
table (`molecular_consequence.tsv`, produced by `clinvar/fetch_molecular_consequence.py`), and the trained main
DNA-only and DNA+evidence checkpoints (seed 24, final epoch).

1. Build the consequence-matched swap parquets and donor table:
   ```bash
   python experiments/conseq_swap/build_conseq_swap.py \
       --eval_data_dir "$BIOREASON_DATA/clinvar_eval_data" \
       --mc_file "$BIOREASON_DATA/clinvar_data/molecular_consequence.tsv" \
       --out_dir "$BIOREASON_ANALYSIS/conseq_swap/data" \
       --seed 0
   ```
2. Evaluate the DNA-only and DNA+evidence models (greedy decoding):
   ```bash
   HF="$BIOREASON_DATA/checkpoints/clinvar_dna_s24_ep4_hf" \
   EVALS="dna_s24_ep4_cqswap_1k=$BIOREASON_ANALYSIS/conseq_swap/data/test_1k_minimal_conseqswap.parquet" \
   bsub < experiments/conseq_swap/run_eval_conseq.bsub

   HF="$BIOREASON_DATA/checkpoints/clinvar_fus_s24_ep4_hf" \
   EVALS="fus_s24_ep4_cqswap_1k=$BIOREASON_ANALYSIS/conseq_swap/data/test_1k_json_conseqswap.parquet" \
   bsub < experiments/conseq_swap/run_eval_conseq.bsub
   ```
3. Score matched against random donors and write the summary tables:
   ```bash
   python experiments/conseq_swap/analyze_conseq_swap.py \
       --out_dir "$BIOREASON_ANALYSIS/conseq_swap"
   ```
