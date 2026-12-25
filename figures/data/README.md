# Plotted values

Each figure script reads only the files with its prefix (plus `clinvar_per_variant.csv`, shared by `fig2.py` and
`figS3.py`); `figures/export/export_figN.py` wrote them from the evaluation outputs. Percentages are in percent.
`lo`/`hi` columns are 95% confidence intervals unless named otherwise: Wilson for proportions, gene-level bootstrap
(B = 10,000) for ClinVar macro-F1 and ClinVar DNA contributions, Wald for paired accuracy differences. `W` and `L` are
the discordant counts of a paired comparison (correct only under the first condition, correct only under the second).
All models are at their final checkpoint and were evaluated with greedy decoding. KEGG accuracies use substring-match
scoring. "DNA contribution" is the score with intact DNA minus the score with perturbed DNA.

## Per-example table

`clinvar_per_variant.csv` (Fig. 2b, c; Fig. S3b, c; also used by `experiments/paralog/` and `experiments/seqsim/`):
one row per ClinVar full-test variant (n = 9,998) for the DNA-only and DNA+evidence models (1.7B, main runs).

| Column | Meaning |
|---|---|
| `variation_id`, `gene`, `true_label` | Variant, gene (used for the gene-level bootstrap) and ClinVar label |
| `<model>_pred` | Predicted label from greedy generation |
| `<model>_lp_pathogenic`, `<model>_lp_benign` | Log probability of the first token of "pathogenic" and of "benign" as the first answer token |
| `<model>_log_odds` | Class score plotted in Fig. S3b: `lp_pathogenic - lp_benign`; `inf` where `lp_benign` underflowed to `-inf` (drawn at the +32 cap) |

`<model>` is `dna_only` or `dna_evidence`.

## Summary tables

| File | Figure / panel | Contents |
|---|---|---|
| `fig1_b_dna_contribution.csv` | Fig. 1b | DNA contribution under sequence shuffle and DNA swap with the Wald 90% CI (`ci90_lo`, `ci90_hi`) |
| `fig1_c_gene_masking.csv` | Fig. 1c | Accuracy with the gene name in the prompt and masked at test time (Wilson CIs, rounded to 0.1 pp), and the drop |
| `fig1_d_baselines.csv` | Fig. 1d | Accuracy of the baselines and LLMs on each split; majority-class accuracy and the gene-name lookup have no CI |
| `fig2_a_dna_contribution.csv` | Fig. 2a | Macro-F1 with intact and perturbed DNA, DNA contribution and gene-level bootstrap CI (`ci_lo`, `ci_hi`) |
| `fig2_b_classical_macro_f1.csv` | Fig. 2b | Classical models on the full test set: macro-F1 with gene-level bootstrap CI |
| `fig2_c_classical_evidence_gain.csv` | Fig. 2c | XGBoost (NT + evidence) minus XGBoost (NT), macro-F1 difference with gene-level bootstrap CI |
| `fig3_hint_models.csv` | Fig. 3a to c | One row per hint model (`kind`: hint reliability r, never shown a hint, or hint coverage, the partial-coverage models of the supplement). Accuracy per test condition, DNA contribution under swap and shuffle with gene-level CIs and McNemar's P, DNA follow rate (among `n_correct_intact` variants answered correctly with intact inputs), follow rate of an always-wrong hint, and the Wilson CI of accuracy with the hint removed |
| `fig3_xgboost.csv` | Fig. 3a, 3c | XGBoost on NT embeddings and the hint, with the hint set to missing at test time (`missing_hint_encoding` = `nan_test`) |
| `figS2_genemask_training.csv` | Fig. S2a, b | Models trained and tested with the gene name masked (released split), with the model trained with the gene name as reference: accuracy with intact DNA (Wilson CI) and paired counts under sequence shuffle and DNA swap |
| `figS3_a_follow_rates.csv` | Fig. S3a | DNA and evidence follow rates: `k` of `n` variants answered correctly with intact inputs (1,000-variant subset) |
| `figS4_a_trace_swap.csv` | Fig. S4a | Trace follow rate: `k` of `n` examples answered correctly with the model's own trace; `cond` = `full` donor trace or `stripped` (answer-naming sentences removed) |
| `figS4_b_clinvar_truncation.csv` | Fig. S4b | ClinVar accuracy and macro-F1 with CIs by the percentage of the own trace kept |
| `figS4_b_kegg_truncation.csv` | Fig. S4b | KEGG forced-choice accuracy with Wilson CI by the percentage of the own trace kept |
| `figS4_c_kegg_claims.csv` | Fig. S4c | KEGG traces stating a position: share with the correct position (`pos_matches_true`) and share whose position occurs in training traces (`pos_seen_in_train`) |
| `figS5_a_accuracy.csv` | Fig. S5a | 4B reasoning-model accuracy (SFT, GRPO, GRPO + perception) on the two test subsets, with McNemar's test against SFT; the reference row is the DNA+evidence model without reasoning |
| `figS5_b_embshuf_contribution.csv` | Fig. S5b | Accuracy with intact and embedding-shuffled DNA and the paired DNA contribution with Wald 95% CI |
| `figS6_ad_kegg_claims.csv` | Fig. S6a to d | KEGG trace statements per model and input condition (`k` of `n` traces) |
| `figS6_c_allele_chance.csv` | Fig. S6c | Allele chance level per model, intact DNA |
| `figS6_e_clinvar_claims.csv` | Fig. S6e | ClinVar trace statements that match the evidence record |
| `figS7_ab_kegg_accuracy.csv` | Fig. S7a, b | KEGG held-out-split accuracy of the main model, replicates A and B and the 4B model, with intact DNA, embedding shuffle, and for the text-only model of the same seed (Wilson CIs rounded to 0.1 pp) |
| `figS7_ab_kegg_intact_vs_embshuf.csv` | Fig. S7a, b | Discordant counts and exact McNemar's P, intact DNA vs embedding shuffle |
| `figS7_c_clinvar_macro_f1.csv` | Fig. S7c | ClinVar full-test macro-F1 of each training run |
| `figS8_follow_rates.csv` | Fig. S8 | DNA follow rate with Wilson CI for every model (`n` = examples answered correctly with intact inputs) |
