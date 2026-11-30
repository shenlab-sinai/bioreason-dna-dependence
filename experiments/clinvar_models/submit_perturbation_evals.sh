#!/bin/bash
cd ${BIOREASON_CODE}
O=${BIOREASON_WORK}/outputs; PP=$O/clinvar_labels/perturbations
DNA4=$O/sft_clinvar_gene_holdout_minimal_delta_full_nt/hf_checkpoint_latest_epoch04_step31240
DNA1=$O/sft_clinvar_gene_holdout_minimal_delta_full_nt/hf_checkpoint_epoch01_valloss0.0249
NR=$O/sft_clinvar_json_evidence_no_reasoning_delta_full_nt/hf_checkpoint_epoch02_valloss0.0223
R17=$O/sft_clinvar_json_evidence_gptoss_reasoning_delta_full_nt_1p7b/hf_checkpoint_latest_epoch04_step28854
R4=$O/sft_clinvar_json_evidence_gptoss_reasoning_delta_full_nt_4b/hf_checkpoint_latest_epoch04_step28854
MINF=$O/clinvar_labels/dna_llm_dataset_gene_holdout/test_minimal.parquet
JSF=$O/clinvar_labels/dna_llm_dataset_gene_holdout/test_motif_evidence_json_v1.parquet
T1K=$O/clinvar_labels/greedy_trace_subset/test_1k.parquet
G4=$O/grpo_clinvar_json_evidence_gptoss_4b_20261008_003553
G17=$O/grpo_clinvar_json_evidence_gptoss_1p7b_20261008_003553/checkpoint-200
LOG=${BIOREASON_ANALYSIS}/clinvar_perturbations/jobs.tsv
sub() {  # TAG then env assignments; optional DEP env
    local tag=$1; shift
    local dep=()
    [ -n "$DEP" ] && dep=(-w "done($DEP)")
    local id=$( (unset HF_CKPT GRPO_CKPT SFT_HF TEXT_MODEL DATA MODE MAX_NEW; export "$@" TAG=$tag; bsub -J clinvar_$tag "${dep[@]}" < jobs/run_eval_clinvar.bsub) | grep -oP '<\K[0-9]+' | head -1)
    echo -e "$id\t$tag" | tee -a $LOG
    LAST=$id
}
L17="TEXT_MODEL=Qwen/Qwen3-1.7B"; L4="TEXT_MODEL=Qwen/Qwen3-4B"
# --- no-reasoning arms, full test (n=9,998), greedy, first-answer parse (MAX_NEW=24) ---
DEP= sub dna4_none_full      HF_CKPT=$DNA4 $L17 DATA=$MINF MODE=none    MAX_NEW=24
DEP= sub dna4_embshuf_full   HF_CKPT=$DNA4 $L17 DATA=$MINF MODE=shuffle MAX_NEW=24
DEP= sub dna4_nucshuf_full   HF_CKPT=$DNA4 $L17 DATA=$PP/test_full_minimal_nucshuf.parquet MODE=none MAX_NEW=24
DEP= sub dna4_swap_full      HF_CKPT=$DNA4 $L17 DATA=$PP/test_full_minimal_swap.parquet    MODE=none MAX_NEW=24
DEP= sub dna1_none_full      HF_CKPT=$DNA1 $L17 DATA=$MINF MODE=none    MAX_NEW=24
DEP= sub dna1_embshuf_full   HF_CKPT=$DNA1 $L17 DATA=$MINF MODE=shuffle MAX_NEW=24
DEP= sub nr_none_full        HF_CKPT=$NR $L17 DATA=$JSF MODE=none    MAX_NEW=24
DEP= sub nr_embshuf_full     HF_CKPT=$NR $L17 DATA=$JSF MODE=shuffle MAX_NEW=24
DEP= sub nr_nucshuf_full     HF_CKPT=$NR $L17 DATA=$PP/test_full_json_nucshuf.parquet  MODE=none MAX_NEW=24
DEP= sub nr_swap_full        HF_CKPT=$NR $L17 DATA=$PP/test_full_json_swap.parquet     MODE=none MAX_NEW=24
DEP= sub nr_genemask_full    HF_CKPT=$NR $L17 DATA=$PP/test_full_json_genemask.parquet MODE=none MAX_NEW=24
# --- reasoners, test_1k, greedy, 800 tokens (intact none/shuffle already exist: *_greedy1k_*_latestckpt) ---
for k in nucshuf swap genemask; do
  DEP= sub r17_${k}_1k HF_CKPT=$R17 $L17 DATA=$PP/test_1k_json_$k.parquet MODE=none
  DEP= sub r4_${k}_1k  HF_CKPT=$R4  $L4  DATA=$PP/test_1k_json_$k.parquet MODE=none
done
# --- perception-GRPO, test_1k (none then shuffle chained: shared hf_converted dir) ---
DEP= sub prc4b_ck200_none_1k  GRPO_CKPT=${G4}_prc/checkpoint-200 SFT_HF=$R4 $L4 DATA=$T1K MODE=none
DEP=$LAST sub prc4b_ck200_shuffle_1k GRPO_CKPT=${G4}_prc/checkpoint-200 SFT_HF=$R4 $L4 DATA=$T1K MODE=shuffle
DEP= sub ctrl4b_ck200_none_1k  GRPO_CKPT=${G4}_ctrl/checkpoint-200 SFT_HF=$R4 $L4 DATA=$T1K MODE=none
DEP=$LAST sub ctrl4b_ck200_shuffle_1k GRPO_CKPT=${G4}_ctrl/checkpoint-200 SFT_HF=$R4 $L4 DATA=$T1K MODE=shuffle
DEP= sub prc17_ck200_none_1k    GRPO_CKPT=$G17 SFT_HF=$R17 $L17 DATA=$T1K MODE=none
DEP= sub prc17_ck200_shuffle_1k GRPO_CKPT=$G17 SFT_HF=$R17 $L17 DATA=$T1K MODE=shuffle
# --- verdict-stripped trace swap (forced choice), 1.7B and 4B ---
for sz in 1p7b 4b; do
  tm=Qwen/Qwen3-1.7B; [ $sz = 4b ] && tm=Qwen/Qwen3-4B
  id=$( (export SIZE=$sz TEXT_MODEL=$tm; sed 's#bash .*sh_eval_clinvar.sh#bash ${BIOREASON_CODE}/jobs/sh_clinvar_trace_interventions.sh#; s#eval_clinvar_%J#ti_v2_%J#g' jobs/run_eval_clinvar.bsub | bsub -J clinvar_ti_v2_$sz) | grep -oP '<\K[0-9]+')
  echo -e "$id\tti_v2_$sz" | tee -a $LOG
done
