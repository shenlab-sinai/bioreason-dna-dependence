#!/bin/bash
set -eo pipefail
: "${CKPT:?}" "${TAG:?}" "${MODE:?}"
SUBSET=${SUBSET:-val_1k}
echo "[$(date)] Starting on $(hostname)  CKPT=$CKPT TAG=$TAG MODE=$MODE SUBSET=$SUBSET"
module load python/3.12.5
module load cuda/13.0.0
export CC=/usr/bin/gcc CXX=/usr/bin/g++
export PATH=$(echo $PATH | tr ':' '\n' | grep -v "gcc/14" | tr '\n' ':' || echo "$PATH")
export CUDA_HOME=$(dirname $(dirname $(which nvcc)))
export LD_LIBRARY_PATH=$CUDA_HOME/lib64:$(python3 -c "import sysconfig; print(sysconfig.get_config_var('LIBDIR'))"):$LD_LIBRARY_PATH
export CUDA_VISIBLE_DEVICES=0
export VLLM_WORKER_MULTIPROC_METHOD=spawn
source ${BIOREASON_CODE}/venv/bin/activate
cd ${BIOREASON_CODE}
export HF_HOME=${BIOREASON_WORK}/cache
export HUGGINGFACE_HUB_CACHE=${BIOREASON_WORK}/cache
export HF_DATASETS_CACHE=${BIOREASON_WORK}/cache
export TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 WANDB_MODE=offline PYTHONNOUSERSITE=1
export PYTHONPATH="${BIOREASON_CODE}:${BIOREASON_CODE}/venv/lib/python3.12/site-packages"
export VLLM_HOST_IP=$(hostname -I | awk '{print $1}')
export FLASHINFER_WORKSPACE_BASE=${BIOREASON_WORK}/cache/flashinfer_$LSB_JOBID

CACHE_DIR=${BIOREASON_WORK}/cache
OUT=${BIOREASON_WORK}/outputs
SFT_HF=$OUT/sft_clinvar_json_evidence_gptoss_reasoning_delta_full_nt_1p7b/hf_checkpoint_latest_epoch04_step28854
case "$SUBSET" in
    val_1k)    DATA=$OUT/clinvar_labels/greedy_trace_subset/val_1k.parquet ;;
    test_1k)   DATA=$OUT/clinvar_labels/greedy_trace_subset/test_1k.parquet ;;
    test_full) DATA=$OUT/clinvar_labels/dna_llm_dataset_gene_holdout/test_motif_evidence_json_v1.parquet ;;
    *) echo "unknown SUBSET=$SUBSET" >&2; exit 1 ;;
esac

if [ "$CKPT" = "sft" ]; then
    HF_CKPT=$SFT_HF
else
    HF_CKPT=$CKPT/hf_converted
    if [ ! -f "$HF_CKPT/dna_projection.pt" ]; then
        echo "[$(date)] converting $CKPT -> $HF_CKPT"
        python bioreason/utils/save_grpo_ckpt.py \
            --checkpoint_path "$CKPT" --save_dir "$HF_CKPT" \
            --text_model_name Qwen/Qwen3-1.7B \
            --dna_model_name InstaDeepAI/nucleotide-transformer-v2-500m-multi-species \
            --cache_dir "$CACHE_DIR" --max_length_text 2048 --max_length_dna 2048 \
            --lora_rank 16 --lora_alpha 32 --lora_dropout 0.0
        for f in added_tokens.json chat_template.jinja merges.txt special_tokens_map.json tokenizer.json tokenizer_config.json vocab.json; do
            [ -f "$SFT_HF/$f" ] && cp "$SFT_HF/$f" "$HF_CKPT/$f"
        done
    fi
fi
[ -f "$HF_CKPT/dna_projection.pt" ] || { echo "ERROR: no dna_projection.pt in $HF_CKPT" >&2; exit 1; }
echo "HF_CKPT=$HF_CKPT"
OUTPUT_DIR=$OUT/eval_grpo_json_evidence_1p7b_${TAG}_${SUBSET}_greedy_${MODE}
mkdir -p "$OUTPUT_DIR"
python clinvar/eval_clinvar_independent_vllm.py \
    --ckpt_dir "$HF_CKPT" --cache_dir "$CACHE_DIR" --val_path "$DATA" --output_dir "$OUTPUT_DIR" \
    --text_model_name Qwen/Qwen3-1.7B \
    --dna_model_name "InstaDeepAI/nucleotide-transformer-v2-500m-multi-species" \
    --max_length_text 1024 --max_length_dna 2048 \
    --temperature 0 --top_p 1.0 --max_new_tokens 800 \
    --gpu_memory_utilization 0.4 --truncate_dna_per_side 1024 \
    --skip_vus_conflict --ablate_dna "$MODE" --dna_fusion_mode delta_full
echo "[$(date)] done -> $OUTPUT_DIR"
