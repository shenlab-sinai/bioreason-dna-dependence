#!/bin/bash
set -eo pipefail
: "${SPLIT:?}" "${MT:?}"
case "$MT" in dna-llm) MT_TAG=dna ;; llm) MT_TAG=textonly ;; *) echo "bad MT=$MT" >&2; exit 1 ;; esac
MODES="${MODES:-none shuffle}"
module load python/3.12.5
module load cuda/13.0.0

export CC=/usr/bin/gcc
export CXX=/usr/bin/g++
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
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export WANDB_MODE=offline
export PYTHONNOUSERSITE=1
export PYTHONPATH="${BIOREASON_CODE}:${BIOREASON_CODE}/venv/lib/python3.12/site-packages"

export VLLM_HOST_IP=$(hostname -I | awk '{print $1}')
echo "VLLM_HOST_IP: $VLLM_HOST_IP"

export FLASHINFER_WORKSPACE_BASE=${BIOREASON_WORK}/cache/flashinfer_jobs/${LSB_JOBID:-$$}
mkdir -p "$FLASHINFER_WORKSPACE_BASE"

CACHE_DIR=${BIOREASON_WORK}/cache
KEGG_DATA_DIR=${BIOREASON_WORK}/kegg_data/heldout_${SPLIT}

mapfile -t _CANDS < <(ls -dt ${BIOREASON_WORK}/checkpoints/sft_kegg_heldout_${SPLIT}_${MT_TAG}_lr*/ 2>/dev/null)
CKPT=""
for d in "${_CANDS[@]}"; do
    c=$(find "$d" -maxdepth 3 -name "*-latest-epoch=04-*.ckpt" 2>/dev/null | sort | tail -1)
    if [ -n "$c" ]; then CKPT=$c; break; fi
done
[ -n "$CKPT" ] || { echo "ERROR: no *-latest-epoch=04-* ckpt under checkpoints/sft_kegg_heldout_${SPLIT}_${MT_TAG}_lr*" >&2; exit 1; }
echo "Checkpoint: $CKPT"
STEP=$(basename "$CKPT" .ckpt | grep -oP 'step=?\K\d+' | tail -1)
HF_CKPT=${BIOREASON_WORK}/outputs/sft_kegg_heldout_${SPLIT}_${MT_TAG}/hf_checkpoint_latest_epoch04_step${STEP}
if [ ! -f "$HF_CKPT/dna_projection.pt" ]; then
    python bioreason/utils/save_ckpt_dna.py \
        --checkpoint_path "$CKPT" --save_dir "$HF_CKPT" \
        --text_model_name "Qwen/Qwen3-1.7B" \
        --dna_model_name "InstaDeepAI/nucleotide-transformer-v2-500m-multi-species" \
        --cache_dir "$CACHE_DIR" --max_length_text 2048 --max_length_dna 2048 \
        --lora_rank 16 --lora_alpha 32 --lora_dropout 0.05
fi

[ "$MT" = "llm" ] && MODES="textonly"
for MODE in $MODES; do
    OUTPUT_DIR=${BIOREASON_WORK}/outputs/eval_kegg_heldout_${SPLIT}_${MT_TAG}_${MODE}
    mkdir -p "$OUTPUT_DIR"
    echo "[$(date)] eval SPLIT=$SPLIT MT=$MT MODE=$MODE -> $OUTPUT_DIR"
    if [ "$MT" = "llm" ]; then ABL=(--model_type llm); else ABL=(--ablate_dna "$MODE"); fi
    python eval_kegg_dna_vllm.py \
        --ckpt_dir "$HF_CKPT" --cache_dir "$CACHE_DIR" --output_dir "$OUTPUT_DIR" \
        --text_model_name "Qwen/Qwen3-1.7B" \
        --dna_model_name "InstaDeepAI/nucleotide-transformer-v2-500m-multi-species" \
        --temperature 0 --max_new_tokens 800 --gpu_memory_utilization 0.3 \
        --truncate_dna_per_side 1024 --kegg_data_dir "$KEGG_DATA_DIR" "${ABL[@]}"
done
echo "[$(date)] done"
