#!/bin/bash

set -eo pipefail
: "${TEXT_MODEL:?}" "${DATA:?}" "${TAG:?}"
MODE=${MODE:-none}
MAX_NEW=${MAX_NEW:-800}
echo "[$(date)] Starting on $(hostname)  TAG=$TAG MODE=$MODE DATA=$DATA"

module load python/3.12.5
module load cuda/13.0.0
export CC=/usr/bin/gcc CXX=/usr/bin/g++
export PATH=$(echo $PATH | tr ':' '\n' | grep -v "gcc/14" | tr '\n' ':' || echo "$PATH")
export CUDA_HOME=$(dirname $(dirname $(which nvcc)))
export LD_LIBRARY_PATH=$CUDA_HOME/lib64:$(python3 -c "import sysconfig; print(sysconfig.get_config_var('LIBDIR'))"):$LD_LIBRARY_PATH
export CUDA_VISIBLE_DEVICES=0
export VLLM_WORKER_MULTIPROC_METHOD=spawn

DATA_ROOT=${BIOREASON_DATA}
VENV=$DATA_ROOT/venv_bioreason
source $VENV/bin/activate
cd ${BIOREASON_CODE}

export HF_HOME=${BIOREASON_WORK}/cache
export HUGGINGFACE_HUB_CACHE=${BIOREASON_WORK}/cache
export HF_DATASETS_CACHE=${BIOREASON_WORK}/cache
export TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 WANDB_MODE=offline PYTHONNOUSERSITE=1
export PYTHONPATH="${BIOREASON_CODE}:$VENV/lib/python3.12/site-packages"
export VLLM_HOST_IP=$(hostname -I | awk '{print $1}')
export FLASHINFER_WORKSPACE_BASE=${BIOREASON_WORK}/cache/flashinfer_$LSB_JOBID

CACHE_DIR=${BIOREASON_WORK}/cache
OUT=${BIOREASON_WORK}/outputs

if [ -n "$GRPO_CKPT" ]; then
    HF_CKPT=$GRPO_CKPT/hf_converted
    if [ ! -f "$HF_CKPT/dna_projection.pt" ]; then
        : "${SFT_HF:?}"
        echo "[$(date)] converting $GRPO_CKPT -> $HF_CKPT"
        python bioreason/utils/save_grpo_ckpt.py \
            --checkpoint_path "$GRPO_CKPT" --save_dir "$HF_CKPT" \
            --text_model_name "$TEXT_MODEL" \
            --dna_model_name InstaDeepAI/nucleotide-transformer-v2-500m-multi-species \
            --cache_dir "$CACHE_DIR" --max_length_text 2048 --max_length_dna 2048 \
            --lora_rank 16 --lora_alpha 32 --lora_dropout 0.0
        for f in added_tokens.json chat_template.jinja merges.txt special_tokens_map.json tokenizer.json tokenizer_config.json vocab.json; do
            [ -f "$SFT_HF/$f" ] && cp "$SFT_HF/$f" "$HF_CKPT/$f"
        done
    fi
fi
: "${HF_CKPT:?}"
[ -f "$HF_CKPT/dna_projection.pt" ] || { echo "ERROR: no dna_projection.pt in $HF_CKPT" >&2; exit 1; }
echo "HF_CKPT=$HF_CKPT"

OUTPUT_DIR=$OUT/eval_clinvar_$TAG
mkdir -p "$OUTPUT_DIR"
python clinvar/eval_clinvar_independent_vllm.py \
    --ckpt_dir "$HF_CKPT" --cache_dir "$CACHE_DIR" --val_path "$DATA" --output_dir "$OUTPUT_DIR" \
    --text_model_name "$TEXT_MODEL" \
    --dna_model_name "InstaDeepAI/nucleotide-transformer-v2-500m-multi-species" \
    --max_length_text 1024 --max_length_dna 2048 \
    --temperature 0 --top_p 1.0 --max_new_tokens "$MAX_NEW" \
    --gpu_memory_utilization 0.4 --truncate_dna_per_side 1024 \
    --skip_vus_conflict --ablate_dna "$MODE" --dna_fusion_mode delta_full
echo "[$(date)] done -> $OUTPUT_DIR"
