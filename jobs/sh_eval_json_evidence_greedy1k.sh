#!/bin/bash
set -eo pipefail
: "${RUN:?}" "${TEXT_MODEL:?}" "${MODE:?}"
echo "[$(date)] Starting on $(hostname)  RUN=$RUN TEXT_MODEL=$TEXT_MODEL MODE=$MODE"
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
SUBSET=$OUT/clinvar_labels/greedy_trace_subset/test_1k.parquet

HF_CKPT=$(ls -d $OUT/$RUN/hf_checkpoint_latest_epoch04_step* 2>/dev/null | head -1)
[ -f "$HF_CKPT/dna_projection.pt" ] || { echo "ERROR: no converted epoch-04 latest checkpoint under $OUT/$RUN" >&2; exit 1; }
echo "HF_CKPT=$HF_CKPT"
OUTPUT_DIR=$OUT/eval_${RUN#sft_}_greedy1k_${MODE}_latestckpt
mkdir -p "$OUTPUT_DIR"
python clinvar/eval_clinvar_independent_vllm.py \
    --ckpt_dir "$HF_CKPT" --cache_dir "$CACHE_DIR" --val_path "$SUBSET" --output_dir "$OUTPUT_DIR" \
    --text_model_name "$TEXT_MODEL" \
    --dna_model_name "InstaDeepAI/nucleotide-transformer-v2-500m-multi-species" \
    --max_length_text 1024 --max_length_dna 2048 \
    --temperature 0 --top_p 1.0 --max_new_tokens 800 \
    --gpu_memory_utilization 0.4 --truncate_dna_per_side 1024 \
    --skip_vus_conflict --ablate_dna "$MODE" --dna_fusion_mode delta_full
echo "[$(date)] done -> $OUTPUT_DIR"
