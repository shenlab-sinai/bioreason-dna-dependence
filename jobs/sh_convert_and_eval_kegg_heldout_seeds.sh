#!/bin/bash
set -eo pipefail
: "${SPLIT:?}" "${MT:?}" "${SIZE:?}" "${TAG:?}" "${SFT_JOBID:?}"
MODES="${MODES:-none shuffle}"
case "$SIZE" in 1p7b) TEXT_MODEL=Qwen/Qwen3-1.7B ;; 4b) TEXT_MODEL=Qwen/Qwen3-4B ;; *) echo "bad SIZE=$SIZE" >&2; exit 1 ;; esac
module load python/3.12.5
module load cuda/13.0.0
export CC=/usr/bin/gcc CXX=/usr/bin/g++
export PATH=$(echo $PATH | tr ':' '\n' | grep -v "gcc/14" | tr '\n' ':' || echo "$PATH")
export CUDA_HOME=$(dirname $(dirname $(which nvcc)))
export LD_LIBRARY_PATH=$CUDA_HOME/lib64:$(python3 -c "import sysconfig; print(sysconfig.get_config_var('LIBDIR'))"):$LD_LIBRARY_PATH
export CUDA_VISIBLE_DEVICES=0 VLLM_WORKER_MULTIPROC_METHOD=spawn
DATA_ROOT=${BIOREASON_DATA}
VENV=$DATA_ROOT/venv_bioreason
source $VENV/bin/activate
cd ${BIOREASON_CODE}
B=${BIOREASON_WORK}
export HF_HOME=$B/cache HUGGINGFACE_HUB_CACHE=$B/cache HF_DATASETS_CACHE=$B/cache
export TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 WANDB_MODE=offline PYTHONNOUSERSITE=1
export PYTHONPATH="${BIOREASON_CODE}:$VENV/lib/python3.12/site-packages"
export VLLM_HOST_IP=$(hostname -I | awk '{print $1}')
export FLASHINFER_WORKSPACE_BASE=$B/cache/flashinfer_jobs/${LSB_JOBID:-$$}
mkdir -p "$FLASHINFER_WORKSPACE_BASE"
DNA=InstaDeepAI/nucleotide-transformer-v2-500m-multi-species
CKPT=$(find $DATA_ROOT/checkpoints_kegg/kegg_valD_${TAG}_${SFT_JOBID} -maxdepth 3 -name "*-latest-epoch=04-*.ckpt" | sort | tail -1)
[ -n "$CKPT" ] || { echo "ERROR: no *-latest-epoch=04-* ckpt in checkpoints_kegg/kegg_valD_${TAG}_${SFT_JOBID}" >&2; exit 1; }
echo "Checkpoint: $CKPT"
STEP=$(basename "$CKPT" .ckpt | grep -oP 'step=?\K\d+' | tail -1)
HF_CKPT=$DATA_ROOT/kegg_replicate_evals/kegg_valD_${TAG}_${SFT_JOBID}/hf_checkpoint_latest_epoch04_step${STEP}
if [ ! -f "$HF_CKPT/dna_projection.pt" ]; then
    python bioreason/utils/save_ckpt_dna.py --checkpoint_path "$CKPT" --save_dir "$HF_CKPT" \
        --text_model_name "$TEXT_MODEL" --dna_model_name "$DNA" --cache_dir $B/cache \
        --max_length_text 2048 --max_length_dna 2048 --lora_rank 16 --lora_alpha 32 --lora_dropout 0.05
fi
[ "$MT" = "llm" ] && MODES="textonly"
for MODE in $MODES; do
    [ "$MODE" = zero ] && { echo "zero ablation is not allowed, skipping"; continue; }
    OUT=$DATA_ROOT/kegg_replicate_evals/eval_kegg_valD_${TAG}_${MODE}
    mkdir -p "$OUT"
    echo "[$(date)] eval TAG=$TAG MODE=$MODE -> $OUT"
    if [ "$MT" = "llm" ]; then ABL=(--model_type llm); else ABL=(--ablate_dna "$MODE"); fi
    python eval_kegg_dna_vllm.py --ckpt_dir "$HF_CKPT" --cache_dir $B/cache --output_dir "$OUT" \
        --text_model_name "$TEXT_MODEL" --dna_model_name "$DNA" \
        --temperature 0 --max_new_tokens 800 --gpu_memory_utilization 0.3 \
        --truncate_dna_per_side 1024 --kegg_data_dir $DATA_ROOT/kegg_data/heldout_${SPLIT} "${ABL[@]}"
done
echo "[$(date)] done"
