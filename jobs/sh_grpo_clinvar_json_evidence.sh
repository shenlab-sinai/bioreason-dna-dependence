#!/bin/bash

set -eo pipefail

# ---- modules ----
module load python/3.12.5
module load cuda/13.0.0
module load proxies              # internet: wandb online + HF Hub

export CC=/usr/bin/gcc
export CXX=/usr/bin/g++
export PATH=$(echo "$PATH" | tr ':' '\n' | grep -v "gcc/14" | tr '\n' ':')
export CUDA_HOME=$(dirname "$(dirname "$(which nvcc)")")
export LD_LIBRARY_PATH=$CUDA_HOME/lib64:$(python3 -c "import sysconfig; print(sysconfig.get_config_var('LIBDIR'))"):$LD_LIBRARY_PATH

source ${BIOREASON_CODE}/venv/bin/activate
export PYTHONNOUSERSITE=1
export PYTHONPATH="${BIOREASON_CODE}:${BIOREASON_CODE}/venv/lib/python3.12/site-packages"

# ---- cache dirs ----
export PIP_CACHE_DIR=${BIOREASON_WORK}/pip_cache
export TRITON_CACHE_DIR=${BIOREASON_WORK}/cache/triton
export XDG_CACHE_HOME=${BIOREASON_WORK}/cache/xdg
export HF_HOME=${BIOREASON_WORK}/cache
export HUGGINGFACE_HUB_CACHE=${BIOREASON_WORK}/cache
mkdir -p "$TRITON_CACHE_DIR" "$XDG_CACHE_HOME" "$PIP_CACHE_DIR"

# ---- online mode (wandb + any HF lookups) ----
export HF_DATASETS_OFFLINE=0
export TRANSFORMERS_OFFLINE=0
export WANDB_MODE=online
export WANDB_PROJECT=bioreason_grpo_clinvar_json_evidence

# ---- GPU / runtime ----
export CUDA_VISIBLE_DEVICES=0
export VLLM_HOST_IP=$(hostname -I | awk '{print $1}')
export VLLM_WORKER_MULTIPROC_METHOD=fork
export MASTER_PORT=$(python3 -c "import socket; s=socket.socket(); s.bind(('',0)); p=s.getsockname()[1]; s.close(); print(p)")
export HF_DATASETS_DISABLE_MULTIPROCESSING=1
export PL_CLUSTER_ENV=LightningEnvironment

# ---- per-job flashinfer workspace (an rm -rf of the shared cache breaks concurrent vLLM jobs) ----
export FLASHINFER_WORKSPACE_BASE=${BIOREASON_WORK}/cache/flashinfer_jobs/${LSB_JOBID:-$$}
mkdir -p "$FLASHINFER_WORKSPACE_BASE"

# ---- paths ----
BIOREASON_DIR=${BIOREASON_WORK}
CACHE_DIR=$BIOREASON_DIR/cache
DATASET_DIR=$BIOREASON_DIR/outputs/clinvar_labels/dna_llm_dataset_gene_holdout
SFT_CKPT=${SFT_CKPT:-$BIOREASON_DIR/outputs/sft_clinvar_json_evidence_gptoss_reasoning_delta_full_nt_1p7b/hf_checkpoint_latest_epoch04_step28854}
MAX_STEPS=${MAX_STEPS:-500}
GRAD_ACCUM=${GRAD_ACCUM:-8}
LR=${LR:-1e-5}
SAVE_STEPS=${SAVE_STEPS:-100}
RUN_TAG=${RUN_TAG:-grpo-json-evidence-gptoss-1p7b}
[ -f "$SFT_CKPT/dna_projection.pt" ] || { echo "[ERROR] no dna_projection.pt in $SFT_CKPT" >&2; exit 1; }

if [ -n "${RESUME_CKPT:-}" ]; then
    OUTPUT_DIR=$(dirname "$RESUME_CKPT")
else
    OUTPUT_DIR=$BIOREASON_DIR/outputs/grpo_clinvar_json_evidence_gptoss_${SIZE_TAG:-1p7b}_$(date +%Y%m%d_%H%M%S)${LSB_JOBID:+_j$LSB_JOBID}
fi
mkdir -p "$OUTPUT_DIR"

cd ${BIOREASON_CODE}

TRAIN_PATH=${TRAIN_PATH_OVERRIDE:-$DATASET_DIR/train_motif_evidence_json_v1.parquet}
if [ -n "${POOL_PROBE_DIRS:-}" ]; then
    TRAIN_PATH=$OUTPUT_DIR/train_pool_mixed.parquet
    [ -f "$TRAIN_PATH" ] && [ -n "${RESUME_CKPT:-}" ] || python clinvar/build_grpo_mixed_pool.py --probe_dirs $POOL_PROBE_DIRS --out "$TRAIN_PATH"
fi

echo "[$(date)] GRPO json-evidence 1.7B starting on $(hostname)"
echo "  SFT checkpoint : $SFT_CKPT"
echo "  max_steps      : $MAX_STEPS"
echo "  Output dir     : $OUTPUT_DIR"
echo "  Train path     : $TRAIN_PATH  (grad_accum $GRAD_ACCUM, lr $LR)"
echo "  Resume from    : ${RESUME_CKPT:-<none>}"
echo "  DAPO rounds    : ${DAPO_MAX_ROUNDS:-<off>}"
echo "  DNA perception : ${DNA_PERCEPTION_COEF:-<off>}"
nvidia-smi -L || true

python -u train_grpo.py \
    --text_model_name "${TEXT_MODEL:-Qwen/Qwen3-1.7B}" \
    --dna_model_name "InstaDeepAI/nucleotide-transformer-v2-500m-multi-species" \
    --cache_dir "$CACHE_DIR" \
    --sft_checkpoint "$SFT_CKPT" \
    --vllm_ckpt "$SFT_CKPT" \
    --peft_ckpt False \
    --dna_fusion_mode delta_full \
    --dataset_name "clinvar_independent" \
    --clinvar_independent_train_path "$TRAIN_PATH" \
    --clinvar_independent_val_path "$DATASET_DIR/val_motif_evidence_json_v1.parquet" \
    --max_length_text 2048 \
    --max_length_dna 2048 \
    --truncate_dna_per_side 1024 \
    --deepspeed grpo_trainer_lora_model/ds_config_stage2_no_offload.json \
    --lora_r 16 --lora_alpha 32 --lora_dropout 0 \
    --per_device_train_batch_size "${PER_DEVICE_BS:-4}" \
    --gradient_accumulation_steps "$GRAD_ACCUM" \
    --num_generations 8 \
    --gradient_checkpointing True \
    --max_steps "$MAX_STEPS" \
    --max_completion_length 768 \
    --beta 0.04 \
    --reward_funcs first_answer clean_stop think_length \
    --run_name "${RUN_TAG}-$(date +%Y%m%d)" \
    --learning_rate "$LR" \
    --logging_steps 1 \
    --temperature 1.0 \
    --top_p 0.95 \
    --top_k 20 \
    --output_dir "$OUTPUT_DIR" \
    --save_strategy steps --save_steps "$SAVE_STEPS" --save_total_limit 6 \
    --lr_scheduler_type cosine --warmup_ratio 0.03 \
    --log_completions True \
    --use_vllm True \
    --vllm_mode colocate \
    --vllm_tensor_parallel_size 1 \
    --vllm_gpu_memory_utilization 0.35 \
    --vllm_max_model_len 4096 \
    --bf16 True \
    --resume_from_checkpoint "${RESUME_CKPT:-False}" \
    ${DAPO_MAX_ROUNDS:+--dynamic_sampling True --dynamic_sampling_max_rounds $DAPO_MAX_ROUNDS} \
    ${DNA_PERCEPTION_COEF:+--dna_perception_coef $DNA_PERCEPTION_COEF}

echo "[$(date)] GRPO json-evidence 1.7B done. Output at $OUTPUT_DIR"
