#!/bin/bash
# ClinVar SFT of the DNA+evidence model without reasoning: DNA+evidence prompts
# (train/val_motif_evidence_json_v1.parquet), three-part DNA input (dna_fusion_mode delta_full).
#
# Called by jobs/run_sft_clinvar_json_evidence_no_reasoning_delta_full_nt.bsub.

set -eo pipefail

module load python/3.12.5
module load cuda/13.0.0
module load proxies

CUDA_DRIVER=$(python3 -c "
import ctypes, sys
try:
    lib = ctypes.CDLL('libcuda.so.1')
    v = ctypes.c_int(0)
    lib.cuDriverGetVersion(ctypes.byref(v))
    print(v.value)
except Exception as e:
    print(0)
" 2>/dev/null || echo 0)
echo "[preflight] CUDA driver version: $CUDA_DRIVER (need >= 13000)"
if [ "$CUDA_DRIVER" -lt 13000 ] 2>/dev/null; then
    echo "[preflight] Driver too old on $(hostname), requeuing job..."
    cd ${BIOREASON_CODE}
    bsub < jobs/run_sft_clinvar_json_evidence_no_reasoning_delta_full_nt.bsub
    exit 0
fi

export CC=/usr/bin/gcc
export CXX=/usr/bin/g++
export PATH=$(echo "$PATH" | tr ':' '\n' | grep -v "gcc/14" | tr '\n' ':')
export CUDA_HOME=$(dirname "$(dirname "$(which nvcc)")")
export LD_LIBRARY_PATH=$CUDA_HOME/lib64:$(python3 -c "import sysconfig; print(sysconfig.get_config_var('LIBDIR'))"):$LD_LIBRARY_PATH

source ${BIOREASON_CODE}/venv/bin/activate
export PYTHONNOUSERSITE=1
export PYTHONPATH="${BIOREASON_CODE}:${BIOREASON_CODE}/venv/lib/python3.12/site-packages"

export PIP_CACHE_DIR=${BIOREASON_WORK}/pip_cache
export TRITON_CACHE_DIR=${BIOREASON_WORK}/cache/triton
export XDG_CACHE_HOME=${BIOREASON_WORK}/cache/xdg
export HF_HOME=${BIOREASON_WORK}/cache
export HUGGINGFACE_HUB_CACHE=${BIOREASON_WORK}/cache
mkdir -p "$TRITON_CACHE_DIR" "$XDG_CACHE_HOME" "$PIP_CACHE_DIR"

export HF_DATASETS_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export WANDB_MODE=online
export WANDB_PROJECT=bioreason_clinvar_json_evidence_no_reasoning_delta_full

export PL_CLUSTER_ENV=LightningEnvironment
export USE_TF=0
export USE_TORCH=1

BIOREASON_DIR=${BIOREASON_WORK}
CACHE_DIR=$BIOREASON_DIR/cache
DATASET_DIR=$BIOREASON_DIR/outputs/clinvar_labels/dna_llm_dataset_gene_holdout
LR=${LR:-1e-4}
RANK=${RANK:-16}
ALPHA=${ALPHA:-32}
CKPT_PATH=${CKPT_PATH:-}

if [ -n "$CKPT_PATH" ]; then
    if [ ! -e "$CKPT_PATH" ]; then
        echo "[ERROR] CKPT_PATH set but not found: $CKPT_PATH"
        exit 1
    fi
    CKPT_DIR=$(dirname "$CKPT_PATH")
    RESUME_ARGS=(--ckpt_path "$CKPT_PATH")
    echo "[$(date)] Resuming from checkpoint: $CKPT_PATH"
else
    TIMESTAMP=$(date +%Y%m%d_%H%M%S)
    CKPT_DIR=$BIOREASON_DIR/checkpoints/sft_clinvar_json_evidence_no_reasoning_delta_full_nt_lr${LR}_rank${RANK}_${TIMESTAMP}
    mkdir -p "$CKPT_DIR"
    RESUME_ARGS=()
fi

echo "[$(date)] ClinVar FULL JSON-evidence (no reasoning) DELTA_FULL-FUSION NT-500M SFT starting on $(hostname)"
echo "  LR=$LR  LoRA rank=$RANK  alpha=$ALPHA  dna_fusion_mode=delta_full"
echo "  Dataset dir: $DATASET_DIR (train_motif_evidence_json_v1.parquet / val_motif_evidence_json_v1.parquet)"
echo "  Checkpoint dir: $CKPT_DIR"
nvidia-smi -L || true

cd ${BIOREASON_CODE}

stdbuf -oL -eL python train_dna_qwen.py \
    --cache_dir "$CACHE_DIR" \
    --wandb_project "$WANDB_PROJECT" \
    --text_model_name Qwen/Qwen3-1.7B \
    --dna_model_name InstaDeepAI/nucleotide-transformer-v2-500m-multi-species \
    --strategy deepspeed \
    --max_epochs 5 \
    --num_gpus 1 \
    --batch_size 1 \
    --model_type dna-llm \
    --dataset_type clinvar_independent \
    --clinvar_independent_train_path "$DATASET_DIR/train_motif_evidence_json_v1.parquet" \
    --clinvar_independent_val_path "$DATASET_DIR/val_motif_evidence_json_v1.parquet" \
    --dna_fusion_mode delta_full \
    --max_length_dna 2048 \
    --truncate_dna_per_side 1024 \
    --learning_rate "$LR" \
    --lora_rank "$RANK" \
    --lora_alpha "$ALPHA" \
    --return_answer_in_batch \
    --skip_test \
    --checkpoint_dir "$CKPT_DIR" \
    "${RESUME_ARGS[@]}"

echo "[$(date)] ClinVar FULL JSON-evidence (no reasoning) DELTA_FULL-FUSION SFT done. Checkpoint at $CKPT_DIR"
echo "  Next: find best ckpt, convert with bioreason/utils/save_ckpt_dna.py, then run"
echo "  eval_clinvar_independent_vllm.py --dna_fusion_mode delta_full --ablate_dna none/shuffle"
echo "  against test_motif_evidence_json_v1.parquet -- this is the no-reasoning control to compare"
echo "  against the reasoning delta_full numbers (none=76.13%/76.10%F1, shuffle=62.98%/61.19%F1)."
