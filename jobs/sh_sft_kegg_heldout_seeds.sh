#!/bin/bash
set -eo pipefail
: "${SPLIT:?}" "${MT:?}" "${SIZE:?}" "${TAG:?}"
SEED=${SEED:-23}
case "$MT" in dna-llm) EXTRA_ARGS=() ;; llm) EXTRA_ARGS=(--max_length_text 8192) ;; *) echo "bad MT=$MT" >&2; exit 1 ;; esac
case "$SIZE" in 1p7b) TEXT_MODEL=Qwen/Qwen3-1.7B ;; 4b) TEXT_MODEL=Qwen/Qwen3-4B ;; *) echo "bad SIZE=$SIZE" >&2; exit 1 ;; esac
module load python/3.12.5
module load cuda/13.0.0
CUDA_DRIVER=$(python3 -c "
import ctypes
try:
    v = ctypes.c_int(0); ctypes.CDLL('libcuda.so.1').cuDriverGetVersion(ctypes.byref(v)); print(v.value)
except Exception: print(0)" 2>/dev/null || echo 0)
echo "[preflight] CUDA driver $CUDA_DRIVER on $(hostname)"
if [ "$CUDA_DRIVER" -lt 13000 ] 2>/dev/null; then echo "[preflight] driver too old, exit 99 -> requeue"; exit 99; fi
export CC=/usr/bin/gcc CXX=/usr/bin/g++
export PATH=$(echo "$PATH" | tr ':' '\n' | grep -v "gcc/14" | tr '\n' ':')
export CUDA_HOME=$(dirname "$(dirname "$(which nvcc)")")
export LD_LIBRARY_PATH=$CUDA_HOME/lib64:$(python3 -c "import sysconfig; print(sysconfig.get_config_var('LIBDIR'))"):$LD_LIBRARY_PATH
DATA_ROOT=${BIOREASON_DATA}
VENV=$DATA_ROOT/venv_bioreason
source $VENV/bin/activate
export PYTHONNOUSERSITE=1 PYTHONPATH="${BIOREASON_CODE}:$VENV/lib/python3.12/site-packages"
B=${BIOREASON_WORK}
export TRITON_CACHE_DIR=$B/cache/triton XDG_CACHE_HOME=$B/cache/xdg HF_HOME=$B/cache HUGGINGFACE_HUB_CACHE=$B/cache
export HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=offline PL_CLUSTER_ENV=LightningEnvironment USE_TF=0 USE_TORCH=1
CKPT_DIR=$DATA_ROOT/checkpoints_kegg/kegg_valD_${TAG}_${LSB_JOBID}
mkdir -p "$CKPT_DIR"
echo "[$(date)] KEGG heldout SPLIT=$SPLIT MT=$MT SIZE=$SIZE SEED=$SEED -> $CKPT_DIR"
nvidia-smi -L || true
cd ${BIOREASON_CODE}
stdbuf -oL -eL python train_dna_qwen.py \
    --cache_dir $B/cache --wandb_project bioreason_kegg_heldout_seeds \
    --text_model_name "$TEXT_MODEL" \
    --dna_model_name InstaDeepAI/nucleotide-transformer-v2-500m-multi-species \
    --strategy deepspeed --max_epochs 5 --num_gpus 1 --batch_size 1 \
    --model_type "$MT" "${EXTRA_ARGS[@]}" \
    --dataset_type kegg --kegg_data_dir_local $DATA_ROOT/kegg_data/heldout_${SPLIT} \
    --merge_val_test_set --return_answer_in_batch \
    --seed "$SEED" --learning_rate 1e-4 --lora_rank 16 --lora_alpha 32 \
    --checkpoint_dir "$CKPT_DIR"
echo "[$(date)] done. ckpt $CKPT_DIR"
