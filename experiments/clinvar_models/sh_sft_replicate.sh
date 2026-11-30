#!/bin/bash
set -eo pipefail
: "${TAG:?}" "${ARM:?}"
SEED=${SEED:-23}; TEXT_MODEL=${TEXT_MODEL:-Qwen/Qwen3-1.7B}
module load python/3.12.5
module load cuda/13.0.0
CUDA_DRIVER=$(python3 -c "
import ctypes
try:
    v = ctypes.c_int(0); ctypes.CDLL('libcuda.so.1').cuDriverGetVersion(ctypes.byref(v)); print(v.value)
except Exception: print(0)" 2>/dev/null || echo 0)
echo "[preflight] CUDA driver $CUDA_DRIVER on $(hostname)"
if [ "$CUDA_DRIVER" -lt 13000 ] 2>/dev/null; then
    echo "[preflight] driver too old, requeuing"; cd "$(dirname "$0")/.."; bsub -J clinvar_$TAG < ${BIOREASON_CODE}/experiments/clinvar_models/run_sft_replicate.bsub; exit 0
fi
export CC=/usr/bin/gcc CXX=/usr/bin/g++
export PATH=$(echo "$PATH" | tr ':' '\n' | grep -v "gcc/14" | tr '\n' ':')
export CUDA_HOME=$(dirname "$(dirname "$(which nvcc)")")
export LD_LIBRARY_PATH=$CUDA_HOME/lib64:$(python3 -c "import sysconfig; print(sysconfig.get_config_var('LIBDIR'))"):$LD_LIBRARY_PATH
DATA_ROOT=${BIOREASON_DATA}
VENV=$DATA_ROOT/venv_bioreason
source $VENV/bin/activate
export PYTHONNOUSERSITE=1 PYTHONPATH="${BIOREASON_CODE}:$VENV/lib/python3.12/site-packages"
B=${BIOREASON_WORK}
HC=${BIOREASON_DATA}/hf_cache_models; mkdir -p ${BIOREASON_DATA}/tmp_cache; export TRITON_CACHE_DIR=${BIOREASON_DATA}/tmp_cache/triton XDG_CACHE_HOME=${BIOREASON_DATA}/tmp_cache/xdg HF_HOME=$HC HUGGINGFACE_HUB_CACHE=$HC
export HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=offline PL_CLUSTER_ENV=LightningEnvironment USE_TF=0 USE_TORCH=1
DS=${BIOREASON_DATA}/clinvar_data/dna_llm_dataset_gene_holdout
case $ARM in
    dna)    TR=$DS/train_minimal.parquet; VA=$DS/val_minimal.parquet ;;
    fusion) TR=$DS/train_motif_evidence_json_v1.parquet; VA=$DS/val_motif_evidence_json_v1.parquet ;;
    fusion_mismatch) MISMATCHED=$DATA_ROOT/clinvar_mismatched_evidence_data
        TR=$MISMATCHED/train_motif_evidence_json_v1_mismatch.parquet; VA=$MISMATCHED/val_motif_evidence_json_v1_mismatch.parquet ;;
    *) echo "bad ARM $ARM"; exit 1 ;;
esac
CKPT_DIR=${CKPT_ROOT:-$B/checkpoints}/clinvar_${TAG}_${LSB_JOBID}
mkdir -p "$CKPT_DIR"
EXTRA=(); [ -n "$PROJ_INIT" ] && EXTRA=(--projection_init_path "$PROJ_INIT")
echo "[$(date)] ClinVar SFT $TAG ARM=$ARM SEED=$SEED TEXT_MODEL=$TEXT_MODEL PROJ_INIT=${PROJ_INIT:-none} -> $CKPT_DIR"
cd ${BIOREASON_CODE}
stdbuf -oL -eL python train_dna_qwen.py \
    --cache_dir $HC --wandb_project bioreason_clinvar_seeds \
    --text_model_name "$TEXT_MODEL" \
    --dna_model_name InstaDeepAI/nucleotide-transformer-v2-500m-multi-species \
    --strategy deepspeed --max_epochs 5 --num_gpus 1 --batch_size 1 \
    --model_type dna-llm --dataset_type clinvar_independent \
    --clinvar_independent_train_path "$TR" --clinvar_independent_val_path "$VA" \
    --dna_fusion_mode delta_full --max_length_dna 2048 --truncate_dna_per_side 1024 \
    --learning_rate 1e-4 --lora_rank 16 --lora_alpha 32 \
    --return_answer_in_batch --skip_test --seed "$SEED" \
    --checkpoint_dir "$CKPT_DIR" "${EXTRA[@]}"
echo "[$(date)] ClinVar SFT $TAG done -> $CKPT_DIR"
