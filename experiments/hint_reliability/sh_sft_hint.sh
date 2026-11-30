#!/bin/bash
set -eo pipefail
: "${ARM:?}"
module load python/3.12.5; module load cuda/13.0.0
export CC=/usr/bin/gcc CXX=/usr/bin/g++
export PATH=$(echo "$PATH" | tr ':' '\n' | grep -v "gcc/14" | tr '\n' ':')
export CUDA_HOME=$(dirname "$(dirname "$(which nvcc)")")
export LD_LIBRARY_PATH=$CUDA_HOME/lib64:$(python3 -c "import sysconfig; print(sysconfig.get_config_var('LIBDIR'))"):$LD_LIBRARY_PATH
DATA_ROOT=${BIOREASON_DATA}
VENV=$DATA_ROOT/venv_bioreason; source $VENV/bin/activate
export PYTHONNOUSERSITE=1 PYTHONPATH="${BIOREASON_CODE}:$VENV/lib/python3.12/site-packages"
B=${BIOREASON_WORK}
export TRITON_CACHE_DIR=$B/cache/triton XDG_CACHE_HOME=$B/cache/xdg HF_HOME=$B/cache HUGGINGFACE_HUB_CACHE=$B/cache
export HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=offline PL_CLUSTER_ENV=LightningEnvironment USE_TF=0 USE_TORCH=1
DD=$DATA_ROOT/hint_data
CKPT_DIR=$DATA_ROOT/checkpoints_hint/hint_${ARM}_${LSB_JOBID}; mkdir -p "$CKPT_DIR"
EXTRA=()
echo "[$(date)] hint-model SFT ARM=$ARM on $(hostname) -> $CKPT_DIR"
cd ${BIOREASON_CODE}
stdbuf -oL -eL python train_dna_qwen.py \
    --cache_dir $B/cache --wandb_project bioreason_dial \
    --text_model_name Qwen/Qwen3-1.7B \
    --dna_model_name InstaDeepAI/nucleotide-transformer-v2-500m-multi-species \
    --strategy deepspeed --max_epochs ${MAX_EPOCHS:-3} --num_gpus 1 --batch_size 1 \
    --model_type dna-llm --dataset_type clinvar_independent \
    --clinvar_independent_train_path ${TRAIN:-$DD/train_${ARM}.parquet} --clinvar_independent_val_path ${VAL:-$DD/val_${ARM}.parquet} \
    --dna_fusion_mode delta_full --max_length_dna 2048 --truncate_dna_per_side 1024 \
    --learning_rate 1e-4 --lora_rank 16 --lora_alpha 32 \
    --return_answer_in_batch --skip_test --seed 23 \
    --checkpoint_dir "$CKPT_DIR" "${EXTRA[@]}"
echo "[$(date)] hint-model SFT $ARM done"
