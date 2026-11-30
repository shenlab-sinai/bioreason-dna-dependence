#!/bin/bash
set -eo pipefail
MT=${MT:-dna-llm}
DATA_ROOT=${BIOREASON_DATA}
SFT_DIR=$(ls -d $DATA_ROOT/checkpoints_kegg/*_$SFT_JOBID 2>/dev/null | head -1)
: "${SFT_DIR:?}" "${TAG:?}" "${TEXT_MODEL:?}" "${SPLIT:?}"
module load python/3.12.5
module load cuda/13.0.0
export CC=/usr/bin/gcc CXX=/usr/bin/g++
export PATH=$(echo $PATH | tr ':' '\n' | grep -v "gcc/14" | tr '\n' ':' || echo "$PATH")
export CUDA_HOME=$(dirname $(dirname $(which nvcc)))
export LD_LIBRARY_PATH=$CUDA_HOME/lib64:$(python3 -c "import sysconfig; print(sysconfig.get_config_var('LIBDIR'))"):$LD_LIBRARY_PATH
export CUDA_VISIBLE_DEVICES=0 VLLM_WORKER_MULTIPROC_METHOD=spawn
VENV=$DATA_ROOT/venv_bioreason
source $VENV/bin/activate
cd ${BIOREASON_CODE}
S=${BIOREASON_WORK}
export HF_HOME=$S/cache HUGGINGFACE_HUB_CACHE=$S/cache HF_DATASETS_CACHE=$S/cache
export TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 WANDB_MODE=offline PYTHONNOUSERSITE=1
export PYTHONPATH="${BIOREASON_CODE}:$VENV/lib/python3.12/site-packages"
export VLLM_HOST_IP=$(hostname -I | awk '{print $1}')
export FLASHINFER_WORKSPACE_BASE=$S/cache/flashinfer_jobs/$LSB_JOBID; mkdir -p $FLASHINFER_WORKSPACE_BASE
DNA=InstaDeepAI/nucleotide-transformer-v2-500m-multi-species
CKPT=$(find "$SFT_DIR" -maxdepth 3 -name "*-latest-epoch=04-*.ckpt" | sort | tail -1)
[ -n "$CKPT" ] && [ -n "$(find "$CKPT" -type f -size +0 | head -1)" ] || { echo "ERROR: no non-empty epoch-4 latest ckpt in $SFT_DIR" >&2; exit 1; }
HF=$DATA_ROOT/checkpoints_kegg/hf/$TAG
mkdir -p $DATA_ROOT/checkpoints_kegg/hf
exec 9>$DATA_ROOT/checkpoints_kegg/hf/.$TAG.lock; flock 9
if [ ! -f "$HF/.converted" ]; then
    python bioreason/utils/save_ckpt_dna.py --checkpoint_path "$CKPT" --save_dir "$HF" \
        --text_model_name "$TEXT_MODEL" --dna_model_name $DNA --cache_dir $S/cache \
        --max_length_text 2048 --max_length_dna 2048 --lora_rank 16 --lora_alpha 32 --lora_dropout 0.05
    touch "$HF/.converted"
fi
flock -u 9
OUT=$DATA_ROOT/kegg_trace_evals/$TAG
mkdir -p $OUT
COMMON=(--ckpt_dir "$HF" --cache_dir $S/cache --kegg_data_dir $DATA_ROOT/kegg_data/$SPLIT --output_dir $OUT
        --text_model_name "$TEXT_MODEL" --model_type $MT ${EXTRA_ARGS:-})
echo "[$(date)] $TAG MT=$MT ckpt=$CKPT -> $OUT"
python probe/eval_kegg_trace_interventions.py --phase gen "${COMMON[@]}"
python probe/eval_kegg_trace_interventions.py --phase score "${COMMON[@]}"
echo "[$(date)] done"
