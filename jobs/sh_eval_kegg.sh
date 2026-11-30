#!/bin/bash
set -eo pipefail
MT=${MT:-dna-llm}
DATA_ROOT=${BIOREASON_DATA}
[ -z "$SFT_DIR" ] && [ -n "$SFT_JOBID" ] && SFT_DIR=$(ls -d $DATA_ROOT/checkpoints_kegg/*_$SFT_JOBID 2>/dev/null | head -1)
: "${SFT_DIR:?}" "${TAG:?}" "${TEXT_MODEL:?}" "${SPLIT:?}" "${COND:?}"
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
# convert under a lock so the 5 condition jobs of one model don't race
exec 9>$DATA_ROOT/checkpoints_kegg/hf/.$TAG.lock; flock 9
if [ ! -f "$HF/.converted" ]; then
    python bioreason/utils/save_ckpt_dna.py --checkpoint_path "$CKPT" --save_dir "$HF" \
        --text_model_name "$TEXT_MODEL" --dna_model_name $DNA --cache_dir $S/cache \
        --max_length_text 2048 --max_length_dna 2048 --lora_rank 16 --lora_alpha 32 --lora_dropout 0.05
    touch "$HF/.converted"
fi
flock -u 9
TRUNC=${TRUNC:-1024}; SUF=""; PERT=$DATA_ROOT/kegg_data/perturbations
[ "$TRUNC" != 1024 ] && { SUF=_t$TRUNC; PERT=$DATA_ROOT/kegg_data/perturbations_full_window; }
DATA=$DATA_ROOT/kegg_data/$SPLIT; ABL=none
[ "$MT" = llm ] && case $COND in none|genemask) ;; *) echo "COND $COND invalid for MT=llm"; exit 1 ;; esac
case $COND in none) ;; embshuf) ABL=shuffle ;; nucshuf|swap) DATA=$PERT/$SPLIT/$COND ;; genemask) DATA=$DATA_ROOT/kegg_data/perturbations/$SPLIT/$COND ;; *) echo "bad COND $COND"; exit 1 ;; esac
OUT=${OUTROOT:-$S/outputs}/eval_kegg_${TAG}_${COND}${SUF}
mkdir -p $OUT
MTARGS=(--ablate_dna $ABL); [ "$MT" = llm ] && MTARGS=(--model_type llm)
echo "[$(date)] $TAG MT=$MT COND=$COND ckpt=$CKPT data=$DATA ablate=$ABL -> $OUT"
python eval_kegg_dna_vllm.py --ckpt_dir "$HF" --cache_dir $S/cache --output_dir $OUT \
    --text_model_name "$TEXT_MODEL" --dna_model_name $DNA \
    --temperature 0 --max_new_tokens 800 --gpu_memory_utilization 0.3 \
    --truncate_dna_per_side $TRUNC --kegg_data_dir "$DATA" "${MTARGS[@]}"
mkdir -p $DATA_ROOT/kegg_outputs && cp $OUT/*.csv $OUT/*.json $DATA_ROOT/kegg_outputs/ 2>/dev/null || true
echo "[$(date)] done"
