#!/bin/bash
set -eo pipefail
: "${SFT_JOBID:?}" "${TAG:?}" "${SPLIT:?}" "${MT:?}"
FUSION=${FUSION:-concat}; CONDS=${CONDS:-none nucshuf swap}; [ "$MT" = llm ] && CONDS=none
TEXT_MODEL=Qwen/Qwen3-1.7B
module load python/3.12.5
module load cuda/13.0.0
export CC=/usr/bin/gcc CXX=/usr/bin/g++
export PATH=$(echo $PATH | tr ':' '\n' | grep -v "gcc/14" | tr '\n' ':')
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
SFT_DIR=$(ls -d $DATA_ROOT/checkpoints_kegg/k2_*_$SFT_JOBID | head -1)
CKPT=$(find "$SFT_DIR" -maxdepth 3 -name "*-latest-epoch=04-*.ckpt" | sort | tail -1)
[ -n "$CKPT" ] && [ -n "$(find "$CKPT" -type f -size +0 | head -1)" ] || { echo "ERROR: no non-empty epoch-4 latest ckpt in $SFT_DIR" >&2; exit 1; }
HF=$DATA_ROOT/checkpoints_kegg/hf/k2_$TAG
if [ ! -f "$HF/.converted" ]; then
    python bioreason/utils/save_ckpt_dna.py --checkpoint_path "$CKPT" --save_dir "$HF" \
        --text_model_name "$TEXT_MODEL" --dna_model_name $DNA --cache_dir $S/cache \
        --max_length_text 2048 --max_length_dna 2048 --lora_rank 16 --lora_alpha 32 --lora_dropout 0.05 --dna_fusion_mode $FUSION
    touch "$HF/.converted"
fi
D=$DATA_ROOT/kegg_data/genemask_train/$SPLIT
for COND in $CONDS; do
    case $COND in none) DATA=$D ;; nucshuf|swap) DATA=$D/perturbations/$COND ;; *) echo "bad COND $COND"; exit 1 ;; esac
    OUT=$DATA_ROOT/kegg_gene_masked_evals/eval_kegg_genemask_${TAG}_${COND}; mkdir -p $OUT
    if [ "$MT" = llm ]; then MTARGS=(--model_type llm --max_length_text 8192); else MTARGS=(--dna_fusion_mode $FUSION --max_length_text 2048); fi
    echo "[$(date)] gene-masked $TAG MT=$MT FUSION=$FUSION COND=$COND ckpt=$CKPT data=$DATA -> $OUT"
    python eval_kegg_dna_vllm.py --ckpt_dir "$HF" --cache_dir $S/cache --output_dir $OUT \
        --text_model_name "$TEXT_MODEL" --dna_model_name $DNA \
        --temperature 0 --max_new_tokens 800 --gpu_memory_utilization 0.3 \
        --truncate_dna_per_side 0 --kegg_data_dir "$DATA" ${LIMIT:+--max_examples $LIMIT} "${MTARGS[@]}"
done
echo "[$(date)] done"
