#!/bin/bash
set -eo pipefail
: "${CKPT_GLOB:?}" "${HF:?}" "${EVALS:?}"; CKPT=$(ls -d $CKPT_GLOB 2>/dev/null | head -1); [ -n "$CKPT" ] || { echo "no ckpt for $CKPT_GLOB" >&2; exit 1; }
BASE_TM=${BASE_TM:-Qwen/Qwen3-1.7B}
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
CACHE_DIR=${BIOREASON_DATA}/hf_cache_models
export HF_HOME=$CACHE_DIR HUGGINGFACE_HUB_CACHE=$CACHE_DIR HF_DATASETS_CACHE=$CACHE_DIR
export TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 WANDB_MODE=offline PYTHONNOUSERSITE=1
export PYTHONPATH="${BIOREASON_CODE}:$VENV/lib/python3.12/site-packages"
export VLLM_HOST_IP=$(hostname -I | awk '{print $1}')
mkdir -p ${BIOREASON_DATA}/tmp_cache; export FLASHINFER_WORKSPACE_BASE=${BIOREASON_DATA}/tmp_cache/flashinfer_$LSB_JOBID
OUTROOT=$DATA_ROOT/clinvar_evals
DNA=InstaDeepAI/nucleotide-transformer-v2-500m-multi-species
echo "[$(date)] $(hostname) CKPT=$CKPT HF=$HF BASE_TM=$BASE_TM"
if [ ! -f "$HF/dna_projection.pt" ]; then
    python bioreason/utils/save_ckpt_dna.py --checkpoint_path "$CKPT" --save_dir "$HF" \
        --text_model_name "$BASE_TM" --dna_model_name $DNA --cache_dir "$CACHE_DIR" \
        --max_length_text 2048 --max_length_dna 2048 --lora_rank 16 --lora_alpha 32 --lora_dropout 0.05 \
        --dna_fusion_mode delta_full
fi
[ -f "$HF/dna_projection.pt" ] || { echo "ERROR: conversion failed, no dna_projection.pt in $HF" >&2; exit 1; }
for e in $EVALS; do
    IFS='=' read -r TAG DATA MODE <<< "$e"
    O=$OUTROOT/eval_clinvar_$TAG; mkdir -p $O
    if ls $O/*.csv >/dev/null 2>&1; then echo "[skip] $TAG has output"; continue; fi
    for pf in "$O"/partial_*.jsonl; do
        [ -f "$pf" ] || continue
        cp -p "$pf" "$pf.bak_${LSB_JOBID:-manual}"
        python3 - "$pf" <<'PYEOF'
import json, sys
p = sys.argv[1]; good = []
for line in open(p):
    s = line.strip()
    if not s: continue
    try: json.loads(s)
    except json.JSONDecodeError: break
    good.append(s)
open(p, "w").write("".join(g + "\n" for g in good))
print(f"[resume] {p}: {len(good)} valid rows kept")
PYEOF
    done
    echo "[$(date)] eval $TAG DATA=$DATA MODE=$MODE"
    python clinvar/eval_clinvar_independent_vllm.py \
        --ckpt_dir "$HF" --cache_dir "$CACHE_DIR" --val_path "$DATA" --output_dir "$O" \
        --text_model_name Qwen/Qwen3-1.7B --dna_model_name $DNA \
        --max_length_text 1024 --max_length_dna 2048 \
        --temperature 0 --top_p 1.0 --max_new_tokens 24 \
        --gpu_memory_utilization 0.4 --truncate_dna_per_side 1024 \
        --skip_vus_conflict --ablate_dna "$MODE" --dna_fusion_mode delta_full
done
echo "[$(date)] done"
