#!/bin/bash
# Evaluate ClinVar models on the consequence-matched DNA swap 1,000-variant subset (greedy decoding).
# Env: HF      converted Hugging Face checkpoint dir (final epoch)
#      EVALS   space-separated TAG=DATA pairs (ablation mode is none; the swap is already in DATA)
set -eo pipefail
: "${HF:?}" "${EVALS:?}"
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
SCRATCH_CACHE=${BIOREASON_WORK}/cache
export HF_HOME=$CACHE_DIR HUGGINGFACE_HUB_CACHE=$CACHE_DIR HF_DATASETS_CACHE=$CACHE_DIR
export TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 WANDB_MODE=offline PYTHONNOUSERSITE=1
export PYTHONPATH="${BIOREASON_CODE}:$VENV/lib/python3.12/site-packages"
export VLLM_HOST_IP=$(hostname -I | awk '{print $1}')
export FLASHINFER_WORKSPACE_BASE=$SCRATCH_CACHE/flashinfer_${LSB_JOBID:-local}
OUTROOT=$DATA_ROOT/clinvar_evals
DNA=InstaDeepAI/nucleotide-transformer-v2-500m-multi-species
echo "[$(date)] $(hostname) HF=$HF"
if [ ! -f "$HF/dna_projection.pt" ]; then
    echo "ERROR: $HF is not a converted checkpoint (no dna_projection.pt)" >&2; exit 1
fi
for e in $EVALS; do
    IFS='=' read -r TAG DATA <<< "$e"
    O=$OUTROOT/eval_clinvar_$TAG; mkdir -p $O
    if ls $O/*.csv >/dev/null 2>&1; then echo "[skip] $TAG has output"; continue; fi
    echo "[$(date)] eval $TAG DATA=$DATA"
    python clinvar/eval_clinvar_independent_vllm.py \
        --ckpt_dir "$HF" --cache_dir "$CACHE_DIR" --val_path "$DATA" --output_dir "$O" \
        --text_model_name Qwen/Qwen3-1.7B --dna_model_name $DNA \
        --max_length_text 1024 --max_length_dna 2048 \
        --temperature 0 --top_p 1.0 --max_new_tokens 24 \
        --gpu_memory_utilization 0.4 --truncate_dna_per_side 1024 \
        --skip_vus_conflict --ablate_dna none --dna_fusion_mode delta_full
done
echo "[$(date)] done"
