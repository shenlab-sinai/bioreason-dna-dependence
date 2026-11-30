#!/bin/bash
set -eo pipefail
: "${SIZE:?}" "${TEXT_MODEL:?}"
MODES=${MODES:-"swap swap_stripped"}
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
export HF_HOME=${BIOREASON_WORK}/cache HUGGINGFACE_HUB_CACHE=${BIOREASON_WORK}/cache HF_DATASETS_CACHE=${BIOREASON_WORK}/cache
export TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 WANDB_MODE=offline PYTHONNOUSERSITE=1
export PYTHONPATH="${BIOREASON_CODE}:$VENV/lib/python3.12/site-packages"
export VLLM_HOST_IP=$(hostname -I | awk '{print $1}')
export FLASHINFER_WORKSPACE_BASE=${BIOREASON_WORK}/cache/flashinfer_$LSB_JOBID
OUT=${BIOREASON_WORK}/outputs
RUN=clinvar_json_evidence_gptoss_reasoning_delta_full_nt_$SIZE
HF_CKPT=$(ls -d $OUT/sft_$RUN/hf_checkpoint_latest_epoch04_step* | head -1)
G=$OUT/eval_${RUN}_greedy1k
for M in $MODES; do
    python probe/eval_clinvar_trace_interventions.py --ckpt_dir "$HF_CKPT" --cache_dir $HF_HOME \
        --subset $OUT/clinvar_labels/greedy_trace_subset/test_1k.parquet --output_dir $OUT/trace_interventions_v2_$RUN \
        --text_model_name "$TEXT_MODEL" --mode "$M" --forced_choice \
        --greedy_none_dir "${G}_none_latestckpt" --greedy_shuffle_dir "${G}_shuffle_latestckpt"
done
echo "[$(date)] done"
