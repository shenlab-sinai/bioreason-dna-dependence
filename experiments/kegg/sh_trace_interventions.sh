#!/bin/bash
set -eo pipefail
: "${HF:?}" "${SPLIT:?}" "${TEXT_MODEL:?}" "${NAME:?}"
DATA_ROOT=${BIOREASON_DATA}
module load python/3.12.5; module load cuda/13.0.0
export CC=/usr/bin/gcc CXX=/usr/bin/g++
export PATH=$(echo $PATH | tr ':' '\n' | grep -v "gcc/14" | tr '\n' ':')
export CUDA_HOME=$(dirname $(dirname $(which nvcc)))
export LD_LIBRARY_PATH=$CUDA_HOME/lib64:$(python3 -c "import sysconfig; print(sysconfig.get_config_var('LIBDIR'))"):$LD_LIBRARY_PATH
export CUDA_VISIBLE_DEVICES=0 VLLM_WORKER_MULTIPROC_METHOD=spawn
source $DATA_ROOT/venv_bioreason/bin/activate; cd ${BIOREASON_CODE}
S=${BIOREASON_WORK}
export HF_HOME=$S/cache HUGGINGFACE_HUB_CACHE=$S/cache HF_DATASETS_CACHE=$S/cache TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 PYTHONNOUSERSITE=1
export PYTHONPATH="${BIOREASON_CODE}:$DATA_ROOT/venv_bioreason/lib/python3.12/site-packages"
export VLLM_HOST_IP=$(hostname -I | awk '{print $1}')
export FLASHINFER_WORKSPACE_BASE=$S/cache/flashinfer_jobs/$LSB_JOBID; mkdir -p $FLASHINFER_WORKSPACE_BASE
[ -f "$HF/.converted" ] || { echo "ERROR: $HF not converted" >&2; exit 1; }
OUT=$DATA_ROOT/kegg_trace_evals/$NAME; mkdir -p $OUT
C=(--ckpt_dir $HF --cache_dir $S/cache --kegg_data_dir $DATA_ROOT/kegg_data/$SPLIT --output_dir $OUT
   --text_model_name $TEXT_MODEL --gpu_mem ${GPU_MEM:-0.5})
[ -n "$LIMIT" ] && C+=(--limit $LIMIT)
echo "[$(date)] $NAME HF=$HF SPLIT=$SPLIT -> $OUT"
python probe/eval_kegg_trace_interventions.py --phase gen "${C[@]}"
python probe/eval_kegg_trace_interventions.py --phase score "${C[@]}"
echo "[$(date)] done"
