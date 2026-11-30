#!/bin/bash
set -eo pipefail
: "${MODEL:?}" "${JOB:?}"
SPLIT=${SPLIT:-data}
DATA_ROOT=${BIOREASON_DATA}
E=${BIOREASON_ANALYSIS}/released_checkpoints
module load python/3.12.5; module load cuda/13.0.0
export CC=/usr/bin/gcc CXX=/usr/bin/g++
export PATH=$(echo $PATH | tr ':' '\n' | grep -v "gcc/14" | tr '\n' ':')
export CUDA_HOME=$(dirname $(dirname $(which nvcc)))
export LD_LIBRARY_PATH=$CUDA_HOME/lib64:$(python3 -c "import sysconfig; print(sysconfig.get_config_var('LIBDIR'))"):$LD_LIBRARY_PATH
export CUDA_VISIBLE_DEVICES=0 VLLM_WORKER_MULTIPROC_METHOD=spawn
source $DATA_ROOT/venv_bioreason/bin/activate
mkdir -p $DATA_ROOT/released_checkpoint_evals/cwd; cd $DATA_ROOT/released_checkpoint_evals/cwd  # vortex writes activations_debug.log to cwd; BioReason/ is read-only
export HF_HOME=$DATA_ROOT/hf_cache_evo2 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 PYTHONNOUSERSITE=1
export TORCHDYNAMO_DISABLE=1 BIOREASON_USE_VORTEX_PYTORCH_LINEAR=1
export PYTHONPATH="${BIOREASON_CODE}:$DATA_ROOT/venv_bioreason/lib/python3.12/site-packages:$DATA_ROOT/pylibs_evo2"
export VLLM_HOST_IP=$(hostname -I | awk '{print $1}')
S=${BIOREASON_WORK}
export FLASHINFER_WORKSPACE_BASE=$S/cache/flashinfer_jobs/$LSB_JOBID; mkdir -p $FLASHINFER_WORKSPACE_BASE
CK=$DATA_ROOT/released_checkpoints/$MODEL
O=$DATA_ROOT/released_checkpoint_evals
echo "[$(date)] MODEL=$MODEL JOB=$JOB SPLIT=$SPLIT COND=$COND host=$(hostname)"
if [ "$JOB" = eval ]; then
    : "${COND:?}"
    DATA=$DATA_ROOT/kegg_data/$SPLIT; ABL=none
    case $COND in none) ;; embshuf) ABL=shuffle ;; nucshuf|swap|genemask) DATA=$DATA_ROOT/kegg_data/perturbations/$SPLIT/$COND ;;
        *) echo "bad COND $COND"; exit 1 ;; esac
    OUT=$O/eval_${MODEL}_${SPLIT}_${COND}${MAXEX:+_smoke$MAXEX}; mkdir -p $OUT
    python $E/eval_kegg_released.py --ckpt_dir $CK --cache_dir $HF_HOME --output_dir $OUT \
        --text_model_name Qwen/Qwen3-1.7B --dna_model_name evo2_1b_base --dna_is_evo2 True \
        --dna_embedding_layer blocks.20.mlp.l3 --max_length_dna 2048 \
        --temperature 0 --max_new_tokens 800 --gpu_memory_utilization 0.3 \
        --truncate_dna_per_side 1024 --kegg_data_dir $DATA --ablate_dna $ABL ${MAXEX:+--max_examples $MAXEX}
else
    OUT=$O/trace_${MODEL}_${SPLIT}${LIMIT:+_smoke$LIMIT}; mkdir -p $OUT
    C=(--ckpt_dir $CK --cache_dir $HF_HOME --kegg_data_dir $DATA_ROOT/kegg_data/$SPLIT --output_dir $OUT
       --text_model_name Qwen/Qwen3-1.7B --gpu_mem 0.4)
    [ -n "$LIMIT" ] && C+=(--limit $LIMIT --batch_size 4)
    python $E/eval_kegg_trace_interventions_released.py --phase gen "${C[@]}"
    python $E/eval_kegg_trace_interventions_released.py --phase score "${C[@]}"
fi
echo "[$(date)] done"
