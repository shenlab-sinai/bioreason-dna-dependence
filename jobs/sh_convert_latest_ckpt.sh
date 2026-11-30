#!/bin/bash
set -eo pipefail
module load python/3.12.5 cuda/13.0.0
export CC=/usr/bin/gcc CXX=/usr/bin/g++
export LD_LIBRARY_PATH=$(dirname $(dirname $(which nvcc)))/lib64:$(python3 -c "import sysconfig; print(sysconfig.get_config_var('LIBDIR'))"):$LD_LIBRARY_PATH
source ${BIOREASON_CODE}/venv/bin/activate
cd ${BIOREASON_CODE}
export HF_HOME=${BIOREASON_WORK}/cache HUGGINGFACE_HUB_CACHE=${BIOREASON_WORK}/cache
export TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 PYTHONNOUSERSITE=1
export PYTHONPATH="$PWD:${BIOREASON_CODE}/venv/lib/python3.12/site-packages"

: "${RUN:?set RUN}" "${TEXT_MODEL:?set TEXT_MODEL}"
PARENT=$(ls -dt ${BIOREASON_WORK}/checkpoints/${RUN}_lr*/ | head -1)
CKPT=$(find "$PARENT" -name "*-latest-epoch=*.ckpt" -type d | head -1)
[ -d "$CKPT" ] || { echo "ERROR: no -latest- checkpoint under $PARENT" >&2; exit 1; }
B=$(basename "$CKPT" .ckpt)
EPOCH=$(echo "$B" | grep -oP 'epoch=\K\d+'); STEP=$(echo "$B" | grep -oP 'step=\K\d+')
[ "$EPOCH" = "04" ] || echo "WARNING: latest checkpoint is epoch $EPOCH, not 04 (training incomplete?)" >&2
SAVE=${BIOREASON_WORK}/outputs/$RUN/hf_checkpoint_latest_epoch${EPOCH}_step${STEP}
echo "[$(date)] $CKPT -> $SAVE"
[ -f "$SAVE/dna_projection.pt" ] && { echo "exists, skipping"; exit 0; }
python bioreason/utils/save_ckpt_dna.py \
    --checkpoint_path "$CKPT" --save_dir "$SAVE" \
    --text_model_name "$TEXT_MODEL" \
    --dna_model_name "InstaDeepAI/nucleotide-transformer-v2-500m-multi-species" \
    --cache_dir ${BIOREASON_WORK}/cache \
    --max_length_text 1024 --max_length_dna 2048 \
    --lora_rank 16 --lora_alpha 32 --lora_dropout 0.05 \
    --dna_fusion_mode delta_full
echo "[$(date)] done"
