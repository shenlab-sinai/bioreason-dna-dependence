#!/bin/bash
set -eo pipefail
: "${ARM:?}" "${SFT_JOBID:?}"
unset PYTHONPATH
DATA_ROOT=${BIOREASON_DATA}
CK=$(ls -d $DATA_ROOT/checkpoints_hint/hint_${ARM}_${SFT_JOBID}/*/*${EPOCH_GLOB:-latest-epoch=02}*.ckpt 2>/dev/null | head -1)
[ -n "$CK" ] && [ -s "$CK/checkpoint/mp_rank_00_model_states.pt" ] || { echo "ERROR: no ckpt for $ARM/$SFT_JOBID" >&2; exit 1; }
export CKPT=$CK
export DATA=${DATA:-$DATA_ROOT/hint_data_extra/eval_${ARM}.parquet}
export TAG=${TAG:-$ARM}
for d in "$DATA_ROOT/checkpoints_hint/hf/$TAG" "$DATA_ROOT/hint_evals/eval_$TAG"; do
  [ -e "$d" ] && [ -z "$ALLOW_EXISTING" ] && { echo "ERROR: $d exists; refusing to overwrite" >&2; exit 1; }
done
exec bash ${BIOREASON_CODE}/experiments/hint_reliability/sh_eval_hint.sh
