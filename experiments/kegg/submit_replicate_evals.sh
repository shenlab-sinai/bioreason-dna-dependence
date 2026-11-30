#!/bin/bash
cd ${BIOREASON_CODE}
LOG=${BIOREASON_ANALYSIS}/kegg_replicates/jobs.tsv
unset PYTHONPATH
sub() { # split mt size seed
    local split=$1 mt=$2 size=$3 seed=$4
    local arm=dna; [ $mt = llm ] && arm=textonly
    local tag=${split}_${arm}_${size}_s${seed} gm=40G; [ $size = 4b ] && gm=75G
    local sid=$(bsub -J kvD_$tag -gpu "num=1:mode=exclusive_process:gmem=$gm" \
        -env "all, SPLIT=$split, MT=$mt, SIZE=$size, SEED=$seed, TAG=$tag" < jobs/run_sft_kegg_heldout_seeds.bsub | grep -oP '<\K[0-9]+' | head -1)
    echo -e "$sid\tsft_$tag" | tee -a $LOG
    local eid=$(bsub -J kvDe_$tag -w "done($sid)" \
        -env "all, SPLIT=$split, MT=$mt, SIZE=$size, TAG=$tag, SFT_JOBID=$sid" < jobs/run_convert_and_eval_kegg_heldout_seeds.bsub | grep -oP '<\K[0-9]+' | head -1)
    echo -e "$eid\teval_$tag" | tee -a $LOG
}
for split in question gene; do
  for mt in dna-llm llm; do
    sub $split $mt 1p7b 24
    sub $split $mt 1p7b 25
    sub $split $mt 4b 23
  done
done
