#!/bin/bash
cd ${BIOREASON_CODE}
K=${BIOREASON_DATA}/kegg_data/perturbations
O=${BIOREASON_WORK}/outputs
A=${BIOREASON_ANALYSIS}/kegg_main
LOG=$A/jobs.tsv ARMS=$A/arms.tsv
unset PYTHONPATH
printf 'tag\tsplit\tmodel\tcond\toutdir\tpartner_csv\n' > $ARMS
ev() { # SFTID TAG TEXT_MODEL SPLIT MT MODEL_LABEL CONDS...
    local sid=$1 tag=$2 tm=$3 split=$4 mt=$5 label=$6; shift 6
    local csplit=${split#heldout_}; [ $split = data ] && csplit=released
    for c in "$@"; do
        local eid=$(bsub -J kp0e_${tag}_$c -w "done($sid)" \
            -env "all, SFT_JOBID=$sid, TAG=$tag, TEXT_MODEL=$tm, SPLIT=$split, COND=$c, MT=$mt" \
            < jobs/run_eval_kegg.bsub | grep -oP '<\K[0-9]+' | head -1)
        echo -e "$eid\teval_${tag}_$c" | tee -a $LOG
        local cc=$c; [ $c = embshuf ] && cc=shuffle; [ $mt = llm ] && [ $c = none ] && cc=textonly
        local pc=""; [ $c = swap ] && pc=$K/$split/manifest.csv
        printf '%s\t%s\t%s\t%s\t%s\t%s\n' "A_${tag}_$c" $csplit "$label" $cc $O/eval_kegg_${tag}_$c "$pc" >> $ARMS
    done
}
DNA="none embshuf nucshuf swap genemask"; TXT="none genemask"
ev 278289776 rel_dna_1p7b Qwen/Qwen3-1.7B data             dna-llm "1.7B DNA-LLM ep4 retrain" $DNA
ev 278289777 rel_dna_4b   Qwen/Qwen3-4B   data             dna-llm "4B DNA-LLM ep4 retrain"   $DNA
ev 278289778 q_dna_1p7b   Qwen/Qwen3-1.7B heldout_question dna-llm "1.7B DNA-LLM ep4 retrain" $DNA
ev 278289779 g_dna_1p7b   Qwen/Qwen3-1.7B heldout_gene     dna-llm "1.7B DNA-LLM ep4 retrain" $DNA
ev 278289780 rel_txt_1p7b Qwen/Qwen3-1.7B data             llm     "1.7B text-only ep4 retrain" $TXT
ev 278289781 q_txt_1p7b   Qwen/Qwen3-1.7B heldout_question llm     "1.7B text-only ep4 retrain" $TXT
ev 278289782 g_txt_1p7b   Qwen/Qwen3-1.7B heldout_gene     llm     "1.7B text-only ep4 retrain" $TXT
