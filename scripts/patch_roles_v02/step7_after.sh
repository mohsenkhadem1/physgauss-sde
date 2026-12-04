#!/bin/bash
# Usage: step7_after.sh WAIT_UNIT NEW_UNIT GPU LOG CMD...
w=$1; u=$2; g=$3; log=$4; shift 4; cd /home/bayespc2/vscode/guassianSDE
while systemctl --user is-active -q "$w"; do sleep 60; done
scripts/stem_trial_v01/run_unit.sh "$u" 24G $PWD "$log" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 CUDA_VISIBLE_DEVICES="$g" -- "$@"
