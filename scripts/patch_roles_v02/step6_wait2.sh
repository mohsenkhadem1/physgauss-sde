#!/bin/bash
# Usage: step6_wait2.sh UNIT1 UNIT2 NEW_UNIT GPU LOG CMD...  (start after both units ended)
a=$1; b=$2; u=$3; g=$4; log=$5; shift 5; cd /home/bayespc2/vscode/guassianSDE
while systemctl --user is-active -q "$a" || systemctl --user is-active -q "$b" || [ ! -f runs/patch-roles-v02/step6/calib/kappa.json ] || ! grep -q kappa_full runs/patch-roles-v02/step6/calib/kappa.json; do sleep 60; done
scripts/stem_trial_v01/run_unit.sh "$u" 24G $PWD "$log" OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 CUDA_VISIBLE_DEVICES="$g" -- "$@"
