#!/bin/bash
# Usage: step5_queue.sh "ARGS1" "ARGS2" ...   Each ARGS is a step5_run argument string; waits until the case's
# topfine sensitivity file exists, skips finished cases (step5_run does), continues past failures.
P=/home/bayespc2/vscode/guassianSDE/.venv/bin/python
for a in "$@"; do
  amp=$(echo $a | sed -E 's/.*--amp ([a-z]+).*/\1/'); w=$(echo $a | sed -E 's/.*--world ([A-Za-z]+).*/\1/')
  case "$a" in *topfine*) while [ ! -f runs/patch-roles-v02/step5/sens/sens-$amp-$w-topfine.npz ]; do sleep 60; done;; esac
  echo "=== $a $(date)"; PR4_SBATCH=32 PR4_FBATCH=32 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $P -m scripts.patch_roles_v02.step5_run $a || echo "FAILED $a"
done; echo "=== queue done $(date)"
