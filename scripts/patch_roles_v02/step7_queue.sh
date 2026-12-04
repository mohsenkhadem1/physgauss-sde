#!/bin/bash
# Usage: step7_queue.sh "ARGS1" ...   (step7_run cases; finished cases skipped)
P=/home/bayespc2/vscode/guassianSDE/.venv/bin/python
for a in "$@"; do echo "=== $a $(date)"; PR4_SBATCH=64 PR4_FBATCH=64 $P -m scripts.patch_roles_v02.step7_run $a || echo "FAILED $a"; done; echo "=== queue done $(date)"
