#!/bin/bash
# Usage: step4_batch.sh "ARGS1" "ARGS2" ...  (sequential step4_run cases; completed cases are skipped by step4_run)
P=/home/bayespc2/vscode/guassianSDE/.venv/bin/python
for a in "$@"; do echo "=== $a $(date)"; $P -m scripts.patch_roles_v02.step4_run $a || echo "FAILED $a"; done; echo "=== batch done $(date)"
