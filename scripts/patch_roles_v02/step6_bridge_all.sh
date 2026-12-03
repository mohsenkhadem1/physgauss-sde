#!/bin/bash
# runs step6_bridge for all six cases (resumable: finished config-seeds are skipped)
P=/home/bayespc2/vscode/guassianSDE/.venv/bin/python
for c in "low Bright" "low Bleft" "low Bcentre" "full Bright" "full Bleft" "full Bcentre"; do
  $P -m scripts.patch_roles_v02.step6_bridge $c 1F0S 1F1S 2F0S || echo "FAILED $c"
done; echo "=== bridge done $(date)"
