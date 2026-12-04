#!/bin/bash
P=/home/bayespc2/vscode/guassianSDE/.venv/bin/python
for c in "low Bright" "low Bleft" "low Bcentre" "full Bright"; do $P -m scripts.patch_roles_v02.step7_bridge $c 1F0S 1F1S 2F0S || echo "FAILED $c"; done; echo "=== bridge done $(date)"
