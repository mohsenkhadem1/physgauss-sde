#!/bin/bash
P=/home/bayespc2/vscode/guassianSDE/.venv/bin/python
for c in "low Bright" "full Bright" "low Bcentre"; do [ -f runs/patch-roles-v02/step7/planner/${c// /-}.json ] || $P -m scripts.patch_roles_v02.step7_planner $c || echo "FAILED planner $c"; done
[ -f runs/patch-roles-v02/step7/cases/full-Bleft-hidden-nl/result-s0.json ] || PR4_SBATCH=32 PR4_FBATCH=32 $P -m scripts.patch_roles_v02.step7_nlrun --amp full --world Bleft --variant hidden --seed 0 || echo "FAILED nl Bleft"
echo "=== chainA done $(date)"
