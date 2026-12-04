#!/bin/bash
P=/home/bayespc2/vscode/guassianSDE/.venv/bin/python
PR4_SBATCH=32 scripts/patch_roles_v02/step7_bridge_all.sh; scripts/patch_roles_v02/step7_rean_queue.sh low; scripts/patch_roles_v02/step7_rean_queue.sh full
[ -f runs/patch-roles-v02/step7/cases/full-Bcentre-hidden-nl/result-s0.json ] || PR4_SBATCH=32 PR4_FBATCH=32 $P -m scripts.patch_roles_v02.step7_nlrun --amp full --world Bcentre --variant hidden --seed 0 || echo "FAILED nl Bcentre"
echo "=== chainB done $(date)"
