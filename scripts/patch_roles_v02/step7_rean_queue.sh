#!/bin/bash
# Usage: step7_rean_queue.sh AMP  -> reanalysis of the 3 worlds x 3 seeds (skips finished results)
P=/home/bayespc2/vscode/guassianSDE/.venv/bin/python
for w in Bright Bleft Bcentre; do for s in 0 1 2; do
  [ -f runs/patch-roles-v02/step7/cases/$1-$w-hidden-rean/result-s$s.json ] || PR4_SBATCH=32 PR4_FBATCH=64 $P -m scripts.patch_roles_v02.step7_rean --amp $1 --world $w --seed $s || echo "FAILED $1 $w $s"
done; done; echo "=== rean $1 done $(date)"
