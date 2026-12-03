#!/bin/bash
# Usage: step5_sens_chain.sh AMP WORLD [AMP WORLD ...]  (skips cases whose topfine file exists)
P=/home/bayespc2/vscode/guassianSDE/.venv/bin/python
while [ $# -ge 2 ]; do
  f=runs/patch-roles-v02/step5/sens/sens-$1-$2-topfine.npz
  [ -f "$f" ] || $P -m scripts.patch_roles_v02.step5_sens "$1" "$2"
  shift 2
done
