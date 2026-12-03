#!/bin/bash
P=/home/bayespc2/vscode/guassianSDE/.venv/bin/python
for c in "low Bright" "full Bright" "low Bcentre"; do $P -m scripts.patch_roles_v02.step6_planner $c || echo "FAILED $c"; done
