"""Step 7 runner = step5_run with Step7Model (support prior), outputs in runs/patch-roles-v02/step7/cases.
Configurations without supports are identical to step 5 and are copied (step7_seed.py) instead of re-run."""
from scripts.patch_roles_v02 import run as R2, step5_run as S5, step7_model as S7
S5.Step5Model = S7.Step7Model
S5.RUNS = R2.RUNS/'step7'
if __name__ == '__main__':
    S5.main()
