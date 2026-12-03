"""Step 6 runner: step5_run with Step6Model (explicit press-local nonlinear near-field term); outputs under
runs/patch-roles-v02/step6/cases.  Same arguments as step5_run (default basis dense)."""
from scripts.patch_roles_v02 import run as R2, step5_run as S5, step6_model as S6
S5.Step5Model = S6.Step6Model
S5.RUNS = R2.RUNS/'step6'
if __name__ == '__main__':
    S5.main()
