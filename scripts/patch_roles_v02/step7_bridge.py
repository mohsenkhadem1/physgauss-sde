"""Step 7 bridge evidences: step6_bridge with the step-7 support prior (Step7Model), particles from step7/cases.
Run: python -m scripts.patch_roles_v02.step7_bridge AMP WORLD [cfgs]"""
import sys
from scripts.patch_roles_v02 import run as R2, step5_run as S5, step7_model as S7, step6_bridge as B6
S5.Step5Model = S7.Step7Model; S5.RUNS = R2.RUNS/'step7'; B6.OUT = R2.RUNS/'step7'/'bridge'
if __name__ == '__main__':
    B6.main(sys.argv[1], sys.argv[2], sys.argv[3:] or ['1F0S', '1F1S', '2F0S'])
