"""Step 7 item 2 runner: hidden variant with Step7NLModel (commanded + hidden-press nonlinear near-field terms) and
the step-7 support prior; outputs runs/patch-roles-v02/step7/cases/{case}-hidden-nl.  The hidden time profile is the
normalised posterior-mean vertical resultant of the step-5 1F0S fit (seed 0, 64 particles), squared.
Usage: python -m scripts.patch_roles_v02.step7_nlrun --amp full --world Bleft --variant hidden --seed 0"""
import sys
import numpy as np
import torch
from scripts.patch_roles_v02 import model as M, run as R2, step4_run as S4R, step5_run as S5, step7_model as S7, step7_nlmodel as NL

a = dict(zip(sys.argv[1::2], sys.argv[2::2])); amp, world = a['--amp'], a['--world']
case = R2.load_case(amp, world, []); eps = R2.episodes('hidden', case, [])
bank = M.Bank('cuda', supports=True); hyp = S4R.fit_disc4(bank, case)
pm0 = S5.Step5Model(bank, eps, hyp, S4R.RUNS/'sens'/f'sens-{amp}-{world}-dense.npz')
th = np.load(R2.RUNS/'step5'/'cases'/f'{amp}-{world}-hidden'/'1F0S-s0.npz')['theta'][:64]
with torch.no_grad():
    op = pm0.operators(th, 1, 0, list(range(60))); _, (mu, _) = pm0.marginal(th, 1, 0, op, conditionals=True)
fy = mu.view(len(th), 1, 3, M.NH)[:, 0, 1].mean(0).cpu().numpy(); prof = (fy/np.abs(fy).max())**2
del bank, pm0; torch.cuda.empty_cache()


class Model(NL.Step7NLModel, S7.Step7Model):
    hprof = prof


S5.Step5Model = Model; S5.RUNS = R2.RUNS/'step7'
sys.argv = [sys.argv[0]]+sys.argv[1:]+['--tag=-nl']
S5.main()
