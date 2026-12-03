"""Step 5: stiffness-field sensitivities with the 'topfine' basis = step-4 dense basis (84 RBFs) + a fine layer of
65 RBFs just under the loaded top face (13 x 5 at y = 0.62 m, widths 12/8/15 mm), to absorb press-local stiffness
errors at 30 N.  Wraps step4_sens (unchanged) with this basis; output runs/patch-roles-v02/step5/sens/sens-AMP-WORLD-topfine.npz
Usage: step5_sens.py AMP WORLD"""
import os, sys
import numpy as np
from scripts.patch_roles_v02 import step4_sens as S
TOP = (np.linspace(-0.11, 0.11, 13), np.array([0.62]), np.linspace(-0.05, 0.05, 5)); WTOP = np.array([0.012, 0.008, 0.015])


def basis(cent, dense=True):
    Pd, Cd = S.__dict__['_orig_basis'](cent, True)
    Ct = np.stack(np.meshgrid(*TOP, indexing='ij'), -1).reshape(-1, 3)
    Pt = np.exp(-.5*(((cent[:, None]-Ct[None])/WTOP)**2).sum(-1))
    return np.concatenate([Pd, Pt], 1), np.concatenate([Cd, Ct])


if __name__ == '__main__':
    amp, world = sys.argv[1:3]
    S._orig_basis = S.basis; S.basis = basis; S.OUT = S.BK.R/'runs/patch-roles-v02/step5/sens'
    S.main(amp, world, 'dense')
    os.replace(S.OUT/f'sens-{amp}-{world}-dense.npz', S.OUT/f'sens-{amp}-{world}-topfine.npz')
