"""Step 4 physical discrepancy: sensitivities of the linear dynamic response to a smooth log-modulus perturbation
    log E(x) -> log E(x) + sum_j z_j phi_j(x),   phi_j = Gaussian RBFs on a 5 x 2 x 3 grid over the block (30)
linearised at a reference material theta* (posterior median of the step-3 commanded oracle run of the case):
    M dU'' + K dU = - K_j U(t)    (same Newmark recursion and dt as the model), per basis j and per known load.
Output runs/patch-roles-v02/step4/sens/sens-{amp}-{world}.npz with J[load] (24 frames, 141 rows, 30) for loads
gravity (step) and 1 N presses at every bank x (smooth ramp).
Usage: step4_sens.py AMP WORLD"""
import json, math, sys, time
from pathlib import Path
import numpy as np
from scripts.patch_roles_v02 import bank as BK, model as M
sys.path.insert(0, str(BK.R/'scripts/fig1_v01')); sys.path.insert(0, str(BK.R/'scripts/stem_trial_v01'))
import fem, block as B
OUT = BK.R/'runs/patch-roles-v02/step4/sens'
GRID = (np.linspace(-0.10, 0.10, 5), np.array([0.555, 0.605]), np.linspace(-0.04, 0.04, 3))
WIDTH = np.array([0.05, 0.035, 0.04])
DT, SAVE = 1/480, 10


DENSE = (np.linspace(-0.105, 0.105, 7), np.array([0.545, 0.58, 0.615]), np.linspace(-0.045, 0.045, 4))
WIDTH_DENSE = np.array([0.035, 0.025, 0.03])


def basis(cent, dense=False):
    C = np.stack(np.meshgrid(*(DENSE if dense else GRID), indexing='ij'), -1).reshape(-1, 3)
    return np.exp(-.5*(((cent[:, None]-C[None])/(WIDTH_DENSE if dense else WIDTH))**2).sum(-1)), C


def ref_material(amp, world):
    z = np.load(BK.R/f'runs/patch-roles-v02/step3/cases/{amp}-{world}-oracle-vol/0F0S-s0.npz'); th = z['theta']
    mi = M.PatchModel.material_index(th); vals, cnt = np.unique(mi, return_counts=True); mat = BK.materials()[int(vals[np.argmax(cnt)])]
    return mat, float(np.exp(np.median(th[:, 0])))


def main(amp, world, variant=''):
    dense = variant == 'dense'
    OUT.mkdir(parents=True, exist_ok=True); t0 = time.time()
    (xc, k, nu), E = ref_material(amp, world)
    G = BK.Geometry(); m = G.m; fr = m.free
    Eel = B.modulus(m, xc, contrast=k, e_soft=E)
    model = fem.Elastic(m, Eel, nu, B.RHO); K = model.linear_K().tocsr(); Mm = model.M.tocsr()
    Phi, C = basis(m.element_centroids(), dense)
    Kj = []
    for j in range(Phi.shape[1]):
        mj = fem.Elastic(m, Eel*Phi[:, j], nu, B.RHO); Kj.append(mj.linear_K().tocsr()[fr][:, fr])
    Kf = K[fr][:, fr]; Mf = Mm[fr][:, fr]; c0 = 4/DT**2; fac = fem._factor(Kf+c0*Mf); facM = fem._factor(Mf)
    Hrow = np.zeros((G.nrow, 3*m.n))
    for q in range(len(G.points)):
        for d in range(3): Hrow[3*q+d, d::3] = G.H[q]
    Hf = Hrow[:, fr]
    inp = M.time_inputs()
    loads = [('gravity', G.g[fr], inp[:, M.COL_STEP])]+[(f'press{x:+.2f}', BK.press_load(m, x)[fr], inp[:, M.COL_RAMP]) for x in BK.PRESS_X]
    out = {}
    nz = Phi.shape[1]
    for name, f, hist in loads:
        n = len(fr); u = np.zeros(n); v = np.zeros(n); a = facM(f*hist[0])
        du = np.zeros((n, nz)); dv = np.zeros_like(du); da = np.zeros_like(du)          # d u / d z_j, u(0)=0 -> da(0)=0
        frames = []
        for s in range(1, len(hist)):
            pc = c0*u+4/DT*v+a; x = fac(f*hist[s]+Mf@pc); an = c0*x-pc; v = v+DT/2*(a+an); a = an; u = x
            rhs = -np.stack([Kj[j]@u for j in range(nz)], 1)
            pcd = c0*du+4/DT*dv+da; xd = fac(rhs+Mf@pcd); adn = c0*xd-pcd; dv = dv+DT/2*(da+adn); da = adn; du = xd
            if s % SAVE == 0: frames.append(Hf@du)
        out[name] = np.stack(frames)                                                    # (24,141,30)
        print(name, f'{time.time()-t0:.0f}s', flush=True)
    np.savez(OUT/f'sens-{amp}-{world}{"-dense" if dense else ""}.npz', centres=C, width=WIDTH_DENSE if dense else WIDTH, ref=np.array([np.nan if xc is None else xc, k, nu, E]),
             names=np.array([n for n, _, _ in loads]), **{n: out[n] for n in out})
    print('done', amp, world, f'{time.time()-t0:.0f}s')


if __name__ == '__main__':
    main(*sys.argv[1:4])
