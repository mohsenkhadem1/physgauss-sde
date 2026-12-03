"""Step 6, item 4a: predictive scale factor from SEVERAL held-out commanded episodes.  For each amplitude x world:
fit the commanded model (0F0S, step-5 model incl. stiffness field) on ONE commanded episode and predict the other
commanded episode at the 27 probes (D0 -> D1 and D1 -> D0).  z = (truth - predictive mean)/predictive sd with the
same predictive as the hidden runs (particle spread + shared discrepancy c,d + near-field of the target press).
kappa_amp = rms(z) pooled over the 3 worlds x 2 directions.  Writes runs/patch-roles-v02/step6/calib/kappa.json
Usage: python -m scripts.patch_roles_v02.step6_calib"""
from __future__ import annotations
import json, math, sys
from pathlib import Path
import numpy as np
import torch
from scripts.patch_roles_v02 import model as M, run as R2, step4_run as S4R, step5_run as S5
sys.path.insert(0, str(R2.ROOT/'scripts/fig1_v01')); import block as B
OUT = R2.RUNS/'step6'/'calib'


def truth_probes(amp, world, ep):
    f = R2.ROOT/f'runs/fig1-v01/block/truth/{ep}-{world}.npz' if amp == 'full' else R2.RUNS/f'truth/{ep}-{world}-a0.333333.npz'
    z = np.load(f); m = B.mesh(tuple(z['cells'])); return np.einsum('pn,fnj->fpj', m.interpolation(B.PROBES).toarray(), z['U'])[1:]


def one(amp, world, fit_ep, tgt_ep, bank):
    case = R2.load_case(amp, world, []); pidx = {x: 1+i for i, x in enumerate(M.BK.PRESS_X)}; xs = dict(D0=0.0, D1=0.05); F = case['force']
    eps = [dict(name=fit_ep, y=case['y'][fit_ep], known=[('step', 0, 1.), ('ramp', pidx[xs[fit_ep]], F)]),
           dict(name=tgt_ep, y=None, known=[('step', 0, 1.), ('ramp', pidx[xs[tgt_ep]], F)])]
    hyp = S4R.fit_disc4(bank, case)
    pm = S5.Step5Model(bank, eps, hyp, S4R.RUNS/'sens'/f'sens-{amp}-{world}-dense.npz')
    out = OUT/'cases'/f'{amp}-{world}-{fit_ep}to{tgt_ep}'; out.mkdir(parents=True, exist_ok=True)
    tid = R2.data_hash(eps, 'step6-calib')
    r = R2.run_config(pm, 0, 0, seed=7, path=out/'0F0S.npz', particles=1024, moves=10, tid=tid)
    th = r['theta'][np.random.default_rng(1).choice(len(r['theta']), 256, replace=False)]; preds = []
    for i in range(0, len(th), 32):
        with torch.no_grad():
            op = pm.operators(th[i:i+32], 0, 0, list(range(141)))
            opm = dict(op); opm['d_'+fit_ep] = op['d_'+fit_ep][:, :, :60]; opm['G'] = None
            pm.marginal(th[i:i+32], 0, 0, opm, conditionals=True)                 # applies stiffness-field shift to op
            preds.append(op['d_'+tgt_ep][:, :, 60:].cpu().numpy())
    q = np.concatenate(preds); mean = q.mean(0); pvar = q.var(0)
    nf = S4R.nf_probes(hyp['s_nf']*F/30., [xs[tgt_ep], B.TOP, 0.0], hyp['len_nf'])
    dvar = np.tile(np.repeat(hyp['c']**2+hyp['d']**2+nf**2, 3), 24).reshape(24, 81)
    t = truth_probes(amp, world, tgt_ep).reshape(24, 81)
    z = (t-mean)/np.sqrt(pvar+dvar)
    rms = float(np.sqrt((((mean-t).reshape(24, 27, 3))**2).sum(-1).sum()/(25*27))*1e3)
    return dict(z_rms=float(np.sqrt((z**2).mean())), rmse_mm=rms, pred_sd_mm=float(np.sqrt((pvar+dvar).mean())*1e3))


def main():
    torch.set_num_threads(4); OUT.mkdir(parents=True, exist_ok=True); p = OUT/'kappa.json'
    res = json.loads(p.read_text()) if p.exists() else {}
    bank = M.Bank('cuda', supports=False)
    for amp in ('low', 'full'):
        for world in ('Bright', 'Bleft', 'Bcentre'):
            for a, b in (('D0', 'D1'), ('D1', 'D0')):
                k = f'{amp}-{world}-{a}to{b}'
                if k not in res:
                    res[k] = one(amp, world, a, b, bank); print(k, res[k], flush=True); p.write_text(json.dumps(res, indent=1))
        zs = [res[f'{amp}-{w}-{a}to{b}']['z_rms'] for w in ('Bright', 'Bleft', 'Bcentre') for a, b in (('D0', 'D1'), ('D1', 'D0'))]
        res[f'kappa_{amp}'] = float(np.sqrt(np.mean(np.square(zs))))
    p.write_text(json.dumps(res, indent=1)); print({k: v for k, v in res.items() if k.startswith('kappa')})


if __name__ == '__main__':
    main()
