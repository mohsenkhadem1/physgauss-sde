"""Step 7 (derived from step6_planner): predictive of the new press INFLATED by (i) the shared discrepancy
(c^2 I + d^2 SE, unconditional), (ii) the stiffness-field prior (sE^2 J J^T diag) -- both ignored in step 6 --
and reports E[P(1F0S | y)] under the bridge prior odds, to compare with the executed probes.
Original step-6 doc:
Step 6, item 3: direct expected-Bayes-factor planner for 1F0S vs 1F1S, configuration-stratified.
For each candidate calibrated press x (bank presses), with the step-5 posterior particles of each configuration
(all seeds pooled):
    y ~ p(y | c)  (stratified: N_Y draws from each configuration's particles + observation noise),
    log p(y | c') ~= log mean_{theta in c'} p(y | theta)          (particle estimate of the predictive),
    D(x) = E_{y|1F0S}[log BF01(y)] - E_{y|1F1S}[log BF01(y)]     (symmetrised expected discrimination, nats)
The planner picks argmax D; also reports P(correct decision | each config).  Candidate responses are the
known-load responses of each particle (stiffness-field posterior shift neglected).
Usage: python -m scripts.patch_roles_v02.step6_planner AMP WORLD"""
from __future__ import annotations
import json, math, sys
import numpy as np
import torch
from scripts.patch_roles_v02 import model as M, run as R2, step4_run as S4R, step5_run as S5

N_Y = 256
import json as _j
_b = _j.loads((R2.RUNS/'step6'/'bridge'/'summary.json').read_text())
PRIOR_LOGODDS = {k: float(np.log(max(v['1F0S']['post'], 1e-6))-np.log(max(v['1F1S']['post'], 1e-6))) for k, v in _b.items()}


def main(amp, world):
    torch.set_num_threads(4); rng = np.random.default_rng(0)
    case = R2.load_case(amp, world, []); eps = R2.episodes('hidden', case, [])
    bank = M.Bank('cuda', supports=True); hyp = S4R.fit_disc4(bank, case)
    pm = S5.Step5Model(bank, eps, hyp, S4R.RUNS/'sens'/f'sens-{amp}-{world}-dense.npz')
    xs = [x for x in R2.PROBE_X if any(e['name'] == f'C{x:+.2f}' for e in pm.episodes)]
    src = S5.RUNS/'cases'/f'{amp}-{world}-hidden'; dev = pm.dev
    resp, var = {}, {}
    for c, (nF, nS) in (('1F0S', (1, 0)), ('1F1S', (1, 1))):
        th = np.concatenate([np.load(src/f'{c}-s{s}.npz')['theta'] for s in (0, 1, 2)])
        th = th[rng.choice(len(th), 2048, replace=False)]
        P, V = [], []
        for i in range(0, len(th), 32):
            with torch.no_grad():
                op = pm.operators(th[i:i+32], nF, nS, list(range(60)))
                P.append(torch.stack([op[f'd_C{x:+.2f}'] for x in xs], 1)); V.append(pm.noise_var(th[i:i+32]))
        P = torch.cat(P); V = torch.cat(V)                                                        # (N,X,24,60), (N,24,20)
        resp[c] = torch.einsum('gi,mj,bxgmk->bxijk', pm.Ut, pm.Us, P.reshape(len(th), len(xs), 24, 20, 3))
        se = torch.linalg.eigvalsh(pm.SE).clamp_min(0)                                             # same eigenbasis as pm.Us
        shared = pm.lt[:, None]*(hyp['c']**2+hyp['d']**2*se)[None]                               # (24,20)
        sE2 = torch.as_tensor(np.exp(2*th[:, -1]), dtype=torch.float64, device=dev)              # logsE (last coordinate)
        zv = torch.stack([(torch.einsum('gi,mj,gmkq->ijkq', pm.Ut, pm.Us, pm.J[f'C{x:+.2f}'][:, :60].reshape(24, 20, 3, -1))**2).sum(-1) for x in xs])  # (X,24,20,3)
        var[c] = (V[:, None, :, :, None]+shared[None, None, :, :, None]+sE2[:, None, None, None, None]*zv[None])  # (N,X,24,20,3)
    out = {}
    for ix, x in enumerate(xs):
        def logpred(y, c):          # y (Y,24,20,3) -> (Y,) log mean_theta p(y|theta)
            Pc = resp[c][:, ix]; Vc = var[c][:, ix]
            ll = torch.stack([-.5*(((yy[None]-Pc)**2/Vc).sum((1, 2, 3))+torch.log(Vc).sum((1, 2, 3))) for yy in y], 0)   # (Y,N)
            return torch.logsumexp(ll, 1)-math.log(Pc.shape[0])
        lbf = {}
        for c in ('1F0S', '1F1S'):
            j = rng.integers(0, resp[c].shape[0], N_Y)
            y = resp[c][j, ix]+var[c][j, ix].sqrt()*torch.randn(N_Y, 24, 20, 3, dtype=torch.float64, device=dev)
            l0 = torch.cat([logpred(y[k:k+16], '1F0S') for k in range(0, N_Y, 16)]); l1 = torch.cat([logpred(y[k:k+16], '1F1S') for k in range(0, N_Y, 16)])
            lbf[c] = (l0-l1).cpu().numpy()
        D = float(lbf['1F0S'].mean()-lbf['1F1S'].mean())
        lo = PRIOR_LOGODDS.get(f'{amp}-{world}', 0.0)
        post0 = 1/(1+np.exp(-(lo+lbf['1F0S'])))
        out[f'{x:+.2f}'] = dict(D=D, E_lbf_given_1F0S=float(lbf['1F0S'].mean()), E_lbf_given_1F1S=float(lbf['1F1S'].mean()),
                                p_correct_1F0S=float((lbf['1F0S'] > 0).mean()), p_correct_1F1S=float((lbf['1F1S'] < 0).mean()), E_post_1F0S_given_1F0S=float(post0.mean()))
        print(x, out[f'{x:+.2f}'], flush=True)
    best = max(out, key=lambda k: out[k]['D'])
    res = dict(candidates=out, choice=best, n_y=N_Y)
    p = R2.RUNS/'step7'/'planner'; p.mkdir(parents=True, exist_ok=True); (p/f'{amp}-{world}.json').write_text(json.dumps(res, indent=1))
    print('choice', best)


if __name__ == '__main__':
    main(*sys.argv[1:3])
