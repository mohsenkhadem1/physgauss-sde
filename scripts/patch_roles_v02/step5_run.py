"""Step 5 runner (wraps step4_run; resumable: finished cases are skipped, SMC configs cached).
Changes vs step 4:
  * stiffness field basis 'topfine' (step5_sens.py) -- dense 84 + 65 fine RBFs under the top face;
  * force patches may not overlap: two force patches must satisfy |c1-c2| > h1 + h2 + 5 mm (a single press can no
    longer be split into two patches; genuinely separate forces are still allowed);
  * hidden configurations {0F0S, 1F0S, 1F1S, 2F0S} (support-only configs were >= 1000 nats behind in every step-4
    hidden run) -- seeds 0,1,2 are run and role posteriors use the seed-averaged evidence (step5_roles.py);
  * planner: J = expected D2 risk + LAMBDA * expected role-set entropy (nats) + cost; also reports the expected
    reduction of the final-force variance; probes are candidate bank presses (grid + near-MAP patches);
  * predictive calibration: variant 'calib' fits D0 only (commanded) and predicts the commanded D1 (held out);
    kappa = z_rms of that prediction scales the discrepancy part of the predictive in all runs of the case.
Usage: python -m scripts.patch_roles_v02.step5_run --amp low --world Bright --variant hidden --seed 0 [--probes x]
"""
from __future__ import annotations
import argparse, json, math, time
from pathlib import Path
import numpy as np
import torch
from scripts.patch_roles_v02 import model as M, run as R2, step3_run as S3R, step4_run as S4R, step4_model as S4

RUNS = R2.RUNS/'step5'
LAMBDA = 1.0
HID_CFGS = [(0, 0), (1, 0), (1, 1), (2, 0)]


class Step5Model(S4.Step4ModelZ):
    def ordered(self, th, nF, nS):
        ok = super().ordered(th, nF, nS)
        if nF > 1:
            F, _, _ = self.split(th, nF, nS)
            c = M.surface_point(F[..., 0], F[..., 1])[0]; h = np.exp(F[..., 2])
            for i in range(nF):
                for j in range(i+1, nF):
                    ok &= np.linalg.norm(c[:, i]-c[:, j], axis=-1) > h[:, i]+h[:, j]+0.005
        return ok


_orig_extras = R2.extras


def extras(pm, theta, nF, nS, batch=32):
    r = _orig_extras(pm, theta, nF, nS, batch=batch); r['cfg'] = np.full(len(theta), 10*nF+nS); return r


R2.extras = extras


def design(pm, w, cat, sigma_d, rng, cands, n_y=48):
    """Same pre-posterior machinery as step 3 (same particles, same risk) + expected role entropy + force variance."""
    base = S3R.design(pm, w, cat, sigma_d, rng, cands, n_y=n_y)
    d = S3R.CTX['d2']; idx = d['idx']; f = d['f']; dev = pm.dev; n = len(idx)
    cfg = cat('cfg')[idx]; codes = np.unique(cfg); onehot = torch.as_tensor(cfg[:, None] == codes[None], dtype=torch.float32, device=dev)
    rm = cat('res_mean')[idx][:, 1, -1]; rv = cat('res_var')[idx][:, 1, -1]
    rmt = torch.as_tensor(rm, dtype=torch.float32, device=dev); rvt = torch.as_tensor(rv, dtype=torch.float32, device=dev)
    def roleH(W):
        p = (W@onehot).clamp_min(1e-12); return float(-(p*p.log()).sum())
    def fvar(W):
        m = W@rmt; return float(W@(rvt+(rmt-m)**2))
    W0 = torch.full((n,), 1/n, device=dev)
    v = torch.as_tensor(cat('v')[idx], dtype=torch.float64, device=dev)
    allx = [x for x in R2.PROBE_X if any(e['name'] == f'C{x:+.2f}' for e in pm.episodes)]
    cand = cat('cand')[idx]
    rot = lambda X: torch.einsum('gi,mj,bgmk->bijk', pm.Ut, pm.Us, X.reshape(-1, 24, 20, 3))
    rows = {r['action']: r for r in base['rows']}
    rows['proceed'].update(role_entropy=roleH(W0), force_var=fvar(W0))
    rows['proceed']['J5'] = rows['proceed']['expected_risk']+LAMBDA*rows['proceed']['role_entropy']
    for x in [r['x'] for r in base['rows'] if 'x' in r]:
        P = rot(torch.as_tensor(cand[:, allx.index(x)], dtype=torch.float64, device=dev))
        j = rng.integers(0, n, n_y); z = torch.as_tensor(rng.standard_normal((n_y, 24, 20, 3)), dtype=torch.float64, device=dev)
        y = P[j]+v[j].sqrt()[..., None]*z; Hs, Fs = [], []
        for k in range(n_y):
            ll = -.5*(((y[k][None]-P)**2/v[..., None]).sum((1, 2, 3))+3*torch.log(v).sum((1, 2)))
            Wp = torch.softmax(ll, 0).float(); Hs.append(roleH(Wp)); Fs.append(fvar(Wp))
        r = rows[f'press x={x:+.2f}']; r.update(role_entropy=float(np.mean(Hs)), force_var=float(np.mean(Fs)))
        r['J5'] = r['expected_risk']+LAMBDA*r['role_entropy']+r['cost']
    best = min(rows.values(), key=lambda r: r['J5'])
    base.update(rows=list(rows.values()), decision5=best['action'], lambda_entropy=LAMBDA,
                best_force_info=min([r for r in rows.values() if 'x' in r] or [rows['proceed']], key=lambda r: r['force_var'])['action'])
    return base


R2.design = design


def episodes(variant, case, probes):
    if variant != 'calib':
        return R2.episodes(variant, case, probes)
    pidx = {x: 1+i for i, x in enumerate(M.BK.PRESS_X)}; F = case['force']; grav = ('step', 0, 1.0)
    eps = [dict(name='D0', y=case['y']['D0'], known=[grav, ('ramp', pidx[0.0], F)]),
           dict(name='D1', y=None, known=[grav, ('ramp', pidx[0.05], F)]),
           dict(name='D2', y=None, known=[grav, ('ramp', pidx[-0.07], F)])]
    for x in R2.PROBE_X:
        eps.append(dict(name=f'C{x:+.2f}', y=None, known=[grav, ('ramp', pidx[x], F)]))
    return eps


def kappa(amp, world):
    p = RUNS/'cases'/f'{amp}-{world}-calib'/'result-s0.json'
    if not p.exists():
        return 1.0, None
    d = json.loads(p.read_text())['D1_hidden']; return float(d['z_rms']), d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--amp', default='low'); ap.add_argument('--world', default='Bright'); ap.add_argument('--variant', default='hidden')
    ap.add_argument('--seed', type=int, default=0); ap.add_argument('--probes', type=float, nargs='*', default=[]); ap.add_argument('--tag', default='')
    ap.add_argument('--basis', default='dense', choices=['dense', 'topfine'])
    a = ap.parse_args(); torch.set_num_threads(4)
    name = f'{a.amp}-{a.world}-{a.variant}' + ''.join(f'-P{x:+.2f}' for x in a.probes) + ('-topfine' if a.basis == 'topfine' else '') + a.tag
    out = RUNS/'cases'/name; out.mkdir(parents=True, exist_ok=True); rp = out/f'result-s{a.seed}.json'
    if rp.exists():
        print('skip (done)', rp); return
    case = R2.load_case(a.amp, a.world, a.probes); eps = episodes(a.variant, case, a.probes)
    bank = M.Bank('cuda', supports=a.variant not in ('oracle', 'calib'))
    hyp = S4R.fit_disc4(bank, case)
    sens = RUNS/'sens'/f'sens-{a.amp}-{a.world}-topfine.npz' if a.basis == 'topfine' else S4R.RUNS/'sens'/f'sens-{a.amp}-{a.world}-dense.npz'
    pm = Step5Model(bank, eps, hyp, sens)
    k, kd = (1.0, None) if a.variant == 'calib' else kappa(a.amp, a.world)
    hyp_pred = dict(hyp, c=hyp['c']*k, d=hyp['d']*k)
    S4R.CTX['hyp'] = hyp_pred; S3R.CTX['hyp'] = dict(hyp_pred, sigma_d=math.sqrt(hyp_pred['c']**2+hyp_pred['d']**2), pred_sd=math.sqrt(hyp_pred['c']**2+hyp_pred['d']**2))
    tid = R2.data_hash(eps, 'step5-'+'-'.join(f"{hyp[q]:.6g}" for q in ('a', 'c', 'd', 'len_t', 'len_s', 's_nf', 'len_nf'))+f'-{a.basis}-noovl')
    cfgs = HID_CFGS if a.variant == 'hidden' else R2.configs(2, 'oracleK' if a.variant == 'oracleK' else 'oracle')
    t0 = time.time(); runs = {}
    for c in cfgs:
        npart, mv = S3R.BUDGET['sup' if c[1] else 'nosup']   # same budgets as step 4 (1F1S at 1024x10 was biased ~-9 nats)
        runs[c] = R2.run_config(pm, *c, seed=a.seed*1000+17*c[0]+c[1], path=out/f'{c[0]}F{c[1]}S-s{a.seed}.npz', particles=npart, moves=mv, tid=tid)
    smc = time.time()-t0; t1 = time.time()
    krig, nf = S4R.posterior_pieces(pm, runs, 2, 'oracle' if a.variant == 'calib' else a.variant, case)
    S4R.CTX['shift'] = np.zeros_like(krig); S4R.CTX['nf_sd'] = {q: v*k for q, v in nf.items()}; S4R.CTX['_d2args'] = None
    res = R2.analyze(pm, case, runs, 2, 'oracle' if a.variant == 'calib' else a.variant, 0.0, name, a.seed)
    res.update(case=name, seed=a.seed, disc=hyp, kappa=k, kappa_source=kd, configs=[f'{c[0]}F{c[1]}S' for c in cfgs],
               compute=dict(smc_seconds=smc, analysis_seconds=time.time()-t1,
                            per_config={f'{c[0]}F{c[1]}S': dict(seconds=r['seconds'], stages=r['stages'], evals=r['evals']) for c, r in runs.items()}))
    rp.write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps({q: v for q, v in res.items() if q not in ('design',)}, indent=1, default=float)[:2500]); print('decision5', res['design'].get('decision5'))


if __name__ == '__main__':
    main()
