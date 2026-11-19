"""Step 4 runner: step-4 near-field + shared-smooth discrepancy (step4_model), volume force patches, per-component
force scales, kriging of the shared discrepancy into the D2 / hidden-D1 probe predictions, threshold sweep for risk
calibration.  Resumable: a case whose result file exists is skipped (SMC configs are cached per config anyway).
  python -m scripts.patch_roles_v02.step4_run --amp low --world Bright --variant hidden --seed 0 [--probes x]
"""
from __future__ import annotations
import argparse, json, math, time
from pathlib import Path
import numpy as np
import torch
from scripts.joint_field_identification.continuous import SMCConfig, run_smc
from scripts.joint_field_identification.hierarchy_surface import gaussian_mixture_quantiles
from scripts.patch_roles_v02 import model as M, run as R2, step3_run as S3R, step4_model as S4
from scipy.special import logsumexp

RUNS = R2.RUNS/'step4'
DELTAS = [1.0e-4, 1.5e-4, 2.0e-4, 2.5e-4]
REL = [0.1, 0.2]
CTX = {}


def fit_disc4(bank, case):
    """(a, c, d, l_t, l_s, s_nf, l_nf) + material + sigma_w from the COMMANDED D0 + D1 episodes (0F0S), 1024 x 10."""
    p = RUNS/'disc'/f'disc4-{case["amp"]}-{case["world"]}.json'
    if p.exists():
        return json.loads(p.read_text())
    pidx = {x: 1+i for i, x in enumerate(M.BK.PRESS_X)}; xs = dict(D0=0.0, D1=0.05)
    eps_ = [dict(name=e, y=case['y'][e], known=[('step', 0, 1.0), ('ramp', pidx[xs[e]], case['force'])]) for e in ('D0', 'D1')]
    pm0 = M.PatchModel(bank, eps_); dev = pm0.dev; dt = torch.float64
    Y = torch.stack([torch.as_tensor(e['y'], dtype=dt, device=dev).reshape(24, 20, 3) for e in eps_], 1)        # (24,2,20,3)
    tk = torch.as_tensor(M.TF[1:], dtype=dt, device=dev); X = torch.as_tensor(S4.B.MARKERS, dtype=dt, device=dev)
    P = torch.as_tensor([[x, S4.B.TOP, 0.] for x in (0.0, 0.05)], dtype=dt, device=dev)
    dP = ((X[None]-P[:, None])**2).sum(-1)                                                                    # (2,20)
    _, b0 = pm0.layout(0, 0); lo, hi = math.log(3e-6), math.log(1e-3)
    bounds = np.vstack([b0, [[lo, hi]]*3, [[math.log(.01), math.log(.5)], [math.log(.02), math.log(.3)], [math.log(1e-5), math.log(3e-3)],
                                           [math.log(.01), math.log(.08)]]])
    I20 = torch.eye(20, dtype=dt, device=dev)

    def ll(th, batch=128):
        out = []
        for i in range(0, len(th), batch):
            t = th[i:i+batch]; Bn = len(t)
            with torch.no_grad():
                op = pm0.operators(t[:, :5], 0, 0, list(range(60)))
                ex = lambda k: torch.as_tensor(np.exp(t[:, k]), dtype=dt, device=dev)
                sw, a, c, d, lt_, ls_, snf, lnf = (ex(k) for k in range(4, 12))
                r = np.sqrt(3)*(tk[None, :, None]-tk[None, None, :]).abs()/lt_[:, None, None]
                et, Ut = torch.linalg.eigh((1+r)*torch.exp(-r)); et = et.clamp_min(0)
                SE = torch.exp(-.5*((X[:, None]-X[None])**2).sum(-1)[None]/ls_[:, None, None]**2)
                Ssh = c[:, None, None]**2*I20+d[:, None, None]**2*SE
                A = torch.kron(torch.ones(2, 2, dtype=dt, device=dev), torch.ones(20, 20, dtype=dt, device=dev))[None]*Ssh.repeat(1, 2, 2)
                for k, F in enumerate([case['force']]*2):
                    nf = (snf[:, None]*F/30.)**2*torch.exp(-dP[k][None]/lnf[:, None]**2)
                    idx = torch.arange(20*k, 20*k+20, device=dev); A[:, idx, idx] += a[:, None]**2+nf
                Sig = sw[:, None, None, None]**2*torch.eye(40, dtype=dt, device=dev)+et[:, :, None, None]*A[:, None]
                L, info = torch.linalg.cholesky_ex(Sig)
                Rr = torch.stack([(Y[:, k][None]-op['d_'+eps_[k]['name']].reshape(Bn, 24, 20, 3)) for k in range(2)], 2)
                Rr = torch.einsum('bgi,bgemk->biemk', Ut, Rr).reshape(Bn, 24, 40, 3)
                Z = torch.linalg.solve_triangular(L, Rr, upper=False)
                l = -.5*((Z**2).sum((1, 2, 3))+6*torch.log(torch.diagonal(L, dim1=-2, dim2=-1)).sum((1, 2))+2880*math.log(2*math.pi))
                l = torch.where(info.amax(1) == 0, l, torch.full_like(l, -math.inf))
            out.append(l.cpu().numpy())
        return np.concatenate(out)
    t0 = time.time()
    res = run_smc(ll, bounds=bounds, config=SMCConfig(particles=1024, moves=10, batch_size=1024, maximum_stages=300), seed=0,
                  target_id=f'disc4-{case["amp"]}-{case["world"]}')
    th = res.theta; q = lambda k: [float(np.exp(np.quantile(th[:, k], x))) for x in (.05, .5, .95)]
    hyp = dict(sigma_w_mm=[1e3*x for x in q(4)], a_mm=[1e3*x for x in q(5)], c_mm=[1e3*x for x in q(6)], d_mm=[1e3*x for x in q(7)],
               len_t_s=q(8), len_s_m=q(9), s_nf_mm=[1e3*x for x in q(10)], len_nf_m=q(11),
               a=q(5)[1], c=q(6)[1], d=q(7)[1], len_t=q(8)[1], len_s=q(9)[1], s_nf=q(10)[1], len_nf=q(11)[1],
               log_evidence=res.log_evidence, seconds=time.time()-t0)
    p.parent.mkdir(parents=True, exist_ok=True); p.write_text(json.dumps(hyp, indent=1)); print('disc4 fit', hyp, flush=True)
    return hyp


# ------------------------------------------------------------------ predictive pieces
def probe_disc_draws(rng, n, hyp, nf_sd):
    """(n, 24*81) draws of the TRUE-response discrepancy at the 27 probes: shared (c iid + d smooth) + near-field nf_sd (27,)."""
    Lt = np.linalg.cholesky(M.matern(M.TF[1:], hyp['len_t'])+1e-10*np.eye(24))
    Cs = hyp['c']**2*np.eye(27)+hyp['d']**2*S4.S3.se_kernel(S4.B.PROBES, hyp['len_s'])+np.diag(nf_sd**2)
    Ls = np.linalg.cholesky(Cs+1e-16*np.eye(27))
    return np.einsum('gh,pq,nhqk->ngpk', Lt, Ls, rng.standard_normal((n, 24, 27, 3))).reshape(n, -1)


def nf_probes(s, centre, len_nf):
    d2 = ((S4.B.PROBES-np.asarray(centre)[None])**2).sum(-1)
    return s*np.exp(-.5*d2/len_nf**2)


def target_metrics(w, q, var, truth, sigma_d, rng, name, n_mc=None):
    hyp = CTX['hyp']; dev = 'cuda'; tt = lambda a: torch.as_tensor(a, dtype=torch.float32, device=dev)
    key = 'D2' if name.startswith('D2') else 'D1'
    if key == 'D2' and CTX.get('_d2args') is None:
        CTX['_d2args'] = (w, q, var, truth, sigma_d, rng, name)
    nfsd = CTX['nf_sd'][key]; shift = CTX['shift'].reshape(-1)
    N = len(w); qf = q.reshape(N, -1)+shift[None]; vf = var.reshape(N, -1); tf = truth.reshape(-1)
    pvar = np.tile(np.repeat(hyp['c']**2+hyp['d']**2+nfsd**2, 3), 24)
    mean = w@qf; tot = vf+pvar[None]
    lo, hi = gaussian_mixture_quantiles(w, qf, tot); tot_var = w@(tot+(qf-mean)**2)
    rmsf = lambda e: float(np.sqrt((e.reshape(-1, 24, 27, 3)**2).sum(-1).sum((1, 2))/(25*27)).squeeze())
    rms = rmsf(mean-tf)*1e3; sig = rmsf(mean)*1e3
    idx = S3R.thin(w, rng); E = tt(probe_disc_draws(rng, S3R.N_DISC, hyp, nfsd)); Z = tt(rng.standard_normal((S3R.N_DISC, qf.shape[1])))
    Q = tt(qf[idx]); Vs = tt(np.sqrt(vf[idx])); Wn = torch.full((len(idx),), 1/len(idx), device=dev)
    mq = Wn@Q; x = Q[:, None]+Vs[:, None]*Z[None]+E[None]-mq[None, None]
    err = torch.sqrt((x**2).reshape(len(idx), S3R.N_DISC, 24, 27, 3).sum(-1).sum((2, 3))/(25*27)).cpu().numpy()*1e3      # mm
    thr = {f'{d*1e3:.2f}mm': d*1e3 for d in DELTAS}; thr.update({f'{r:.0%}rel': r*sig for r in REL})
    risks = {k: dict(delta_mm=v, risk=float((err > v).mean()), exceeded=bool(rms > v)) for k, v in thr.items()}
    if key == 'D2':
        S3R.CTX['d2'] = dict(idx=idx, E=E, Z=Z, f=S3R.risk_fn(Q, Vs, E, Z))
    r25 = risks['0.25mm']
    return dict(target=name, rmse_mm=rms, truth_rms_mm=rmsf(tf)*1e3, pred_sd_mm=float(np.sqrt(tot_var.mean())*1e3),
                cover90=float(np.mean((tf >= lo) & (tf <= hi))), z_rms=float(np.sqrt(np.mean((mean-tf)**2/tot_var))),
                delta_mm=0.25, risk=r25['risk'], exceeded=r25['exceeded'], risks=risks, kriging_shift_rms_mm=rmsf(shift)*1e3,
                pred_err_median_mm=float(np.median(err)))


R2.target_metrics = target_metrics
R2.design = S3R.design


def posterior_pieces(pm, runs, K, variant, case):
    """config posterior, kriged shared discrepancy at probes, near-field sds at probes for D2 and hidden D1."""
    orc = variant.startswith('oracle')
    lp = R2.config_logprior(K, list(runs)) if variant != 'oracle' else {(0, 0): 0.}
    lw = {c: lp[c]+runs[c]['logZ'] for c in runs}; z = logsumexp(list(lw.values())); post = {c: math.exp(v-z) for c, v in lw.items()}
    krig = np.zeros((24, 27, 3)); rng = np.random.default_rng(5)
    for c, pc in post.items():
        if pc < 1e-3: continue
        th = runs[c]['theta'][rng.choice(len(runs[c]['theta']), min(96, len(runs[c]['theta'])), replace=False)]
        with torch.no_grad():
            op = pm.operators(th, *c, list(range(60)))
            opm = dict(op); opm['G'] = op['G'] if op['G'] is not None else None
            _, cond = pm.marginal(th, *c, opm, conditionals=True)
            mu = cond[0] if cond is not None else None
            krig += pc*pm.kriged_shared(th, *c, op, mu, S4.B.PROBES).cpu().numpy()
    h = pm.h; nf = {'D2': nf_probes(h['s_nf']*case['force']/30., [-0.07, S4.B.TOP, 0.0], h['len_nf'])}
    cm = max(post, key=post.get)
    if not orc and cm[0]:
        th = runs[cm]['theta']; F, _, _ = pm.split(th, *cm)
        cent = np.median(M.surface_point(F[..., 0], F[..., 1])[0], 0)[0]
        nf['D1'] = nf_probes(float(np.exp(np.median(th[:, -3]))), cent, h['len_nf'])
    else:
        nf['D1'] = nf_probes(h['s_nf']*case['force']/30., [0.05, S4.B.TOP, 0.0], h['len_nf']) if orc else np.zeros(27)
    return krig, nf


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--amp', default='low'); ap.add_argument('--world', default='Bright'); ap.add_argument('--variant', default='hidden')
    ap.add_argument('--seed', type=int, default=0); ap.add_argument('--K', type=int, default=2)
    ap.add_argument('--probes', type=float, nargs='*', default=[]); ap.add_argument('--tag', default='')
    ap.add_argument('--no-hidden-nf', action='store_true'); ap.add_argument('--zfield', action='store_true'); ap.add_argument('--zbasis', default=''); ap.add_argument('--budget-scale', type=float, default=1.0)
    a = ap.parse_args()
    torch.set_num_threads(4)
    name = f'{a.amp}-{a.world}-{a.variant}' + ''.join(f'-P{x:+.2f}' for x in a.probes) + ('-nohnf' if a.no_hidden_nf else '') + ('-z' if a.zfield else '') + (f'-{a.zbasis}' if a.zbasis else '') + a.tag
    out = RUNS/'cases'/name; out.mkdir(parents=True, exist_ok=True)
    rp = out/f'result-s{a.seed}.json'
    if rp.exists():
        print('skip (done)', rp); return
    case = R2.load_case(a.amp, a.world, a.probes); eps = R2.episodes(a.variant, case, a.probes)
    bank = M.Bank('cuda', supports=a.variant != 'oracle')
    hyp = fit_disc4(bank, case); CTX['hyp'] = hyp; S3R.CTX['hyp'] = dict(hyp, sigma_d=math.sqrt(hyp['c']**2+hyp['d']**2), pred_sd=math.sqrt(hyp['c']**2+hyp['d']**2))
    pm = S4.Step4ModelZ(bank, eps, hyp, RUNS/'sens'/(f'sens-{a.amp}-{a.world}' + (f'-{a.zbasis}' if a.zbasis else '') + '.npz'), hidden_nf=not a.no_hidden_nf) if a.zfield else \
        S4.Step4Model(bank, eps, hyp, hidden_nf=not a.no_hidden_nf)
    tid = R2.data_hash(eps, 'step4-'+'-'.join(f"{hyp[k]:.6g}" for k in ('a', 'c', 'd', 'len_t', 'len_s', 's_nf', 'len_nf'))+str(pm.hidden_nf)+('-z' if a.zfield else '')+a.zbasis)
    t0 = time.time(); runs = {}
    for c in R2.configs(a.K, a.variant):
        npart, mv = S3R.BUDGET['sup' if c[1] else 'nosup']; npart = max(64, int(npart*a.budget_scale)); mv = max(1, int(mv*a.budget_scale))
        runs[c] = R2.run_config(pm, *c, seed=a.seed*1000+17*c[0]+c[1], path=out/f'{c[0]}F{c[1]}S-s{a.seed}.npz', particles=npart, moves=mv, tid=tid)
    smc = time.time()-t0; t1 = time.time()
    krig, nf = posterior_pieces(pm, runs, a.K, a.variant, case)
    # primary: with the stiffness field (z) the shared-discrepancy kriging is NOT applied (it degraded D2 in the
    # z gate runs, development decision); without z the kriging is applied.  The other variant is stored for D2.
    use_krig = not a.zfield
    CTX['shift'] = krig if use_krig else np.zeros_like(krig); CTX['nf_sd'] = nf; CTX['_d2args'] = None
    res = R2.analyze(pm, case, runs, a.K, a.variant, 0.0, name, a.seed)
    args = CTX.get('_d2args')
    CTX['shift'] = np.zeros_like(krig) if use_krig else krig
    res['kriging_primary'] = use_krig
    res['without_kriging' if use_krig else 'with_kriging'] = dict(D2=target_metrics(*args) if args else None)
    res.update(case=name, seed=a.seed, K=a.K, disc=hyp, compute=dict(smc_seconds=smc, analysis_seconds=time.time()-t1,
               per_config={f'{c[0]}F{c[1]}S': dict(seconds=r['seconds'], stages=r['stages'], evals=r['evals']) for c, r in runs.items()}))
    rp.write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps({k: v for k, v in res.items() if k not in ('design',)}, indent=1, default=float)[:3000])


if __name__ == '__main__':
    main()
