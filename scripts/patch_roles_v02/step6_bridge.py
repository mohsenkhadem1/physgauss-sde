"""Step 6, item 1: bridge-sampling evidence (Meng & Wong 1996, iterative optimal bridge) for the role-deciding
configurations, using the step-5 SMC particles as posterior samples and a Gaussian-mixture proposal fitted in
logit-transformed unit coordinates.  Independent estimate per seed (proposal fitted on half of that seed's particles,
bridge on the other half + N2 fresh proposal draws), so the seed-to-seed spread is an honest error check.
Writes runs/patch-roles-v02/step6/bridge/{case}.json
Usage: python -m scripts.patch_roles_v02.step6_bridge AMP WORLD [configs ...]   (configs like 1F0S 1F1S 2F0S)"""
from __future__ import annotations
import json, math, sys, time
from pathlib import Path
import numpy as np
import torch
from scipy.special import logsumexp
from scripts.patch_roles_v02 import model as M, run as R2, step4_run as S4R, step5_run as S5

OUT = R2.RUNS/'step6'/'bridge'
N2, KMIX = 16384, 8
DEFENSIVE = 0.1          # weight of a broad Gaussian (4x covariance) mixed into the proposal


def fit_gmm(X, K, rng, iters=200):
    n, d = X.shape; mu = X[rng.choice(n, K, replace=False)]; cov = np.stack([np.cov(X.T)+1e-6*np.eye(d)]*K); pi = np.full(K, 1/K)
    for _ in range(iters):
        lp = np.stack([np.log(pi[k])+gauss_logpdf(X, mu[k], cov[k]) for k in range(K)], 1)
        r = np.exp(lp-logsumexp(lp, 1, keepdims=True)); nk = r.sum(0)+1e-9
        pi = nk/n; mu = (r.T@X)/nk[:, None]
        for k in range(K):
            D = X-mu[k]; cov[k] = (r[:, k, None]*D).T@D/nk[k]+1e-4*np.eye(d)
    return pi, mu, cov


def gauss_logpdf(X, mu, cov):
    L = np.linalg.cholesky(cov); Z = np.linalg.solve(L, (X-mu).T)
    return -.5*(Z**2).sum(0)-np.log(np.diag(L)).sum()-.5*len(mu)*math.log(2*math.pi)


def gmm_logpdf(X, g):
    pi, mu, cov = g
    return logsumexp(np.stack([np.log(pi[k])+gauss_logpdf(X, mu[k], cov[k]) for k in range(len(pi))], 1), 1)


def gmm_sample(g, n, rng):
    pi, mu, cov = g; k = rng.choice(len(pi), n, p=pi)
    return np.stack([rng.multivariate_normal(mu[j], cov[j]) for j in k])


def bridge(l1, l2, q1, q2, iters=500):
    """l: log unnormalised target, q: log proposal; 1 = posterior draws, 2 = proposal draws. Returns log Z."""
    n1, n2 = len(l1), len(l2); s1, s2 = n1/(n1+n2), n2/(n1+n2)
    a1 = l1-q1; a2 = l2-q2; lz = np.median(a1)
    for _ in range(iters):
        num = logsumexp(a2-np.logaddexp(np.log(s1)+a2-lz, np.log(s2)))-math.log(n2)
        den = logsumexp(-np.logaddexp(np.log(s1)+a1-lz, np.log(s2)))-math.log(n1)
        new = num-den
        if abs(new-lz) < 1e-10: break
        lz = new
    return float(lz)


def main(amp, world, cfgs):
    torch.set_num_threads(4); OUT.mkdir(parents=True, exist_ok=True)
    case = R2.load_case(amp, world, []); eps = R2.episodes('hidden', case, [])
    bank = M.Bank('cuda', supports=True); hyp = S4R.fit_disc4(bank, case)
    pm = S5.Step5Model(bank, eps, hyp, S4R.RUNS/'sens'/f'sens-{amp}-{world}-dense.npz')
    src = S5.RUNS/'cases'/f'{amp}-{world}-hidden'; res = {}
    p = OUT/f'{amp}-{world}.json'
    if p.exists(): res = json.loads(p.read_text())
    for cname in cfgs:
        nF, nS = int(cname[0]), int(cname[2]); _, bounds = pm.layout(nF, nS); lo, w = bounds[:, 0], bounds[:, 1]-bounds[:, 0]
        logprior = -np.log(w).sum()
        for seed in (0, 1, 2):
            key = f'{cname}-s{seed}'
            if key in res: continue
            f = src/f'{cname}-s{seed}.npz'
            if not f.exists(): continue
            t0 = time.time(); z = np.load(f); th = z['theta']; ll = z['ll']; rng = np.random.default_rng(seed)
            tz = lambda t: np.log(np.clip((t-lo)/w, 1e-9, 1-1e-9))-np.log1p(-np.clip((t-lo)/w, 1e-9, 1-1e-9))
            u = np.clip((th-lo)/w, 1e-9, 1-1e-9); Z = tz(th); logJ = (np.log(w)+np.log(u)+np.log1p(-u)).sum(1)
            # leave-one-seed-out proposal: fitted on the OTHER seeds' particles; this seed's particles are the posterior draws
            others = [np.load(src/f'{cname}-s{o}.npz')['theta'] for o in (0, 1, 2) if o != seed and (src/f'{cname}-s{o}.npz').exists()]
            Zfit = tz(np.concatenate(others)) if others else Z
            gm = fit_gmm(Zfit, KMIX, rng); C0 = np.cov(Zfit.T)*4+1e-4*np.eye(Z.shape[1])
            g = (np.r_[gm[0]*(1-DEFENSIVE), DEFENSIVE], np.vstack([gm[1], Zfit.mean(0)[None]]), np.concatenate([gm[2], C0[None]]))
            post = np.arange(len(th))
            Zq = gmm_sample(g, N2, rng); uq = 1/(1+np.exp(-Zq)); thq = lo+uq*w
            llq = pm.loglik(thq, nF, nS, batch=32 if nS else 64)
            logJq = (np.log(w)+np.log(np.clip(uq, 1e-300, 1))+np.log(np.clip(1-uq, 1e-300, 1))).sum(1)
            l1 = ll[post]+logprior+logJ[post]; q1 = gmm_logpdf(Z[post], g)
            l2 = np.where(np.isfinite(llq), llq, -np.inf)+logprior+logJq; q2 = gmm_logpdf(Zq, g)
            l2 = np.where(np.isfinite(l2), l2, -1e300)
            lz = bridge(l1, l2, q1, q2)+math.lgamma(nF+1)+math.lgamma(nS+1)
            iw = l2-q2; ess = float(np.exp(2*logsumexp(iw)-logsumexp(2*iw)))
            res[key] = dict(logZ_bridge=lz, logZ_smc=float(z['logZ']), proposal_ess=ess, frac_finite=float(np.isfinite(llq).mean()), seconds=time.time()-t0)
            print(amp, world, key, res[key], flush=True)
            p.write_text(json.dumps(res, indent=1))
    return res


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2], sys.argv[3:] or ['1F0S', '1F1S', '2F0S'])
