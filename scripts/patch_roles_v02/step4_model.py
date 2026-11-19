"""Step 4 model: step-3 volume-force patch model with a NEAR-FIELD + SHARED-SMOOTH discrepancy.

Diagnostic (step4_meshdiag.py, truth): the structured model error sits at the markers under / next to each
press (load representation in the top 1 cm, local mesh resolution and local large-strain nonlinearity); it is
not removed by mesh refinement, by a nonlinear gravity offset or by linearisation about the gravity state.

Covariance of the 24 x 20 x 3 marker residuals of all observed episodes e (Matern-3/2 time kernel Kt, exact
time-eigen whitening; markers m; coordinates independent):
    sigma_w^2 I + Kt (x) [ blockdiag_e( a^2 I + diag(nf_e(m)^2) ) + 1 1^T (x) ( c^2 I + d^2 SE(l_s) ) ] (x) I_3
  nf_e(m)^2 = s_e^2 exp(-|x_m - p_e|^2 / l_nf^2)  around the press centre p_e of episode e:
     commanded episode: s_e = s_nf * F_e / 30 N, p_e = commanded window centre;
     hidden episode   : s_e = s_h (inferred, extra theta coordinate), p_e = nearest force-patch centre of the particle
                        (no force patch -> no near-field term).
Per particle and time eigencomponent the (n_ep*20)^2 matrix is factorised exactly (Cholesky); hidden force
amplitudes are integrated out exactly (Woodbury in amplitude space).  Hyperparameters fit on commanded episodes.
"""
from __future__ import annotations
import math
import numpy as np
import torch
from scripts.patch_roles_v02 import model as M, step3_model as S3
B = S3.B
MK = torch.float64


class Step4Model(S3.Step3ModelVol):
    def __init__(self, bank, episodes, h, hidden_nf=True):
        hh = dict(a=h['a'], b=0.0, c=h['c'], d=h['d'], len_t=h['len_t'], len_s=h['len_s'])
        super().__init__(bank, episodes, hh)
        self.h = h; self.hidden_nf = hidden_nf
        X = torch.as_tensor(B.MARKERS, dtype=MK, device=self.dev); self.Xm = X
        self.SE = torch.exp(-.5*((X[:, None]-X[None])**2).sum(-1)/h['len_s']**2)
        self.obs = [e['name'] for e in episodes if e.get('y') is not None]
        self.press = {}
        pidx_inv = {1+i: x for i, x in enumerate(M.BK.PRESS_X)}
        for e in episodes:
            ps = [(pidx_inv[l], amp) for col, l, amp in e['known'] if col == 'ramp']
            if ps:
                x, F = ps[0]; self.press[e['name']] = (torch.as_tensor([x, B.TOP, 0.0], dtype=MK, device=self.dev), F)

    # theta: [... step-3 layout ..., (log s_h if nF), logtau_y, logtau_z]  (tau scales stay the last two)
    def layout(self, nF, nS):
        names, bounds = super().layout(nF, nS)
        if nF and self.hidden_nf:
            names = names[:-2]+['logsh']+names[-2:]
            bounds = np.vstack([bounds[:-2], [[math.log(1e-5), math.log(2e-3)]], bounds[-2:]])
        return names, bounds

    def nf_var(self, name, th, nF, nS):
        """(B,20) near-field variance for episode `name`."""
        Bn = len(th)
        if name in self.press:
            p, F = self.press[name]
            d2 = ((self.Xm-p)**2).sum(-1)
            return ((self.h['s_nf']*F/30.)**2*torch.exp(-d2/self.h['len_nf']**2))[None].expand(Bn, -1)
        if nF and self.hidden_nf:
            Fp, _, _ = self.split(th, nF, nS)
            c = torch.as_tensor(M.surface_point(Fp[..., 0], Fp[..., 1])[0], dtype=MK, device=self.dev)      # (B,nF,3)
            d2 = ((self.Xm[None, None]-c[:, :, None])**2).sum(-1).min(1).values                             # (B,20)
            sh2 = torch.as_tensor(np.exp(2*th[:, -3]), dtype=MK, device=self.dev)
            return sh2[:, None]*torch.exp(-d2/self.h['len_nf']**2)
        return torch.zeros(Bn, 20, dtype=MK, device=self.dev)

    def cov_factor(self, th, nF, nS):
        """Cholesky of Sigma_{b,i} (B,24,nE*20,nE*20) in the time-eigen basis, plus per-episode near-field vars."""
        Bn = len(th); n = len(self.obs); h = self.h; dev = self.dev
        sw2 = torch.as_tensor(np.exp(2*th[:, 4]), dtype=MK, device=dev)
        Ssh = h['c']**2*torch.eye(20, dtype=MK, device=dev)+h['d']**2*self.SE
        A = torch.kron(torch.ones(n, n, dtype=MK, device=dev), Ssh)[None].repeat(Bn, 1, 1)                 # (B,20n,20n)
        nfs = {}
        for k, e in enumerate(self.obs):
            nfs[e] = self.nf_var(e, th, nF, nS)
            idx = torch.arange(20*k, 20*k+20, device=dev)
            A[:, idx, idx] += h['a']**2+nfs[e]
        Sig = sw2[:, None, None, None]*torch.eye(20*n, dtype=MK, device=dev)+self.lt[None, :, None, None]*A[:, None]
        L, info = torch.linalg.cholesky_ex(Sig)
        return L, info, nfs

    def marginal(self, th, nF, nS, op, conditionals=False):
        Bn = len(th); n = len(self.obs); dev = self.dev
        L, info, _ = self.cov_factor(th, nF, nS)                                                            # (B,24,20n,20n)
        # residuals in time-eigen basis: (B,24,n*20,3)
        R = torch.stack([(self.Y[e][None]-op['d_'+e]).reshape(Bn, 24, 20, 3) for e in self.obs], 2)          # (B,24,n,20,3)
        R = torch.einsum('gi,bgemk->biemk', self.Ut, R).reshape(Bn, 24, n*20, 3)
        Z = torch.linalg.solve_triangular(L, R, upper=False)                                                 # L^-1 r
        logdet = 2*torch.log(torch.diagonal(L, dim1=-2, dim2=-1)).sum((1, 2))*3
        ll = -.5*((Z**2).sum((1, 2, 3))+logdet+Z[0].numel()*math.log(2*math.pi))
        cond = None
        hid = [k for k, e in enumerate(self.obs) if any(x['name'] == e and x.get('hidden') for x in self.episodes)]
        if hid and nF:
            k = hid[0]; G = op['G']; nA = G.shape[-1]
            Gt = torch.einsum('gi,bgmkq->bimkq', self.Ut, G.reshape(Bn, 24, 20, 3, nA))                      # (B,24,20,3,nA)
            Gfull = torch.zeros(Bn, 24, n*20, 3, nA, dtype=MK, device=dev); Gfull[:, :, 20*k:20*k+20] = Gt
            Gfull = Gfull.permute(0, 1, 3, 2, 4).reshape(Bn, 24*3, n*20, nA)
            Lr = L.repeat_interleave(3, 1)                                                                   # (B,72,20n,20n)
            ZG = torch.linalg.solve_triangular(Lr, Gfull, upper=False)                                       # (B,72,20n,nA)
            Zr = Z.permute(0, 1, 3, 2).reshape(Bn, 72, n*20, 1)
            lam3 = self.lam3(th, op)
            P = torch.zeros(Bn, nA, nA, dtype=MK, device=dev)
            for p_ in range(nF):
                for e in range(3):
                    o = (3*p_+e)*24; P[:, o:o+24, o:o+24] = self.Minv[None]/lam3[:, e, None, None]
            P = P+torch.einsum('bsra,bsrc->bac', ZG, ZG)
            bv = torch.einsum('bsra,bsr->ba', ZG, Zr[..., 0])
            Lp, info2 = torch.linalg.cholesky_ex(P)
            z = torch.linalg.solve_triangular(Lp, bv[..., None], upper=False)[..., 0]
            ll = ll+.5*((z**2).sum(1)-nF*24*torch.log(lam3).sum(1)-3*nF*self.logdetM-2*torch.log(torch.diagonal(Lp, dim1=1, dim2=2)).sum(1))
            info = info.amax(1) | info2
            if conditionals:
                cond = (torch.cholesky_solve(bv[..., None], Lp)[..., 0], torch.cholesky_inverse(Lp))
        else:
            info = info.amax(1)
        ll = torch.where(info == 0, ll, torch.full_like(ll, -math.inf))
        return ll, cond

    def lam3(self, th, op):
        lt = np.stack([th[:, 5], th[:, -2], th[:, -1]], 1)
        return torch.as_tensor(np.exp(2*lt), dtype=MK, device=self.dev)*self.SIGMA_F**2

    def noise_var(self, th):          # planner approximation for a NEW episode (independent of observed ones)
        sw2 = torch.as_tensor(np.exp(2*th[:, 4]), dtype=MK, device=self.dev); h = self.h
        return sw2[:, None, None]+self.lt[None, :, None]*(h['a']**2+h['c']**2+h['d']**2)*torch.ones(1, 1, 20, dtype=MK, device=self.dev)

    def kriged_shared(self, th, nF, nS, op, mu, points):
        """Posterior mean of the SHARED smooth discrepancy at `points` (P,3) given the observed residuals (force at
        its conditional mean mu), averaged over the given particles -> (24,P,3)."""
        Bn = len(th); n = len(self.obs); dev = self.dev
        L, _, _ = self.cov_factor(th, nF, nS)
        R = []
        for e in self.obs:
            r = self.Y[e][None]-op['d_'+e]
            if any(x['name'] == e and x.get('hidden') for x in self.episodes) and nF:
                r = r-torch.einsum('bgrq,bq->bgr', op['G'], mu)
            R.append(r.reshape(Bn, 24, 20, 3))
        R = torch.einsum('gi,bgemk->biemk', self.Ut, torch.stack(R, 2)).reshape(Bn, 24, n*20, 3)
        alpha = torch.cholesky_solve(R, L)                                                                    # Sigma^-1 r
        P = torch.as_tensor(points, dtype=MK, device=dev)
        Kpm = self.h['d']**2*torch.exp(-.5*((P[:, None]-self.Xm[None])**2).sum(-1)/self.h['len_s']**2)        # (P,20)
        a_sum = alpha.reshape(Bn, 24, n, 20, 3).sum(2)
        krig = self.lt[None, :, None, None]*torch.einsum('pm,bimk->bipk', Kpm, a_sum)
        return torch.einsum('gi,bipk->bgpk', self.Ut, krig).mean(0)


class Step4ModelZ(Step4Model):
    """Step 4 + physical discrepancy: a smooth log-modulus perturbation field z (30 RBF coefficients, prior
    N(0, sE^2 I), log sE inferred: LAST theta coordinate) acting on the KNOWN-load part of every episode through
    sensitivities linearised at a reference material (step4_sens.py).  z is shared by all episodes and is integrated
    out exactly together with the hidden force amplitudes.  (z x hidden-force and z x support cross terms ignored.)"""
    def __init__(self, bank, episodes, h, sens_path, hidden_nf=True):
        super().__init__(bank, episodes, h, hidden_nf)
        z = np.load(sens_path); names = [str(n) for n in z['names']]
        pidx_inv = {1+i: x for i, x in enumerate(M.BK.PRESS_X)}
        self.J = {}
        for e in episodes:
            J = 0.
            for col, l, amp in e['known']:
                key = 'gravity' if col == 'step' else f'press{pidx_inv[l]:+.2f}'
                J = J+amp*z[key]
            self.J[e['name']] = torch.as_tensor(J, dtype=MK, device=self.dev)                                # (24,141,30)
        self.nz = z['gravity'].shape[-1]
        self._zmu = None

    def layout(self, nF, nS):
        names, bounds = super().layout(nF, nS)
        return names+['logsE'], np.vstack([bounds, [[math.log(0.003), math.log(0.5)]]])

    def marginal(self, th, nF, nS, op, conditionals=False):
        thc = th[:, :-1]; sE2 = torch.as_tensor(np.exp(2*th[:, -1]), dtype=MK, device=self.dev)
        Bn = len(th); n = len(self.obs); dev = self.dev; nz = self.nz
        L, info, _ = self.cov_factor(thc, nF, nS)
        R = torch.stack([(self.Y[e][None]-op['d_'+e]).reshape(Bn, 24, 20, 3) for e in self.obs], 2)
        R = torch.einsum('gi,bgemk->biemk', self.Ut, R).reshape(Bn, 24, n*20, 3)
        Z = torch.linalg.solve_triangular(L, R, upper=False)
        logdet = 2*torch.log(torch.diagonal(L, dim1=-2, dim2=-1)).sum((1, 2))*3
        ll = -.5*((Z**2).sum((1, 2, 3))+logdet+Z[0].numel()*math.log(2*math.pi))
        Lr = L.repeat_interleave(3, 1)
        # z columns (identical for all particles before whitening)
        Jt = torch.stack([torch.einsum('gi,gmkq->imkq', self.Ut, self.J[e][:, :60].reshape(24, 20, 3, nz)) for e in self.obs], 1)  # (24,n,20,3,nz)
        Jt = Jt.permute(0, 3, 1, 2, 4).reshape(72, n*20, nz)
        cols = [torch.linalg.solve_triangular(Lr, Jt[None].expand(Bn, -1, -1, -1), upper=False)]
        prior = [1/sE2[:, None].expand(-1, nz)]
        hid = [k for k, e in enumerate(self.obs) if any(x['name'] == e and x.get('hidden') for x in self.episodes)]
        nA = 0
        if hid and nF:
            k = hid[0]; G = op['G']; nA = G.shape[-1]
            Gt = torch.einsum('gi,bgmkq->bimkq', self.Ut, G.reshape(Bn, 24, 20, 3, nA))
            Gfull = torch.zeros(Bn, 24, n*20, 3, nA, dtype=MK, device=dev); Gfull[:, :, 20*k:20*k+20] = Gt
            Gfull = Gfull.permute(0, 1, 3, 2, 4).reshape(Bn, 72, n*20, nA)
            cols = [torch.linalg.solve_triangular(Lr, Gfull, upper=False)]+cols
        C = torch.cat(cols, -1); nT = C.shape[-1]
        P = torch.zeros(Bn, nT, nT, dtype=MK, device=dev)
        logdetLam = nz*torch.log(sE2)
        if nA:
            lam3 = self.lam3(thc, op)
            for p_ in range(nF):
                for e in range(3):
                    o = (3*p_+e)*24; P[:, o:o+24, o:o+24] = self.Minv[None]/lam3[:, e, None, None]
            logdetLam = logdetLam+nF*24*torch.log(lam3).sum(1)+3*nF*self.logdetM
        idx = torch.arange(nA, nT, device=dev); P[:, idx, idx] += 1/sE2[:, None]
        Zr = Z.permute(0, 1, 3, 2).reshape(Bn, 72, n*20)
        P = P+torch.einsum('bsra,bsrc->bac', C, C); bv = torch.einsum('bsra,bsr->ba', C, Zr)
        Lp, info2 = torch.linalg.cholesky_ex(P)
        zz = torch.linalg.solve_triangular(Lp, bv[..., None], upper=False)[..., 0]
        ll = ll+.5*((zz**2).sum(1)-logdetLam-2*torch.log(torch.diagonal(Lp, dim1=1, dim2=2)).sum(1))
        ll = torch.where((info.amax(1) == 0) & (info2 == 0), ll, torch.full_like(ll, -math.inf))
        cond = None
        if conditionals:
            mu = torch.cholesky_solve(bv[..., None], Lp)[..., 0]; S = torch.cholesky_inverse(Lp)
            self._zmu = mu[:, nA:]
            cond = (mu[:, :nA], S[:, :nA, :nA]) if nA else None
            lo = getattr(self, '_last_op', None)
            if lo is not None and lo['d_'+self.obs[0]].shape[0] == Bn and lo['d_'+self.obs[0]].shape[2] == 141:
                # predictions carry the posterior-mean stiffness-field correction (probe rows of observed episodes,
                # all rows of unobserved ones); observed marker rows are left untouched
                for e in self.episodes:
                    nm = e['name']; d = lo['d_'+nm]
                    if nm in self.obs:
                        d[:, :, 60:] += self.z_shift(nm, list(range(60, 141)))
                    else:
                        d += self.z_shift(nm, list(range(141)))
                self._last_op = None
        return ll, cond

    def operators(self, th, nF, nS, rows):
        out = super().operators(th, nF, nS, rows)
        self._last_op = out if len(rows) == 141 else None
        return out

    def z_shift(self, name, rows):
        """(B,24,len(rows)) response shift J_name z_mu for the last conditionals call."""
        return torch.einsum('grq,bq->bgr', self.J[name][:, rows], self._zmu)

    def kriged_shared(self, th, nF, nS, op, mu, points):
        thc = th[:, :-1]; Bn = len(th); n = len(self.obs); dev = self.dev
        L, _, _ = self.cov_factor(thc, nF, nS)
        R = []
        for e in self.obs:
            r = self.Y[e][None]-op['d_'+e]-torch.einsum('grq,bq->bgr', self.J[e][:, :60], self._zmu)
            if any(x['name'] == e and x.get('hidden') for x in self.episodes) and nF:
                r = r-torch.einsum('bgrq,bq->bgr', op['G'], mu)
            R.append(r.reshape(Bn, 24, 20, 3))
        R = torch.einsum('gi,bgemk->biemk', self.Ut, torch.stack(R, 2)).reshape(Bn, 24, n*20, 3)
        alpha = torch.cholesky_solve(R, L)
        P = torch.as_tensor(points, dtype=MK, device=dev)
        Kpm = self.h['d']**2*torch.exp(-.5*((P[:, None]-self.Xm[None])**2).sum(-1)/self.h['len_s']**2)
        krig = self.lt[None, :, None, None]*torch.einsum('pm,bimk->bipk', Kpm, alpha.reshape(Bn, 24, n, 20, 3).sum(2))
        return torch.einsum('gi,bipk->bgpk', self.Ut, krig).mean(0)


def _z_loglik(self, theta, nF, nS, batch=None):
    # smaller batches: the dense z columns + support coupling ran out of GPU memory at batch 256
    import os
    return M.PatchModel.loglik(self, theta, nF, nS, batch=batch or (int(os.environ.get("PR4_SBATCH", 64)) if nS else int(os.environ.get("PR4_FBATCH", 128))))


Step4ModelZ.loglik = _z_loglik
