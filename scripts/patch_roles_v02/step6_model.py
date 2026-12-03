"""Step 6 model: step-5 model + an explicit press-local NONLINEAR near-field term for every observed episode whose
press is commanded:
    delta_e(t, m) = (F_e(t)/30 N)^2 * sum_j beta_{e,j} phi_j(x_m - p_e),  beta ~ N(0, s_nl^2 I) per direction,
phi_j = 9 Gaussian bumps (3 x 3 offsets of 0/+-25 mm in the face plane around the press centre p_e, width 20 mm),
3 directions -> 27 columns per episode, integrated out exactly together with the force amplitudes and the
stiffness field (log s_nl inferred: last theta coordinate; log sE is now the second-to-last).
The quadratic-in-load time profile is the leading term of the large-strain response under the press."""
from __future__ import annotations
import math
import numpy as np
import torch
from scripts.patch_roles_v02 import model as M, step4_model as S4, step5_run as S5
B = S4.B; MK = torch.float64
OFFS = [-0.025, 0.0, 0.025]; WNL = 0.020


class Step6Model(S5.Step5Model):
    def __init__(self, bank, episodes, h, sens_path, hidden_nf=True):
        super().__init__(bank, episodes, h, sens_path, hidden_nf)
        ramp = .5*(1-np.cos(np.pi*np.clip(M.TF[1:]/M.RAMP, 0, 1)))
        X = B.MARKERS; cols = []
        for k, e in enumerate(self.obs):
            if e not in self.press: continue
            p, F = self.press[e]; p = p.cpu().numpy()
            prof = (F*ramp/30.)**2
            for dx in OFFS:
                for dz in OFFS:
                    c = p+np.array([dx, 0, dz]); phi = np.exp(-.5*((X-c)**2).sum(-1)/WNL**2)
                    for d in range(3):
                        col = np.zeros((24, len(self.obs), 20, 3)); col[:, k, :, d] = prof[:, None]*phi[None]
                        cols.append(col)
        self.nnl = len(cols)
        self.Cnl = torch.as_tensor(np.stack(cols, -1), dtype=MK, device=self.dev) if cols else None   # (24,n,20,3,nnl)

    def layout(self, nF, nS):
        names, bounds = super().layout(nF, nS)
        return names+['lognl'], np.vstack([bounds, [[math.log(1e-6), math.log(1e-3)]]])

    def operators(self, th, nF, nS, rows):
        return super().operators(th[:, :-1], nF, nS, rows)

    def ordered(self, th, nF, nS):
        return super().ordered(th[:, :-1], nF, nS)

    def marginal(self, th, nF, nS, op, conditionals=False):
        thc = th[:, :-2]; sE2 = torch.as_tensor(np.exp(2*th[:, -2]), dtype=MK, device=self.dev)
        snl2 = torch.as_tensor(np.exp(2*th[:, -1]), dtype=MK, device=self.dev)
        Bn = len(th); n = len(self.obs); dev = self.dev; nz = self.nz
        L, info, _ = self.cov_factor(thc, nF, nS)
        R = torch.stack([(self.Y[e][None]-op['d_'+e]).reshape(Bn, 24, 20, 3) for e in self.obs], 2)
        R = torch.einsum('gi,bgemk->biemk', self.Ut, R).reshape(Bn, 24, n*20, 3)
        Z = torch.linalg.solve_triangular(L, R, upper=False)
        ll = -.5*((Z**2).sum((1, 2, 3))+6*torch.log(torch.diagonal(L, dim1=-2, dim2=-1)).sum((1, 2))+Z[0].numel()*math.log(2*math.pi))
        Lr = L.repeat_interleave(3, 1)
        Jt = torch.stack([torch.einsum('gi,gmkq->imkq', self.Ut, self.J[e][:, :60].reshape(24, 20, 3, nz)) for e in self.obs], 1)
        ext = [Jt.permute(0, 3, 1, 2, 4).reshape(72, n*20, nz)]; pvar = [sE2[:, None].expand(-1, nz)]
        if self.nnl:
            Ct = torch.einsum('gi,gemkq->iemkq', self.Ut, self.Cnl).permute(0, 3, 1, 2, 4).reshape(72, n*20, self.nnl)
            ext.append(Ct); pvar.append(snl2[:, None].expand(-1, self.nnl))
        E = torch.cat(ext, -1); cols = [torch.linalg.solve_triangular(Lr, E[None].expand(Bn, -1, -1, -1), upper=False)]
        hid = [k for k, e in enumerate(self.obs) if any(x['name'] == e and x.get('hidden') for x in self.episodes)]
        nA = 0
        if hid and nF:
            k = hid[0]; G = op['G']; nA = G.shape[-1]
            Gt = torch.einsum('gi,bgmkq->bimkq', self.Ut, G.reshape(Bn, 24, 20, 3, nA))
            Gfull = torch.zeros(Bn, 24, n*20, 3, nA, dtype=MK, device=dev); Gfull[:, :, 20*k:20*k+20] = Gt
            cols = [torch.linalg.solve_triangular(Lr, Gfull.permute(0, 1, 3, 2, 4).reshape(Bn, 72, n*20, nA), upper=False)]+cols
        C = torch.cat(cols, -1); nT = C.shape[-1]; pv = torch.cat(pvar, 1)
        P = torch.zeros(Bn, nT, nT, dtype=MK, device=dev); logdetLam = torch.log(pv).sum(1)
        if nA:
            lam3 = self.lam3(thc, op)
            for p_ in range(nF):
                for e in range(3):
                    o = (3*p_+e)*24; P[:, o:o+24, o:o+24] = self.Minv[None]/lam3[:, e, None, None]
            logdetLam = logdetLam+nF*24*torch.log(lam3).sum(1)+3*nF*self.logdetM
        idx = torch.arange(nA, nT, device=dev); P[:, idx, idx] += 1/pv
        Zr = Z.permute(0, 1, 3, 2).reshape(Bn, 72, n*20)
        P = P+torch.einsum('bsra,bsrc->bac', C, C); bv = torch.einsum('bsra,bsr->ba', C, Zr)
        Lp, info2 = torch.linalg.cholesky_ex(P)
        zz = torch.linalg.solve_triangular(Lp, bv[..., None], upper=False)[..., 0]
        ll = ll+.5*((zz**2).sum(1)-logdetLam-2*torch.log(torch.diagonal(Lp, dim1=1, dim2=2)).sum(1))
        ll = torch.where((info.amax(1) == 0) & (info2 == 0), ll, torch.full_like(ll, -math.inf))
        cond = None
        if conditionals:
            mu = torch.cholesky_solve(bv[..., None], Lp)[..., 0]; S = torch.cholesky_inverse(Lp)
            self._zmu = mu[:, nA:nA+nz]
            cond = (mu[:, :nA], S[:, :nA, :nA]) if nA else None
        return ll, cond

    def kriged_shared(self, th, nF, nS, op, mu, points):
        return super().kriged_shared(th[:, :-1], nF, nS, op, mu, points)

    def lam3(self, th, op):
        return super().lam3(th, op)
