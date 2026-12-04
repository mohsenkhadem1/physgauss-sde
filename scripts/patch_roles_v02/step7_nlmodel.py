"""Step 7 item 2: step-6 model + a hidden-press nonlinear near-field term: 9 bumps x 3 directions centred on the
particle's (first) force patch, time profile = (normalised posterior-mean resultant force of the case's step-5
1F0S fit)^2 -- a case-level two-pass profile; prior variance shared with the commanded term (s_nl)."""
import math
import numpy as np
import torch
from scripts.patch_roles_v02 import model as M, step6_model as S6
from scripts.patch_roles_v02.step6_model import OFFS, WNL, B, MK


class Step7NLModel(S6.Step6Model):
    hprof = None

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
        hidk = [k for k, e in enumerate(self.obs) if any(x['name'] == e and x.get('hidden') for x in self.episodes)]
        if hidk and nF and self.hprof is not None:            # hidden-press nonlinear near-field around the particle's force patch
            Fp, _, _ = self.split(thc, nF, nS); cen = M.surface_point(Fp[:, 0, 0], Fp[:, 0, 1])[0]
            Xm = B.MARKERS; hc = []
            for dx in OFFS:
                for dz in OFFS:
                    c = cen+np.array([dx, 0, dz]); phi = np.exp(-.5*((Xm[None]-c[:, None])**2).sum(-1)/WNL**2)     # (B,20)
                    for d in range(3):
                        col = np.zeros((Bn, 24, n, 20, 3)); col[:, :, hidk[0], :, d] = self.hprof[None, :, None]*phi[:, None, :]
                        hc.append(col)
            H = torch.as_tensor(np.stack(hc, -1), dtype=MK, device=dev)
            Ht = torch.einsum('gi,bgemkq->biemkq', self.Ut, H).permute(0, 1, 4, 2, 3, 5).reshape(Bn, 72, n*20, H.shape[-1])
            cols.append(torch.linalg.solve_triangular(Lr, Ht, upper=False)); pvar.append(snl2[:, None].expand(-1, H.shape[-1]))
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

