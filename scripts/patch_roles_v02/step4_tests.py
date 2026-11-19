"""Step-4 identity test: near-field/shared marginal == dense Gaussian (D0 commanded + D1 hidden, 1F1S)."""
import json, math
from pathlib import Path
import numpy as np, torch
from scipy.stats import multivariate_normal
from scripts.patch_roles_v02 import model as M, step4_model as S4
R = Path(__file__).resolve().parents[2]
bank = M.Bank('cuda'); rng = np.random.default_rng(2); pidx = {x: 1+i for i, x in enumerate(M.BK.PRESS_X)}
eps = [dict(name='D0', y=rng.standard_normal((24, 60))*3e-4, known=[('step', 0, 1.), ('ramp', pidx[0.0], 30.)]),
       dict(name='D1', y=rng.standard_normal((24, 60))*3e-4, known=[('step', 0, 1.)], hidden=True)]
h = dict(a=4e-5, c=5e-5, d=6e-5, len_t=0.2, len_s=0.05, s_nf=1.5e-4, len_nf=0.03)
pm = S4.Step4Model(bank, eps, h)
names, _ = pm.layout(1, 1); print(names)
u, b = M.surface_uv([0.05, 0.63, 0.0])
th = np.array([[math.log(6.3e4), 7.5, 1/9+2.5, 1.5, math.log(8e-5), math.log(0.8), u, b, math.log(0.02), 0.2, 0.3, math.log(0.012), math.log(2e3),
                math.log(2e-4), math.log(1.5), math.log(0.5)]])
with torch.no_grad():
    op = pm.operators(th, 1, 1, list(range(60))); ll, _ = pm.marginal(th, 1, 1, op)
    A = None
    nf0 = pm.nf_var('D0', th, 1, 1)[0].cpu().numpy(); nf1 = pm.nf_var('D1', th, 1, 1)[0].cpu().numpy()
Kt = M.matern(M.TF[1:], h['len_t']); SE = pm.SE.cpu().numpy()
Ssh = h['c']**2*np.eye(20)+h['d']**2*SE
A = np.kron(np.ones((2, 2)), Ssh); A[:20, :20] += np.diag(h['a']**2+nf0); A[20:, 20:] += np.diag(h['a']**2+nf1)
# order (e, g, m, k)
C = 8e-5**2*np.eye(2*1440)+np.einsum('gh,EF,kl->EgkFhl', Kt, A.reshape(2, 20, 2, 20).transpose(0, 1, 2, 3).reshape(40, 40), np.eye(3)).reshape(0, 0) if False else None
A4 = A.reshape(2, 20, 2, 20)
C = np.einsum('gh,emfn,kl->egmkfhnl', Kt, A4, np.eye(3)).reshape(2880, 2880)+8e-5**2*np.eye(2880)
G = op['G'][0].cpu().numpy().reshape(1440, -1); Gs = np.zeros((2880, G.shape[1])); Gs[1440:] = G
Lam = pm.SIGMA_F**2*np.kron(np.diag([0.8**2, 1.5**2, 0.5**2]), M.matern(M.TF[1:], pm.LEN_F))
C = C+Gs@Lam@Gs.T
d = np.concatenate([op['d_'+e['name']][0].cpu().numpy().ravel() for e in eps]); y = np.concatenate([e['y'].ravel() for e in eps])
ref = multivariate_normal(d, C).logpdf(y)
res = dict(abs_err=float(abs(ll.item()-ref)), value=float(ref), nf_hidden_max_mm=float(np.sqrt(nf1.max())*1e3)); res['passed'] = res['abs_err'] < 1e-3
print(res); (R/'runs/patch-roles-v02/step4').mkdir(parents=True, exist_ok=True); (R/'runs/patch-roles-v02/step4/tests.json').write_text(json.dumps(res, indent=1))
