"""Step 4, task 1 (dev diagnostic, uses truth): noise-free forward-model error at the TRUE parameters against
the nonlinear (18,8,9) truth at the 20 markers (and 27 probes), per episode, for candidate forward models:
  lin           linear T10 on mesh M from rest (step-2/3 model class)
  lin+gNL       + nonlinear-minus-linear GRAVITY correction computed on the same mesh (known load; per material)
  gNL+tan       nonlinear gravity trajectory + press response of the tangent operator at the static gravity state
Usage: step4_meshdiag.py WORLD AMP(full|low) nx ny nz [variants]"""
import json, sys, time
from pathlib import Path
import numpy as np
R = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(R/'scripts/fig1_v01')); sys.path.insert(0, str(R/'scripts/stem_trial_v01'))
import fem, block as B
OUT = R/'runs/patch-roles-v02/step4/meshdiag'; OUT.mkdir(parents=True, exist_ok=True)
DT = 1/480; SAVE = 10; T = 0.5


def press(m, x, F):
    return m.body_force_box([x-B.PATCH, B.TOP-0.01, -B.PATCH], [x+B.PATCH, B.TOP+1e-6, B.PATCH], [0, -F, 0])


def newmark_K(model, K, f_fn):
    """linear Newmark with a given stiffness K (full), from rest."""
    m = model.m; fr = m.free; Mf = model.M.tocsr()[fr][:, fr]; Kf = K.tocsr()[fr][:, fr]; c0 = 4/DT**2
    fac = fem._factor(Kf+c0*Mf); facM = fem._factor(Mf)
    n = len(fr); u = np.zeros(n); v = np.zeros(n); a = facM(f_fn(0.)[fr]); out = [np.zeros(n)]
    for s in range(1, round(T/DT)+1):
        pc = c0*u+4/DT*v+a; x = fac(f_fn(s*DT)[fr]+Mf@pc); an = c0*x-pc; v = v+DT/2*(a+an); a = an; u = x
        if s % SAVE == 0: out.append(u.copy())
    U = np.zeros((len(out), 3*m.n)); U[:, fr] = np.stack(out); return U.reshape(len(out), -1, 3)


def static_gravity(model, g):
    m = model.m; fr = m.free; u = np.zeros(3*m.n)
    for it in range(30):
        f, K = model.internal(u); r = (f-g)[fr]
        if np.linalg.norm(r) < 1e-10*np.linalg.norm(g[fr]): break
        u[fr] -= fem._factor(K.tocsr()[fr][:, fr])(r)
    return u, model.internal(u)[1]


def main(world, amp, cells, variants):
    sc = 1.0 if amp == 'full' else 1/3; F = 30*sc; xc = B.WORLDS[world]
    m = B.mesh(tuple(cells)); model = fem.Elastic(m, B.modulus(m, xc), B.NU, B.RHO); g = m.gravity(B.RHO)
    pts = np.concatenate([B.MARKERS, B.PROBES]); H = m.interpolation(pts).toarray()
    obs = lambda U: np.einsum('pn,fnj->fpj', H, U)
    t0 = time.time(); K0 = model.linear_K()
    Ug_lin = newmark_K(model, K0, lambda t: g); tl = time.time()-t0
    res = dict(world=world, amp=amp, cells=list(cells), dofs=int(len(m.free)), t_lin_gravity_s=tl)
    if 'gNL' in variants:
        t0 = time.time(); Ug_nl, _ = fem.newmark(model, lambda t: g, T, DT, SAVE, nonlinear=True); res['t_nl_gravity_s'] = time.time()-t0
        t0 = time.time(); us, KT = static_gravity(model, g); res['t_static_tangent_s'] = time.time()-t0
    for ep, x in (('D0', 0.0), ('D1', 0.05), ('D2', -0.07)):
        f = press(m, x, F); ramp = lambda t: fem.smooth_ramp(t, B.EPISODE['ramp_s'])
        z = np.load(R/f'runs/fig1-v01/block/truth/{ep}-{world}.npz' if amp == 'full' else R/f'runs/patch-roles-v02/truth/{ep}-{world}-a0.333333.npz')
        mt = B.mesh(tuple(z['cells'])); Ht = mt.interpolation(pts).toarray(); tru = np.einsum('pn,fnj->fpj', Ht, z['U'])[1:]
        Up = newmark_K(model, K0, lambda t: ramp(t)*f)
        cand = {'lin': obs(Ug_lin+Up)[1:]}
        if 'gNL' in variants:
            cand['lin+gNL'] = obs(Ug_nl+Up)[1:]
            Upt = newmark_K(model, KT, lambda t: ramp(t)*f)
            cand['gNL+tan'] = obs(Ug_nl+Upt)[1:]
        if 'NL' in variants:      # full nonlinear forward model on this mesh (the 'evaluate nonlinear at a reference point' offset)
            Unl, _ = fem.newmark(model, lambda t: g+ramp(t)*f, T, DT, SAVE, nonlinear=True)
            cand['NL'] = obs(Unl)[1:]
        for k, c in cand.items():
            e = (c-tru)*1e3
            res[f'{ep}:{k}'] = dict(markers_rms_mm=float(np.sqrt((e[:, :20]**2).mean())), probes_rms_mm=float(np.sqrt((e[:, 20:]**2).mean())))
        print(ep, {k: round(v['markers_rms_mm'], 4) for k, v in res.items() if k.startswith(ep)}, flush=True)
    name = f'{world}-{amp}-{cells[0]}x{cells[1]}x{cells[2]}'
    (OUT/f'{name}.json').write_text(json.dumps(res, indent=1)); print(name, json.dumps(res)[:300])


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2], [int(c) for c in sys.argv[3:6]], sys.argv[6:] or ['gNL'])
