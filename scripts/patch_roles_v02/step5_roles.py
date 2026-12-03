"""Step 5 collation: seed-averaged role posteriors (log mean_s Z_s per configuration), per-case metrics (mean over
seeds), gates, planner decisions and the risk-calibration sweep.  Writes runs/patch-roles-v02/step5/summary.json."""
import json, math
from pathlib import Path
import numpy as np
from scipy.special import logsumexp
from scripts.patch_roles_v02 import run as R2
R = Path(__file__).resolve().parents[2]/'runs/patch-roles-v02/step5'


def main():
    out = {}
    for d in sorted((R/'cases').iterdir()):
        res = [json.loads(p.read_text()) for p in sorted(d.glob('result-s?.json'))]
        if not res: continue
        cfgs = list(res[0]['config_log_evidence'])
        lz = {c: [r['config_log_evidence'][c] for r in res] for c in cfgs}
        lbar = {c: float(logsumexp(v)-math.log(len(v))) for c, v in lz.items()}
        parse = lambda c: (int(c[0]), int(c[2]))
        orc = 'oracle' in d.name or 'calib' in d.name
        lp = R2.config_logprior(2, [parse(c) for c in cfgs]) if not (d.name.endswith('-oracle') or 'calib' in d.name) else {parse(c): 0. for c in cfgs}
        lw = {c: lp[parse(c)]+lbar[c] for c in cfgs}; z = logsumexp(list(lw.values()))
        post = {c: math.exp(v-z) for c, v in lw.items()}
        m = lambda f: float(np.mean([f(r) for r in res]))
        row = dict(n_seeds=len(res), posterior_seedavg={c: round(p, 3) for c, p in post.items() if p > 1e-3},
                   logZ_rel={c: round(lbar[c]-lbar.get('1F0S' if not orc else '0F0S', 0), 1) for c in cfgs},
                   logZ_seed_spread={c: round(max(v)-min(v), 1) for c, v in lz.items()},
                   per_seed_map=[r['map_config'] for r in res], D2=m(lambda r: r['D2']['rmse_mm']), D2_cov=m(lambda r: r['D2']['cover90']),
                   D1=m(lambda r: r['D1_hidden']['rmse_mm']), D1_cov=m(lambda r: r['D1_hidden']['cover90']), kappa=res[0].get('kappa'),
                   risks=[{t: r[t].get('risks') for t in ('D2', 'D1_hidden')} for r in res],
                   decision=[r['design'].get('decision5') for r in res], decision_risk_only=[r['design']['decision'] for r in res],
                   design=[[(q['action'], round(q['expected_risk'], 3), round(q.get('role_entropy', float('nan')), 3), round(q.get('force_var', float('nan')), 3))
                            for q in r['design']['rows']] for r in res])
        fh = [r.get('force_history') for r in res if r.get('force_history')]
        if fh:
            row.update(Fy=[round(f['final_Fy_mean'], 2) for f in fh], Fy90=[[round(x, 2) for x in f['final_Fy_90']] for f in fh],
                       Fy_true=fh[0]['final_Fy_true'], Fcov=float(np.mean([f['cover90'] for f in fh])),
                       loc=[r.get('force_loc_map_config_mean_err_mm') for r in res])
        out[d.name] = row
    cal = {}
    rows = [(rk, t) for k, v in out.items() if 'oracleK' not in k for rk in v['risks'] for t in ('D2', 'D1_hidden') if rk[t]]
    for th in sorted({k for rk, t in rows for k in rk[t]}):
        pr = np.array([[rk[t][th]['risk'], float(rk[t][th]['exceeded'])] for rk, t in rows if th in rk[t]])
        cal[th] = dict(n=len(pr), mean_risk=float(pr[:, 0].mean()), exceed=float(pr[:, 1].mean()), brier=float(((pr[:, 0]-pr[:, 1])**2).mean()),
                       brier_clim=float(((pr[:, 1].mean()-pr[:, 1])**2).mean()))
    out['_calibration'] = cal
    (R/'summary.json').write_text(json.dumps(out, indent=1, default=float))
    for k, v in out.items():
        if k.startswith('_'): print('calibration', json.dumps(v)); continue
        print(k, {q: v[q] for q in ('n_seeds', 'posterior_seedavg', 'logZ_rel', 'logZ_seed_spread', 'D2', 'D1', 'kappa') if q in v}, v.get('Fy'), v.get('decision'))


if __name__ == '__main__':
    main()
