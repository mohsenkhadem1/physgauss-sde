"""Collect runs/patch-roles-v02/step4/cases/*/result-s*.json -> step4/summary.json, table, threshold-sweep calibration."""
import json
from pathlib import Path
import numpy as np
R = Path(__file__).resolve().parents[2]/'runs/patch-roles-v02/step4'


def main():
    rows = []
    for p in sorted(R.glob('cases/*/result-s*.json')):
        d = json.loads(p.read_text()); fh = d.get('force_history', {}); m = d['material']
        rows.append(dict(case=d['case'], seed=d['seed'], post={k: round(v, 3) for k, v in d['config_posterior'].items() if v > 1e-3},
                         p_true=d['true_config_mass'], loc=d.get('force_loc_map_config_mean_err_mm'), Fy=fh.get('final_Fy_mean'), Fy90=fh.get('final_Fy_90'),
                         Fy_true=fh.get('final_Fy_true'), Fcov=fh.get('cover90'), dlogE=m['logE_err'], logE_cov=m['logE_cover90'],
                         D2=d['D2']['rmse_mm'], D2sd=d['D2']['pred_sd_mm'], D2cov=d['D2']['cover90'], D1=d['D1_hidden']['rmse_mm'],
                         D1sd=d['D1_hidden']['pred_sd_mm'], D1cov=d['D1_hidden']['cover90'],
                         risks={'D2': d['D2'].get('risks'), 'D1': d['D1_hidden'].get('risks')}, decision=d['design']['decision'],
                         design=[(r['action'], round(r['expected_risk'], 3)) for r in d['design']['rows']],
                         logZ=d['config_log_evidence'], smc_min=d['compute']['smc_seconds']/60))
    (R/'summary.json').write_text(json.dumps(rows, indent=1, default=float))
    f = lambda v, n=2: '-' if v is None else f'{v:.{n}f}'
    print('| case | s | posterior | P(true) | loc mm | Fy [90%] | F cov | dlogE | D2 rmse/sd (cov) | D1 rmse/sd (cov) | min |'); print('|'+'---|'*11)
    for r in rows:
        fy = '-' if r['Fy'] is None else f"{r['Fy']:.1f} [{r['Fy90'][0]:.1f}, {r['Fy90'][1]:.1f}]"
        print(f"| {r['case']} | {r['seed']} | {r['post']} | {r['p_true']:.3f} | {f(r['loc'], 1)} | {fy} | {f(r['Fcov'])} | {r['dlogE']:.3f}{'' if r['logE_cov'] else '*'} | "
              f"{r['D2']:.3f}/{r['D2sd']:.3f} ({r['D2cov']:.2f}) | {r['D1']:.3f}/{r['D1sd']:.3f} ({r['D1cov']:.2f}) | {r['smc_min']:.0f} |")
    cal = {}
    use = [r for r in rows if 'oracleK' not in r['case']]
    keys = sorted({k for r in use for t in ('D2', 'D1') if r['risks'][t] for k in r['risks'][t]})
    for k in keys:
        pr = [(r['risks'][t][k]['risk'], float(r['risks'][t][k]['exceeded'])) for r in use for t in ('D2', 'D1') if r['risks'][t]]
        p = np.array([a for a, _ in pr]); x = np.array([b for _, b in pr])
        cal[k] = dict(n=len(p), mean_risk=float(p.mean()), exceed_rate=float(x.mean()), brier=float(((p-x)**2).mean()),
                      brier_climatology=float(((x.mean()-x)**2).mean()),
                      low=dict(n=int((p < .2).sum()), exceed=float(x[p < .2].mean()) if (p < .2).any() else None),
                      mid=dict(n=int(((p >= .2) & (p < .8)).sum()), exceed=float(x[(p >= .2) & (p < .8)].mean()) if ((p >= .2) & (p < .8)).any() else None),
                      high=dict(n=int((p >= .8).sum()), exceed=float(x[p >= .8].mean()) if (p >= .8).any() else None))
    print(json.dumps(cal, indent=1)); (R/'calibration.json').write_text(json.dumps(cal, indent=1))


if __name__ == '__main__':
    main()
