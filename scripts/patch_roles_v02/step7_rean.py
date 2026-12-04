"""Step 7 item 4 (derived from step6_rean): hidden-D1 particles whose mean force-conditional predictive variance exceeds
10x the weighted median are DROPPED (unobservable force patch), the rest renormalised.  kappa from step-6 calibration.
Original doc: Step 6, item 4b: re-analysis of the step-5 hidden runs (SMC particles symlinked, not recomputed) with
  * kappa_amp from step6_calib.py (6 held-out commanded predictions per amplitude) scaling the discrepancy predictive;
  * unobservable-patch downweighting for the hidden-D1 target: particles whose mean force-conditional predictive
    variance exceeds the (weighted) 90% quantile get weight x cap/var.
Usage: python -m scripts.patch_roles_v02.step6_rean --amp A --world W --seed S   (writes step6/cases/{A}-{W}-hidden-rean)"""
import json, sys
import numpy as np
from scripts.patch_roles_v02 import run as R2, step4_run as S4R, step5_run as S5
STEP5 = R2.RUNS/'step5'/'cases'
S5.RUNS = R2.RUNS/'step7'
K = json.loads((R2.RUNS/'step6'/'calib'/'kappa.json').read_text())
S5.kappa = lambda amp, world: (K[f'kappa_{amp}'], {'source': 'step6_calib pooled', 'kappa': K[f'kappa_{amp}']})
_tm = S4R.target_metrics


def target_metrics(w, q, var, truth, sigma_d, rng, name, n_mc=None):
    if name.startswith('D1'):
        m = var.reshape(len(w), -1).mean(1); o = np.argsort(m); c = np.cumsum(w[o]); med = m[o][np.searchsorted(c, 0.5)]
        keep = m <= 10*med; w = np.where(keep, w, 0.0); w = w/w.sum()
    return _tm(w, q, var, truth, sigma_d, rng, name, n_mc)


S4R.target_metrics = target_metrics
R2.target_metrics = target_metrics
if __name__ == '__main__':
    a = dict(zip(sys.argv[1::2], sys.argv[2::2]))
    src = STEP5/f"{a['--amp']}-{a['--world']}-hidden"; dst = S5.RUNS/'cases'/f"{a['--amp']}-{a['--world']}-hidden-rean"; dst.mkdir(parents=True, exist_ok=True)
    for f in src.glob(f"*-s{a['--seed']}.npz"):
        if not (dst/f.name).exists(): (dst/f.name).symlink_to(f)
    sys.argv = [sys.argv[0], '--amp', a['--amp'], '--world', a['--world'], '--variant', 'hidden', '--seed', a['--seed'], '--tag=-rean']
    S5.main()
