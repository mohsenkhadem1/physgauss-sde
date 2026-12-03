"""Reuse step-4 SMC particle sets for configurations whose step-5 model is identical (0F0S, 1F0S, 1F1S: the
no-overlap rule only acts with two force patches), seeds 0 and 1, by re-tagging them with the step-5 target id.
(1F1S was run at 2048 x 12 in step 4.)  Never overwrites an existing step-5 file."""
import json, shutil
import numpy as np
from scripts.patch_roles_v02 import run as R2, step4_run as S4R, step5_run as S5
import scripts.patch_roles_v02.model as M
n = 0
for amp in ('low', 'full'):
    for world in ('Bright', 'Bleft', 'Bcentre'):
        case = R2.load_case(amp, world, []); eps = R2.episodes('hidden', case, [])
        hyp = json.loads((S4R.RUNS/'disc'/f'disc4-{amp}-{world}.json').read_text())
        tid = R2.data_hash(eps, 'step5-'+'-'.join(f"{hyp[q]:.6g}" for q in ('a', 'c', 'd', 'len_t', 'len_s', 's_nf', 'len_nf'))+'-dense-noovl')
        src = S4R.RUNS/'cases'/f'{amp}-{world}-hidden-z-dense'; dst = S5.RUNS/'cases'/f'{amp}-{world}-hidden'; dst.mkdir(parents=True, exist_ok=True)
        for seed in (0, 1):
            for nF, nS in ((0, 0), (1, 0), (1, 1)):
                f = src/f'{nF}F{nS}S-s{seed}.npz'; g = dst/f'{nF}F{nS}S-s{seed}.npz'
                if g.exists() or not f.exists(): continue
                z = dict(np.load(f)); z['tid'] = f'{tid}-{nF}-{nS}-{2048 if nS else 1024}-{12 if nS else 10}-{seed*1000+17*nF+nS}'; z['reused_from'] = str(f)
                np.savez(g, **z); n += 1
print('reused', n)
