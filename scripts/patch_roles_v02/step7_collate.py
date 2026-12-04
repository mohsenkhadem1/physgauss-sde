"""Step 7 role collation: bridge log Z (seed log-mean-exp) + support-prior normalisation (+0.336 nats per support),
step-5 role prior over {1F0S, 1F1S, 2F0S}; spread vs margin.  Writes runs/patch-roles-v02/step7/roles.json"""
import json, glob, math
from scipy.special import logsumexp
from scripts.patch_roles_v02 import run as R2, step7_model as S7
out = {}
for f in sorted(glob.glob(str(R2.RUNS/'step7'/'bridge'/'*-*.json'))):
    d = json.load(open(f)); row = {}
    for c, nS in (('1F0S', 0), ('1F1S', 1), ('2F0S', 0)):
        ks = [k for k in d if k.startswith(c) and math.isfinite(d[k]['logZ_bridge']) and abs(d[k]['logZ_bridge']-d[k]['logZ_smc']) < 30]
        if not ks: continue
        b = [d[k]['logZ_bridge']-nS*math.log(S7.P_NONTOP) for k in ks]
        row[c] = dict(lz=float(logsumexp(b)-math.log(len(b))), spread=max(b)-min(b), n=len(ks), ess=min(d[k]['proposal_ess'] for k in ks))
    lp = {'1F0S': math.log(.25), '1F1S': math.log(.125), '2F0S': math.log(.0625)}
    lw = {c: lp[c]+row[c]['lz'] for c in row}; z = logsumexp(list(lw.values())); ref = row['1F0S']['lz']
    name = f.split('/')[-1][:-5]
    out[name] = {c: dict(dlogZ=round(row[c]['lz']-ref, 2), spread=round(row[c]['spread'], 2), n=row[c]['n'], min_ess=round(row[c]['ess'], 1), post=round(math.exp(lw[c]-z), 3)) for c in row}
    print(name, out[name])
(R2.RUNS/'step7'/'roles.json').write_text(json.dumps(out, indent=1))
