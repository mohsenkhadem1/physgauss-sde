"""Step 7 support-role prior: support patches are physical fixtures -- stiff (k in [1e4, 1e6] N/m instead of
[1e2, 1e6]) and not on the top face (the observed, pressed face).  Implemented as a truncation of the step-5 prior:
the top-face part of the patch-centre prior has zero likelihood, so evidences of configurations with nS supports
need + nS * log(1/P(non-top)) = nS * 0.336 nats (P(non-top) = 1 - 0.0288/0.1008) to be normalised (applied when
collating, see step7_collate.py)."""
import math
import numpy as np
from scripts.patch_roles_v02 import model as M, step5_run as S5
LOGK_MIN = math.log(1e4)
P_NONTOP = 1-0.0288/0.1008


class Step7Model(S5.Step5Model):
    def layout(self, nF, nS):
        names, bounds = super().layout(nF, nS)
        for j in range(nS):
            bounds[names.index(f'S{j}_logk'), 0] = LOGK_MIN
        return names, bounds

    def ordered(self, th, nF, nS):
        ok = super().ordered(th, nF, nS)
        if nS:
            _, S, _ = self.split(th, nF, nS)
            for j in range(nS):
                ok &= M.surface_point(S[:, j, 0], S[:, j, 1])[1] != 'top'
        return ok
