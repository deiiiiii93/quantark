"""Item 3 diagnostic: where does the low-vol / strong-carry KI error come from?

Runtime patch of the space builder: subdivide the profile mesh's cells inside a window on the LIVE side of the KI
barrier to at most `hc` (graded geometrically, ratio 1.25, back to the base spacing). Every other cell is the profile's
own. Error vs QUAD V2 per window: which window removes the error says where it lives."""
# Run from the repository root: PYTHONPATH=.:test python docs/research/ki-boundary-layer-fitting/where_error.py

import math
import sys
import warnings

warnings.filterwarnings("ignore")
import numpy as np

from test_asset.equity.product_other.test_quad_v2_engine import environment, snowball
from quantark.asset.equity.engine.pde import SnowballPDESolver
from quantark.asset.equity.engine.pde.grid import binder as binder_mod
from quantark.asset.equity.engine.pde.grid import space as space_mod
from quantark.asset.equity.engine.quad import SnowballQuadEngineV2
from quantark.asset.equity.param import PDEParams, QuadV2Params

ORIG = space_mod.build_space
PATCH = {}


def refined(request, market, config):
    base = ORIG(request, market, config)
    if not PATCH:
        PATCH["last_n"] = len(base.x)
        return base
    x = np.asarray(base.x)
    b, reverse, lo_w, hi_w, hc = PATCH["b"], PATCH["reverse"], PATCH["lo"], PATCH["hi"], PATCH["hc"]
    # window in log distance from the barrier on the live side: [lo_w, hi_w]
    xb = math.log(b)
    a, z = (xb - hi_w, xb - lo_w) if reverse else (xb + lo_w, xb + hi_w)

    def target(xm):
        dist = max(a - xm, xm - z, 0.0)
        return hc + 0.25 * dist                      # geometric-ish grading back out
    nodes = [x[0]]
    for i in range(len(x) - 1):
        dx = x[i + 1] - x[i]
        k = max(1, math.ceil(dx / target(0.5 * (x[i] + x[i + 1])) - 1e-12))
        for m in range(1, k):
            nodes.append(x[i] + dx * m / k)
        nodes.append(x[i + 1])
    xn = np.array(nodes)
    sn = np.exp(xn)
    sn[0], sn[-1] = base.s[0], base.s[-1]
    dxn = np.diff(xn)
    for arr in (xn, sn, dxn):
        arr.setflags(write=False)
    PATCH["last_n"] = len(xn)
    return space_mod.SpatialLayout(s=sn, x=xn, dx=dxn, bounds=base.bounds, achieved_eps=base.achieved_eps,
                                   active_critical_prices=base.active_critical_prices,
                                   ignored_critical_prices=base.ignored_critical_prices)


binder_mod.build_space = refined

CELLS = [("2Y down s2 q30", dict(times=(1.0, 2.0), ki=60.0, ko=103.0), 0.02, 0.30),
         ("1Y-m reverse s3 q-26", dict(times=tuple(np.arange(1, 13) / 12.0), ki=140.0, ko=97.0, reverse=True),
          0.03, -0.26),
         ("2Y down s5 q30", dict(times=(1.0, 2.0), ki=60.0, ko=103.0), 0.05, 0.30)]
for label, kw, vol, q in CELLS:
    p = snowball(continuous=True, **kw)
    e = environment(vol=vol, q=q, r=0.02)
    ref = SnowballQuadEngineV2(QuadV2Params(order=10, cells_per_sd=3.0)).price(p, e)
    mu = 0.02 - q - 0.5 * vol * vol
    delta = vol * vol / (2 * abs(mu))
    print(f"== {label}: delta = sigma^2/(2|mu|) = {delta:.2e}")
    PATCH.clear()
    base = SnowballPDESolver(params=PDEParams(accuracy="standard")).price(p, e)
    print(f"  base standard               N {PATCH['last_n']:5d}  err {base - ref:+.3e}")
    for name, lo_w, hi_w, hc in [("layer 0..5d, h=d/2", 0.0, 5 * delta, delta / 2),
                                 ("near 0..0.02, h=d/2", 0.0, 0.02, delta / 2),
                                 ("near 0..0.02, h=1e-3", 0.0, 0.02, 1e-3),
                                 ("wide 0..0.2, h=1e-3", 0.0, 0.2, 1e-3),
                                 ("far 0.2..1.0, h=1e-3", 0.2, 1.0, 1e-3)]:
        PATCH.clear()
        PATCH.update(b=kw["ki"], reverse=kw.get("reverse", False), lo=lo_w, hi=hi_w, hc=hc)
        pv = SnowballPDESolver(params=PDEParams(accuracy="standard")).price(p, e)
        print(f"  {name:26s} N {PATCH['last_n']:5d}  err {pv - ref:+.3e}")
        sys.stdout.flush()
    PATCH.clear()
    hi = SnowballPDESolver(params=PDEParams(accuracy="high")).price(p, e)
    print(f"  base high                   N {PATCH['last_n']:5d}  err {hi - ref:+.3e}")
