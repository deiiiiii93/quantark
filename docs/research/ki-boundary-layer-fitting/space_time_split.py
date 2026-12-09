"""Item 3 diagnostic 2: space vs time. Points x steps-per-day ladder around the standard profile (400 pts, 4/day,
eps_crit 0.003), error vs QUAD V2 per 100."""
# Run from the repository root: PYTHONPATH=.:test python docs/research/ki-boundary-layer-fitting/space_time_split.py

import sys
import warnings

warnings.filterwarnings("ignore")
import numpy as np

from test_asset.equity.product_other.test_quad_v2_engine import environment, snowball
from quantark.asset.equity.engine.pde import SnowballPDESolver
from quantark.asset.equity.engine.pde.grid.config import GridConfig
from quantark.asset.equity.engine.quad import SnowballQuadEngineV2
from quantark.asset.equity.param import PDEParams, QuadV2Params

CELLS = [("2Y down s2 q30", dict(times=(1.0, 2.0), ki=60.0, ko=103.0), 0.02, 0.30),
         ("1Y-m reverse s3 q-26", dict(times=tuple(np.arange(1, 13) / 12.0), ki=140.0, ko=97.0, reverse=True),
          0.03, -0.26),
         ("2Y down s20 q0 (control)", dict(times=(1.0, 2.0), ki=60.0, ko=103.0), 0.20, 0.0)]
for label, kw, vol, q in CELLS:
    p = snowball(continuous=True, **kw)
    e = environment(vol=vol, q=q, r=0.02)
    ref = SnowballQuadEngineV2(QuadV2Params(order=10, cells_per_sd=3.0)).price(p, e)
    print(f"== {label}")
    print("   points \\ steps/day " + "".join(f"{spd:>11g}" for spd in (4, 16, 64)))
    for pts in (400, 1600):
        row = []
        for spd in (4.0, 16.0, 64.0):
            g = GridConfig(points=pts, steps_per_day=spd, max_points=10000, max_steps=400000)
            pv = SnowballPDESolver(params=PDEParams(accuracy="standard", grid=g)).price(p, e)
            row.append(pv - ref)
        print(f"   {pts:6d}              " + "".join(f"{v:+11.2e}" for v in row))
        sys.stdout.flush()
