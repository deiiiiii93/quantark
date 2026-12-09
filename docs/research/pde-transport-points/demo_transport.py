"""Item 3, option B demo: size the profile's point count from the transport metric (runtime patch, nothing edited).

Model: central differences carry a feature a distance |mu| T, and its shape (width ~ sigma sqrt T) is resolved by
h, so the position error is ~ |mu| h^2 / sigma^2 (T cancels). Rule: with h_bar = span / N of the profile mesh,
m = |mu_ref| h_bar^2 / sigma_ref^2; if m > m_star, points' = min(ceil(points * sqrt(m / m_star)), max_points).
Below m_star the layout is the profile's own object path (bitwise).

Cells: snowballs (QUAD V2 reference, self-gap ~1e-13) and European puts/calls (exact Black-Scholes reference).
"""
import dataclasses
import json
import pathlib
import math
import sys
import time
import warnings

warnings.filterwarnings("ignore")
import numpy as np

from test_asset.equity.product_other.test_quad_v2_engine import environment, snowball
from quantark.asset.equity.engine.analytical import BlackScholesEngine
from quantark.asset.equity.engine.pde import EuropeanPDESolver, SnowballPDESolver
from quantark.asset.equity.engine.pde.grid import binder as binder_mod
from quantark.asset.equity.engine.pde.grid import space as space_mod
from quantark.asset.equity.engine.quad import SnowballQuadEngineV2
from quantark.asset.equity.param import PDEParams, QuadV2Params
from quantark.asset.equity.product.option import EuropeanVanillaOption
from quantark.util.enum import OptionType

ORIG = space_mod.build_space
RULE = {"m_star": None}
SEEN = {}


def sized(request, market, config):
    base = ORIG(request, market, config)
    span = float(base.x[-1] - base.x[0])
    n = len(base.x) - 1
    mu = market.r_ref - market.q_ref - 0.5 * market.sigma_ref ** 2
    m = abs(mu) * (span / n) ** 2 / market.sigma_ref ** 2
    SEEN.update(m=m, points=len(base.x), span=span)
    if RULE["m_star"] is None or m <= RULE["m_star"]:
        return base
    pts = min(math.ceil(config.points * math.sqrt(m / RULE["m_star"])), config.max_points)
    out = ORIG(request, market, dataclasses.replace(config, points=pts))
    SEEN.update(points=len(out.x))
    return out


binder_mod.build_space = sized

TWO_Y = dict(times=(1.0, 2.0), ki=60.0, ko=103.0)
ONE_Y_M = dict(times=tuple(np.arange(1, 13) / 12.0), ki=75.0, ko=103.0)
REV_M = dict(times=tuple(np.arange(1, 13) / 12.0), ki=140.0, ko=97.0, reverse=True)
SIX_M = dict(times=(0.25, 0.5), ki=75.0, ko=103.0)
THREE_Y = dict(times=(1.0, 2.0, 3.0), ki=65.0, ko=103.0)
CELLS = [  # (label, kind, spec, vol, q, r)
    ("2Y down", "sb", TWO_Y, 0.02, 0.30, 0.02), ("2Y down", "sb", TWO_Y, 0.01, 0.30, 0.02),
    ("2Y down", "sb", TWO_Y, 0.05, 0.30, 0.02), ("2Y down", "sb", TWO_Y, 0.10, 0.15, 0.02),
    ("1Y-m reverse", "sb", REV_M, 0.03, -0.26, 0.02), ("1Y-m reverse", "sb", REV_M, 0.02, -0.26, 0.02),
    ("1Y-m down", "sb", ONE_Y_M, 0.05, 0.20, 0.02), ("6M down", "sb", SIX_M, 0.03, 0.25, 0.02),
    ("3Y down", "sb", THREE_Y, 0.04, 0.20, 0.02),
    ("2Y down ctl", "sb", TWO_Y, 0.20, 0.00, 0.02), ("2Y down ctl", "sb", TWO_Y, 0.20, 0.10, 0.02),
    ("1Y-m down ctl", "sb", ONE_Y_M, 0.30, 0.00, 0.03), ("1Y-m down ctl", "sb", ONE_Y_M, 0.15, 0.08, 0.03),
    ("Eur put K100 1Y", "eu", (100.0, OptionType.PUT, 1.0), 0.03, 0.25, 0.02),
    ("Eur call K100 2Y", "eu", (100.0, OptionType.CALL, 2.0), 0.02, -0.20, 0.02),
    ("Eur put K100 1Y ctl", "eu", (100.0, OptionType.PUT, 1.0), 0.20, 0.02, 0.02),
]
M_STARS = (None, 3e-4, 1e-4, 3e-5)
rows = []
for label, kind, spec, vol, q, r in CELLS:
    env = environment(vol=vol, q=q, r=r)
    if kind == "sb":
        prod = snowball(continuous=True, **spec)
        ref = SnowballQuadEngineV2(QuadV2Params(order=10, cells_per_sd=3.0)).price(prod, env)
        make = lambda acc: SnowballPDESolver(params=PDEParams(accuracy=acc))
    else:
        k, typ, T = spec
        prod = EuropeanVanillaOption(strike=k, option_type=typ, maturity=T)
        ref = BlackScholesEngine().price(prod, env)
        make = lambda acc: EuropeanPDESolver(params=PDEParams(accuracy=acc))
    for acc in ("fast", "standard", "high"):
        rec = dict(cell=f"{label} s{vol:g} q{q:+g}", acc=acc)
        for ms in M_STARS:
            RULE["m_star"] = ms
            solver = make(acc)
            solver.price(prod, env)                                   # warm (layout cache is per solver)
            t0 = time.perf_counter()
            pv = make(acc).price(prod, env)
            dt = time.perf_counter() - t0
            tag = "base" if ms is None else f"{ms:g}"
            rec[tag] = dict(err=pv - ref, pts=SEEN["points"], m=SEEN["m"], sec=dt, pv=pv)
        base = rec["base"]
        bit = {t: rec[t]["pv"] == base["pv"] for t in rec if t not in ("cell", "acc", "base")}
        print(f"{rec['cell']:30s} {acc:8s} m {base['m']:.1e} base {base['err']:+.2e} ({base['pts']})  "
              + "  ".join(f"m*{t}: {rec[t]['err']:+.2e} ({rec[t]['pts']}, x{rec[t]['sec'] / base['sec']:.1f}"
                          f"{', bitwise' if bit[t] else ''})" for t in rec if t not in ("cell", "acc", "base")),
              flush=True)
        rows.append(rec)
json.dump(rows, open(str(pathlib.Path(__file__).with_name("results.json")), "w"), indent=1)
