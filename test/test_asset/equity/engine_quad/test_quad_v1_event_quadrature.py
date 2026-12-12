"""QUAD V1: a discrete event's jump is projected as the next convolution's quadrature of it.

At a knock-out (or discrete knock-in) date the value jumps across the barrier, and the next backward step integrates
``K (V_survive + D 1_breach)``, ``D = V_breach - V_survive`` smooth. The dual-cell projection matched the jump's mass in
the barrier's cell only, so the lattice rule left an ``O(h^2)`` error per event (``K D`` is not constant across the
cell): -0.52 bp of notional on a monthly-KO snowball at default params (24 events), and -19 of the -19.58 gap of the
V1 backtest anchor to V2. The projection now carries the rule's exact endpoint weights for a cubic model of ``K D``
through the two nodes on each side of the barrier (``bridge_endpoint.breach_quadrature_weights``).
"""
import math

import numpy as np
import pytest
from scipy.integrate import quad

from test_asset.equity.product_other.test_quad_v2_engine import environment, snowball

from quantark.asset.equity.engine.quad import SnowballQuadEngineV2
from quantark.asset.equity.engine.quad.v1.snowball import SnowballQuadEngine
from quantark.asset.equity.param import QuadParams

MONTHLY = tuple(np.arange(1, 25) / 12.0)


def _jump_error(rule, b_x, breach_up):
    """Lattice-rule integral of the projected jump against a Gaussian kernel, minus the exact one."""
    engine = SnowballQuadEngine(QuadParams(integration_rule=rule))
    h = 0.004
    grid = h * np.arange(-400, 401)
    jump = 0.3 + np.sin(3.0 * grid) + grid**2           # D = V_breach - V_survive: smooth across the barrier
    projected = engine._project_quad_event(
        grid, 100.0 * math.exp(b_x), 100.0, v_survive=np.zeros_like(grid), v_breach=jump, breach_up=breach_up)
    target = 0.013

    def kernel(y):
        return math.exp(-((target - y) ** 2) / (2.0 * 0.05**2))

    node_weight = np.ones_like(grid)
    if rule == "simpson":
        node_weight[1::2], node_weight[2::2] = 4.0 / 3.0, 2.0 / 3.0
    lattice = h * float(np.sum(node_weight * projected * np.array([kernel(y) for y in grid])))
    lo, hi = (b_x, 1.6) if breach_up else (-1.6, b_x)
    exact = quad(lambda y: kernel(y) * (0.3 + math.sin(3.0 * y) + y**2), lo, hi, epsabs=1e-14, epsrel=1e-13)[0]
    return lattice - exact, exact


@pytest.mark.parametrize("rule", ["trapezoid", "simpson"])
@pytest.mark.parametrize("breach_up", [True, False])
@pytest.mark.parametrize("phase", [0.0, 0.13, 0.37, 0.5, 0.71, 0.96])
def test_projected_jump_integrates_exactly_against_a_smooth_kernel(rule, breach_up, phase):
    # the barrier at every phase of its cell (0.0: on a node). Relative error: the dual-cell projection left 4.4e-5 to
    # 2.3e-4 (trapezoid) and up to 1.4e-2 (Simpson); the centred cubic's weights leave <= 2.3e-7, converging as h^5
    # (2.4e-6 / 6.2e-8 / 1.9e-9 / 5.9e-11 at h = 0.008 / 0.004 / 0.002 / 0.001, trapezoid, phase 0)
    error, exact = _jump_error(rule, 0.004 * (5 + phase), breach_up)
    assert abs(error) < 1e-6 * abs(exact)


@pytest.mark.parametrize("vol, q, ki", [(0.15, 0.05, 60.0), (0.20, 0.0, 60.0), (0.25, 0.05, 75.0)])
def test_monthly_knock_out_default_price_matches_v2(vol, q, ki):
    # V1 - V2 at default params, bp of notional: was -0.52 / -0.26 / +0.083 (the dual-cell projection), now
    # -0.0052 / -0.0018 / -0.0019
    p, e = snowball(times=MONTHLY, continuous=True, ki=ki), environment(vol=vol, q=q, r=0.02)
    v2 = float(SnowballQuadEngineV2().price(p, e))
    assert float(SnowballQuadEngine().price(p, e)) == pytest.approx(v2, abs=2e-4)


def test_monthly_knock_out_simpson_price_matches_v2():
    # Simpson's alternating weights: was +0.77 bp, now -0.0014 bp
    p, e = snowball(times=MONTHLY, continuous=True, ki=60.0), environment(vol=0.15, q=0.05, r=0.02)
    v2 = float(SnowballQuadEngineV2().price(p, e))
    assert float(SnowballQuadEngine(QuadParams(integration_rule="simpson")).price(p, e)) == pytest.approx(v2, abs=2e-4)


def test_phoenix_joint_coupon_knock_out_projection_price_matches_v2():
    # the guard's Phoenix (test/data/capture_five_products_guard.py): its coupon / knock-out / knock-in observations
    # are one piecewise projection (``projection_plans.project_piecewise_event``), now the jump quadrature of each
    # break. V1 - V2: was -0.136 bp of notional (all dual-cell), -0.174 bp with only the one-threshold events
    # corrected, now -0.0065 bp
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "data"))
    from capture_five_products_guard import MARKET, env, products

    from quantark.asset.equity.engine.quad.v1.phoenix import PhoenixQuadEngine
    from quantark.asset.equity.engine.quad.v2 import PhoenixQuadEngineV2

    product, pricing_env = products()["phoenix"], env(MARKET)
    v2 = float(PhoenixQuadEngineV2().price(product, pricing_env))
    assert float(PhoenixQuadEngine().price(product, pricing_env)) == pytest.approx(v2, abs=2e-4)
