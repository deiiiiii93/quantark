"""Continuous knock-in on the 1D PDE routes as an implicit interface (spec 2026-12-08 pde-1d-continuous-ki-interface).

The reference is QUAD V2 at a refined lattice (exact continuous monitoring through its Brownian-bridge transition).
"""
import numpy as np
import pytest

from test_asset.equity.product_other.test_quad_v2_engine import environment, snowball
from quantark.asset.equity.engine.pde import GridConfig, SnowballPDESolver
from quantark.asset.equity.engine.quad import SnowballQuadEngineV2
from quantark.asset.equity.param import PDEParams, QuadV2Params

MONTHLY = tuple(np.arange(1, 13) / 12.0)


def _reference(product, env):
    return SnowballQuadEngineV2(QuadV2Params(order=10, cells_per_sd=3.0)).price(product, env)


def _pde(product, env, points=None, steps_per_day=None):
    grid = GridConfig() if points is None else GridConfig(points=points, steps_per_day=steps_per_day)
    return SnowballPDESolver(params=PDEParams(grid=grid, cache_enabled=False)).price(product, env)


def test_low_volatility_high_carry_converges_monotonically_and_is_insensitive_to_the_step_count():
    """AC1: sigma 5 %, q 30 %, 2Y annual KO, KI 60 -- the case the first-passage correction left erratic in N."""
    p = snowball(times=(1.0, 2.0), continuous=True, ki=60.0, ko=103.0)
    e = environment(vol=0.05, q=0.30, r=0.02)
    ref = _reference(p, e)
    errors = [abs(_pde(p, e, n, 4.0) - ref) for n in (400, 800, 1200, 1600, 2000)]
    assert all(b < a for a, b in zip(errors, errors[1:])), errors
    coarse, fine = _pde(p, e, 800, 4.0) - ref, _pde(p, e, 800, 16.0) - ref
    assert abs(fine - coarse) < 0.1 * abs(coarse), (coarse, fine)


@pytest.mark.parametrize("vol, q", [(0.20, 0.05), (0.30, 0.00)])
def test_ordinary_parameters_on_the_default_profile(vol, q):
    """AC2: 1Y monthly KO, KI 75 -- the default grid within 5e-4 per 100 of the exact price."""
    p = snowball(times=MONTHLY, continuous=True, ki=75.0, ko=103.0)
    e = environment(vol=vol, q=q, r=0.02)
    assert abs(_pde(p, e) - _reference(p, e)) <= 5e-4


@pytest.mark.parametrize("vol, q", [(0.20, 0.05), (0.05, -0.20)])
def test_reverse_note(vol, q):
    p = snowball(times=MONTHLY, continuous=True, ki=125.0, ko=97.0, reverse=True)
    e = environment(vol=vol, q=q, r=0.02)
    ref = _reference(p, e)
    errors = [abs(_pde(p, e, n, 4.0) - ref) for n in (400, 800, 1600)]
    # measured 2026-12-08: (1.5e-4, 8.5e-5, 6.7e-5) and (1.7e-2, 4.6e-3, 1.4e-3); before the interface
    # (4.1e-4, 4.5e-4, 1.8e-3) and (6.8e-2, 4.2e-2, 1.7e-2)
    assert all(b < a for a, b in zip(errors, errors[1:])) and errors[-1] <= 2e-3, errors


def test_the_value_group_carries_the_interface_for_continuous_knock_in_only():
    from quantark.asset.equity.engine.pde.core.prepare import Operation, OutputRequest, prepare
    solver = SnowballPDESolver(params=PDEParams(grid=GridConfig(points=200), cache_enabled=False))
    env = environment()
    for continuous in (True, False):
        problem = prepare(solver, snowball(times=MONTHLY, continuous=continuous), env, OutputRequest(Operation.PRICE))
        group, = problem.groups
        assert (group.interface is not None) is continuous
        assert solver._ki_fp is None


@pytest.mark.parametrize("vol, q, reverse", [(0.20, 0.05, False), (0.05, 0.30, False), (0.10, -0.20, True)])
def test_knock_in_statistics_from_the_transposed_interface(vol, q, reverse):
    """AC3: pv is price() bitwise, the outcomes reconcile, and P(knock in before any knock-out) converges to QUAD V2's
    -- the forward pass reads the interface step's own first knock-in mass."""
    kw = dict(ki=125.0, ko=97.0, reverse=True) if reverse else dict(ki=60.0 if vol < 0.1 else 75.0, ko=103.0)
    times = (1.0, 2.0) if vol < 0.1 else MONTHLY
    p = snowball(times=times, continuous=True, **kw)
    e = environment(vol=vol, q=q, r=0.02)
    ref = SnowballQuadEngineV2(QuadV2Params(order=10, cells_per_sd=3.0)).calculate_event_stats(p, e)
    errors = []
    for n in (400, 800, 1600):
        solver = SnowballPDESolver(params=PDEParams(grid=GridConfig(points=n, steps_per_day=4.0), cache_enabled=False))
        s = solver.calculate_event_stats(p, e)
        assert s.pv == solver.price(p, e)
        assert abs(s.reconciliation_error) <= 1e-10
        assert not s.unavailable, s.unavailable
        errors.append(abs(s.knock_in.probability - ref.knock_in.probability))
    assert errors[-1] < errors[0], errors


# --- Phoenix (memory states, the EXPIRY termination pair) and KO-reset (seed-gated) -- AC4 ------------------------
# Measured 2026-12-08 against QUAD V2 (order 10, 3 cells per sd), points 400 / 800 / 1600 at 4 steps per day:
#   Phoenix plain / memory / EXPIRY  pv -1.4e-4 -2.8e-4 -3.0e-5   P(KI) 5e-6 1.2e-5 2e-6   (before: pv to -3.2e-3)
#   Phoenix sigma 6 % q 25 %         pv -4.4e-3 -1.9e-3 -1.3e-3   (before: +4.0e-2 +8.6e-3 +1.1e-2)
#   KO-reset                         pv -1.3e-4 -4.9e-4 -1.7e-4   P(KI) 3e-6 1.1e-5 6e-6   (before: pv -1.0e-3 flat)
#   KO-reset sigma 6 % q 25 %        pv +1.8e-2 +9.8e-3 +3.2e-3   (before: +1.1e-1 +7.6e-3 -4.9e-3)

def _family_cases():
    from pde_3a.products import KO_RESET, PHOENIX
    from quantark.asset.equity.engine.pde import KOResetSnowballPDESolver, PhoenixPDESolver
    from quantark.asset.equity.engine.quad.v2.engine import KOResetSnowballQuadEngineV2, PhoenixQuadEngineV2
    from quantark.modelvalidation.builders.equity_ko_reset import make_ko_reset
    from quantark.modelvalidation.builders.equity_phoenix import make_phoenix
    ph = (PhoenixPDESolver, PhoenixQuadEngineV2)
    kr = (KOResetSnowballPDESolver, KOResetSnowballQuadEngineV2)
    return {
        "phoenix": ph + (lambda: make_phoenix(PHOENIX), {}),
        "phoenix_memory": ph + (lambda: make_phoenix(dict(PHOENIX, memory_coupon=True)), {}),
        "phoenix_expiry": ph + (lambda: make_phoenix(dict(PHOENIX, coupon_pay_type="expiry")), {}),
        "phoenix_low_vol": ph + (lambda: make_phoenix(PHOENIX), dict(vol=0.06, div_yield=0.25)),
        "ko_reset": kr + (lambda: make_ko_reset(KO_RESET), {}),
        "ko_reset_low_vol": kr + (lambda: make_ko_reset(KO_RESET), dict(vol=0.06, div_yield=0.25)),
    }


@pytest.mark.parametrize("name", ["phoenix", "phoenix_memory", "phoenix_expiry", "phoenix_low_vol", "ko_reset",
                                  "ko_reset_low_vol"])
def test_phoenix_and_ko_reset(name):
    from pde_3a.products import env
    Pde, V2, make, over = _family_cases()[name]
    p, e = make(), env(**over)
    ref = V2(QuadV2Params(order=10, cells_per_sd=3.0)).calculate_event_stats(p, e)
    pv, pki = [], []
    for n in (400, 800, 1600):
        solver = Pde(params=PDEParams(grid=GridConfig(points=n, steps_per_day=4.0), cache_enabled=False))
        s = solver.calculate_event_stats(p, e)
        assert s.pv == solver.price(p, e)
        assert abs(s.reconciliation_error) <= 1e-10
        assert not s.unavailable, s.unavailable
        pv.append(abs(s.pv - ref.pv))
        pki.append(abs(s.knock_in.probability - ref.knock_in.probability))
    if name.endswith("low_vol"):
        assert all(b < a for a, b in zip(pv, pv[1:])) and all(b < a for a, b in zip(pki, pki[1:])), (pv, pki)
    else:
        assert max(pv) <= 6e-4 and max(pki) <= 3e-5, (pv, pki)
