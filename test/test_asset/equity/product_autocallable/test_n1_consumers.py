"""The knock-in-termination snowball (N1) and the triggered KO-reset in the vol-model consumers.

* Local-vol 1D PDE: ``LocalVolKITerminationSnowballPDESolver`` prices N1 (the termination seed on the local-vol
  march); at a flat local-vol surface it is the BSM N1 PDE, on a skewed surface it agrees with the local-vol MC
  engine's N1 kernel.  The replay routes N1 to it under ``vol_model='localvol'``, ``solver='pde'``.
* Heston / SLV 2D ADI: N1 is seeded with its knock-in termination on each variance slice and tends to the BSM N1
  PDE at the flat-vol limit (it used to price as the plain snowball, +0.74 on 1y_flat_s85). There is no
  reset-trigger surface on the native march, so a KO-reset with a reset trigger raises ``NotImplementedError`` on
  every 2D entry point that would return a number (measured before: +1.05 / +2.62 off).

The plain products' numbers are pinned at values computed before the change (same small grids, same machine).
"""
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from autocall_path_reference import CONTRACTS, MARKETS, check_grid  # noqa: E402
import autocall_reference_builders as B  # noqa: E402

from quantark.asset.equity.engine.mc import LocalVolSnowballMCEngine  # noqa: E402
from quantark.asset.equity.engine.pde import (  # noqa: E402
    HestonKOResetSnowballPDESolver,
    HestonSLVKOResetSnowballPDESolver,
    HestonSLVSnowballPDESolver,
    HestonSnowballPDESolver,
    KITerminationSnowballPDESolver,
    LocalVolSnowballPDESolver,
)
from quantark.asset.equity.param import MCParams, PDEParams  # noqa: E402
from quantark.param import GridVolSurface  # noqa: E402
from quantark.priceenv import PricingEnvironment  # noqa: E402
from quantark.volmodels.heston import HestonParams  # noqa: E402
from quantark.volmodels.slv.leverage import LeverageSurface  # noqa: E402

VOL = 0.22
#: the flat-vol limit of the Heston / SLV models (v0 = theta = VOL^2, a vanishing vol of variance)
HESTON = HestonParams(v0=VOL ** 2, kappa=1.0, theta=VOL ** 2, sigma=0.01, rho=0.0)
SMALL_ADI = dict(n_x=60, n_v=12, n_t=126)


def _n1(market):
    c, m = CONTRACTS["ki_termination"], MARKETS[market]
    return B.ki_termination(c, m), B.env(m)


def _plain(market):
    c, m = CONTRACTS["ki_termination"], MARKETS[market]
    return B.snowball(c, m), B.env(m)


def _with_surface(env, vols):
    strikes = list(100.0 * np.exp(np.linspace(-1.0, 0.6, 13)))
    mats = list(np.linspace(0.1, 2.5, 13))
    surface = GridVolSurface(strikes, mats, np.array([[vols(k) for k in strikes] for _ in mats]))
    return PricingEnvironment(rate_curve=env.rate_curve, valuation_date=env.valuation_date,
                              spot_quote=env.spot_quote, vol_surface=surface, div_yield=env.div_yield)


def _flat(env):
    return _with_surface(env, lambda k: VOL)


def _skew(env):
    return _with_surface(env, lambda k: VOL - 0.10 * math.log(k / 100.0))


def LocalVolKITerminationSnowballPDESolver(*args, **kwargs):  # noqa: N802 - the class, imported where it is used
    from quantark.asset.equity.engine.pde import LocalVolKITerminationSnowballPDESolver as cls
    return cls(*args, **kwargs)


def _unit_leverage(horizon=2.5):
    k = 100.0 * np.exp(np.linspace(-1.0, 1.0, 11))
    return LeverageSurface(time_grid=np.linspace(0.0, horizon, 5), strike_grid=k, leverage_grid=np.ones((5, k.size)))


# --- local-vol 1D PDE: real N1 support ---------------------------------------------------------------------------

@pytest.mark.parametrize("market", ["1y_flat", "1y_flat_s85", "2y_flat"])
def test_local_vol_n1_pde_is_the_bsm_n1_pde_at_a_flat_surface(market):
    product, env = _n1(market)
    lv = LocalVolKITerminationSnowballPDESolver(PDEParams()).price(product, _flat(env))
    bsm = KITerminationSnowballPDESolver(PDEParams()).price(product, env)
    assert abs(lv - bsm) <= 1e-9
    check_grid(lv, "ki_termination", market)


def test_local_vol_n1_pde_agrees_with_local_vol_mc_on_a_skewed_surface():
    product, env = _n1("1y_flat_s85")
    skew = _skew(env)
    pde = LocalVolKITerminationSnowballPDESolver(PDEParams()).price(product, skew)
    mc = LocalVolSnowballMCEngine(MCParams(num_paths=100_000, seed=7), max_sde_step_days=1.0)
    value = mc.price(product, skew)
    se = mc.get_last_std_error()
    assert abs(pde - value) <= 3.0 * se, (pde, value, se)
    # and not the plain snowball on the same surface (88.887, pinned below)
    assert pde < 88.0


def test_local_vol_n1_pde_event_statistics_are_the_termination_family():
    product, env = _n1("1y_flat_s85")
    solver = LocalVolKITerminationSnowballPDESolver(PDEParams())
    stats = solver.calculate_event_stats(product, _flat(env))
    assert stats.product_family == "ki_termination"
    assert abs(stats.pv - solver.price(product, _flat(env))) <= 1e-9


def test_local_vol_n1_pde_greeks_run_on_the_surface():
    product, env = _n1("1y_flat_s85")
    greeks = LocalVolKITerminationSnowballPDESolver(PDEParams()).calculate_greeks(product, _flat(env))
    bsm = KITerminationSnowballPDESolver(PDEParams()).calculate_greeks(product, env)
    assert greeks["delta"] == pytest.approx(bsm["delta"], abs=1e-6)


def test_local_vol_plain_snowball_pde_is_unchanged():
    product, env = _plain("1y_flat_s85")
    # computed before the N1 solver existed (2026-12-11, PDEParams(), skewed surface above), then moved from
    # 88.88732908022597 by the grid-reach check (2026-12-29; 88.8872 on a 1900-node, 6-deviation grid)
    assert LocalVolSnowballPDESolver(params=PDEParams()).price(product, _skew(env)) == pytest.approx(
        88.89032423609669, rel=0, abs=1e-9)


def test_replay_day_engines_hand_the_product_to_the_vol_model_factory(monkeypatch):
    """``_calibrate_day`` passes every replay's product, so the factory can route N1 (and DCN) by type."""
    import quantark.backtest.replay.engine as replay_engine

    seen = []
    monkeypatch.setattr(replay_engine, "create_vol_model_engine", lambda **kw: seen.append(kw.get("product")))
    product, _ = _n1("1y_flat")
    owner = SimpleNamespace(
        config=SimpleNamespace(
            engine_config=SimpleNamespace(vol_model="localvol", vol_model_solver="pde", pde_params=None,
                                          mc_params=None, vol_model_engine_options={},
                                          resolve_vol_model_mc_method=lambda: None),
            market_data=SimpleNamespace(surface_history=SimpleNamespace(surface_for=lambda d: None)),
            delta_bump_size=None, gamma_bump_size=None),
        _calibrator=SimpleNamespace(calibrate=lambda model, artifact: SimpleNamespace(record={})),
        _replays=[SimpleNamespace(product=product)])
    replay_engine.ReplayBacktestEngine._calibrate_day(owner, pd.Timestamp("2026-01-05"))
    assert seen == [product]


# --- Heston / SLV 2D ADI: N1 priced with the knock-in termination seed -------------------------------------------

#: HESTON is the 22% flat-vol limit, so the ADI N1 price tends to the 1D BSM termination PDE (87.8230). Measured
#: 2026-12-13, ADI - 1D: +0.0704 (60x12x126, SMALL_ADI), +0.0621 (120x12x252), +0.0109 (240x12x504) -- grid error,
#: shrinking. The old route priced N1 as the plain snowball, 0.78 higher on the same ADI grid.
N1_ADI_SMALL_GRID_TOL = 0.1
N1_TERMINATION_EFFECT_FLOOR = 0.6


def _adi_routes(env):
    return ((HestonSnowballPDESolver(HESTON, **SMALL_ADI), env),
            (HestonSLVSnowballPDESolver(HESTON, leverage_surface=_unit_leverage(), **SMALL_ADI), _flat(env)))


def test_heston_and_slv_adi_price_n1_with_its_termination():
    product, env = _n1("1y_flat_s85")
    plain, _ = _plain("1y_flat_s85")
    reference = KITerminationSnowballPDESolver().price(product, env)
    for solver, pricing_env in _adi_routes(env):
        value = solver.price(product, pricing_env)
        assert value == pytest.approx(reference, abs=N1_ADI_SMALL_GRID_TOL)
        assert solver.price(plain, pricing_env) - value > N1_TERMINATION_EFFECT_FLOOR
        assert math.isfinite(solver.calculate_greeks(product, pricing_env)["delta"])


def test_heston_and_slv_adi_n1_event_statistics_reconcile():
    product, env = _n1("1y_flat_s85")
    for solver, pricing_env in _adi_routes(env):
        stats = solver.calculate_event_stats(product, pricing_env)
        assert stats.product_family == "ki_termination"
        assert stats.pv == solver.price(product, pricing_env)
        assert abs(stats.reconciliation_error) < 1e-10
        assert stats.termination.probability.sum() == pytest.approx(stats.knock_in.probability, abs=1e-12)


def test_heston_adi_n1_on_the_flat_vol_surrogate_statistics():
    product, env = _n1("1y_flat_s85")
    solver = HestonSnowballPDESolver(HESTON, statistics="flat_vol_surrogate", **SMALL_ADI)
    stats = solver.calculate_event_stats(product, env, npv=88.0)
    assert stats.product_family == "ki_termination"
    assert stats.pv == 88.0
    assert 0.0 < stats.termination.probability.sum() < 1.0


#: The Heston / SLV ADI pins below were captured on arm64 (numpy 2.4.6, scipy 1.17.1). x86_64 CI (numpy 2.5.5,
#: scipy 1.18.1) prices them 8.6e-7 / 5.2e-7 relative lower (88.67384889573137, 99.34775758713441), the same on
#: py3.10-3.13; numba and TZ are ruled out, the platform cause is not isolated (open item). A guard that touched the
#: plain march would raise or move the price far more than this bound.
HESTON_ADI_PLATFORM_REL = 1e-5


def test_heston_and_slv_adi_plain_snowball_is_unchanged():
    product, env = _plain("1y_flat_s85")
    # computed before the guard (2026-12-11, n_x=60, n_v=12, n_t=126)
    assert HestonSnowballPDESolver(HESTON, **SMALL_ADI).price(product, env) == pytest.approx(
        88.67392489546296, rel=HESTON_ADI_PLATFORM_REL, abs=0)
    assert HestonSLVSnowballPDESolver(HESTON, leverage_surface=_unit_leverage(), **SMALL_ADI).price(
        product, _flat(env)) == pytest.approx(88.67392489546296, rel=HESTON_ADI_PLATFORM_REL, abs=0)


# --- Heston / SLV 2D ADI: a KO-reset with a reset trigger refused --------------------------------------------------

def _ko_reset(cell="conditional", **overrides):
    c, m = CONTRACTS[cell], MARKETS["1y_flat"]
    return B.ko_reset_trigger(c, m, **overrides), B.env(m)


@pytest.mark.parametrize("cell", ["conditional", "conditional_triggered"])
@pytest.mark.parametrize("operation", ["price", "calculate_greeks", "calculate_event_stats"])
def test_heston_and_slv_ko_reset_adi_refuse_a_reset_trigger(cell, operation):
    product, env = _ko_reset(cell)
    for solver, pricing_env in (
            (HestonKOResetSnowballPDESolver(HESTON, **SMALL_ADI), env),
            (HestonSLVKOResetSnowballPDESolver(HESTON, leverage_surface=_unit_leverage(), **SMALL_ADI), _flat(env))):
        with pytest.raises(NotImplementedError, match="TODO\\(owner\\)"):
            getattr(solver, operation)(product, pricing_env)


def test_heston_ko_reset_adi_refuses_a_reset_trigger_on_the_surrogate_statistics():
    product, env = _ko_reset()
    solver = HestonKOResetSnowballPDESolver(HESTON, statistics="flat_vol_surrogate", **SMALL_ADI)
    with pytest.raises(NotImplementedError, match="TODO\\(owner\\)"):
        solver.calculate_event_stats(product, env, npv=97.0)


def test_heston_ko_reset_adi_without_a_trigger_is_unchanged():
    product, env = _ko_reset(reset_trigger_barrier=None, post_trigger_rebate_rate=None)
    # computed before the guard (2026-12-11, n_x=60, n_v=12, n_t=126)
    assert HestonKOResetSnowballPDESolver(HESTON, **SMALL_ADI).price(product, env) == pytest.approx(
        99.34780951916449, rel=HESTON_ADI_PLATFORM_REL, abs=0)
