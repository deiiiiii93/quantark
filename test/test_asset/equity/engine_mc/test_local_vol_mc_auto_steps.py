"""Local-vol Snowball and Phoenix Monte Carlo take daily steps across long observation intervals by default.

One Euler step per interval froze the local vol at the interval's start: on stored index surfaces a one-year note was
off by up to 0.22 per 100 with monthly observations and 0.41 with quarterly ones. The reference is the local-vol PDE.
"""
from datetime import datetime

import numpy as np
import pytest

from quantark.asset.equity.engine.mc.phoenix_vol_mc_engines import HestonPhoenixMCEngine, LocalVolPhoenixMCEngine
from quantark.asset.equity.engine.mc.richardson import richardson_pair_price
from quantark.asset.equity.engine.mc.snowball_vol_mc_engines import HestonSnowballMCEngine, LocalVolSnowballMCEngine
from quantark.asset.equity.engine.pde import LocalVolSnowballPDESolver
from quantark.asset.equity.engine.pde.phoenix_vol_pde_solvers import LocalVolPhoenixPDESolver
from quantark.asset.equity.param import MCParams, PDEParams
from quantark.asset.equity.product.option.phoenix_config import CouponBarrierConfig
from quantark.asset.equity.product.option.phoenix_option import PhoenixOption
from quantark.asset.equity.product.option.snowball_config import BarrierConfig
from quantark.asset.equity.product.option.snowball_option import SnowballOption
from quantark.param import FlatDividendYield, FlatRateCurve, GridVolSurface, SpotQuote
from quantark.priceenv import PricingEnvironment
from quantark.util.enum import ObservationType
from quantark.util.enum.engine_enums import MonteCarloMethod
from quantark.util.exceptions import ValidationError
from quantark.volmodels.heston import HestonParams
from quantark.volmodels.localvol import build_dupire_local_vol

HESTON = HestonParams(v0=0.04, kappa=2.0, theta=0.04, sigma=0.3, rho=-0.5)
QUARTERLY = tuple(np.arange(1, 5) / 4)
#: longest interval 11 calendar days: a Spring Festival closure
DAILY_WITH_HOLIDAY = tuple(np.concatenate([np.arange(1, 30), np.arange(40, 61)]) / 365)


def _env():
    strikes = 100.0 * np.exp(np.linspace(-0.6, 0.6, 13))
    k = np.log(strikes / 100.0)
    # near-dated vol well above the year's: the level a single step freezes is far from the interval's average
    vols = [0.20 + 0.15 * np.exp(-4 * t) - 0.20 * k / np.sqrt(1 + 10 * t) + 0.15 * k * k for t in (0.1, 0.25, 0.5, 1.0)]
    surface = GridVolSurface(list(strikes), [0.1, 0.25, 0.5, 1.0], np.clip(np.array(vols), 0.08, None))
    return PricingEnvironment(rate_curve=FlatRateCurve(0.02), valuation_date=datetime(2026, 1, 1),
                              spot_quote=SpotQuote(spot=100.0), vol_surface=surface, div_yield=FlatDividendYield(0.04))


def _local_vol(env):
    return build_dupire_local_vol(env.vol_surface, spot=env.spot, rate_curve=env.rate_curve,
                                  div_yield=env.get_div_yield)


def _barriers(times, **kw):
    return BarrierConfig(ko_barrier=103.0, ko_observation_dates=list(times), ki_barrier=80.0,
                         ki_continuous=False, ki_observation_type=ObservationType.DISCRETE,
                         ki_observation_dates=list(times), **kw)


def _snowball(times):
    return SnowballOption(initial_price=100.0, strike=100.0, contract_multiplier=1.0, maturity=times[-1],
                          barrier_config=_barriers(times, ko_rate=0.12))


def _phoenix(times):
    return PhoenixOption(initial_price=100.0, strike=100.0, contract_multiplier=1.0, maturity=times[-1],
                         barrier_config=_barriers(times, ko_rate=0.0),
                         coupon_config=CouponBarrierConfig(coupon_barrier=85.0, coupon_rate=0.03))


CASES = {"snowball": (LocalVolSnowballMCEngine, LocalVolSnowballPDESolver, _snowball),
         "phoenix": (LocalVolPhoenixMCEngine, LocalVolPhoenixPDESolver, _phoenix)}
ROUTES = {"pseudo": dict(params=MCParams(num_paths=1 << 16, seed=7, use_antithetic=True)),
          "quasi": dict(params=MCParams(num_paths=1 << 15, seed=7, use_antithetic=False),
                        method=MonteCarloMethod.QUASI),
          "randomized": dict(params=MCParams(num_paths=1 << 15, seed=7, use_antithetic=False),
                             method=MonteCarloMethod.RANDOMIZED_QUASI)}


@pytest.mark.parametrize("route", list(ROUTES))
@pytest.mark.parametrize("name", list(CASES))
def test_quarterly_notes_reprice_the_pde_by_default(name, route):
    engine_cls, pde_cls, make = CASES[name]
    env, product = _env(), make(QUARTERLY)
    lv = _local_vol(env)
    reference = pde_cls(params=PDEParams(), local_vol_surface=lv).price(product, env)
    default = engine_cls(local_vol_surface=lv, **ROUTES[route]).price(product, env)
    one_step = engine_cls(local_vol_surface=lv, max_sde_step_days=None, **ROUTES[route]).price(product, env)
    assert abs(default - reference) < 0.10
    assert abs(one_step - reference) > 0.30                   # what the default used to be


def test_one_step_survival_reprices_the_pde_by_default():
    env, product = _env(), _snowball(QUARTERLY)
    lv = _local_vol(env)
    reference = LocalVolSnowballPDESolver(params=PDEParams(), local_vol_surface=lv).price(product, env)
    price = LocalVolSnowballMCEngine(local_vol_surface=lv, estimator="one_step_survival", method=MonteCarloMethod.QUASI,
                                     params=MCParams(num_paths=1 << 15, seed=7, use_antithetic=False)).price(product, env)
    assert abs(price - reference) < 0.10


@pytest.mark.parametrize("times", [DAILY_WITH_HOLIDAY, tuple(np.arange(1, 9) * 7 / 365)], ids=["daily", "weekly"])
@pytest.mark.parametrize("name", list(CASES))
def test_daily_and_weekly_schedules_keep_their_prices(name, times):
    engine_cls, _, make = CASES[name]
    env, product = _env(), make(times)
    for route in ROUTES.values():
        a = engine_cls(**route)
        assert a.price(product, env) == engine_cls(max_sde_step_days=None, **route).price(product, env)
        assert a._substep_counts is None and "cap" not in a._rqmc_scheme_label()


@pytest.mark.parametrize("name", list(CASES))
def test_automatic_steps_are_the_explicit_daily_cap(name):
    engine_cls, _, make = CASES[name]
    env, product = _env(), make(QUARTERLY)
    for route in ROUTES.values():
        assert engine_cls(**route).price(product, env) == engine_cls(max_sde_step_days=1, **route).price(product, env)


@pytest.mark.parametrize("name", list(CASES))
def test_explicit_substeps_take_precedence(name):
    engine_cls, _, make = CASES[name]
    env, product, p = _env(), make(QUARTERLY), MCParams(num_paths=2048, seed=5)
    engine = engine_cls(p, substeps_per_interval=2)
    assert engine.price(product, env) == engine_cls(p, substeps_per_interval=2, max_sde_step_days=None).price(product, env)
    assert engine._substep_counts is None


@pytest.mark.parametrize("name", list(CASES))
def test_the_session_plan_counts_the_steps_it_draws(name):
    engine_cls, _, make = CASES[name]
    engine = engine_cls(**ROUTES["randomized"])
    spec = engine.build_rqmc_session_spec(make(QUARTERLY), _env())
    counts = engine._substep_counts
    assert spec.time_steps == 4 and len(counts) == 4 and spec.dimension == counts.sum() >= 240
    assert spec.scheme.endswith("+cap:auto")


def test_richardson_pairs_keep_their_own_step_sizes():
    env, product = _env(), _snowball(QUARTERLY)

    def factory(**kw):
        return lambda n: LocalVolSnowballMCEngine(MCParams(num_paths=2048, seed=10 + n), substeps_per_interval=n, **kw)

    pair = richardson_pair_price(factory(), product, env)
    assert pair == richardson_pair_price(factory(max_sde_step_days=None), product, env)


def test_stochastic_vol_engines_do_not_split_by_default():
    assert HestonSnowballMCEngine(HESTON).max_sde_step_days is None
    assert HestonPhoenixMCEngine(HESTON).max_sde_step_days is None
    with pytest.raises(ValidationError, match="max_sde_step_days"):
        LocalVolSnowballMCEngine(max_sde_step_days="daily")
