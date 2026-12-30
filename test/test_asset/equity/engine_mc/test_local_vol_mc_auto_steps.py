"""Local-vol and Heston-SLV Snowball and Phoenix Monte Carlo take daily steps across long observation intervals.

One Euler step per interval froze the local vol at the interval's start: on stored index surfaces a one-year note was
off by up to 0.22 per 100 with monthly observations and 0.41 with quarterly ones. The reference is the local-vol PDE.
The SLV engines are held to the same PDE at zero vol of vol, where their leverage times sqrt(v) is the local vol.
"""
from dataclasses import replace
from datetime import datetime

import numpy as np
import pytest

from quantark.asset.equity.engine.mc.phoenix_vol_mc_engines import (
    HestonPhoenixMCEngine,
    HestonSLVPhoenixMCEngine,
    HestonSLVQEPhoenixMCEngine,
    LocalVolPhoenixMCEngine,
)
from quantark.asset.equity.engine.mc.richardson import richardson_pair_price
from quantark.asset.equity.engine.mc.snowball_vol_mc_engines import (
    HestonSLVQESnowballMCEngine,
    HestonSLVSnowballMCEngine,
    HestonSnowballMCEngine,
    LocalVolSnowballMCEngine,
)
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
from quantark.volmodels.slv.leverage import LeverageSurface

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


def _slv(cls, eta=0.0):
    return lambda params=None, **kw: cls(HESTON, params=params, eta=eta, **kw)


CASES = {"snowball": (LocalVolSnowballMCEngine, LocalVolSnowballPDESolver, _snowball),
         "phoenix": (LocalVolPhoenixMCEngine, LocalVolPhoenixPDESolver, _phoenix),
         "slv_snowball": (_slv(HestonSLVSnowballMCEngine), LocalVolSnowballPDESolver, _snowball),
         "slv_qe_snowball": (_slv(HestonSLVQESnowballMCEngine), LocalVolSnowballPDESolver, _snowball),
         "slv_phoenix": (_slv(HestonSLVPhoenixMCEngine), LocalVolPhoenixPDESolver, _phoenix),
         "slv_qe_phoenix": (_slv(HestonSLVQEPhoenixMCEngine), LocalVolPhoenixPDESolver, _phoenix)}
ROUTES = {"pseudo": dict(params=MCParams(num_paths=1 << 15, seed=7, use_antithetic=True)),
          "quasi": dict(params=MCParams(num_paths=1 << 14, seed=7, use_antithetic=False),
                        method=MonteCarloMethod.QUASI),
          "randomized": dict(params=MCParams(num_paths=1 << 13, seed=7, use_antithetic=False, rqmc_min_batches=4,
                                             rqmc_max_batches=4),
                             method=MonteCarloMethod.RANDOMIZED_QUASI)}
#: the same routes on few paths, for equalities that hold path by path
SMALL = {name: dict(kw, params=replace(kw["params"], num_paths=2048))
         for name, kw in ROUTES.items()}


@pytest.mark.parametrize("route", list(ROUTES))
@pytest.mark.parametrize("name", list(CASES))
def test_quarterly_notes_reprice_the_pde_by_default(name, route):
    engine_cls, pde_cls, make = CASES[name]
    env, product = _env(), make(QUARTERLY)
    lv = _local_vol(env)
    reference = pde_cls(params=PDEParams(), local_vol_surface=lv).price(product, env)
    default = engine_cls(local_vol_surface=lv, **ROUTES[route]).price(product, env)
    one_step = engine_cls(local_vol_surface=lv, max_sde_step_days=None, **ROUTES[route]).price(product, env)
    # pseudo-random draws: four standard errors of about 0.05
    assert abs(default - reference) < (0.20 if route == "pseudo" else 0.10)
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
    for route in SMALL.values():
        a = engine_cls(**route)
        assert a.price(product, env) == engine_cls(max_sde_step_days=None, **route).price(product, env)
        assert a._substep_counts is None and "cap" not in a._rqmc_scheme_label()


@pytest.mark.parametrize("name", list(CASES))
def test_automatic_steps_are_the_explicit_daily_cap(name):
    engine_cls, _, make = CASES[name]
    env, product = _env(), make(QUARTERLY)
    for route in SMALL.values():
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
    engine = engine_cls(**SMALL["randomized"])
    spec = engine.build_rqmc_session_spec(make(QUARTERLY), _env())
    counts = engine._substep_counts
    assert spec.time_steps == 4 and len(counts) == 4 and counts.sum() >= 240
    assert spec.dimension == engine._rqmc_streams_per_step() * counts.sum()
    assert spec.scheme.endswith("+cap:auto")


def test_richardson_pairs_keep_their_own_step_sizes():
    env, product = _env(), _snowball(QUARTERLY)

    def factory(**kw):
        return lambda n: LocalVolSnowballMCEngine(MCParams(num_paths=2048, seed=10 + n), substeps_per_interval=n, **kw)

    pair = richardson_pair_price(factory(), product, env)
    assert pair == richardson_pair_price(factory(max_sde_step_days=None), product, env)


def _leverage():
    strikes = 100.0 * np.exp(np.linspace(-0.8, 0.8, 11))
    smile = np.linspace(1.15, 0.90, strikes.size)
    return LeverageSurface(time_grid=np.linspace(0.0, 1.0, 4), strike_grid=strikes,
                           leverage_grid=np.vstack([smile, 0.75 * smile + 0.25, 0.5 * smile + 0.5, np.ones_like(smile)]))


@pytest.mark.parametrize("flags", [
    dict(rqmc_heston_conditional_control=True),
    dict(rqmc_heston_conditional_control=True, rqmc_spot_bridge_strata=2),
    dict(rqmc_heston_conditional_control=True, rqmc_spot_strata=2, rqmc_spot_antithetic=True),
    dict(rqmc_heston_conditional_control=True, rqmc_frozen_leverage_conditional_control=True,
         rqmc_conditional_control_only=True),
], ids=["control", "bridge_strata", "spot_strata", "control_only"])
def test_slv_conditioning_reads_the_contractual_nodes_under_a_cap(flags):
    """A cap that splits every interval alike is the uniform factor, through each conditioning route."""
    env, product = _env(), _snowball(QUARTERLY)
    kw = dict(params=MCParams(num_paths=2048, seed=5, use_antithetic=False), leverage_surface=_leverage(),
              method=MonteCarloMethod.RANDOMIZED_QUASI, **flags)
    cap = 0.25 * env.bus_days_in_year / 8 * (1 + 1e-6)
    capped = HestonSLVQESnowballMCEngine(HESTON, max_sde_step_days=cap, **kw)
    uniform = HestonSLVQESnowballMCEngine(HESTON, substeps_per_interval=8, **kw)
    assert capped.price(product, env) == uniform.price(product, env)
    assert list(capped._substep_counts) == [8, 8, 8, 8]
    assert np.isfinite(HestonSLVQESnowballMCEngine(HESTON, **kw).price(product, env))


@pytest.mark.parametrize("cls,make", [(HestonSLVSnowballMCEngine, _snowball), (HestonSLVQESnowballMCEngine, _snowball),
                                      (HestonSLVPhoenixMCEngine, _phoenix), (HestonSLVQEPhoenixMCEngine, _phoenix)])
def test_slv_daily_steps_have_converged(cls, make):
    env, product = _env(), make(QUARTERLY)

    def price(**kw):
        params = MCParams(num_paths=1 << 14, seed=7, use_antithetic=False)
        return cls(HESTON, params=params, method=MonteCarloMethod.QUASI, **kw).price(product, env)

    fine = price(max_sde_step_days=0.5)
    assert abs(price() - fine) < 0.10
    assert abs(price(max_sde_step_days=None) - fine) > 0.30


def test_an_injected_draw_block_keeps_its_own_steps():
    class Block:
        dimension, label, randomization_key = 3 * 4, "block", ("block",)

        def draws(self, *, n_paths, dt_array, batch_id):
            assert len(dt_array) == 4
            z = np.random.default_rng(3).standard_normal((3, n_paths, 4))
            return z[0], z[1], np.full((n_paths, 4), 0.5)

    kw = dict(params=MCParams(num_paths=1024, seed=5, use_antithetic=False), leverage_surface=_leverage(),
              method=MonteCarloMethod.QUASI, rqmc_qe_draw_provider=Block())
    assert np.isfinite(HestonSLVQESnowballMCEngine(HESTON, **kw).price(_snowball(QUARTERLY), _env()))
    with pytest.raises(ValidationError, match="rqmc_qe_draw_provider"):
        HestonSLVQESnowballMCEngine(HESTON, max_sde_step_days=1, **kw)


def test_heston_engines_do_not_split_by_default():
    assert HestonSnowballMCEngine(HESTON).max_sde_step_days is None
    assert HestonPhoenixMCEngine(HESTON).max_sde_step_days is None
    with pytest.raises(ValidationError, match="max_sde_step_days"):
        LocalVolSnowballMCEngine(max_sde_step_days="daily")
