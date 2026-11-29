"""The shared QUAD V1 march setup (``quad/v1/setup.py``, 0.17.0 T3): ``_march_times`` and ``_march_setup``."""

from datetime import datetime

import numpy as np
import pytest

from quantark.asset.equity.engine.quad.v1.ko_reset import KOResetSnowballQuadEngine
from quantark.asset.equity.engine.quad.v1.setup import MarchGrid, V1SetupMixin
from quantark.asset.equity.engine.quad.v1.snowball import SnowballQuadEngine
from quantark.asset.equity.param import QuadParams
from quantark.asset.equity.product.option.observation_schedule import ObservationRecord
from quantark.asset.equity.product.option.snowball_config import BarrierConfig
from quantark.asset.equity.product.option.snowball_option import SnowballOption
from quantark.param import ContinuousDividendYield, FlatRateCurve, FlatVolSurface, SpotQuote
from quantark.priceenv import PricingEnvironment
from quantark.util.enum import ObservationType
from quantark.util.exceptions import ValidationError


def _env():
    return PricingEnvironment(
        spot_quote=SpotQuote(spot=100.0), vol_surface=FlatVolSurface(volatility=0.2),
        rate_curve=FlatRateCurve(rate=0.03), div_yield=ContinuousDividendYield(div_yield=0.01),
        valuation_date=datetime(2024, 1, 1),
    )


def _snowball():
    return SnowballOption(
        initial_price=100.0, strike=100.0, contract_multiplier=1.0, maturity=1.0, is_reverse=False,
        barrier_config=BarrierConfig(
            ko_barrier=103.0, ko_rate=0.15, ko_observation_type=ObservationType.DISCRETE,
            ko_observation_dates=[0.25, 0.5, 0.75, 1.0], ki_barrier=75.0,
            ki_observation_type=ObservationType.DISCRETE, ki_observation_dates=[0.5, 1.0], ki_continuous=False,
        ),
    )


def _setup(engine, product, env, **overrides):
    times = engine._march_times(env, [0.25, 0.5, 0.75, 1.0], [0.5, 1.0], 1.0, ki_continuous=False)
    kwargs = dict(
        spot=100.0, maturity=1.0, rate=0.03, div=0.01, vol=0.2, ki_times=[0.5, 1.0],
        lattice_targets=lambda reachable: (0.0, ()), level_groups=(),
    )
    kwargs.update(overrides)
    return engine._march_setup(env, product, times, **kwargs)


def test_snowball_engine_inherits_the_setup_mixin():
    assert issubclass(SnowballQuadEngine, V1SetupMixin)
    assert SnowballQuadEngine._merge_times is V1SetupMixin._merge_times


def test_march_times_adds_settlement_nodes_only_when_asked():
    engine = SnowballQuadEngine(QuadParams(grid_points=201))
    records = [ObservationRecord(observation_time=0.5, settlement_time=0.52, barrier=103.0, payoff=1.0)]
    plain = engine._march_times(_env(), [0.5], [], 1.0, ki_continuous=False)
    recorded = engine._march_times(_env(), [0.5], [], 1.0, ki_continuous=False, settlement_records=records)
    assert plain == [0.5, 1.0]
    assert recorded == [0.5, 0.52, 1.0]


def test_march_setup_coefficients_are_the_marches_formulas():
    engine = SnowballQuadEngine(QuadParams(grid_points=201))
    march = _setup(engine, _snowball(), _env(), reachability_records=None)
    assert isinstance(march, MarchGrid)
    vol, dt = march.vol_vec, march.dt
    np.testing.assert_array_equal(march.tau, 0.5 * vol * vol * dt)
    mu = march.rate_vec - march.div_vec - 0.5 * vol * vol
    np.testing.assert_array_equal(march.alpha_vec, mu / (vol * vol))
    np.testing.assert_array_equal(march.beta_vec, mu ** 2 / vol ** 4 + 2.0 * march.rate_vec / (vol * vol))
    np.testing.assert_array_equal(march.spot_grid, 100.0 * np.exp(march.grid))
    assert march.reachable_ko == ()
    assert march.first_coefficients == (float(march.tau[1]), float(march.alpha_vec[1]), float(march.beta_vec[1]))


def test_reachability_runs_only_on_the_records_given_and_records_ignored_on_request():
    engine = SnowballQuadEngine(QuadParams(grid_points=201))
    product, env = _snowball(), _env()
    records = product.resolve_ko_observations(env)
    seen = []
    march = _setup(engine, product, env, reachability_records=records,
                   lattice_targets=lambda reachable: seen.append(reachable) or (0.0, ()))
    assert march.reachable_ko == seen[0] and len(march.reachable_ko) == len(records)
    assert "_last_ignored_ko_observation_indices" not in engine.__dict__
    _setup(engine, product, env, reachability_records=records, record_ignored=True)
    assert engine._last_ignored_ko_observation_indices == tuple(
        i for i, active in enumerate(march.reachable_ko) if not active)


def test_lattice_comes_first_when_it_sizes_on_a_given_vol_without_a_filter(monkeypatch):
    """KO-reset's order: the lattice is built before the step coefficients (it needs neither)."""
    engine = KOResetSnowballQuadEngine(QuadParams(grid_points=201))
    calls = []
    for name in ("_lattice", "_term_step_params", "_build_dt"):
        original = getattr(engine, name)
        monkeypatch.setattr(engine, name, lambda *a, _o=original, _n=name, **k: calls.append(_n) or _o(*a, **k))
    _setup(engine, _snowball(), _env(), sizing_vol=0.2)
    assert calls == ["_lattice", "_term_step_params", "_build_dt"]
    calls.clear()
    _setup(engine, _snowball(), _env(), reachability_records=[])
    assert calls == ["_term_step_params", "_build_dt", "_lattice"]


def test_sizing_vol_defaults_to_the_largest_step_vol(monkeypatch):
    engine = SnowballQuadEngine(QuadParams(grid_points=201))
    sized = []
    original = engine._size
    monkeypatch.setattr(engine, "_size", lambda product, maturity, vol, ki_times: sized.append(vol)
                        or original(product, maturity, vol, ki_times))
    march = _setup(engine, _snowball(), _env())
    _setup(engine, _snowball(), _env(), sizing_vol=0.37)
    assert sized == [float(np.max(march.vol_vec)), 0.37]


def test_a_step_without_variance_is_refused_only_when_required(monkeypatch):
    engine = SnowballQuadEngine(QuadParams(grid_points=201))
    original = engine._term_step_params

    def zero_vol_step(*args):
        rate_vec, div_vec, vol_vec = original(*args)
        vol_vec = vol_vec.copy()
        vol_vec[2] = 0.0
        return rate_vec, div_vec, vol_vec

    monkeypatch.setattr(engine, "_term_step_params", zero_vol_step)
    with pytest.raises(ValidationError, match="time step too small for quadrature solver"):
        _setup(engine, _snowball(), _env())
    with np.errstate(divide="ignore", invalid="ignore"):
        march = _setup(engine, _snowball(), _env(), require_positive_tau=False)
    assert march.tau[2] == 0.0
