"""The shared QUAD V1 march (``quad/v1/march.py``, 0.17.0 T4): the two-state step and the backward driver."""

from datetime import datetime

import numpy as np
import pytest

from quantark.asset.equity.engine.quad.v1.march import V1MarchMixin
from quantark.asset.equity.engine.quad.v1.snowball import SnowballQuadEngine
from quantark.asset.equity.param import QuadParams
from quantark.asset.equity.product.option.snowball_config import BarrierConfig
from quantark.asset.equity.product.option.snowball_option import SnowballOption
from quantark.param import ContinuousDividendYield, FlatRateCurve, FlatVolSurface, SpotQuote
from quantark.priceenv import PricingEnvironment
from quantark.util.enum import ObservationType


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


@pytest.fixture
def march_and_engine():
    engine = SnowballQuadEngine(QuadParams(grid_points=201))
    env = _env()
    times = engine._march_times(env, [0.25, 0.5, 0.75, 1.0], [0.5, 1.0], 1.0, ki_continuous=False)
    march = engine._march_setup(
        env, _snowball(), times, spot=100.0, maturity=1.0, rate=0.03, div=0.01, vol=0.2, ki_times=[0.5, 1.0],
        lattice_targets=lambda reachable: (0.0, ()), level_groups=(), reachability_records=None,
    )
    return engine, march


def _surfaces(march):
    spots = march.spot_grid
    return np.maximum(spots - 100.0, 0.0), np.minimum(spots / 100.0, 1.2)


def test_snowball_engine_inherits_the_march_mixin():
    assert issubclass(SnowballQuadEngine, V1MarchMixin)
    assert SnowballQuadEngine._march_backward is V1MarchMixin._march_backward


def test_two_state_step_without_a_bridge_is_two_fft_diffusions_bitwise(march_and_engine):
    engine, march = march_and_engine
    v_out, v_in = _surfaces(march)
    step = engine._step_kernel(march, 2)
    mu = march.math_utils
    out, inn = engine._diffuse_two_state(v_out, v_in, step, mu, None)
    expected_in = engine._diffuse_fft(v_in, mu, step.omega, step.prefactor, step.alpha, step.beta, step.tau)
    expected_out = engine._diffuse_fft(v_out, mu, step.omega, step.prefactor, step.alpha, step.beta, step.tau)
    assert np.array_equal(out, expected_out) and np.array_equal(inn, expected_in)


def test_two_state_step_with_a_bridge_reads_the_undiffused_knocked_in_surface(march_and_engine):
    engine, march = march_and_engine
    v_out, v_in = _surfaces(march)
    step = engine._step_kernel(march, 2)
    mu = march.math_utils
    log_ki = float(np.log(0.75))
    out, inn = engine._diffuse_two_state(v_out, v_in, step, mu, (log_ki, False))
    expected_out = engine._diffuse_with_bridge(
        v_out, v_in, mu, step.omega, step.prefactor, log_ki, step.alpha, step.beta, step.vol, step.dt, step.tau,
        False)
    expected_in = engine._diffuse_fft(v_in, mu, step.omega, step.prefactor, step.alpha, step.beta, step.tau)
    assert np.array_equal(out, expected_out) and np.array_equal(inn, expected_in)


def test_two_state_step_can_hold_the_out_state(march_and_engine):
    engine, march = march_and_engine
    v_out, v_in = _surfaces(march)
    step = engine._step_kernel(march, 1)
    out, inn = engine._diffuse_two_state(v_out, v_in, step, march.math_utils, None, diffuse_out=False)
    assert out is v_out
    expected_in = engine._diffuse_fft(
        v_in, march.math_utils, step.omega, step.prefactor, step.alpha, step.beta, step.tau)
    assert np.array_equal(inn, expected_in)


def test_two_state_step_goes_through_the_engine_methods(march_and_engine, monkeypatch):
    engine, march = march_and_engine
    calls = []
    monkeypatch.setattr(engine, "_diffuse_fft", lambda v, *args: calls.append("fft") or v)
    monkeypatch.setattr(engine, "_diffuse_with_bridge", lambda v, *args: calls.append("bridge") or v)
    v_out, v_in = _surfaces(march)
    step = engine._step_kernel(march, 1)
    engine._diffuse_two_state(v_out, v_in, step, march.math_utils, (-0.3, False))
    engine._diffuse_two_state(v_out, v_in, step, march.math_utils, None)
    assert calls == ["fft", "bridge", "fft", "fft"]


def test_march_visits_steps_backward_observe_then_after_event_then_diffuse(march_and_engine):
    engine, march = march_and_engine
    calls = []

    def observe(step_index, obs_time, state):
        calls.append(("observe", step_index, obs_time))
        return state

    def after_event(step_index, obs_time, step, state):
        calls.append(("after_event", step_index, obs_time, step.tau))

    def diffuse(step_index, obs_time, step, state):
        calls.append(("diffuse", step_index, obs_time))
        return state + 1

    final = engine._march_backward(march, 0, observe=observe, after_event=after_event, diffuse=diffuse)
    n = len(march.times)
    assert final == n
    expected = []
    for k in range(n, 0, -1):
        t = march.times[k - 1]
        expected += [("observe", k, t), ("after_event", k, t, float(march.tau[k])), ("diffuse", k, t)]
    assert calls == expected


def test_march_default_diffusion_is_the_two_state_step(march_and_engine):
    engine, march = march_and_engine
    v_out, v_in = _surfaces(march)
    final_out, final_in = engine._march_backward(
        march, (v_out, v_in), observe=lambda k, t, state: state)
    out, inn = v_out, v_in
    for k in range(len(march.times), 0, -1):
        out, inn = engine._diffuse_two_state(out, inn, engine._step_kernel(march, k), march.math_utils, None)
    assert np.array_equal(final_out, out) and np.array_equal(final_in, inn)


def test_march_default_diffusion_carries_the_bridge(march_and_engine, monkeypatch):
    engine, march = march_and_engine
    seen = []
    monkeypatch.setattr(engine, "_diffuse_with_bridge", lambda v, v_in, mu, omega, pre, log_ki, *rest:
                        seen.append((log_ki, rest[-1])) or v)
    v_out, v_in = _surfaces(march)
    engine._march_backward(march, (v_out, v_in), observe=lambda k, t, state: state, bridge=(-0.25, True))
    assert seen == [(-0.25, True)] * len(march.times)


def test_a_diffuse_hook_replaces_the_default(march_and_engine, monkeypatch):
    engine, march = march_and_engine
    monkeypatch.setattr(engine, "_diffuse_fft", lambda *args: pytest.fail("the default diffusion ran"))
    final = engine._march_backward(
        march, ["seed"], observe=lambda k, t, state: state + [k], diffuse=lambda k, t, step, state: state)
    assert final == ["seed"] + list(range(len(march.times), 0, -1))
