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
    monkeypatch.setattr(engine, "_diffuse_fft", lambda v, *args: calls.append(("fft", np.shape(v))) or v)
    monkeypatch.setattr(engine, "_diffuse_with_bridge", lambda v, *args: calls.append(("bridge", np.shape(v))) or v)
    v_out, v_in = _surfaces(march)
    n = v_out.shape
    step = engine._step_kernel(march, 1)
    engine._diffuse_two_state(v_out, v_in, step, march.math_utils, (-0.3, False))
    engine._diffuse_two_state(v_out, v_in, step, march.math_utils, None)
    # without a bridge both states ride ONE diffusion as two rows (0.17.0, T8 L3a)
    assert calls == [("fft", n), ("bridge", n), ("fft", (2,) + n)]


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


# --- the shared terminal seed (0.17.0 T5): one per-node payoff loop for every V1 march ---------------------------


def _phoenix():
    from quantark.asset.equity.product.option.phoenix_config import CouponBarrierConfig
    from quantark.asset.equity.product.option.phoenix_option import PhoenixOption
    from quantark.asset.equity.product.option.snowball_config import PayoffConfig
    from quantark.util.calendar.day_counter import DayCountConvention
    from quantark.util.enum import CouponPayType

    return PhoenixOption(
        initial_price=100.0, strike=100.0, contract_multiplier=1.0, maturity=1.0,
        barrier_config=BarrierConfig(
            ko_barrier=103.0, ko_rate=0.0, ko_observation_type=ObservationType.DISCRETE,
            ko_observation_dates=[0.5, 1.0], ki_barrier=75.0, ki_observation_type=ObservationType.DISCRETE,
            ki_observation_dates=[0.5, 1.0], ki_continuous=False,
        ),
        coupon_config=CouponBarrierConfig(
            coupon_barrier=80.0, coupon_rate=0.02, coupon_pay_type=CouponPayType.INSTANT,
            day_count_convention=DayCountConvention.ACT_365, memory_coupon=True,
        ),
        payoff_config=PayoffConfig(rebate_rate=0.0, include_principal=True),
    )


_NODES = np.array([40.0, 74.999, 75.0, 75.001, 99.5, 100.0, 100.0 + 1e-9, 103.0, 180.0])


def test_maturity_payoff_arrays_equal_the_per_node_scalar_calls_bitwise():
    engine, env, product = SnowballQuadEngine(QuadParams(grid_points=201)), _env(), _snowball()
    v1_cash, v0_cash = engine._maturity_payoff_arrays(product, env, _NODES)
    expected_v1 = np.array([product.get_maturity_payoff_v1(s, pricing_env=env) for s in _NODES], dtype=float)
    expected_v0 = np.array([product.get_maturity_payoff_v0(s, pricing_env=env) for s in _NODES], dtype=float)
    assert v1_cash.dtype == np.float64 and v0_cash.dtype == np.float64
    assert np.array_equal(v1_cash, expected_v1) and np.array_equal(v0_cash, expected_v0)
    assert not np.array_equal(v1_cash, v0_cash)


def test_maturity_payoff_arrays_pass_the_phoenix_accumulated_coupons_keyword_bitwise():
    from quantark.asset.equity.engine.quad.v1.phoenix import PhoenixQuadEngine

    engine, env, product = PhoenixQuadEngine(QuadParams(grid_points=201)), _env(), _phoenix()
    v1_cash, v0_cash = engine._maturity_payoff_arrays(product, env, _NODES, accumulated_coupons=0.0)
    expected_v1 = np.array([product.get_maturity_payoff_v1(s, pricing_env=env) for s in _NODES], dtype=float)
    expected_v0 = np.array(
        [product.get_maturity_payoff_v0(s, accumulated_coupons=0.0, pricing_env=env) for s in _NODES], dtype=float)
    assert np.array_equal(v1_cash, expected_v1) and np.array_equal(v0_cash, expected_v0)
    # the statistics' seed is the same helper with the same keyword
    stats_v1, stats_v0 = engine._terminal_cash_surfaces(product, env, _NODES)
    assert np.array_equal(stats_v1, expected_v1) and np.array_equal(stats_v0, expected_v0)


def test_maturity_payoff_arrays_call_v1_on_every_node_then_v0_with_the_keywords():
    calls = []

    class Recorder:
        def get_maturity_payoff_v1(self, spot, **kwargs):
            calls.append(("v1", spot, kwargs))
            return spot + 1.0

        def get_maturity_payoff_v0(self, spot, **kwargs):
            calls.append(("v0", spot, kwargs))
            return spot - 1.0

    engine, env = SnowballQuadEngine(QuadParams(grid_points=201)), object()
    v1_cash, v0_cash = engine._maturity_payoff_arrays(Recorder(), env, [1.0, 2.0], accumulated_coupons=0.0)
    assert calls == [
        ("v1", 1.0, {"pricing_env": env}), ("v1", 2.0, {"pricing_env": env}),
        ("v0", 1.0, {"accumulated_coupons": 0.0, "pricing_env": env}),
        ("v0", 2.0, {"accumulated_coupons": 0.0, "pricing_env": env}),
    ]
    assert v1_cash.tolist() == [2.0, 3.0] and v0_cash.tolist() == [0.0, 1.0]


# --- KO-reset on the driver (0.17.0 T6): v_out stops living past the first schedule's end --------------------------


def test_ko_reset_diffuse_hook_holds_v_out_past_the_first_schedule_and_rolls_it_back_up_to_its_end(
        march_and_engine):
    from quantark.asset.equity.engine.quad.v1.ko_reset import KOResetSnowballQuadEngine

    _, march = march_and_engine
    engine = KOResetSnowballQuadEngine(QuadParams(grid_points=201))
    mu = march.math_utils
    pre_maturity = 0.5
    diffuse = engine._reset_diffuse(mu, None, pre_maturity)
    v_out, v_in = _surfaces(march)
    step = engine._step_kernel(march, 3)
    expected_in = engine._diffuse_fft(v_in, mu, step.omega, step.prefactor, step.alpha, step.beta, step.tau)
    expected_out = engine._diffuse_fft(v_out, mu, step.omega, step.prefactor, step.alpha, step.beta, step.tau)

    # past schedule 1's end: v_in rolls back, v_out is held (the same object)
    out, inn = diffuse(3, 0.75, step, (v_out, v_in))
    assert out is v_out and np.array_equal(inn, expected_in)
    # at schedule 1's end (and within the contract clock's instant of it) and before it: both roll back, bitwise
    for obs_time in (pre_maturity, pre_maturity + 5e-11, 0.25):
        out, inn = diffuse(3, obs_time, step, (v_out, v_in))
        assert np.array_equal(out, expected_out) and np.array_equal(inn, expected_in)


def test_ko_reset_diffuse_hook_carries_the_bridge_through_the_engine(march_and_engine, monkeypatch):
    from quantark.asset.equity.engine.quad.v1.ko_reset import KOResetSnowballQuadEngine

    _, march = march_and_engine
    engine = KOResetSnowballQuadEngine(QuadParams(grid_points=201))
    calls = []
    monkeypatch.setattr(engine, "_diffuse_fft", lambda v, *args: calls.append("fft") or v)
    monkeypatch.setattr(engine, "_diffuse_with_bridge", lambda v, *args: calls.append(("bridge", args[4])) or v)
    diffuse = engine._reset_diffuse(march.math_utils, (-0.3, False), 0.5)
    v_out, v_in = _surfaces(march)
    step = engine._step_kernel(march, 2)
    diffuse(2, 0.25, step, (v_out, v_in))
    diffuse(2, 0.75, step, (v_out, v_in))
    assert calls == ["fft", ("bridge", -0.3), "fft"]
