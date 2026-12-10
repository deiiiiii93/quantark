"""CP2 checkpoint fixes on the carry family (params redesign 0.19.0).

1. A futures-built carry (``carry_invariant`` returned by the futures builders) declares, under ANY rate, the q
   curve's law combined with both rates' laws: a rate-bumped leg keeps the method / grid / intraday admissibility
   0.18 gave it (0.18: the q curve unchanged + the bumped rate).
2. The intraday frozen-market roll of a futures-built carry is the 0.18 rolled-q arithmetic, bitwise, with the
   translated law.
3. A dividend-input carry on the trading clock has a carry view next to a native (unwrapped) rate.
4. Node stresses of a term dividend curve act on its dividend VIEW (a ``q_shift`` is not stressed off).
5. A futures-built q at ``T < 0`` is the q curve's (pillar rate curves refuse negative times).
6. ``CarryCurve`` operations keep a subclass's type and state.
"""
from __future__ import annotations

import copy
import math
from datetime import datetime
from types import SimpleNamespace

import numpy as np
import pytest

from quantark.asset.equity.market import IndexFuturesCurve, IndexFuturesQuote
from quantark.backtest.replay.dividend_source import term_dividend_yield
from quantark.param import FlatRateCurve, FlatVolSurface, SpotQuote
from quantark.param.carry import CarryCurve, DividendCurve, FlatDividendYield
from quantark.param.curve.zero_curve import ZeroCurve
from quantark.param.curve.interpolation import CurveInterpolation
from quantark.param.extrapolation import RateExtrapolation
from test_param._legacy_rate_vol import LinearRateCurve, LogLinearRateCurve
from quantark.priceenv import CurveQuotingBasis, PricingEnvironment
from quantark.util.exceptions import ValidationError

from test_param import _legacy_consumers as legacy
from test_param._legacy_carry import ContinuousDividendYield, ShiftedDividendYield, futures_dividend_curve

D0 = datetime(2026, 1, 5)
SPOT = 100.0
QUOTES = [
    IndexFuturesQuote("A", 0.25, 99.5, 200.0),
    IndexFuturesQuote("B", 0.75, 99.0, 200.0),
    IndexFuturesQuote("C", 1.5, 98.0, 200.0),
]
RATE_PILLARS = [(0.5, 0.02), (1.0, 0.025), (2.0, 0.03)]
RATES = {
    "flat": lambda: FlatRateCurve(0.02),
    "zero": lambda: ZeroCurve(RATE_PILLARS),
    # the frozen 0.18 class: these tests feed the same rate object to the frozen 0.18 consumers
    "loglinear": lambda: LogLinearRateCurve(RATE_PILLARS),
}


def _futures_built(kind, rate):
    """(the 0.19 futures-built carry, the 0.18 q curve the builder returned) for ``kind``."""
    if kind == "single":
        div = term_dividend_yield(QUOTES[:1], spot=SPOT, rate_curve=rate, extrapolation="flat_q")
        q = QUOTES[0]
        old = ContinuousDividendYield(float(rate.get_rate(q.maturity)) - math.log(q.price / SPOT) / q.maturity)
        return div, old
    if kind == "multi_replay":
        div = term_dividend_yield(QUOTES, spot=SPOT, rate_curve=rate, extrapolation="flat_q")
        return div, futures_dividend_curve(IndexFuturesCurve("index", SPOT, list(QUOTES)), rate)
    curve = IndexFuturesCurve("X", SPOT, list(QUOTES))
    return curve.to_dividend_yield_curve(rate), futures_dividend_curve(curve, rate)


def _env(rate, div):
    return PricingEnvironment(rate_curve=rate, valuation_date=D0, spot_quote=SpotQuote(SPOT),
                              vol_surface=FlatVolSurface(0.2), div_yield=div)


# =========================================================================== 1. the rate-bumped leg keeps 0.18's model


@pytest.mark.parametrize("rate_name", sorted(RATES))
@pytest.mark.parametrize("kind", ["single", "multi", "multi_replay"])
def test_rate_bumped_futures_leg_keeps_the_018_coefficient_model(rate_name, kind):
    from quantark.asset.equity.engine.continuous_ki_support import continuous_coefficient_model
    from quantark.asset.equity.riskmeasures.greeks.bump_envs import build_rate_bumped_env
    from quantark.intraday.coefficients import _div_law, _rate_law

    rate = RATES[rate_name]()
    div, old_q = _futures_built(kind, rate)
    env = _env(rate, div)
    for direction in (1.0, -1.0):
        up = build_rate_bumped_env(env, 1e-4, direction=direction)
        # 0.18: the q curve unchanged next to the bumped rate, through the frozen 0.18 consumers
        old_env = SimpleNamespace(rate_curve=up.rate_curve, div_yield=old_q, vol_surface=up.vol_surface)
        old_exact, old_knots = legacy.continuous_coefficient_model(old_env)
        if rate_name == "zero":
            # the default ZeroCurve declares degree 1: a flat futures q (single) over it is now exact; same knots
            assert continuous_coefficient_model(up) == (old_exact or kind == "single", old_knots)
        else:
            assert continuous_coefficient_model(up) == (old_exact, old_knots)
        new_admissible = _rate_law(up.rate_curve) is not None and _div_law(up.div_yield, up.rate_curve) is not None
        old_admissible = legacy.rate_law(up.rate_curve) is not None and legacy.div_law(old_q) is not None
        if rate_name == "zero":
            # the default ZeroCurve declares its degree-1 law (external pricer cross-check); the frozen 0.18
            # intraday table named the log-linear CLASS only and refused it: refusal -> admission
            assert new_admissible and not old_admissible
        else:
            assert new_admissible == old_admissible
        # and the bumped leg answers what the base leg answers (no method / grid change from the bump)
        assert continuous_coefficient_model(up) == continuous_coefficient_model(env)


@pytest.mark.parametrize("kind", ["single", "multi", "multi_replay"])
def test_rate_bumped_futures_leg_on_the_zero_curve_that_replaced_log_linear(kind):
    """T8: the same 0.18 equivalence on the object a user builds since 0.19.0 (C5: LogLinearRateCurve ->
    ZeroCurve(LOG_LINEAR_DF, FLAT_ZERO_RATE)); the frozen consumers read the frozen class + its 0.18 shift wrapper."""
    from quantark.asset.equity.engine.continuous_ki_support import continuous_coefficient_model
    from quantark.asset.equity.riskmeasures.greeks.bump_envs import build_rate_bumped_env
    from quantark.intraday.coefficients import _div_law, _rate_law
    from test_param._legacy_rate_vol import ParallelShiftRateCurve

    rate = ZeroCurve(RATE_PILLARS, CurveInterpolation.LOG_LINEAR_DF, RateExtrapolation.FLAT_ZERO_RATE)
    div, old_q = _futures_built(kind, rate)
    env = _env(rate, div)
    for direction in (1.0, -1.0):
        up = build_rate_bumped_env(env, 1e-4, direction=direction)
        old_rate = ParallelShiftRateCurve(LogLinearRateCurve(RATE_PILLARS), direction * 1e-4)
        old_env = SimpleNamespace(rate_curve=old_rate, div_yield=old_q, vol_surface=up.vol_surface)
        assert continuous_coefficient_model(up) == legacy.continuous_coefficient_model(old_env)
        new_admissible = _rate_law(up.rate_curve) is not None and _div_law(up.div_yield, up.rate_curve) is not None
        old_admissible = legacy.rate_law(old_rate) is not None and legacy.div_law(old_q) is not None
        assert new_admissible == old_admissible
        assert continuous_coefficient_model(up) == continuous_coefficient_model(env)


def test_futures_built_law_under_another_rate_is_the_union_with_both_rates():
    from quantark.param import capabilities as cap
    from quantark.param.capabilities import CumulativeLaw

    # the 0.18 LogLinearRateCurve is this ZeroCurve configuration (C5); it declares the same law
    r = ZeroCurve(RATE_PILLARS, CurveInterpolation.LOG_LINEAR_DF, RateExtrapolation.FLAT_ZERO_RATE)
    div, _ = _futures_built("multi", r)
    bumped = r.parallel_shifted(1e-4)
    union = tuple(sorted({0.25, 0.75, 1.5, 0.5, 1.0, 2.0}))
    assert cap.dividend_law(div, bumped) == CumulativeLaw(union, 2)
    assert cap.dividend_knots(div, bumped) == union
    # the default ZeroCurve declares degree 1 (same pillars): the same union; a rate without a declared law: none
    assert cap.dividend_law(div, ZeroCurve(RATE_PILLARS)) == CumulativeLaw(union, 2)
    assert cap.dividend_law(div, ZeroCurve(RATE_PILLARS, CurveInterpolation.CUBIC_ZERO)) is None
    # at the build rate: the q curve's own answer (unchanged)
    assert cap.dividend_law(div, r) == CumulativeLaw((0.25, 0.75, 1.5), 2)


def test_generic_carry_invariant_keeps_the_018_none_under_another_rate():
    """RATE_KEYRATE's ``carry_invariant`` (0.18 CarryInvariantDividendYield exposed no law) is unchanged."""
    from quantark.param import capabilities as cap

    r = FlatRateCurve(0.02)
    generic = DividendCurve([0.25, 0.75, 1.5], [0.02, 0.025, 0.03]).carry_invariant(r)
    bumped = r.parallel_shifted(1e-4)
    assert cap.dividend_law(generic, bumped) is None
    assert cap.dividend_knots(generic, bumped) == ()
    # a key-rate wrap of a futures-built carry is generic too
    futures, _ = _futures_built("multi", r)
    assert cap.dividend_law(futures.carry_invariant(r), bumped) is None


def test_futures_built_mark_survives_the_carry_operations():
    r = FlatRateCurve(0.02)
    div, _ = _futures_built("multi", r)
    assert div.futures_built
    for moved in (div.adjusted(0.001), div.parallel_shifted(0.001), div.pillar_bumped(0.75, 1e-4),
                  div.with_node_values([0.01, 0.02, 0.03]), copy.deepcopy(div), div.rolled(0.01)):
        assert moved.futures_built
    assert not div.base.carry_invariant(r).futures_built


def test_quad_v2_continuous_ki_scalar_rho_on_a_futures_built_market():
    from pde_3a.products import SNOWBALL, env as pde_env

    from quantark.asset.equity.engine.quad.v2.engine import SnowballQuadEngineV2
    from quantark.asset.equity.riskmeasures import GreeksCalculator
    from quantark.modelvalidation.builders.equity_snowball import make_snowball

    product = make_snowball(dict(SNOWBALL, months=6, maturity=.5, ki_monitoring="continuous"))
    market = pde_env()
    q = IndexFuturesQuote("A", 0.5, 99.5, 200.0)
    market.div_yield = term_dividend_yield([q], spot=market.spot, rate_curve=market.rate_curve, extrapolation="flat_q")
    engine = SnowballQuadEngineV2()
    rho = GreeksCalculator().calculate_numerical_rho(product, market, engine)
    assert math.isfinite(rho)


# =========================================================================== 2. intraday frozen-market roll


@pytest.mark.parametrize("rate_name", ["flat", "zero"])
@pytest.mark.parametrize("kind", ["single", "multi"])
def test_intraday_roll_of_a_futures_built_carry_is_the_018_rolled_q(rate_name, kind):
    from quantark.intraday.coefficients import _div_law

    rate = RATES[rate_name]()
    div, old_q = _futures_built(kind, rate)
    dt = 0.01
    rolled = div.rolled(dt)
    old = ShiftedDividendYield(old_q, dt)                     # intraday 0.18: the q curve's cumulative re-based
    ts = list(np.linspace(0.0, 2.0, 41)) + [1e-9, 0.24, 0.74, 1.49]
    for env_rate in (rate.rolled(dt),):   # frozen_env's rate since T7
        for t in ts:
            assert rolled.dividend_yield(t, env_rate) == old.get_yield(t)
        assert _div_law(rolled, env_rate) == legacy.div_law(old)
    # the deep-copied environment rolls the same way
    assert copy.deepcopy(rolled).dividend_yield(0.5, copy.deepcopy(rate).rolled(dt)) == old.get_yield(0.5)


def test_same_rate_recognises_a_roll_of_the_same_curve():
    # 0.19.0 (T7): intraday's removed ShiftedRateCurve is the params roll, so only rolls of the same curve match
    from quantark.param.carry.composites import same_rate

    r = ZeroCurve(RATE_PILLARS)
    assert same_rate(r.rolled(0.01), r.rolled(0.01))
    assert same_rate(r.rolled(0.01), copy.deepcopy(r).rolled(0.01))
    assert not same_rate(r.rolled(0.01), r.rolled(0.02))
    assert not same_rate(r.parallel_shifted(1e-4).rolled(0.01), r.rolled(0.01))
    assert not same_rate(r.rolled(0.01).adjusted(1e-4), r.rolled(0.01))


# =========================================================================== 3. trading clock, native rate


def _business_days_env(div):
    from quantark.util.calendar import CalendarType, DayCountConvention, create_calendar

    cal = create_calendar(CalendarType.CHINA_SSE, year_range=(2025, 2028))
    return PricingEnvironment(
        rate_curve=FlatRateCurve(0.02), div_yield=div, valuation_date=datetime(2026, 2, 13),
        spot_quote=SpotQuote(100.0), vol_surface=FlatVolSurface(0.2),
        day_count_convention=DayCountConvention.BUSINESS_DAYS, bus_days_in_year=244, calendar=cal,
        rate_curve_quoting=CurveQuotingBasis.TRADING_YEAR, div_yield_quoting=CurveQuotingBasis.CALENDAR_YEAR,
        trading_clock_horizon=datetime(2027, 6, 1),
    )


def test_dividend_input_carry_view_next_to_a_native_rate():
    env = _business_days_env(FlatDividendYield(0.01))
    for u in (0.25, 1.0, np.array([0.1, 0.5, 1.0])):
        expected = env.rate_curve.get_rate(u) - env.get_div_yield(u)
        np.testing.assert_array_equal(env.get_basis_yield(u), expected)


def test_carry_input_carry_view_next_to_a_native_rate_still_refused():
    from quantark.param.carry.trading_clock import TradingClockDividendYield

    env = _business_days_env(FlatDividendYield(0.01))
    wrapped = TradingClockDividendYield(CarryCurve([(0.5, 0.004), (1.0, 0.009)]), env.div_yield.time_map)
    with pytest.raises(ValidationError, match="trading-clock rate wrapper"):
        wrapped.carry_yield(1.0, env.rate_curve)


def test_dynamic_scenario_and_stress_summary_run_on_a_native_rate_business_days_env():
    from quantark.dynamicscenario.engine import DynamicScenarioEngine
    from quantark.stresstest.stress.stress_applicator import StressApplicator

    env = _business_days_env(FlatDividendYield(0.01))
    portfolio = SimpleNamespace(pricing_environments={"X": env})
    engine = DynamicScenarioEngine()
    state = engine._capture_market_state(portfolio)
    assert state.basis_yield["X"] == float(env.rate_curve.get_rate(1.0) - env.get_div_yield(1.0))
    assert engine._get_market_data(portfolio)["basis_yield"] == state.basis_yield["X"]
    assert StressApplicator.get_stress_summary(env, env) is not None


# =========================================================================== 4. node stresses act on the view


def _stress_env(div):
    return PricingEnvironment(rate_curve=FlatRateCurve(0.02), valuation_date=D0, spot_quote=SpotQuote(SPOT),
                              vol_surface=FlatVolSurface(0.2), div_yield=div)


def _q_shifted_curves():
    curve = DividendCurve([0.5, 1.0, 2.0], [0.02, 0.03, 0.035])
    r = FlatRateCurve(0.02)
    return {
        "dividend_curve": curve.adjusted(0.01),
        "futures_built": IndexFuturesCurve("X", SPOT, list(QUOTES)).to_dividend_yield_curve(r).adjusted(0.01),
    }


@pytest.mark.parametrize("name", ["dividend_curve", "futures_built"])
@pytest.mark.parametrize("stress_type,value", [("PERCENTAGE", 0.10), ("VALUE", 0.005), ("ABSOLUTE", -0.05)])
def test_dividend_stress_of_a_q_shifted_node_curve_acts_on_the_view(name, stress_type, value):
    from quantark.stresstest.scenario.scenario import Stress
    from quantark.stresstest.stress.stress_applicator import StressApplicator
    from quantark.stresstest.stress.stress_types import StressLevel, StressType

    env = _stress_env(_q_shifted_curves()[name])
    before = float(env.get_div_yield(1.0))
    kind = StressType[stress_type]
    StressApplicator._stress_dividend(env, Stress("dividend", kind, value, StressLevel.PORTFOLIO))
    assert float(env.get_div_yield(1.0)) == max(0.0, kind.apply(before, value))


@pytest.mark.parametrize("name", ["dividend_curve", "futures_built"])
def test_basis_stress_of_a_q_shifted_node_curve_acts_on_the_view(name):
    from quantark.dynamicscenario.engine import DynamicScenarioEngine
    from quantark.dynamicscenario.path.day_path import ParameterChange
    from quantark.stresstest.scenario.scenario import Stress
    from quantark.stresstest.stress.stress_applicator import StressApplicator
    from quantark.stresstest.stress.stress_types import StressLevel, StressType

    shock = 0.045   # larger than the unshifted q at 1y, smaller than the shifted one: the floor tells them apart
    env = _stress_env(_q_shifted_curves()[name])
    before = float(env.get_div_yield(1.0))
    # sanctioned move 3 (0.19.0): futures_built q(1y) 0.0 -> -0.0015768776152166042, why: T9 -- a basis shock on a
    # CARRY-input object (the futures-built carry, here rho-q shifted so it has no node path) is parallel_shifted(-h),
    # shape kept and no floor, instead of T5's flat rebuild max(0, q(T*) - h); the dividend-input curve keeps the floor
    want = before - shock if name == "futures_built" else max(0.0, before - shock)
    StressApplicator._stress_basis(env, Stress("basis", StressType.ABSOLUTE, shock, StressLevel.PORTFOLIO))
    assert float(env.get_div_yield(1.0)) == pytest.approx(want, abs=1e-15)

    env = _stress_env(_q_shifted_curves()[name])
    change = ParameterChange("basis", StressType.ABSOLUTE, shock, metadata={"time_to_maturity": 1.0})
    DynamicScenarioEngine()._apply_native_parameter_change(env, change, SimpleNamespace(positions={}), "X",
                                                           time_to_maturity=1.0)
    assert float(env.get_div_yield(1.0)) == pytest.approx(want, abs=1e-15)   # sanctioned move 3 (0.19.0), as above


# =========================================================================== 5. futures-built q at negative times


@pytest.mark.parametrize("rate_name", ["flat", "zero", "loglinear", "linear"])
def test_futures_built_q_at_negative_time_is_the_q_curve(rate_name):
    rate = LinearRateCurve(RATE_PILLARS) if rate_name == "linear" else RATES[rate_name]()
    div, old_q = _futures_built("multi", rate)
    for t in (0.0, -0.1):
        assert div.dividend_yield(t, rate) == old_q.get_yield(t)
    np.testing.assert_array_equal(div.dividend_yield(np.array([-0.1, 0.0, 0.5, 2.0]), rate),
                                  old_q.get_yield(np.array([-0.1, 0.0, 0.5, 2.0])))
    bumped = rate.parallel_shifted(1e-4)
    assert div.dividend_yield(-0.1, bumped) == old_q.get_yield(-0.1)


# =========================================================================== 6. CarryCurve subclasses


NODES = [(0.25, 0.002), (0.5, 0.005), (1.0, 0.011), (2.0, 0.019)]


class _TaggedCarryCurve(CarryCurve):
    """Extra state that does not depend on the nodes."""

    def __init__(self, nodes, *, tag, **kw):
        super().__init__(nodes, **kw)
        self.tag = tag


class _SealedCarryCurve(CarryCurve):
    """Attribute assignment refused once built (a frozen subclass)."""

    def __init__(self, nodes, *, tag, **kw):
        super().__init__(nodes, **kw)
        object.__setattr__(self, "tag", tag)
        object.__setattr__(self, "_sealed", True)

    def __setattr__(self, name, value):
        if self.__dict__.get("_sealed", False):
            raise AttributeError(f"{type(self).__name__} is frozen")
        object.__setattr__(self, name, value)


class _LastNodeCarryCurve(CarryCurve):
    """State derived from the nodes, rebuilt by its own ``with_nodes`` (the 2Y study's ConvergingCarryCurve)."""

    def __init__(self, nodes, *, tag, **kw):
        super().__init__(nodes, **kw)
        self.tag = tag
        self.last = self._nodes[-1]

    def with_nodes(self, nodes):
        return _LastNodeCarryCurve(nodes, tag=self.tag, interpolation=self.interpolation,
                                   extrapolation=self.extrapolation, node_roles=self.node_roles,
                                   last_observable_tenor=self.last_observable_tenor,
                                   valuation_date=self.valuation_date, q_shift=self.q_shift)


OPS = {
    "adjusted": lambda c: c.adjusted(0.001),
    "shifted_yield": lambda c: c.shifted_yield(0.001),
    "parallel_shifted": lambda c: c.parallel_shifted(0.001),
    "pillar_bumped": lambda c: c.pillar_bumped(1.0, 1e-4),
    "with_node_values": lambda c: c.with_node_values([b + 1e-4 for _, b in NODES]),
    "with_nodes": lambda c: c.with_nodes([(t, b * 1.01) for t, b in NODES]),
    "with_knots": lambda c: c.with_knots([0.75]),
    "with_pillar_inserted": lambda c: c.with_pillar_inserted(0.75, 0.008),
    "forward_bucket_bumped": lambda c: c.forward_bucket_bumped(0.3, 0.9, 1e-4),
}


@pytest.mark.parametrize("cls", [_TaggedCarryCurve, _SealedCarryCurve, _LastNodeCarryCurve])
@pytest.mark.parametrize("op", sorted(OPS))
def test_carry_curve_operations_keep_the_subclass(cls, op):
    sub = cls(NODES, tag="mine", node_roles=["a", "b", "c", "d"])
    plain = CarryCurve(NODES, node_roles=["a", "b", "c", "d"])
    got, ref = OPS[op](sub), OPS[op](plain)
    assert type(got) is cls and got.tag == "mine"
    assert got.nodes == ref.nodes and got.q_shift == ref.q_shift and got.node_roles == ref.node_roles
    ts = np.linspace(0.05, 3.0, 25)
    np.testing.assert_array_equal(got.carry_yield(ts, None), ref.carry_yield(ts, None))
    if cls is _LastNodeCarryCurve:
        assert got.last == got.nodes[-1]


def test_carry_curve_operations_rebuild_node_derived_subclass_state():
    sub = _LastNodeCarryCurve(NODES, tag="mine")
    assert sub.pillar_bumped(2.0, 1e-4).last == (2.0, 0.019 - 2.0e-4)
    bucketed = sub.forward_bucket_bumped(1.0, 3.0, 1e-4)      # a knot past the last node
    assert bucketed.last == bucketed.nodes[-1] and bucketed.last[0] == 3.0


def test_carry_curve_extended_with_returns_a_plain_curve():
    """``extended_with`` replaces the long end -- what a subclass customises -- so the result is a plain curve."""
    sub = _TaggedCarryCurve(NODES, tag="mine")
    tail = CarryCurve([(1.0, 0.01), (3.0, 0.03)])
    got = sub.extended_with(tail)
    assert type(got) is CarryCurve
    assert got.nodes == CarryCurve(NODES).extended_with(tail).nodes
