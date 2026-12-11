"""Continuous barrier-family analytical engines on a TERM carry / rate curve (spec 2026-12-09 analytical barrier term
carry).

With piecewise-constant forward r and q the price is a backward induction over the coefficient knots, each segment
one closed-form killed transition. The references here share none of that code:

* ``one_knot_reference``: ONE knot t1 -- adaptive quadrature over the log-spot at t1 of the exact GBM density times
  the Brownian-bridge survival over [0, t1], against today's closed form for [t1, T] priced by the PUBLIC engine on a
  flat environment carrying the second segment's forwards;
* the term-aware PDE solvers (several knots);
* in-out parity, which holds exactly on any deterministic curve.

A curve with no coefficient change inside (0, T) prices exactly as before (pinned, bitwise).
"""
import math
from datetime import datetime

import numpy as np
import pytest
from golden_compare import assert_pins_close
from scipy.integrate import quad
from scipy.stats import norm

from quantark.asset.equity.engine.analytical import (
    BarrierAnalyticalEngine,
    BlackScholesEngine,
    DoubleBarrierOptionAnalyticalEngine,
    DoubleSharkfinOptionAnalyticalEngine,
    OneTouchAnalyticalEngine,
    SingleSharkfinOptionAnalyticalEngine,
)
from quantark.asset.equity.engine.pde.barrier_pde_solver import BarrierPDESolver
from quantark.asset.equity.engine.pde.double_barrier_pde_solver import DoubleBarrierPDESolver
from quantark.asset.equity.engine.pde.one_touch_pde_solver import OneTouchPDESolver
from quantark.asset.equity.engine.quad.v1.discrete import DiscreteQuadEngine
from quantark.asset.equity.param import EngineParams, PDEParams, QuadParams
from quantark.asset.equity.riskmeasures.greeks_calculator import GreeksCalculator
from quantark.asset.equity.product.option import (
    BarrierOption,
    DoubleBarrierOption,
    DoubleSharkfinOption,
    EuropeanVanillaOption,
    OneTouchOption,
    SingleSharkfinOption,
)
from quantark.asset.equity.product.option.double_one_touch_option import DoubleOneTouchOption
from quantark.asset.equity.product.option.observation_schedule import ObservationRecord, ObservationSchedule
from quantark.param import CarryCurve, CurveInterpolation, FlatDividendYield, FlatRateCurve, FlatVolSurface, SpotQuote
from quantark.param import ZeroCurve
from quantark.param.extrapolation import CarryExtrapolation, RateExtrapolation
from quantark.priceenv import PricingEnvironment
from quantark.util.barrier_shift import apply_barrier_shift
from quantark.util.enum import BarrierDirection, BarrierType, ObservationType, OptionType, TouchType
from quantark.util.enum.option_enums import DoubleBarrierType
from quantark.util.exceptions import PricingError

R0, SIG, S0, T = 0.02, 0.22, 100.0, 1.0
CONT = ObservationType.CONTINUOUS


def env_of(div, rate=None, spot=S0, vol=SIG):
    return PricingEnvironment(rate_curve=rate if rate is not None else FlatRateCurve(R0),
                              valuation_date=datetime(2026, 11, 5), spot_quote=SpotQuote(spot=spot),
                              vol_surface=FlatVolSurface(volatility=vol), div_yield=div)


def stress_curve():
    """Forward q 0 % to 6M, 20 % after (r 2 %): the coordinator's stress curve."""
    return CarryCurve([(0.5, 0.5 * R0), (1.0, 0.5 * R0 + 0.5 * (R0 - 0.20))],
                      extrapolation=CarryExtrapolation.FLAT_FORWARD_CARRY)


def im_like_curve():
    """Futures-delivery-like carry nodes at 15 / 43 / 134 / 225 days."""
    days, basis = (15, 43, 134, 225), (-0.06, -0.09, -0.12, -0.10)
    return CarryCurve([(d / 365, b * d / 365) for d, b in zip(days, basis)],
                      extrapolation=CarryExtrapolation.FLAT_FORWARD_CARRY)


# ---------------------------------------------------------------------------------------------- products


def _barrier(bt, ot, h, rebate=0.0, pay_at_hit=False, maturity=T, strike=100.0):
    return BarrierOption(strike=strike, option_type=ot, barrier=h, barrier_type=bt, maturity=maturity, rebate=rebate,
                         participation_rate=1.0, pay_at_hit=pay_at_hit, observation_type=CONT)


def _touch(h, up, at_hit, touch=TouchType.ONE_TOUCH, rebate=1.0, maturity=T):
    return OneTouchOption(barrier=h, barrier_direction=BarrierDirection.UP if up else BarrierDirection.DOWN,
                          maturity=maturity, rebate=rebate, payment_at_hit=at_hit, touch_type=touch,
                          observation_type=CONT)


def _double(ot, lo, hi, kind=DoubleBarrierType.KNOCK_OUT, rebate=0.0, maturity=T):
    return DoubleBarrierOption(strike=100.0, option_type=ot, upper_barrier=hi, lower_barrier=lo, barrier_type=kind,
                               maturity=maturity, rebate=rebate, observation_type=CONT)


def _single_sharkfin(at_hit, maturity=T):
    return SingleSharkfinOption(strike=100.0, option_type=OptionType.CALL, barrier=125.0, participation_rate=0.8,
                                knock_out_rebate=3.0, no_hit_rebate=0.5, pay_at_hit=at_hit, observation_type=CONT,
                                maturity=maturity)


def _double_sharkfin(at_hit, maturity=T):
    return DoubleSharkfinOption(strike=100.0, option_type=OptionType.CALL, upper_barrier=125.0, lower_barrier=80.0,
                                participation_rate=0.8, knock_out_rebate=2.0, no_hit_rebate=0.5, pay_at_hit=at_hit,
                                observation_type=CONT, maturity=maturity)


def product_cases(maturity=T):
    """name -> (engine, product): every continuous leg the five engines price."""
    up, do, ui, di = BarrierType.UP_OUT, BarrierType.DOWN_OUT, BarrierType.UP_IN, BarrierType.DOWN_IN
    call, put = OptionType.CALL, OptionType.PUT
    b, o = BarrierAnalyticalEngine(), OneTouchAnalyticalEngine()
    d = DoubleBarrierOptionAnalyticalEngine()
    m = maturity
    return {
        "UO call 120": (b, _barrier(up, call, 120.0, maturity=m)),
        "UO call 120 rebate at hit": (b, _barrier(up, call, 120.0, 3.0, True, maturity=m)),
        "DO put 80 rebate at expiry": (b, _barrier(do, put, 80.0, 2.0, False, maturity=m)),
        "DO call 90": (b, _barrier(do, call, 90.0, maturity=m)),
        "UO put 110": (b, _barrier(up, put, 110.0, maturity=m)),
        "DI put 80 rebate": (b, _barrier(di, put, 80.0, 1.5, maturity=m)),
        "UI call 120": (b, _barrier(ui, call, 120.0, maturity=m)),
        "OT up 110 at hit": (o, _touch(110.0, True, True, maturity=m)),
        "OT down 90 at expiry": (o, _touch(90.0, False, False, maturity=m)),
        "NT up 110": (o, _touch(110.0, True, False, TouchType.NO_TOUCH, maturity=m)),
        "DKO call 80/125": (d, _double(call, 80.0, 125.0, maturity=m)),
        "DKO put 80/125 rebate": (d, _double(put, 80.0, 125.0, rebate=1.0, maturity=m)),
        "DKI put 80/125 rebate": (d, _double(put, 80.0, 125.0, DoubleBarrierType.KNOCK_IN, 1.0, maturity=m)),
        "single sharkfin at hit": (SingleSharkfinOptionAnalyticalEngine(), _single_sharkfin(True, m)),
        "single sharkfin at expiry": (SingleSharkfinOptionAnalyticalEngine(), _single_sharkfin(False, m)),
        "double sharkfin at hit": (DoubleSharkfinOptionAnalyticalEngine(), _double_sharkfin(True, m)),
        "double sharkfin at expiry": (DoubleSharkfinOptionAnalyticalEngine(), _double_sharkfin(False, m)),
    }


def no_change_envs():
    """Environments whose forward r and q do not change inside (0, T = 1)."""
    return {
        "flat": env_of(FlatDividendYield(0.10)),
        "carry knot AT T": env_of(CarryCurve([(1.0, -0.05), (2.0, -0.2)],
                                             extrapolation=CarryExtrapolation.FLAT_FORWARD_CARRY)),
        "rate knots at 0 and T": env_of(FlatDividendYield(0.03), rate=ZeroCurve(
            [(0.0, 0.015), (1.0, 0.03)], CurveInterpolation.LOG_LINEAR_DF, RateExtrapolation.FLAT_ZERO_RATE)),
        "flat-valued carry with inner knots": env_of(CarryCurve(
            [(0.25, -0.02), (0.5, -0.04), (1.0, -0.08)], extrapolation=CarryExtrapolation.FLAT_FORWARD_CARRY)),
    }


# Captured from the engines BEFORE the term-carry change (scratchpad capture_pins.py at 44b7d921).
PINNED = {
    'flat|UO call 120': 0.6816491174927535,
    'flat|UO call 120 rebate at hit': 1.4580097746146818,
    'flat|DO put 80 rebate at expiry': 2.711906372290614,
    'flat|DO call 90': 3.7537338150533373,
    'flat|UO put 110': 9.592777039473695,
    'flat|DI put 80 rebate': 11.551259815818739,
    'flat|UI call 120': 4.343217919565564,
    'flat|OT up 110 at hit': 0.5217122996529592,
    'flat|OT down 90 at expiry': 0.7509605111532011,
    'flat|NT up 110': 0.465959026990598,
    'flat|DKO call 80/125': 1.1292772717663322,
    'flat|DKO put 80/125 rebate': 2.2954382347550784,
    'flat|DKI put 80/125 rebate': 11.24575300268959,
    'flat|single sharkfin at hit': 1.9137596455600292,
    'flat|single sharkfin at expiry': 1.908655322815936,
    'flat|double sharkfin at hit': 2.3605541172871156,
    'flat|double sharkfin at expiry': 2.3482846718115717,
    'carry knot AT T|UO call 120': 0.7623702564913355,
    'carry knot AT T|UO call 120 rebate at hit': 1.6539366578597718,
    'carry knot AT T|DO put 80 rebate at expiry': 2.5836646438341835,
    'carry knot AT T|DO call 90': 4.694307447304347,
    'carry knot AT T|UO put 110': 8.257856818882473,
    'carry knot AT T|DI put 80 rebate': 10.075483971280802,
    'carry knot AT T|UI call 120': 5.43812507109361,
    'carry knot AT T|OT up 110 at hit': 0.5620859100501758,
    'carry knot AT T|OT down 90 at expiry': 0.7154380898583255,
    'carry knot AT T|NT up 110': 0.4261289070920099,
    'carry knot AT T|DKO call 80/125': 1.2801377981849473,
    'carry knot AT T|DKO put 80/125 rebate': 2.2488345573513673,
    'carry knot AT T|DKI put 80/125 rebate': 9.712344783621043,
    'carry knot AT T|single sharkfin at hit': 2.1249850001891404,
    'carry knot AT T|single sharkfin at expiry': 2.118990909474972,
    'carry knot AT T|double sharkfin at hit': 2.4573692374842797,
    'carry knot AT T|double sharkfin at expiry': 2.445479959925658,
    'rate knots at 0 and T|UO call 120': 0.8739613210856119,
    'rate knots at 0 and T|UO call 120 rebate at hit': 1.970780188359571,
    'rate knots at 0 and T|DO put 80 rebate at expiry': 2.2895915505366413,
    'rate knots at 0 and T|DO call 90': 6.581177694791247,
    'rate knots at 0 and T|UO put 110': 6.2292972729499105,
    'rate knots at 0 and T|DI put 80 rebate': 7.834146088872421,
    'rate knots at 0 and T|UI call 120': 7.626231768324854,
    'rate knots at 0 and T|OT up 110 at hit': 0.6274379229377747,
    'rate knots at 0 and T|OT down 90 at expiry': 0.6452896987879626,
    'rate knots at 0 and T|NT up 110': 0.35633323988796406,
    'rate knots at 0 and T|DKO call 80/125': 1.501845652699302,
    'rate knots at 0 and T|DKO put 80/125 rebate': 2.1016479073067376,
    'rate knots at 0 and T|DKI put 80/125 rebate': 7.368990715652229,
    'rate knots at 0 and T|single sharkfin at hit': 2.46267460316946,
    'rate knots at 0 and T|single sharkfin at expiry': 2.4511970069442466,
    'rate knots at 0 and T|double sharkfin at hit': 2.603578556147194,
    'rate knots at 0 and T|double sharkfin at expiry': 2.5864026708448273,
    'flat-valued carry with inner knots|UO call 120': 0.6816491174927535,
    'flat-valued carry with inner knots|UO call 120 rebate at hit': 1.4580097746146818,
    'flat-valued carry with inner knots|DO put 80 rebate at expiry': 2.711906372290614,
    'flat-valued carry with inner knots|DO call 90': 3.7537338150533373,
    'flat-valued carry with inner knots|UO put 110': 9.592777039473695,
    'flat-valued carry with inner knots|DI put 80 rebate': 11.551259815818739,
    'flat-valued carry with inner knots|UI call 120': 4.343217919565564,
    'flat-valued carry with inner knots|OT up 110 at hit': 0.5217122996529592,
    'flat-valued carry with inner knots|OT down 90 at expiry': 0.7509605111532011,
    'flat-valued carry with inner knots|NT up 110': 0.465959026990598,
    'flat-valued carry with inner knots|DKO call 80/125': 1.1292772717663322,
    'flat-valued carry with inner knots|DKO put 80/125 rebate': 2.2954382347550784,
    'flat-valued carry with inner knots|DKI put 80/125 rebate': 11.24575300268959,
    'flat-valued carry with inner knots|single sharkfin at hit': 1.9137596455600292,
    'flat-valued carry with inner knots|single sharkfin at expiry': 1.908655322815936,
    'flat-valued carry with inner knots|double sharkfin at hit': 2.3605541172871156,
    'flat-valued carry with inner knots|double sharkfin at expiry': 2.3482846718115717,
}


# ---------------------------------------------------------------------------------------------- references


def _bridge_survival(x0, x1, v, lo, hi):
    """P(a Brownian bridge x0 -> x1 of variance v stays inside (lo, hi)); lo / hi None = absent."""
    if lo is not None and hi is None:
        return 0.0 if x1 <= lo else -math.expm1(-2.0 * (x0 - lo) * (x1 - lo) / v)
    if hi is not None and lo is None:
        return 0.0 if x1 >= hi else -math.expm1(-2.0 * (hi - x0) * (hi - x1) / v)
    if not lo < x1 < hi:
        return 0.0
    w, a, an = hi - lo, x0 - lo, x1 - lo
    return sum(math.exp(-2.0 * k * w * (k * w - (x1 - x0)) / v) - math.exp(-2.0 * (a + k * w) * (an + k * w) / v)
               for k in range(-6, 7))


def one_knot_reference(value_after, t1, r1, q1, lo, hi, kinks=()):
    """(int p(x1) b(x1) V(x1) dx1, int p(x1) b(x1) dx1) over the log-spot x1 at the knot t1: p the GBM density under
    the first segment's forwards, b the bridge survival, V = value_after(S) the value at t1."""
    x0, v = math.log(S0), SIG * SIG * t1
    mean = x0 + (r1 - q1 - 0.5 * SIG * SIG) * t1
    a = math.log(lo) if lo else mean - 14.0 * math.sqrt(v)
    b = math.log(hi) if hi else mean + 14.0 * math.sqrt(v)
    lo_x, hi_x = (math.log(lo) if lo else None), (math.log(hi) if hi else None)
    pts = [math.log(k) for k in kinks if a < math.log(k) < b] + [mean]

    def dens(x):
        return math.exp(-(x - mean) ** 2 / (2.0 * v)) / math.sqrt(2.0 * math.pi * v) * _bridge_survival(
            x0, x, v, lo_x, hi_x)

    opts = dict(epsabs=1e-13, epsrel=1e-12, limit=400, points=sorted(pts))
    return (quad(lambda x: dens(x) * value_after(math.exp(x)), a, b, **opts)[0], quad(dens, a, b, **opts)[0])


def _segment_env(r, q, spot):
    return env_of(FlatDividendYield(q), rate=FlatRateCurve(r), spot=spot)


def _stress_reference(engine, make_product, lo, hi, hit_seg1, kinks=(100.0,)):
    """One-knot reference on the stress curve: forwards (r, q) = (2 %, 0 %) to 0.5, (2 %, 20 %) after."""
    t1, r1, q1, r2, q2 = 0.5, R0, 0.0, R0, 0.20
    after = make_product(T - t1)
    integral, survival = one_knot_reference(lambda s: engine.price(after, _segment_env(r2, q2, s)), t1, r1, q1, lo, hi,
                                            kinks)
    return hit_seg1(t1, r1, q1, r2, q2, survival) + math.exp(-r1 * t1) * integral


def _no_hit_value(*_):
    return 0.0


# ---------------------------------------------------------------------------------------------- tests


@pytest.mark.parametrize("env_name", list(no_change_envs()))
@pytest.mark.parametrize("case", list(product_cases()))
def test_no_coefficient_change_inside_the_life_prices_bitwise_as_before(env_name, case):
    """A knot at 0, at T, beyond T, or knots with equal forwards on both sides: today's closed form, bitwise."""
    engine, product = product_cases()[case]
    assert_pins_close(engine.price(product, no_change_envs()[env_name]), PINNED[f"{env_name}|{case}"])


def test_the_gate_reads_the_declared_piecewise_constant_laws():
    from quantark.asset.equity.engine.analytical.term_segments import carry_segments

    env = env_of(stress_curve())
    seg = carry_segments(env, T, EngineParams())
    assert seg is not None and seg.exact
    assert seg.times == pytest.approx((0.0, 0.5, 1.0))
    assert seg.rates == pytest.approx((R0, R0), abs=1e-15)
    assert seg.divs == pytest.approx((0.0, 0.20), abs=1e-13)
    # a knot at T, equal forwards on both sides of a knot: no segment boundary
    for name, flat in no_change_envs().items():
        assert carry_segments(flat, T, EngineParams()) is None, name
    # the IM-like curve: nodes at 15 / 43 / 134 / 225 days; its flat-forward tail continues the 134-225 d forward,
    # so the 225 d node is no change and three knots remain
    im = carry_segments(env_of(im_like_curve()), T, EngineParams())
    assert im is not None and im.times == pytest.approx((0.0, 15 / 365, 43 / 365, 134 / 365, T))


def test_term_carry_moves_the_continuous_price():
    """Before the fix every engine returned the flat-10 % price on the stress curve (same zero q at 1Y)."""
    stress, flat = env_of(stress_curve()), env_of(FlatDividendYield(0.10))
    for case, (engine, product) in product_cases().items():
        assert abs(engine.price(product, stress) - engine.price(product, flat)) > 1e-3, case


@pytest.mark.parametrize("bt,ot,h,rebate,at_hit", [
    (BarrierType.UP_OUT, OptionType.CALL, 120.0, 0.0, False),
    (BarrierType.UP_OUT, OptionType.CALL, 120.0, 3.0, True),
    (BarrierType.UP_OUT, OptionType.CALL, 120.0, 3.0, False),
    (BarrierType.DOWN_OUT, OptionType.PUT, 80.0, 2.0, True),
    (BarrierType.DOWN_OUT, OptionType.CALL, 90.0, 0.0, False),
    (BarrierType.UP_OUT, OptionType.PUT, 110.0, 1.0, False),
])
def test_single_knock_out_matches_the_one_knot_reference(bt, ot, h, rebate, at_hit):
    engine = BarrierAnalyticalEngine()
    up = bt == BarrierType.UP_OUT
    lo, hi = (None, h) if up else (h, None)

    def hit_seg1(t1, r1, q1, r2, q2, survival):
        if rebate == 0.0:
            return 0.0
        if at_hit:      # the first segment's pay-at-hit touch, today's closed form on the first segment's forwards
            return rebate * OneTouchAnalyticalEngine().price(_touch(h, up, True, maturity=t1), _segment_env(r1, q1, S0))
        return rebate * math.exp(-r1 * t1 - r2 * (T - t1)) * (1.0 - survival)

    ref = _stress_reference(engine, lambda m: _barrier(bt, ot, h, rebate, at_hit, maturity=m), lo, hi, hit_seg1)
    got = engine.price(_barrier(bt, ot, h, rebate, at_hit), env_of(stress_curve()))
    assert got == pytest.approx(ref, abs=1e-5 * S0)          # 0.1 bp of spot


@pytest.mark.parametrize("up,at_hit,touch", [(True, True, TouchType.ONE_TOUCH), (False, True, TouchType.ONE_TOUCH),
                                             (True, False, TouchType.ONE_TOUCH), (False, False, TouchType.NO_TOUCH)])
def test_touch_matches_the_one_knot_reference(up, at_hit, touch):
    h = 110.0 if up else 90.0
    lo, hi = (None, h) if up else (h, None)
    engine = OneTouchAnalyticalEngine()

    def hit_seg1(t1, r1, q1, r2, q2, survival):
        if touch == TouchType.NO_TOUCH:
            return 0.0
        if at_hit:
            return engine.price(_touch(h, up, True, maturity=t1), _segment_env(r1, q1, S0))
        return math.exp(-r1 * t1 - r2 * (T - t1)) * (1.0 - survival)

    ref = _stress_reference(engine, lambda m: _touch(h, up, at_hit, touch, maturity=m), lo, hi, hit_seg1, kinks=())
    assert engine.price(_touch(h, up, at_hit, touch), env_of(stress_curve())) == pytest.approx(ref, abs=1e-5)


@pytest.mark.parametrize("ot,rebate", [(OptionType.CALL, 0.0), (OptionType.PUT, 1.0)])
def test_double_knock_out_matches_the_one_knot_reference(ot, rebate):
    engine = DoubleBarrierOptionAnalyticalEngine()

    def hit_seg1(t1, r1, q1, r2, q2, survival):
        return rebate * math.exp(-r1 * t1 - r2 * (T - t1)) * (1.0 - survival)

    ref = _stress_reference(engine, lambda m: _double(ot, 80.0, 125.0, rebate=rebate, maturity=m), 80.0, 125.0,
                            hit_seg1)
    got = engine.price(_double(ot, 80.0, 125.0, rebate=rebate), env_of(stress_curve()))
    assert got == pytest.approx(ref, abs=1e-5 * S0)


@pytest.mark.parametrize("at_hit", [True, False])
def test_double_sharkfin_matches_the_one_knot_reference(at_hit):
    engine = DoubleSharkfinOptionAnalyticalEngine()
    cash = _double_sharkfin(at_hit).knock_out_rebate

    def hit_seg1(t1, r1, q1, r2, q2, survival):
        if at_hit:   # the first segment's double pay-at-hit touch: today's closed form, a cash-only double sharkfin
            only_cash = DoubleSharkfinOption(strike=100.0, option_type=OptionType.CALL, upper_barrier=125.0,
                                             lower_barrier=80.0, participation_rate=0.0, knock_out_rebate=cash,
                                             no_hit_rebate=0.0, pay_at_hit=True, observation_type=CONT, maturity=t1)
            return engine.price(only_cash, _segment_env(r1, q1, S0))
        return cash * math.exp(-r1 * t1 - r2 * (T - t1)) * (1.0 - survival)

    ref = _stress_reference(engine, lambda m: _double_sharkfin(at_hit, m), 80.0, 125.0, hit_seg1)
    assert engine.price(_double_sharkfin(at_hit), env_of(stress_curve())) == pytest.approx(ref, abs=1e-5 * S0)


@pytest.mark.parametrize("at_hit", [True, False])
def test_single_sharkfin_matches_the_one_knot_reference(at_hit):
    engine = SingleSharkfinOptionAnalyticalEngine()
    cash = _single_sharkfin(at_hit).knock_out_rebate

    def hit_seg1(t1, r1, q1, r2, q2, survival):
        if at_hit:
            return cash * OneTouchAnalyticalEngine().price(_touch(125.0, True, True, maturity=t1),
                                                           _segment_env(r1, q1, S0))
        return cash * math.exp(-r1 * t1 - r2 * (T - t1)) * (1.0 - survival)

    ref = _stress_reference(engine, lambda m: _single_sharkfin(at_hit, m), None, 125.0, hit_seg1)
    assert engine.price(_single_sharkfin(at_hit), env_of(stress_curve())) == pytest.approx(ref, abs=1e-5 * S0)


@pytest.mark.parametrize("curve", [stress_curve, im_like_curve])
def test_in_out_parity_holds_on_a_term_curve(curve):
    env = env_of(curve())
    b, d, bs = BarrierAnalyticalEngine(), DoubleBarrierOptionAnalyticalEngine(), BlackScholesEngine()
    df = env.get_discount_factor(T)
    for ot, h, (out_t, in_t) in ((OptionType.CALL, 120.0, (BarrierType.UP_OUT, BarrierType.UP_IN)),
                                 (OptionType.PUT, 80.0, (BarrierType.DOWN_OUT, BarrierType.DOWN_IN))):
        vanilla = bs.price(EuropeanVanillaOption(strike=100.0, option_type=ot, maturity=T), env)
        rebate = 1.5         # a knock-out's rebate (at expiry) is paid on a hit, a knock-in's when nothing hits
        ko = b.price(_barrier(out_t, ot, h, rebate, False), env)
        ki = b.price(_barrier(in_t, ot, h, rebate, False), env)
        assert ko + ki == pytest.approx(vanilla + rebate * df, abs=1e-9)
    vanilla = bs.price(EuropeanVanillaOption(strike=100.0, option_type=OptionType.PUT, maturity=T), env)
    dko = d.price(_double(OptionType.PUT, 80.0, 125.0, rebate=1.0), env)
    dki = d.price(_double(OptionType.PUT, 80.0, 125.0, DoubleBarrierType.KNOCK_IN, 1.0), env)
    assert dko + dki == pytest.approx(vanilla + 1.0 * df, abs=1e-9)
    o = OneTouchAnalyticalEngine()
    assert (o.price(_touch(110.0, True, False), env) + o.price(_touch(110.0, True, False, TouchType.NO_TOUCH), env)
            == pytest.approx(df, abs=1e-12))


@pytest.mark.parametrize("curve", [stress_curve, im_like_curve])
@pytest.mark.parametrize("engine,pde,product", [
    (BarrierAnalyticalEngine(), BarrierPDESolver, _barrier(BarrierType.UP_OUT, OptionType.CALL, 120.0)),
    (BarrierAnalyticalEngine(), BarrierPDESolver, _barrier(BarrierType.DOWN_IN, OptionType.PUT, 80.0)),
    (OneTouchAnalyticalEngine(), OneTouchPDESolver, _touch(110.0, True, True)),
    (DoubleBarrierOptionAnalyticalEngine(), DoubleBarrierPDESolver, _double(OptionType.CALL, 80.0, 125.0)),
])
def test_matches_the_term_aware_pde(curve, engine, pde, product):
    env = env_of(curve())
    assert engine.price(product, env) == pytest.approx(pde(params=PDEParams(accuracy="high")).price(product, env),
                                                       abs=3e-5 * S0)   # the PDE's own resolution: 0.3 bp


@pytest.mark.parametrize("engine,pde,product", [
    (BarrierAnalyticalEngine(), BarrierPDESolver, _barrier(BarrierType.UP_OUT, OptionType.CALL, 120.0)),
    (OneTouchAnalyticalEngine(), OneTouchPDESolver, _touch(110.0, True, True)),
])
def test_greeks_through_the_bump_path_match_the_pde(engine, pde, product):
    env = env_of(stress_curve())
    names = ["delta", "gamma", "vega", "rho", "dividend_rho"]
    got = GreeksCalculator().calculate(product, env, engine, greeks=names)
    ref = GreeksCalculator().calculate(product, env, pde(params=PDEParams(accuracy="high")), greeks=names)
    assert got["delta"] == pytest.approx(ref["delta"], abs=2e-5)
    assert got["gamma"] == pytest.approx(ref["gamma"], abs=1e-5)
    for name in ("vega", "rho", "dividend_rho"):
        assert got[name] == pytest.approx(ref[name], rel=1e-3, abs=1e-6), name


def _sloped_rate_env():
    """A LINEAR_ZERO rate curve declares a degree-2 law: not piecewise-constant forward."""
    return env_of(FlatDividendYield(0.03), rate=ZeroCurve(
        [(0.25, 0.01), (0.5, 0.025), (1.0, 0.06)], CurveInterpolation.LINEAR_ZERO, RateExtrapolation.FLAT_ZERO_RATE))


def test_exact_mode_refuses_a_curve_without_a_piecewise_constant_law():
    product = _barrier(BarrierType.UP_OUT, OptionType.CALL, 120.0)
    with pytest.raises(PricingError, match="BarrierPDESolver"):
        BarrierAnalyticalEngine(EngineParams(continuous_term_structure="exact")).price(product, _sloped_rate_env())


def test_piecewise_constant_mode_converges_to_the_pde_under_refinement():
    """The library default (``continuous_term_structure='piecewise_constant'``) holds each forward constant
    between the curve's knots; ``continuous_steps_per_year`` refines that model towards the smooth curve."""
    env, product = _sloped_rate_env(), _barrier(BarrierType.UP_OUT, OptionType.CALL, 120.0)
    pde = BarrierPDESolver(params=PDEParams(accuracy="high")).price(product, env)
    coarse = BarrierAnalyticalEngine().price(product, env)
    fine = BarrierAnalyticalEngine(EngineParams(continuous_steps_per_year=104)).price(product, env)
    assert abs(fine - pde) < abs(coarse - pde)
    assert fine == pytest.approx(pde, abs=3e-5 * S0)


# ============================================================================ DISCRETE monitoring (BGK) on a term carry
#
# The BGK shift reads sigma sqrt(dt) only, so the discrete price is the SAME BGK approximation, now on the term carry:
# the shifted level carried over the forwards' knots; through the first observation t1 the Gaussian step on the zero
# rates at t1 (exact: no barrier before it) and the continuation on the forwards of (t1, T).

DISC = ObservationType.DISCRETE
WEEKLY = [k / 52 for k in range(1, 53)]
DAILY = [k / 252 for k in range(1, 253)]


def _single_schedule(times, level):
    return ObservationSchedule(records=[ObservationRecord(observation_time=t, barrier=level) for t in times])


def _double_schedule(times, upper, lower):
    return ObservationSchedule(records=[ObservationRecord(observation_time=t, upper_barrier=upper,
                                                          lower_barrier=lower) for t in times])


def discrete_cases(times):
    """name -> (engine, product, unit): the discrete legs of the five engines; ``unit`` turns a price gap into bp
    (of spot for options and sharkfins, of the notional 1 for touches)."""
    up, do, ui, di = BarrierType.UP_OUT, BarrierType.DOWN_OUT, BarrierType.UP_IN, BarrierType.DOWN_IN
    call, put = OptionType.CALL, OptionType.PUT

    def barrier(bt, ot, h, rebate=0.0, hit=False):
        return BarrierOption(strike=100.0, option_type=ot, barrier=h, barrier_type=bt, maturity=T, rebate=rebate,
                             pay_at_hit=hit, observation_type=DISC, observation_schedule=_single_schedule(times, h))

    def touch(h, is_up, hit, kind=TouchType.ONE_TOUCH):
        return OneTouchOption(barrier=h, barrier_direction=BarrierDirection.UP if is_up else BarrierDirection.DOWN,
                              maturity=T, rebate=1.0, payment_at_hit=hit, touch_type=kind, observation_type=DISC,
                              observation_schedule=_single_schedule(times, h))

    def dbl(ot, kind=DoubleBarrierType.KNOCK_OUT, rebate=0.0):
        return DoubleBarrierOption(strike=100.0, option_type=ot, upper_barrier=125.0, lower_barrier=80.0,
                                   barrier_type=kind, maturity=T, rebate=rebate, observation_type=DISC,
                                   observation_schedule=_double_schedule(times, 125.0, 80.0))

    def ssf(hit):
        return SingleSharkfinOption(strike=100.0, option_type=call, barrier=125.0, participation_rate=0.8,
                                    knock_out_rebate=3.0, no_hit_rebate=0.5, pay_at_hit=hit, observation_type=DISC,
                                    observation_schedule=_single_schedule(times, 125.0), maturity=T)

    def dsf(hit):
        return DoubleSharkfinOption(strike=100.0, option_type=call, upper_barrier=125.0, lower_barrier=80.0,
                                    participation_rate=0.8, knock_out_rebate=2.0, no_hit_rebate=0.5, pay_at_hit=hit,
                                    observation_type=DISC, observation_schedule=_double_schedule(times, 125.0, 80.0),
                                    maturity=T)

    b, o, d = BarrierAnalyticalEngine(), OneTouchAnalyticalEngine(), DoubleBarrierOptionAnalyticalEngine()
    s, ds = SingleSharkfinOptionAnalyticalEngine(), DoubleSharkfinOptionAnalyticalEngine()
    return {
        "UO call 120": (b, barrier(up, call, 120.0), 1e2),
        "UO call 120 rebate at hit": (b, barrier(up, call, 120.0, 3.0, True), 1e2),
        "DO put 80 rebate at expiry": (b, barrier(do, put, 80.0, 2.0), 1e2),
        "DI put 80 rebate": (b, barrier(di, put, 80.0, 2.0), 1e2),
        "UI call 120": (b, barrier(ui, call, 120.0), 1e2),
        "OT up 110 at hit": (o, touch(110.0, True, True), 1e4),
        "OT down 90 at expiry": (o, touch(90.0, False, False), 1e4),
        "NT down 90": (o, touch(90.0, False, False, TouchType.NO_TOUCH), 1e4),
        "DKO call 80/125": (d, dbl(call), 1e2),
        "DKO put 80/125 rebate": (d, dbl(put, rebate=1.0), 1e2),
        "DKI put 80/125 rebate": (d, dbl(put, DoubleBarrierType.KNOCK_IN, 1.0), 1e2),
        "single sharkfin at hit": (s, ssf(True), 1e2),
        "single sharkfin at expiry": (s, ssf(False), 1e2),
        "double sharkfin at hit": (ds, dsf(True), 1e2),
        "double sharkfin at expiry": (ds, dsf(False), 1e2),
    }


# Captured from the engines BEFORE the discrete term-carry change (scratchpad disc/capture_pins.py on a `git archive`
# of c97d894b): weekly records.
DISCRETE_PINNED = {
    'flat|UO call 120': 0.8989110336008292,
    'flat|UO call 120 rebate at hit': 1.5624586726750678,
    'flat|DO put 80 rebate at expiry': 3.0943234028263555,
    'flat|DI put 80 rebate': 11.427066507925016,
    'flat|UI call 120': 4.125956003457517,
    'flat|OT up 110 at hit': 0.45613251596793486,
    'flat|OT down 90 at expiry': 0.7075367610295492,
    'flat|NT down 90': 0.27266191227720565,
    'flat|DKO call 80/125': 1.424424588596759,
    'flat|DKO put 80/125 rebate': 2.728749861542724,
    'flat|DKI put 80/125 rebate': 10.812441375901887,
    'flat|single sharkfin at hit': 2.059485628391537,
    'flat|single sharkfin at expiry': 2.0554008464835523,
    'flat|double sharkfin at hit': 2.496632552272294,
    'flat|double sharkfin at expiry': 2.4864574573114964,
    'carry knot AT T|UO call 120': 1.0110003617210699,
    'carry knot AT T|UO call 120 rebate at hit': 1.782719770978893,
    'carry knot AT T|DO put 80 rebate at expiry': 2.9451764563765916,
    'carry knot AT T|DI put 80 rebate': 9.996201557902548,
    'carry knot AT T|UI call 120': 5.189494965863905,
    'carry knot AT T|OT up 110 at hit': 0.4980139559349035,
    'carry knot AT T|OT down 90 at expiry': 0.6681632017938419,
    'carry knot AT T|NT down 90': 0.31203547151291344,
    'carry knot AT T|DKO call 80/125': 1.6234655559043198,
    'carry knot AT T|DKO put 80/125 rebate': 2.6578111281069745,
    'carry knot AT T|DKI put 80/125 rebate': 9.30336821286539,
    'carry knot AT T|single sharkfin at hit': 2.2997488861171655,
    'carry knot AT T|single sharkfin at expiry': 2.2948926729378742,
    'carry knot AT T|double sharkfin at hit': 2.6286537712808222,
    'carry knot AT T|double sharkfin at expiry': 2.6188646554224873,
    'rate knots at 0 and T|UO call 120': 1.1701708590650626,
    'rate knots at 0 and T|UO call 120 rebate at hit': 2.1383148309916122,
    'rate knots at 0 and T|DO put 80 rebate at expiry': 2.6022359130651447,
    'rate knots at 0 and T|DI put 80 rebate': 7.838848243442326,
    'rate knots at 0 and T|UI call 120': 7.330022230345401,
    'rate knots at 0 and T|OT up 110 at hit': 0.5671751815745513,
    'rate knots at 0 and T|OT down 90 at expiry': 0.5928975771502977,
    'rate knots at 0 and T|NT down 90': 0.37754795639821087,
    'rate knots at 0 and T|DKO call 80/125': 1.9225291784725318,
    'rate knots at 0 and T|DKO put 80/125 rebate': 2.4534094753855786,
    'rate knots at 0 and T|DKI put 80/125 rebate': 7.017229147573394,
    'rate knots at 0 and T|single sharkfin at hit': 2.6853280245747055,
    'rate knots at 0 and T|single sharkfin at expiry': 2.6758468388558407,
    'rate knots at 0 and T|double sharkfin at hit': 2.8336047417128047,
    'rate knots at 0 and T|double sharkfin at expiry': 2.819566554921852,
    'flat-valued carry with inner knots|UO call 120': 0.8989110336008292,
    'flat-valued carry with inner knots|UO call 120 rebate at hit': 1.5624586726750678,
    'flat-valued carry with inner knots|DO put 80 rebate at expiry': 3.0943234028263555,
    'flat-valued carry with inner knots|DI put 80 rebate': 11.427066507925016,
    'flat-valued carry with inner knots|UI call 120': 4.125956003457517,
    'flat-valued carry with inner knots|OT up 110 at hit': 0.45613251596793486,
    'flat-valued carry with inner knots|OT down 90 at expiry': 0.7075367610295492,
    'flat-valued carry with inner knots|NT down 90': 0.27266191227720565,
    'flat-valued carry with inner knots|DKO call 80/125': 1.424424588596759,
    'flat-valued carry with inner knots|DKO put 80/125 rebate': 2.728749861542724,
    'flat-valued carry with inner knots|DKI put 80/125 rebate': 10.812441375901887,
    'flat-valued carry with inner knots|single sharkfin at hit': 2.059485628391537,
    'flat-valued carry with inner knots|single sharkfin at expiry': 2.0554008464835523,
    'flat-valued carry with inner knots|double sharkfin at hit': 2.496632552272294,
    'flat-valued carry with inner knots|double sharkfin at expiry': 2.4864574573114964,
}


@pytest.mark.parametrize("env_name", list(no_change_envs()))
@pytest.mark.parametrize("case", list(discrete_cases(WEEKLY)))
def test_discrete_with_no_change_inside_the_life_prices_bitwise_as_before(env_name, case):
    engine, product, _ = discrete_cases(WEEKLY)[case]
    assert_pins_close(engine.price(product, no_change_envs()[env_name]), DISCRETE_PINNED[f"{env_name}|{case}"])


def test_forward_start_segments_count_from_the_first_observation():
    from quantark.asset.equity.engine.analytical.term_segments import carry_segments, forward_carry

    env = env_of(stress_curve())
    seg = carry_segments(env, T, EngineParams(), start=0.1)
    assert seg.times == pytest.approx((0.0, 0.4, 0.9))
    assert seg.rates == pytest.approx((R0, R0))
    assert seg.divs == pytest.approx((0.0, 0.2))
    assert carry_segments(env, T, EngineParams(), start=0.6) is None       # no knot left in (0.6, 1)
    assert forward_carry(env, 0.6, T) == pytest.approx((R0, 0.2))
    assert forward_carry(env, 0.0, 0.3) == (env.get_rate(0.3), env.get_div_yield(0.3))


def _stress_forward_env(t1, spot):
    """The stress curve seen from t1 < 0.5: forward q 0 % to 0.5, 20 % after; r 2 %."""
    k = 0.5 - t1
    return env_of(CarryCurve([(k, k * R0), (T - t1, k * R0 + 0.5 * (R0 - 0.20))],
                             extrapolation=CarryExtrapolation.FLAT_FORWARD_CARRY), spot=spot)


def _bgk_on_term_reference(t1, r1, q1, engine, continuous, forward_env, hit_value, lower, upper):
    """DF(t1) E[breach at t1 ? hit_value : the continuation at t1]: the Gaussian step to t1 on the zero rates (r1, q1)
    at t1, the continuation the CONTINUOUS engine on the BGK-shifted level in a forward-start environment; scipy quad
    over the normal variable."""
    mean, sd = math.log(S0) + (r1 - q1 - 0.5 * SIG * SIG) * t1, SIG * math.sqrt(t1)
    z_lo = (math.log(lower) - mean) / sd if lower else -12.0
    z_hi = (math.log(upper) - mean) / sd if upper else 12.0
    alive = quad(lambda z: norm.pdf(z) * engine.price(continuous, forward_env(t1, math.exp(mean + sd * z))),
                 max(z_lo, -12.0), min(z_hi, 12.0), epsabs=1e-12, epsrel=1e-11, limit=200)[0]
    breach = (norm.cdf(z_lo) if lower else 0.0) + (norm.sf(z_hi) if upper else 0.0)
    return math.exp(-r1 * t1) * (alive + breach * hit_value)


def _shifted(level, up, dt=1 / 52):
    return apply_barrier_shift(barrier=level, is_up_barrier=up, volatility=SIG, observation_interval=dt)


def _bgk_cases(dt=1 / 52, r_after=R0):
    """name -> (continuous engine, continuous contract on the shifted level from t1 = dt, hit value at t1 in
    t1-money, lower, upper first-record levels)."""
    tau, fwd_df = T - dt, math.exp(-r_after * (T - dt))
    return {
        "UO call 120": (BarrierAnalyticalEngine(), _barrier(BarrierType.UP_OUT, OptionType.CALL, _shifted(120.0, True),
                                                            maturity=tau), 0.0, None, 120.0),
        "DO put 80 rebate at expiry": (BarrierAnalyticalEngine(), _barrier(
            BarrierType.DOWN_OUT, OptionType.PUT, _shifted(80.0, False), 2.0, maturity=tau), 2.0 * fwd_df, 80.0, None),
        "OT up 110 at hit": (OneTouchAnalyticalEngine(), _touch(_shifted(110.0, True), True, True, maturity=tau),
                             1.0, None, 110.0),
        "OT down 90 at expiry": (OneTouchAnalyticalEngine(), _touch(_shifted(90.0, False), False, False,
                                                                    maturity=tau), fwd_df, 90.0, None),
        "NT down 90": (OneTouchAnalyticalEngine(), _touch(_shifted(90.0, False), False, False, TouchType.NO_TOUCH,
                                                          maturity=tau), 0.0, 90.0, None),
        "DKO put 80/125 rebate": (DoubleBarrierOptionAnalyticalEngine(), DoubleBarrierOption(
            strike=100.0, option_type=OptionType.PUT, upper_barrier=_shifted(125.0, True),
            lower_barrier=_shifted(80.0, False), barrier_type=DoubleBarrierType.KNOCK_OUT, maturity=tau, rebate=1.0,
            observation_type=CONT), fwd_df, 80.0, 125.0),
    }


@pytest.mark.parametrize("case", list(_bgk_cases()))
def test_discrete_is_bgk_on_the_term_curve(case):
    """Weekly records on the stress curve: the engine IS the BGK approximation on the term carry, to quadrature
    accuracy, against an assembly sharing none of the discrete route's code (measured: 1e-11 bp)."""
    engine, continuous, hit, lower, upper = _bgk_cases()[case]
    ref = _bgk_on_term_reference(1 / 52, R0, 0.0, engine, continuous, _stress_forward_env, hit, lower, upper)
    disc_engine, product, unit = discrete_cases(WEEKLY)[case]
    assert unit * (disc_engine.price(product, env_of(stress_curve())) - ref) == pytest.approx(0.0, abs=1e-8)


@pytest.mark.parametrize("case", ["UO call 120", "OT down 90 at expiry", "DKO put 80/125 rebate"])
def test_a_knot_before_the_first_observation_moves_only_the_gaussian_step(case):
    """A carry knot at 3 days, records weekly: the step to t1 crosses it (zero rates at t1), the continuation is the
    flat closed form at the forwards of (t1, T)."""
    knot, q_after = 3 / 365, 0.15
    env = env_of(CarryCurve([(knot, knot * R0), (T, knot * R0 + (T - knot) * (R0 - q_after))],
                            extrapolation=CarryExtrapolation.FLAT_FORWARD_CARRY))
    t1 = 1 / 52
    engine, continuous, hit, lower, upper = _bgk_cases()[case]
    ref = _bgk_on_term_reference(t1, R0, q_after * (t1 - knot) / t1, engine, continuous,
                                 lambda _, s: _segment_env(R0, q_after, s), hit, lower, upper)
    disc_engine, product, unit = discrete_cases(WEEKLY)[case]
    assert unit * (disc_engine.price(product, env) - ref) == pytest.approx(0.0, abs=1e-8)


def _quad_reference(name, product, times, env):
    """The term-aware DiscreteQuadEngine (per-interval forwards on the observation grid: exact for a Gaussian step);
    a sharkfin as participation x knock-out + hit-cash touch + no-hit-cash no-touch."""
    quad_engine = DiscreteQuadEngine(QuadParams())
    if "sharkfin" not in name:
        return quad_engine.price(product, env)
    hit = product.pay_at_hit
    if "double" in name:
        sched = _double_schedule(times, 125.0, 80.0)
        legs = [(0.8, DoubleBarrierOption(strike=100.0, option_type=OptionType.CALL, upper_barrier=125.0,
                                          lower_barrier=80.0, barrier_type=DoubleBarrierType.KNOCK_OUT, maturity=T,
                                          observation_type=DISC, observation_schedule=sched)),
                (1.0, DoubleOneTouchOption(upper_barrier=125.0, lower_barrier=80.0, maturity=T, rebate=2.0,
                                           payment_at_hit=hit, touch_type=TouchType.DOUBLE_ONE_TOUCH,
                                           observation_type=DISC, observation_schedule=sched)),
                (1.0, DoubleOneTouchOption(upper_barrier=125.0, lower_barrier=80.0, maturity=T, rebate=0.5,
                                           payment_at_hit=False, touch_type=TouchType.DOUBLE_NO_TOUCH,
                                           observation_type=DISC, observation_schedule=sched))]
    else:
        sched = _single_schedule(times, 125.0)
        legs = [(0.8, BarrierOption(strike=100.0, option_type=OptionType.CALL, barrier=125.0,
                                    barrier_type=BarrierType.UP_OUT, maturity=T, observation_type=DISC,
                                    observation_schedule=sched)),
                (1.0, OneTouchOption(barrier=125.0, barrier_direction=BarrierDirection.UP, maturity=T, rebate=3.0,
                                     payment_at_hit=hit, touch_type=TouchType.ONE_TOUCH, observation_type=DISC,
                                     observation_schedule=sched)),
                (1.0, OneTouchOption(barrier=125.0, barrier_direction=BarrierDirection.UP, maturity=T, rebate=0.5,
                                     touch_type=TouchType.NO_TOUCH, observation_type=DISC,
                                     observation_schedule=sched))]
    return sum(w * quad_engine.price(leg, env) for w, leg in legs)


@pytest.mark.parametrize("curve", [stress_curve, im_like_curve])
@pytest.mark.parametrize("case", list(discrete_cases(DAILY)))
def test_discrete_on_a_term_curve_is_within_the_bgk_error_of_quad(curve, case):
    """Daily records: before the change the engines were 1.7 - 30 bp of spot (options) and 100 - 830 bp of notional
    (touches) off the term-aware QUAD; after, within the BGK error itself (measured at most 0.92 / 3.3 bp; the same
    error on a flat curve at q(T): 0.68 / 2.1 bp)."""
    engine, product, unit = discrete_cases(DAILY)[case]
    env = env_of(curve())
    gap = unit * (engine.price(product, env) - _quad_reference(case, product, DAILY, env))
    assert abs(gap) < (4.0 if unit == 1e4 else 1.2)


@pytest.mark.parametrize("curve", [stress_curve, im_like_curve])
def test_discrete_in_out_parity_holds_on_a_term_curve(curve):
    env = env_of(curve())
    price = {name: engine.price(product, env) for name, (engine, product, _) in discrete_cases(WEEKLY).items()}
    vanilla = BlackScholesEngine().price(EuropeanVanillaOption(strike=100.0, option_type=OptionType.PUT, maturity=T),
                                         env)
    df = env.get_discount_factor(T)
    # the knock-out's rebate is paid on a hit, the knock-in's when nothing hits: together once, at T
    assert price["DO put 80 rebate at expiry"] + price["DI put 80 rebate"] == pytest.approx(vanilla + 2.0 * df,
                                                                                            abs=1e-9)
    assert price["DKO put 80/125 rebate"] + price["DKI put 80/125 rebate"] == pytest.approx(vanilla + df, abs=1e-9)
    assert price["OT down 90 at expiry"] + price["NT down 90"] == pytest.approx(df, abs=1e-12)


@pytest.mark.parametrize("times", [(0.0, 10 / 52, 0.3, 0.7, T), (0.0, 0.31, 0.71, T)])
def test_double_sharkfin_observation_leg_sums_the_flat_survival_ladder(times):
    """``_hit_discount_on_segments`` on segments whose forwards do NOT change (fake knots, on a record date or between
    records) reproduces the flat ladder sum_j [P(h_{j-1}) - P(h_j)] DF_j. Measured at KAPPA 3: 1.9e-8 / 1.1e-6
    (a record just after a knot: a barrier layer of amplitude DF_j - DF_{j+1}); at KAPPA 12: 3e-14 / 4e-13."""
    from quantark.asset.equity.engine.analytical.double_no_touch import double_no_touch
    from quantark.asset.equity.engine.analytical.term_segments import CarrySegments

    r, q, lower, upper = 0.03, 0.05, 82.0, 122.0
    count = len(times) - 1
    segments = CarrySegments(times=times, rates=(r,) * count, divs=(q,) * count, exact=True)
    horizons = np.array(WEEKLY)
    dfs = np.exp(-r * (horizons + 2 / 365))
    got = DoubleSharkfinOptionAnalyticalEngine()._hit_discount_on_segments(S0, segments, SIG, lower, upper,
                                                                         horizons, dfs)
    survival = np.array([1.0] + [double_no_touch(S0, h, r, q, SIG, lower, upper) for h in horizons])
    assert got == pytest.approx(float(np.sum((survival[:-1] - survival[1:]) * dfs)), abs=3e-6)


def test_discrete_exact_mode_refuses_a_curve_without_a_piecewise_constant_law():
    engine, product, _ = discrete_cases(WEEKLY)["UO call 120"]
    strict = BarrierAnalyticalEngine(EngineParams(continuous_term_structure="exact"))
    with pytest.raises(PricingError, match="BarrierPDESolver"):
        strict.price(product, _sloped_rate_env())
    assert math.isfinite(engine.price(product, _sloped_rate_env()))     # the default holds forwards between knots


@pytest.mark.parametrize("case", ["UO call 120", "OT up 110 at hit", "DKO put 80/125 rebate"])
def test_discrete_greeks_through_the_bump_path_match_quad(case):
    engine, product, unit = discrete_cases(DAILY)[case]
    env = env_of(stress_curve())
    got = GreeksCalculator().calculate(product, env, engine, greeks=["delta", "gamma"])
    ref = GreeksCalculator().calculate(product, env, DiscreteQuadEngine(QuadParams()), greeks=["delta", "gamma"])
    assert got["delta"] == pytest.approx(ref["delta"], abs=DISCRETE_GREEK_TOL[case][0])
    assert got["gamma"] == pytest.approx(ref["gamma"], abs=DISCRETE_GREEK_TOL[case][1])


#: (delta, gamma) bounds vs QUAD, daily records on the stress curve. Measured gaps 9e-6 / 1.4e-5, 5e-6 / 4e-6,
#: 4e-6 / 4e-5 -- at or below the BGK error on the flat q(T) curve (2.2e-5 / 1.9e-5, 6e-6 / 4e-6, 7.6e-5 / 2.9e-5).
#: Before the change the UO call's delta was the flat-q(T) value, +0.0042 against -0.0038: the wrong sign.
DISCRETE_GREEK_TOL = {
    "UO call 120": (3e-5, 4e-5),
    "OT up 110 at hit": (2e-5, 1.5e-5),
    "DKO put 80/125 rebate": (2e-5, 1e-4),
}
