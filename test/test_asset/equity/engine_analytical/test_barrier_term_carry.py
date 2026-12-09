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
from scipy.integrate import quad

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
from quantark.asset.equity.param import EngineParams, PDEParams
from quantark.asset.equity.riskmeasures.greeks_calculator import GreeksCalculator
from quantark.asset.equity.product.option import (
    BarrierOption,
    DoubleBarrierOption,
    DoubleSharkfinOption,
    EuropeanVanillaOption,
    OneTouchOption,
    SingleSharkfinOption,
)
from quantark.param import CarryCurve, CurveInterpolation, FlatDividendYield, FlatRateCurve, FlatVolSurface, SpotQuote
from quantark.param import ZeroCurve
from quantark.param.extrapolation import CarryExtrapolation, RateExtrapolation
from quantark.priceenv import PricingEnvironment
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
    assert engine.price(product, no_change_envs()[env_name]) == PINNED[f"{env_name}|{case}"]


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
