"""In-arrears term-rate coupons with a rate vol: the convexity adjustment against option replication.

Paid at its own fixing date, a coupon on ``L`` is worth ``E[L(1 + τL)]/(1 + τF)`` under the measure in which ``L`` is a
martingale, and ``E[L²]`` is a strip of caplets, ``2∫(L − K)⁺dK``. The reference integrates option prices and shares no
formula with the adjustment.
"""
import warnings
from datetime import datetime

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.stats import norm

from quantark.asset.bond.engine.discount.frn_engine import FRNDiscountEngine
from quantark.asset.bond.product.couponbond.frn import FloatingRateBond
from quantark.asset.rate import IRSDiscountEngine
from quantark.asset.rate.product.irs import (
    BasisSwap,
    FixedLeg,
    FloatingLeg,
    InterestRateSwap,
    NotionalSchedule,
    SwapDirection,
)
from quantark.param import FlatRateCurve, FlatVolSurface, TermVolSurface, simple_forward_rate
from quantark.param.index import SHIBOR_3M, SOFR
from quantark.param.rrf import ArrearsConvexity, ArrearsConvexityWarning, RateVolType
from quantark.priceenv import PricingEnvironment
from quantark.util.calendar import BusinessDayConvention, CalendarType, DayCountConvention, create_calendar
from quantark.util.enum import PaymentFrequency, ResetConvention
from quantark.util.exceptions import ValidationError

VD = datetime(2026, 1, 15)
END = datetime(2036, 1, 15)
CURVE = FlatRateCurve(0.03)
TAU = SHIBOR_3M.tenor_years


def _second_moment(forward, sigma, t, kind):
    """E[L²] from out-of-the-money options on L (undiscounted, martingale measure): F² + 2∫ OTM(K) dK."""
    sd = sigma * np.sqrt(t)

    def option(k):
        s = 1.0 if k >= forward else -1.0
        if kind is RateVolType.NORMAL:
            d = (forward - k) / sd
            return s * (forward - k) * norm.cdf(s * d) + sd * norm.pdf(d)
        d1 = np.log(forward / k) / sd + 0.5 * sd
        return s * (forward * norm.cdf(s * d1) - k * norm.cdf(s * (d1 - sd)))

    # over standard deviations of the rate (normal) or of its logarithm (lognormal: the tail reaches 2 sd² further)
    def integrand(x):
        k = forward + sd * x if kind is RateVolType.NORMAL else forward * np.exp(sd * x)
        return option(k) * sd * (1.0 if kind is RateVolType.NORMAL else k)

    return forward ** 2 + 2 * sum(quad(integrand, a, b, epsabs=1e-16, epsrel=1e-11, limit=300)[0]
                                  for a, b in ((-14.0, 0.0), (0.0, 14.0)))


@pytest.mark.parametrize("t,tau", [(0.25, 0.25), (1.0, 1.0), (5.0, 1.0), (10.0, 0.5)])
@pytest.mark.parametrize("kind,vol,forward", [(RateVolType.LOGNORMAL, 0.20, 0.03), (RateVolType.LOGNORMAL, 0.45, 0.05),
                                              (RateVolType.NORMAL, 0.008, 0.03), (RateVolType.NORMAL, 0.008, -0.004)])
def test_adjusted_rate_is_the_replicated_coupon(kind, vol, forward, t, tau):
    expected = (forward + tau * _second_moment(forward, vol, t, kind)) / (1 + tau * forward)
    rate = ArrearsConvexity(vol, kind).adjusted_rate(forward, t, t + tau, t)
    assert rate == pytest.approx(expected, abs=1e-10)
    assert rate > forward


def test_the_adjustment_follows_the_payment_date():
    arrears = ArrearsConvexity(0.2)
    paid = [arrears.adjusted_rate(0.03, 5.0, 6.0, pay) for pay in (5.0, 5.5, 6.0)]
    assert paid[0] > paid[1] > paid[2] == 0.03            # at the index period's end the forward is fair
    assert arrears.adjusted_rate(0.03, -0.1, 0.9, 0.0) == 0.03


def _leg(cls=FloatingLeg, **kw):
    return cls(**{**dict(
        start_date=VD, end_date=END, notional_schedule=NotionalSchedule.constant(1e6), index=SHIBOR_3M, spread=0.0,
        payment_frequency=PaymentFrequency.QUARTERLY, day_count_convention=DayCountConvention.ACT_365,
        calendar=create_calendar(CalendarType.NONE), business_day_convention=BusinessDayConvention.UNADJUSTED,
        reset_convention=ResetConvention.IN_ARREARS), **kw})


def _env():
    return PricingEnvironment(rate_curve=CURVE, valuation_date=VD)


def _swap(**kw):
    fixed = FixedLeg(start_date=VD, end_date=END, notional_schedule=NotionalSchedule.constant(1e6), fixed_rate=0.03,
                     payment_frequency=PaymentFrequency.QUARTERLY, day_count_convention=DayCountConvention.ACT_365,
                     calendar=create_calendar(CalendarType.NONE),
                     business_day_convention=BusinessDayConvention.UNADJUSTED)
    return InterestRateSwap(fixed_leg=fixed, floating_leg=_leg(**kw), direction=SwapDirection.PAYER)


@pytest.mark.parametrize("kind,vol", [(RateVolType.LOGNORMAL, 0.20), (RateVolType.NORMAL, 0.008)])
def test_swap_value_gains_the_adjustment_of_every_coupon(kind, vol):
    with pytest.warns(ArrearsConvexityWarning, match="SHIBOR"):
        plain = IRSDiscountEngine(_env()).price(_swap())
    swap = _swap()
    gain = IRSDiscountEngine(_env(), vol=vol, vol_type=kind).price(swap) - plain
    expected = 0.0
    for cf in swap.floating_leg.get_floating_cashflows(VD):
        t = (cf.fixing_date - VD).days / 365.0
        forward = simple_forward_rate(CURVE, t, t + TAU)
        fair = (forward + TAU * _second_moment(forward, vol, t, kind)) / (1 + TAU * forward)
        expected += 1e6 * cf.day_count_fraction * (fair - forward) * CURVE.get_discount_factor(t)
    assert gain == pytest.approx(expected, rel=1e-6)
    assert gain > 100.0


def test_surface_and_number_agree_and_risk_runs_with_a_vol():
    number = IRSDiscountEngine(_env(), vol=0.2)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert IRSDiscountEngine(_env(), vol=FlatVolSurface(0.2)).price(_swap()) == number.price(_swap())
        term = IRSDiscountEngine(_env(), vol=TermVolSurface([1.0, 10.0], [0.2, 0.3])).price(_swap())
        assert term > number.price(_swap())
        assert np.isfinite(number.dv01(_swap()))


def test_a_basis_swap_adjusts_its_in_arrears_leg_only():
    def basis():
        return BasisSwap(leg1=_leg(reset_convention=ResetConvention.IN_ADVANCE), leg2=_leg())

    with pytest.warns(ArrearsConvexityWarning):
        plain = IRSDiscountEngine(_env()).price(basis())
    swapped = IRSDiscountEngine(_env(), vol=0.2).price(basis())
    with pytest.warns(ArrearsConvexityWarning):
        single = IRSDiscountEngine(_env()).price(_swap())
    assert swapped - plain == pytest.approx(IRSDiscountEngine(_env(), vol=0.2).price(_swap()) - single, rel=1e-9)


def _note(**kw):
    return FloatingRateBond(**{**dict(
        issue_date=VD, maturity_date=END, denominator=1e6, index=SHIBOR_3M, spread=0.0,
        payment_frequency=PaymentFrequency.QUARTERLY, day_count_convention=DayCountConvention.ACT_365,
        calendar=create_calendar(CalendarType.NONE), business_day_convention=BusinessDayConvention.UNADJUSTED,
        reset_convention=ResetConvention.IN_ARREARS), **kw})


def test_floating_rate_note_gains_what_the_swap_leg_gains():
    with pytest.warns(ArrearsConvexityWarning):
        note = FRNDiscountEngine(_env()).price(_note())
    with pytest.warns(ArrearsConvexityWarning):
        swap = IRSDiscountEngine(_env()).price(_swap())
    gain = FRNDiscountEngine(_env(), vol=0.2).price(_note()) - note
    assert gain == pytest.approx(IRSDiscountEngine(_env(), vol=0.2).price(_swap()) - swap, rel=1e-9)


@pytest.mark.parametrize("kw", [dict(reset_convention=ResetConvention.IN_ADVANCE), dict(index=SOFR)],
                         ids=["in_advance", "overnight"])
def test_other_legs_neither_warn_nor_move(kw):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        plain = IRSDiscountEngine(_env()).price(_swap(**kw))
        assert IRSDiscountEngine(_env(), vol=0.2).price(_swap(**kw)) == plain


def test_invalid_vols_are_refused():
    for bad in (-0.1, float("nan"), "0.2", True):
        with pytest.raises(ValidationError, match="vol"):
            IRSDiscountEngine(_env(), vol=bad)
    with pytest.raises(ValidationError, match="vol_type"):
        FRNDiscountEngine(_env(), vol=0.2, vol_type="normal")
    with pytest.raises(ValidationError, match="normal vol"):
        ArrearsConvexity(0.2).adjusted_rate(-0.001, 1.0, 2.0, 1.0)
