"""Rate + vol switch in quantark/ (params redesign 0.19.0, task T7; spec A1 / A13 / A14 / D13 / D14).

The removed wrappers and legacy classes (``ParallelShiftRateCurve`` / ``ParallelShiftVolSurface``, the report and
sacva ``ScaledVolSurface``, sacva ``ForwardRateCurve``, intraday's roll classes, the legacy rate curves) are the
reference: their frozen copies in ``test_param/_legacy_rate_vol.py``. Every explicit-wrapper call site now builds a
params object through ``adjusted`` / ``rolled``; these tests pin its values to the removed arithmetic with exact
equality on sampled grids, and pin the deliberate behaviour changes (sacva's tau <= 0 rate, A13; the intraday
clock-wrapper refusal; field-less subclasses no longer get a wrapper, D13).
"""
from __future__ import annotations

import importlib
import math
from copy import deepcopy
from datetime import datetime, timezone
from types import SimpleNamespace

import numpy as np
import pytest

from quantark.param import FlatRateCurve, SpotQuote, ZeroCurve
from quantark.param.carry import FlatDividendYield
from quantark.param.curve.interpolation import CurveInterpolation
from quantark.param.extrapolation import RateExtrapolation
from quantark.param.rrf.rate_curve import RateCurve
from quantark.param.rrf.rolled_curve import RolledRateCurve
from quantark.param.rrf.trading_clock_curve import TradingClockRateCurve
from quantark.param.vol.rolled_surface import RolledVolSurface
from quantark.param.vol.sticky import _StickyMoneynessView
from quantark.param.vol.trading_clock_surface import CalendarQuotedVolSurface, TradingClockVolSurface
from quantark.param.vol.vol_surface import BlackImpliedVolSurface, FlatVolSurface, GridVolSurface, TermVolSurface
from quantark.priceenv.clock_validation import is_clock_wrapped
from quantark.util.calendar import CalendarType, DayCountConvention, create_calendar
from quantark.util.calendar.trading_clock import BusinessTimeMap, DateKnotTimeMap, TradingClock
from quantark.util.exceptions import ValidationError

from test_param import _legacy_rate_vol as old

P = [(0.25, 0.020), (1.0, 0.022), (2.0, 0.025), (5.0, 0.027), (10.0, 0.028)]
P0 = [(0.0, 0.019)] + P
T_GRID = [0.0, 1e-9, 0.01, 0.25, 0.3, 0.5, 0.99, 1.0, 1.7, 2.0, 3.3, 5.0, 7.0, 10.0, 12.0, 30.0]
T_POS = [t for t in T_GRID if t > 0.0]
TIMES = [0.25, 0.5, 1.0, 2.0, 3.0]
VOLS = [0.30, 0.27, 0.25, 0.22, 0.215]
SPOT = 100.0
STRIKES = [70.0, 90.0, 100.0, 115.0, 140.0]
V_TIMES = [0.01, 0.1, 0.25, 0.3, 0.5, 0.75, 1.0, 1.3, 1.9]


def _legacy_config(scheme, pillars=P):
    return ZeroCurve(pillars, scheme, RateExtrapolation.FLAT_ZERO_RATE)


def _map():
    cal = create_calendar(CalendarType.CHINA_SSE, year_range=(2026, 2029))
    return BusinessTimeMap(TradingClock(cal, 244), datetime(2026, 11, 5), datetime(2028, 11, 5))


def _knot_map():
    cal = create_calendar(CalendarType.CHINA_SSE, year_range=(2026, 2029))
    return DateKnotTimeMap(TradingClock(cal, 244), datetime(2026, 11, 5), datetime(2028, 11, 5))


def _rates():
    """The rate curves an explicit-wrapper site sees since T7 (the legacy classes are ZeroCurve configs)."""
    return {
        "flat": FlatRateCurve(0.021),
        "linear": _legacy_config(CurveInterpolation.LINEAR_ZERO),
        "loglinear": _legacy_config(CurveInterpolation.LOG_LINEAR_DF),
        "cubic": _legacy_config(CurveInterpolation.CUBIC_ZERO),
        "linear_t0": _legacy_config(CurveInterpolation.LINEAR_ZERO, P0),
        "zero_default": ZeroCurve(P),
        "monotone": ZeroCurve(P, CurveInterpolation.MONOTONE_CONVEX),
    }


def _same_rate_values(new, ref, times=T_GRID):
    """DF and zero rate equal bitwise at every time; where the reference raises, the new object raises too."""
    for t in times:
        for method in ("get_discount_factor", "get_rate"):
            try:
                expected = getattr(ref, method)(t)
            except ValidationError:
                with pytest.raises(ValidationError):
                    getattr(new, method)(t)
                continue
            assert getattr(new, method)(t) == expected, (method, t)


def _vols(surface, strikes=STRIKES, spot=SPOT, times=V_TIMES):
    return [float(surface.get_vol(k, t, spot)) for k in strikes for t in times]


# ----------------------------------------------------------------------------- removed names (D2 / AC2)

@pytest.mark.parametrize("module, name", [
    ("quantark.param", "TermStructureVolSurface"),
    ("quantark.param.vol", "TermStructureVolSurface"),
    ("quantark.param.vol", "ParallelShiftVolSurface"),
    ("quantark.param.vol.vol_surface", "TermStructureVolSurface"),
    ("quantark.param.vol.vol_surface", "ParallelShiftVolSurface"),
    ("quantark.param.rrf", "LinearRateCurve"),
    ("quantark.param.rrf", "LogLinearRateCurve"),
    ("quantark.param.rrf", "CubicSplineRateCurve"),
    ("quantark.param.rrf", "InterpolatedRateCurve"),
    ("quantark.param.rrf", "ParallelShiftRateCurve"),
    ("quantark.param.rrf.rate_curve", "LinearRateCurve"),
    ("quantark.param.rrf.rate_curve", "ParallelShiftRateCurve"),
    ("quantark.param.curve", "AnchoredParallelShiftRateCurve"),
    ("quantark.param.curve.zero_curve", "AnchoredParallelShiftRateCurve"),
    ("quantark.sacva.sensitivities.shifts", "ScaledVolSurface"),
    ("quantark.sacva.exposure.curves", "ForwardRateCurve"),
    ("quantark.intraday.roll", "ShiftedRateCurve"),
    ("quantark.intraday.roll", "ShiftedTradingVolSurface"),
])
def test_removed_names_are_gone(module, name):
    assert not hasattr(importlib.import_module(module), name)


def test_report_term_structure_module_is_removed():
    """The report's market wrappers module (ScaledVolSurface, SkewSmileVolSurface: T7; the bucketed window steps:
    T10) is gone; TenorBucket / default_tenor_buckets live in riskmeasures (C7)."""
    with pytest.raises(ModuleNotFoundError):
        importlib.import_module("quantark.asset.equity.report.term_structure")


def test_param_all_lists_no_removed_name():
    import quantark.param as param
    import quantark.param.curve as curve
    import quantark.param.rrf as rrf
    import quantark.param.vol as vol

    removed = {"TermStructureVolSurface", "ParallelShiftVolSurface", "LinearRateCurve", "LogLinearRateCurve",
               "CubicSplineRateCurve", "InterpolatedRateCurve", "ParallelShiftRateCurve",
               "AnchoredParallelShiftRateCurve"}
    for module in (param, curve, rrf, vol):
        assert not removed & set(module.__all__), module.__name__
    assert "TermVolSurface" in param.__all__ and "TermVolSurface" in vol.__all__


# ----------------------------------------------------------------------------- base defaults (D13)

class _BareRate(RateCurve):
    def get_rate(self, time_to_maturity):
        return 0.02

    def get_discount_factor(self, time_to_maturity):
        return math.exp(-0.02 * time_to_maturity)


class _BareVol(BlackImpliedVolSurface):
    def get_vol(self, strike, time_to_maturity, spot):
        return 0.2


def test_a_rate_curve_without_a_native_shift_refuses_instead_of_wrapping():
    with pytest.raises(ValidationError, match="_BareRate"):
        _BareRate().parallel_shifted(0.01)
    with pytest.raises(ValidationError, match="_BareRate"):
        _BareRate().adjusted(0.01)


def test_a_vol_surface_without_the_adjustment_fields_refuses_instead_of_wrapping():
    with pytest.raises(ValidationError, match="_BareVol"):
        _BareVol().parallel_shifted(0.01)
    with pytest.raises(ValidationError, match="_BareVol"):
        _BareVol().adjusted(shift=0.01)


@pytest.mark.parametrize("name", list(_rates()))
def test_every_shipped_rate_curve_shifts_natively(name):
    curve = _rates()[name]
    for out in (curve.parallel_shifted(0.001), curve.adjusted(0.001),
                TradingClockRateCurve(curve, _map()).adjusted(0.001), curve.rolled(0.3).adjusted(0.001)):
        assert isinstance(out, (FlatRateCurve, ZeroCurve, TradingClockRateCurve, RolledRateCurve))


# ----------------------------------------------------------------------------- explicit rate wrapper sites (A1)

@pytest.mark.parametrize("name", list(_rates()))
@pytest.mark.parametrize("shift", [1e-4, -1e-4, 0.0123])
def test_clock_parallel_shift_rate_is_the_removed_wrapper_arithmetic(name, shift):
    from quantark.priceenv.clock_validation import clock_parallel_shift_rate

    curve = _rates()[name]
    _same_rate_values(clock_parallel_shift_rate(curve, shift), old.ParallelShiftRateCurve(curve, shift))
    wrapped = TradingClockRateCurve(curve, _map())
    new = clock_parallel_shift_rate(wrapped, shift)
    ref = TradingClockRateCurve(old.ParallelShiftRateCurve(curve, shift), wrapped.time_map)
    assert type(new) is TradingClockRateCurve
    _same_rate_values(new, ref, T_POS[:-2])


@pytest.mark.parametrize("scheme, legacy_cls", [
    (CurveInterpolation.LINEAR_ZERO, old.LinearRateCurve),
    (CurveInterpolation.LOG_LINEAR_DF, old.LogLinearRateCurve),
    (CurveInterpolation.CUBIC_ZERO, old.CubicSplineRateCurve),
])
def test_adjusted_legacy_config_is_the_wrapper_around_the_removed_class(scheme, legacy_cls):
    for pillars in (P, P0):
        _same_rate_values(_legacy_config(scheme, pillars).adjusted(2e-4),
                          old.ParallelShiftRateCurve(legacy_cls(pillars), 2e-4))


@pytest.mark.parametrize("name", list(_rates()))
def test_credit_rate_shift_is_the_removed_wrapper_arithmetic(name):
    from quantark.param.credit.hazard_curve import FlatHazardCurve
    from quantark.priceenv.credit_pricing_environment import (
        BasketCreditPricingEnvironment,
        CreditPricingEnvironment,
    )

    curve = _rates()[name]
    env = CreditPricingEnvironment(datetime(2026, 1, 5), curve, FlatHazardCurve(0.01))
    _same_rate_values(env.with_rate_shift(1e-4).discount_curve, old.ParallelShiftRateCurve(curve, 1e-4))
    basket = BasketCreditPricingEnvironment(datetime(2026, 1, 5), curve, [FlatHazardCurve(0.01)])
    _same_rate_values(basket.with_rate_shift(-1e-4).discount_curve, old.ParallelShiftRateCurve(curve, -1e-4))


class _Recorder:
    """A pricing callable that records every rate curve it is handed (and prices 0)."""

    def __init__(self):
        self.domestic, self.foreign, self.rate = [], [], []

    def __call__(self, product, env, *args):
        for attr, store in (("domestic_curve", self.domestic), ("foreign_curve", self.foreign),
                            ("rate_curve", self.rate)):
            if hasattr(env, attr):
                store.append(getattr(env, attr))
        return 0.0


@pytest.mark.parametrize("name", ["flat", "linear", "loglinear", "zero_default"])
def test_fx_rho_bumps_are_the_removed_wrapper_arithmetic(name):
    from quantark.asset.fx.engine.base_fx_engine import BaseFxEngine
    from quantark.asset.fx.engine.localvol_greeks import fx_local_vol_model_greeks

    dom, fgn = _rates()[name], FlatRateCurve(0.01)
    env = SimpleNamespace(domestic_curve=dom, foreign_curve=fgn)
    rec = _Recorder()
    engine = SimpleNamespace(params=SimpleNamespace(rate_bump=1e-4), price=rec,
                             _reanchor_vv_surface=lambda e: None)
    BaseFxEngine._fdm_rho(engine, None, env, "domestic")
    BaseFxEngine._fdm_rho(engine, None, env, "foreign")
    refs_dom = [old.ParallelShiftRateCurve(dom, 1e-4), old.ParallelShiftRateCurve(dom, -1e-4)]
    refs_fgn = [old.ParallelShiftRateCurve(fgn, 1e-4), old.ParallelShiftRateCurve(fgn, -1e-4)]
    for new, ref in zip(rec.domestic[:2], refs_dom):
        _same_rate_values(new, ref)
    for new, ref in zip(rec.foreign[2:], refs_fgn):
        _same_rate_values(new, ref)

    rec = _Recorder()
    fx_env = SimpleNamespace(domestic_curve=dom, foreign_curve=fgn, effective_spot=lambda: 1.2,
                             spot_quote=SimpleNamespace(spot=1.2), valuation_date=datetime(2026, 1, 5))
    fx_local_vol_model_greeks(rec, SimpleNamespace(maturity=None), fx_env, None, rate_bump=1e-4)
    # base, spot up, spot down, then domestic up / down, then foreign up / down
    _same_rate_values(rec.domestic[3], refs_dom[0])
    _same_rate_values(rec.domestic[4], refs_dom[1])
    _same_rate_values(rec.foreign[5], refs_fgn[0])
    _same_rate_values(rec.foreign[6], refs_fgn[1])


@pytest.mark.parametrize("name", ["linear", "loglinear", "cubic", "zero_default"])
def test_rate_keyrate_parallel_row_is_the_removed_wrapper_arithmetic(name):
    from quantark.asset.equity.riskmeasures.bucketed_coordinates import rate_keyrate
    from quantark.asset.equity.riskmeasures.bucketed_greeks import (
        BucketedGreekDifferenceMode,
        BucketedGreeksRequest,
    )
    from quantark.priceenv import PricingEnvironment

    curve = _rates()[name]
    env = PricingEnvironment(rate_curve=curve, valuation_date=datetime(2026, 1, 5),
                             spot_quote=SpotQuote(spot=100.0), vol_surface=FlatVolSurface(0.2),
                             div_yield=FlatDividendYield(0.01))
    rec = _Recorder()
    engine = SimpleNamespace(price=rec)
    calc = SimpleNamespace(_resolve_bump_engine=lambda product, env, engine: engine)
    rate_keyrate.calculate_points(calc, None, env, engine, BucketedGreeksRequest(),
                                  BucketedGreekDifferenceMode.CENTRAL)
    par_up, par_down = rec.rate[-2], rec.rate[-1]
    _same_rate_values(par_up, old.ParallelShiftRateCurve(curve, 1e-4))
    _same_rate_values(par_down, old.ParallelShiftRateCurve(curve, -1e-4))


# ----------------------------------------------------------------------------- vol bump fallback (CP1 note)

def _sticky_bases():
    svi_free = {
        "flat": FlatVolSurface(0.2),
        "term": TermVolSurface(list(TIMES), list(VOLS)),
        "flat_adjusted": FlatVolSurface(0.2).adjusted(shift=0.01),
        "clock_flat": TradingClockVolSurface(FlatVolSurface(0.2), _map()),
        "clock_term": TradingClockVolSurface(TermVolSurface(list(TIMES), list(VOLS)), _map()),
        "calendar_quoted_flat": CalendarQuotedVolSurface(FlatVolSurface(0.2), _knot_map()),
    }
    return svi_free


@pytest.mark.parametrize("name", list(_sticky_bases()))
@pytest.mark.parametrize("shift", [0.01, -0.03])
def test_vega_bump_of_a_sticky_view_is_the_removed_wrapper_arithmetic(name, shift):
    from quantark.asset.equity.riskmeasures.greeks.bump_envs import shift_vol_surface

    view = _StickyMoneynessView(_sticky_bases()[name], 100.0, 104.0)
    new = shift_vol_surface(view, shift)
    ref = old.ParallelShiftVolSurface(view, shift)
    assert _vols(new) == _vols(ref)
    # like the removed wrapper, the bumped view reads only through get_vol: no consumer can unwrap it to the
    # UNSHIFTED base (clock inner, exact total variance)
    assert not is_clock_wrapped(new)
    assert not getattr(new, "exposes_exact_total_variance", False)
    assert new.is_smile == ref.is_smile
    assert new.deterministic_variance() is False and new.total_variance_law() is None
    assert new.knots() == view.knots()


def test_vega_bump_of_an_svi_surface_is_the_removed_wrapper_arithmetic():
    from quantark.asset.equity.riskmeasures.greeks.bump_envs import shift_vol_surface
    from quantark.param.vol.svi import SVIVolSurface

    from dcn_fixtures import synthetic_svi_slices

    svi = SVIVolSurface(synthetic_svi_slices(), forward_provider=lambda t: 5800.0)
    strikes = [5000.0, 5600.0, 5800.0, 6100.0, 6600.0]
    times = [0.1, 0.25, 0.4, 0.5, 0.8]
    new = shift_vol_surface(svi, 0.01)
    ref = old.ParallelShiftVolSurface(svi, 0.01)
    assert _vols(new, strikes, 5800.0, times) == _vols(ref, strikes, 5800.0, times)
    view = _StickyMoneynessView(svi, 5800.0, 5900.0)
    assert _vols(shift_vol_surface(view, 0.01), strikes, 5800.0, times) == _vols(
        old.ParallelShiftVolSurface(view, 0.01), strikes, 5800.0, times)


def test_adjusted_sticky_view_keeps_its_operations():
    view = _StickyMoneynessView(TermVolSurface(list(TIMES), list(VOLS)), 100.0, 104.0).adjusted(shift=0.01)
    up = view.parallel_shifted(0.02)
    ref = old.ParallelShiftVolSurface(
        old.ParallelShiftVolSurface(_StickyMoneynessView(TermVolSurface(list(TIMES), list(VOLS)), 100.0, 104.0),
                                    0.01), 0.02)
    # two shifts fold into one field (spec A1 rounding note): equal to the nested wrappers up to one rounding
    assert np.allclose(_vols(up), _vols(ref), rtol=0.0, atol=1e-16)
    bumped = view.pillar_bumped(1.0, 0.005)
    assert type(bumped) is _StickyMoneynessView
    assert _vols(bumped) == _vols(old.ParallelShiftVolSurface(_StickyMoneynessView(
        TermVolSurface(list(TIMES), list(VOLS)).pillar_bumped(1.0, 0.005), 100.0, 104.0), 0.01))
    assert type(view.rolled(0.1)) is RolledVolSurface
    with pytest.raises(ValidationError):
        _StickyMoneynessView(FlatVolSurface(0.2), 100.0, 104.0).adjusted(scale=1.1).pillar_bumped(1.0, 0.01)


# ----------------------------------------------------------------------------- report scaling / skew-smile

def _grid():
    strikes = [80.0, 90.0, 100.0, 110.0, 120.0]
    mats = [0.25, 0.5, 1.0, 2.0]
    iv = np.array([
        [0.32, 0.29, 0.27, 0.26, 0.255],
        [0.30, 0.28, 0.26, 0.25, 0.245],
        [0.28, 0.26, 0.245, 0.24, 0.236],
        [0.26, 0.245, 0.235, 0.23, 0.228],
    ])
    return GridVolSurface(strikes, mats, iv)


@pytest.mark.parametrize("scale", [0.8, 1.01, 1.25])
def test_report_vol_scaling_maps_exactly_as_today(scale):
    from quantark.asset.equity.report.autocallable_risk_report import _scale_vol_surface

    flat = _scale_vol_surface(FlatVolSurface(0.2), scale)
    assert type(flat) is FlatVolSurface and flat.volatility == 0.2 * scale and flat.iv_scale == 1.0
    term = _scale_vol_surface(TermVolSurface(list(TIMES), list(VOLS)), scale)
    assert type(term) is TermVolSurface and term.iv_scale == 1.0
    assert _vols(term) == _vols(old.TermStructureVolSurface(list(TIMES), list(VOLS)).scaled(scale))
    # everything else had the report's scale wrapper: now the iv_scale field, the same arithmetic
    grid = _scale_vol_surface(_grid(), scale)
    assert type(grid) is GridVolSurface and grid.iv_scale == scale
    assert _vols(grid) == _vols(old.ReportScaledVolSurface(_grid(), scale))
    view = _StickyMoneynessView(_grid(), 100.0, 102.0)
    assert _vols(_scale_vol_surface(view, scale)) == _vols(old.ReportScaledVolSurface(view, scale))


def test_report_vol_scaling_keeps_the_fields_of_an_adjusted_flat():
    from quantark.asset.equity.report.autocallable_risk_report import _scale_vol_surface

    out = _scale_vol_surface(FlatVolSurface(0.2).adjusted(shift=0.01), 1.1)
    assert type(out) is FlatVolSurface and out.iv_scale == 1.1 and out.iv_shift == 0.01 * 1.1
    assert out.get_vol(100.0, 1.0, 100.0) == 0.2 * 1.1 + 0.01 * 1.1


@pytest.mark.parametrize("scale", [0.8, 1.01, 1.25])
def test_report_vol_scaling_of_a_clock_wrapper_scales_its_inner(scale):
    """Measured (sanctioned move 5): the scale moves onto the trading-quoted inner, so the calendar vol
    ``(v_td * k) * r`` is ``k * (v_td * r)`` up to one rounding (the removed outer wrapper)."""
    from quantark.asset.equity.report.autocallable_risk_report import _scale_vol_surface

    for inner in (FlatVolSurface(0.2), TermVolSurface(list(TIMES), list(VOLS))):
        base = TradingClockVolSurface(inner, _map())
        new = _scale_vol_surface(base, scale)
        assert type(new) is TradingClockVolSurface and is_clock_wrapped(new)
        ref = old.ReportScaledVolSurface(base, scale)
        assert np.allclose(_vols(new), _vols(ref), rtol=2.3e-16, atol=0.0)


def test_report_skew_smile_is_the_params_scenario_surface():
    from quantark.param.vol.skew_smile_surface import SkewSmileVolSurface

    for base in (FlatVolSurface(0.2), TermVolSurface(list(TIMES), list(VOLS)), _grid()):
        new = base.with_skew_smile(-0.1, 0.05)
        assert type(new) is SkewSmileVolSurface
        assert _vols(new) == _vols(old.ReportSkewSmileVolSurface(base, -0.1, 0.05))


# ----------------------------------------------------------------------------- sacva

@pytest.mark.parametrize("surface_name", ["flat", "term", "grid"])
def test_sacva_vol_bump_is_the_removed_scale_wrapper(surface_name):
    from quantark.sacva.sensitivities.shifts import bump_vol_env

    surface = {"flat": FlatVolSurface(0.2), "term": TermVolSurface(list(TIMES), list(VOLS)),
               "grid": _grid()}[surface_name]
    env = SimpleNamespace(vol_surface=surface)
    import dataclasses

    @dataclasses.dataclass
    class _Env:
        vol_surface: object

    for factor in (1.01, 0.99):
        new = bump_vol_env(_Env(surface), factor).vol_surface
        assert _vols(new) == _vols(old.SacvaScaledVolSurface(surface, factor))
    del env


def _sacva_env(curve):
    from quantark.priceenv import PricingEnvironment

    return PricingEnvironment(rate_curve=curve, valuation_date=datetime(2026, 1, 5),
                              spot_quote=SpotQuote(spot=100.0), vol_surface=FlatVolSurface(0.2),
                              div_yield=FlatDividendYield(0.01))


@pytest.mark.parametrize("name", ["linear", "loglinear", "cubic", "linear_t0", "zero_default", "monotone"])
@pytest.mark.parametrize("t0", [0.0, 0.25, 0.6, 1.0, 3.7])
def test_sacva_asof_rate_is_the_removed_forward_curve_for_positive_tau(name, t0):
    from quantark.sacva.exposure.asof import equity_asof_env

    curve = _rates()[name]
    rolled = equity_asof_env(_sacva_env(curve), 100.0, t0).rate_curve
    assert type(rolled) is RolledRateCurve
    _same_rate_values(rolled, old.ForwardRateCurve(curve, t0), T_POS)


def test_sacva_asof_rate_at_zero_tau_is_the_one_second_forward():
    """A13: the removed ForwardRateCurve raised at tau <= 0; the rolled curve answers the one-second
    instantaneous forward at the roll date (intraday's rule)."""
    from quantark.sacva.exposure.asof import equity_asof_env

    curve = _rates()["linear"]
    with pytest.raises(ValidationError):
        old.ForwardRateCurve(curve, 0.6).get_rate(0.0)
    rolled = equity_asof_env(_sacva_env(curve), 100.0, 0.6).rate_curve
    instant = 1.0 / (365.0 * 86400.0)
    ref = old.ForwardRateCurve(curve, 0.6)
    assert rolled.get_rate(0.0) == -math.log(ref.get_discount_factor(instant)) / instant
    assert rolled.get_rate(-1.0) == rolled.get_rate(0.0)


def test_sacva_flat_curves_are_not_rolled():
    from quantark.sacva.exposure.asof import equity_asof_env

    flat = FlatRateCurve(0.02)
    assert equity_asof_env(_sacva_env(flat), 100.0, 0.5).rate_curve is flat
    shifted = flat.adjusted(0.001)
    assert equity_asof_env(_sacva_env(shifted), 100.0, 0.5).rate_curve is shifted


@pytest.mark.parametrize("name", ["linear", "loglinear", "zero_default"])
def test_sacva_key_rate_bump_is_the_pillar_bump(name):
    from quantark.sacva.exposure.curves import key_rate_bumped_curve

    curve = _rates()[name]
    new = key_rate_bumped_curve(curve, 1.0, 1e-4)
    ref = curve.with_pillars([(t, r + 1e-4) if t == 1.0 else (t, r) for t, r in curve.pillars])
    _same_rate_values(new, ref)
    with pytest.raises(ValidationError):
        key_rate_bumped_curve(curve, 1.0 + 1e-13, 1e-4)      # exact tenor match, no snapping
    with pytest.raises(ValidationError):
        key_rate_bumped_curve(FlatRateCurve(0.02), 1.0, 1e-4)


# ----------------------------------------------------------------------------- intraday

def test_intraday_frozen_env_rolls_rate_and_vol_with_the_removed_arithmetic():
    from quantark.intraday.roll import frozen_env
    from quantark.priceenv import PricingEnvironment

    ts = datetime(2026, 3, 2, 9, 30, tzinfo=timezone.utc)
    new_ts = datetime(2026, 3, 2, 13, 45, tzinfo=timezone.utc)
    for curve, surface in ((_rates()["linear"], TermVolSurface(list(TIMES), list(VOLS))),
                           (FlatRateCurve(0.02), FlatVolSurface(0.2)),
                           (_rates()["loglinear"], _grid())):
        env = PricingEnvironment(rate_curve=curve, valuation_date=ts, spot_quote=SpotQuote(spot=100.0),
                                 vol_surface=surface, div_yield=FlatDividendYield(0.01))
        ctx = SimpleNamespace(request=SimpleNamespace(pricing_env=env), valuation_timestamp=ts,
                              time_map=SimpleNamespace(to_trading=lambda tau: 0.8 * tau))
        out = frozen_env(ctx, new_ts)
        d_tau = (new_ts - ts).total_seconds() / (365.0 * 86400.0)
        assert type(out.rate_curve) is RolledRateCurve and type(out.vol_surface) is RolledVolSurface
        _same_rate_values(out.rate_curve, old.ShiftedRateCurve(curve, d_tau), [-0.5] + T_GRID)
        ref_vol = old.ShiftedTradingVolSurface(surface, 0.8 * d_tau)
        times = [0.0] + V_TIMES
        assert _vols(out.vol_surface, times=times) == _vols(ref_vol, times=times)
        # QUAD V2 admission as before: the 0.18 roll over the 0.18 class the inner replaces
        legacy_inner = (old.TermStructureVolSurface(list(surface.times), list(surface.vols))
                        if type(surface) is TermVolSurface else surface)
        assert out.vol_surface.deterministic_variance() == old.ShiftedTradingVolSurface(
            legacy_inner, 0.8 * d_tau).quad_v2_deterministic_variance


@pytest.mark.parametrize("wrapper", ["trading_clock", "calendar_quoted"])
def test_intraday_refuses_any_clock_wrapped_surface(wrapper):
    from quantark.intraday.context import _validate_env

    surface = (TradingClockVolSurface(FlatVolSurface(0.2), _map()) if wrapper == "trading_clock"
               else CalendarQuotedVolSurface(FlatVolSurface(0.2), _knot_map()))
    env = SimpleNamespace(valuation_date=datetime(2026, 3, 2, 9, 30, tzinfo=timezone.utc),
                          day_count_convention=DayCountConvention.CALENDAR_DAYS, vol_surface=surface,
                          spot_quote=SimpleNamespace(timestamp=None))
    with pytest.raises(ValidationError, match="inner trading-quoted"):
        _validate_env(env)


# ----------------------------------------------------------------------------- portfolio / builders

def test_flat_builders_build_the_legacy_linear_configuration_and_term_vol():
    from quantark.priceenv.flat_builders import build_flat_curves

    rate, _, vol = build_flat_curves(0.02, 0.01, 0.2, [0.5, 1.0, 2.0])
    assert type(rate) is ZeroCurve and rate.interpolation is CurveInterpolation.LINEAR_ZERO
    assert rate.extrapolation is RateExtrapolation.FLAT_ZERO_RATE
    _same_rate_values(rate, old.LinearRateCurve([(0.5, 0.02), (1.0, 0.02), (2.0, 0.02)]))
    assert type(vol) is TermVolSurface
    assert _vols(vol) == _vols(old.TermStructureVolSurface([0.5, 1.0, 2.0], [0.2] * 3))


# ----------------------------------------------------------------------------- fingerprints (move 4)

def test_execution_vol_summary_of_a_term_vol_keeps_the_pre_switch_bytes():
    from quantark.execution.greeks import _vol_summary

    term = TermVolSurface(list(TIMES), list(VOLS))
    summary = _vol_summary(SimpleNamespace(vol_surface=term))
    assert summary == (tuple(TIMES), tuple(VOLS))
    # an adjusted term vol is a different value: never the same summary as its unadjusted base
    assert _vol_summary(SimpleNamespace(vol_surface=term.adjusted(scale=1.1))) != summary
    assert _vol_summary(SimpleNamespace(vol_surface=term.adjusted(shift=0.01))) != summary


@pytest.mark.parametrize("name", ["linear", "loglinear", "cubic", "zero_default", "monotone"])
def test_execution_rate_summary_of_a_shifted_pillar_curve_is_fingerprintable(name):
    """A rate bump of a pillar curve is its zero_shift field since T7 (the removed wrapper had its own summary
    branch): the summary must stay fingerprintable and distinct, or the scenario planner loses the rate tag."""
    from quantark.execution.cache.fingerprint import try_fingerprint
    from quantark.execution.greeks import _rate_curve_summary

    curve = _rates()[name]
    base = _rate_curve_summary(curve)
    for bumped in (curve.parallel_shifted(1e-4), curve.adjusted(1e-4)):
        s = _rate_curve_summary(bumped)
        assert try_fingerprint(s) is not None and s != base
    assert _rate_curve_summary(curve.adjusted(1e-4)) != _rate_curve_summary(curve.adjusted(2e-4))


def test_bucketed_tenor_vega_of_an_adjusted_term_vol_bumps_its_pillars_keeping_the_shift():
    """Sanctioned move 1 (0.19.0, T10): before T10 an adjusted term vol (the 0.18 shift / scale wrappers) took the
    implied-vol window step; the window step is removed. A shifted term vol is a pillar curve: its own pillars are
    bumped (``pillar_bumped`` keeps ``iv_shift``); a scaled one has no pillar bump (it would be scaled) and
    refuses."""
    from quantark.asset.equity.riskmeasures.bucketed_coordinates.bump_plans import vol_plan
    from quantark.asset.equity.riskmeasures.bucketed_greeks import BucketedBumpShape, default_tenor_buckets

    base = TermVolSurface(list(TIMES), list(VOLS))
    shifted = base.adjusted(shift=0.01)
    plan = vol_plan(shifted, BucketedBumpShape.PILLAR, tuple(default_tenor_buckets(1.0)), False, 1.0, 0.01)
    assert plan.native and plan.base is shifted
    assert [s.up.iv_shift for s in plan.slots] == [0.01] * len(TIMES)
    assert [s.up.vols for s in plan.slots] == [base.pillar_bumped(t, 0.01).vols for t in TIMES]
    with pytest.raises(ValidationError, match="iv_scale"):
        vol_plan(base.adjusted(scale=1.1), BucketedBumpShape.PILLAR, tuple(default_tenor_buckets(1.0)), False,
                 1.0, 0.01)
