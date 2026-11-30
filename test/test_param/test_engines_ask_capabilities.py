"""T4 (spec 0.19.0 D12 / AC5 / A15): the engines ASK ``quantark.param.capabilities``; they name no params class.

Two kinds of test:

* a source guard: the migrated modules import nothing from ``quantark.param`` but ``quantark.param.capabilities``
  (for ``clock_validation`` the guard covers the calendar-quoted vol refusal only; its wrapper constructors are the
  carry / rate switch tasks' business);
* behaviour: each migrated consumer answers what the frozen 0.18.1 copy in ``_legacy_consumers`` answered, on every
  configuration ``test_capabilities`` builds, except the moves listed (and argued) here.
"""
from __future__ import annotations

import ast
import pathlib
from datetime import datetime
from types import SimpleNamespace

import pytest

from quantark.asset.equity.engine.continuous_ki_support import continuous_coefficient_model
from quantark.asset.equity.engine.quad.v2.engine import AutocallableQuadEngineV2
from quantark.intraday.coefficients import _div_law, _rate_law, _vol_pillars_in_trading_time
from quantark.intraday.roll import ShiftedDividendYield, ShiftedRateCurve, ShiftedTradingVolSurface
from quantark.modelvalidation.builders.intraday_gaussian import _time_homogeneous, _unclocked
from quantark.param import capabilities as cap
from quantark.param.capabilities import CumulativeLaw
from quantark.param.carry import CarryCurve, DividendCurve, FlatCarryYield, FlatDividendYield
from quantark.param.curve.interpolation import CurveInterpolation
from quantark.param.div.dividend_yield import (
    ContinuousDividendYield,
    NoDividend,
    ParallelShiftDividendYield,
    TermStructureDividendYield,
)
from quantark.param.extrapolation import CarryExtrapolation
from quantark.param.rrf.rate_curve import FlatRateCurve, LogLinearRateCurve, ParallelShiftRateCurve
from quantark.param.rrf.trading_clock_curve import TradingClockRateCurve
from quantark.param.vol.trading_clock_surface import CalendarQuotedVolSurface, TradingClockVolSurface
from quantark.param.vol.vol_surface import FlatVolSurface, ParallelShiftVolSurface, TermStructureVolSurface
from quantark.priceenv.clock_validation import _refuse_calendar_quoted_vol_off_business
from quantark.util.calendar import CalendarType, DayCountConvention, create_calendar
from quantark.util.calendar.trading_clock import DateKnotTimeMap, TradingClock
from quantark.util.exceptions import ValidationError
from test_param import _legacy_consumers as legacy
from test_param.test_capabilities import FLAT_R, FLAT_V, MAP, P, QT, QY, TS_V, _dividends, _rates, _vols

ROOT = pathlib.Path(__file__).resolve().parents[2]

#: module -> function whose body is guarded (None: the whole module).
GUARDED = {
    "quantark/asset/equity/engine/continuous_ki_support.py": None,
    "quantark/asset/equity/engine/quad/v2/engine.py": None,
    "quantark/intraday/coefficients.py": None,
    "quantark/intraday/admissibility.py": None,
    "quantark/asset/equity/engine/analytical/digital_option_engine.py": None,
    "quantark/modelvalidation/builders/intraday_gaussian.py": None,
    "quantark/priceenv/clock_validation.py": "_refuse_calendar_quoted_vol_off_business",
}


def _params_imports(tree) -> list:
    found = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("quantark.param"):
            if node.module != "quantark.param.capabilities" and not (
                    node.module == "quantark.param" and {a.name for a in node.names} == {"capabilities"}):
                found.append(f"from {node.module} import {', '.join(a.name for a in node.names)}")
        elif isinstance(node, ast.Import):
            found.extend(a.name for a in node.names
                         if a.name.startswith("quantark.param") and a.name != "quantark.param.capabilities")
    return found


@pytest.mark.parametrize("path", list(GUARDED))
def test_migrated_modules_import_no_params_market_class(path):
    tree = ast.parse((ROOT / path).read_text())
    function = GUARDED[path]
    if function is not None:
        tree = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == function)
    assert _params_imports(tree) == [], f"{path} still imports params market classes"


# --------------------------------------------------------------------------- continuous KI


def _exact(*laws):
    return all(law is not None and law.degree <= 1 for law in laws)


def _ki_env(rate=FLAT_R, div=None, vol=FLAT_V):
    return SimpleNamespace(rate_curve=rate, div_yield=div, vol_surface=vol)


#: Configurations whose continuous-KI answer moves from the 0.18.1 consumer (sanctioned move 5 / A3), argued in
#: the T4 report: intraday's roll classes now declare their translated law (no existing test or golden routes a
#: rolled market into continuous KI -- measured), the merged ZeroCurve(LOG_LINEAR_DF, FLAT_ZERO_RATE) declares the
#: LogLinear law (A3), and the anchored-shifted MONOTONE_CONVEX ZeroCurve hides its pillars again (0.18.1's grid).
KI_MOVES = {
    ("rate", "intraday_shifted_flat"), ("rate", "intraday_shifted_loglinear"), ("rate", "intraday_shifted_cubic"),
    ("rate", "zero_mono_shifted"), ("rate", "zero_ll_fzr"),
    ("dividend", "intraday_shifted_continuous"), ("dividend", "intraday_shifted_term_structure"),
    ("vol", "intraday_shifted_flat"), ("vol", "intraday_shifted_term_structure"),
}


def _ki_cases():
    for name, curve in _rates().items():
        yield "rate", name, _ki_env(rate=curve)
    for name, div in _dividends().items():
        yield "dividend", name, _ki_env(div=div)
    for name, surface in _vols().items():
        if name != "declared_double":
            yield "vol", name, _ki_env(vol=surface)


@pytest.mark.parametrize("family,name,env", list(_ki_cases()), ids=lambda v: v if isinstance(v, str) else "")
def test_continuous_ki_asks_the_capability_functions(family, name, env):
    exact, knots = continuous_coefficient_model(env)
    laws = (cap.log_discount_law(env.rate_curve), cap.dividend_law(env.div_yield, env.rate_curve),
            cap.total_variance_law(env.vol_surface))
    union = (set(cap.rate_knots(env.rate_curve)) | set(cap.dividend_knots(env.div_yield, env.rate_curve))
             | set(cap.vol_knots(env.vol_surface)))
    assert (exact, knots) == (_exact(*laws), union)
    before = legacy.continuous_coefficient_model(env)
    if (family, name) in KI_MOVES:
        assert (exact, knots) != before, f"{family}/{name} no longer moves: drop it from KI_MOVES"
    else:
        assert (exact, knots) == before


def test_continuous_ki_legacy_carry_view_reads_its_own_bound_rate():
    from test_param.test_capabilities import _legacy_view
    from quantark.param.rrf.rate_curve import LinearRateCurve

    for view_rate in (FLAT_R, LogLinearRateCurve(P), LinearRateCurve(P)):
        env = _ki_env(rate=LogLinearRateCurve(P), div=_legacy_view(view_rate))
        assert continuous_coefficient_model(env) == legacy.continuous_coefficient_model(env)


def test_continuous_ki_new_carry_classes_answer_by_their_laws():
    nodes = [(0.25, -0.003), (1.0, -0.008), (2.0, -0.012)]
    flat_div = continuous_coefficient_model(_ki_env(div=FlatDividendYield(0.02)))
    assert flat_div == (True, set())
    assert continuous_coefficient_model(_ki_env(div=DividendCurve(QT, QY))) == (False, set(QT))
    exact, knots = continuous_coefficient_model(_ki_env(rate=LogLinearRateCurve(P), div=CarryCurve(nodes)))
    assert exact is True and knots == {t for t, _ in nodes} | {t for t, _ in P}
    assert continuous_coefficient_model(_ki_env(div=FlatCarryYield(0.01))) == (True, set())


# --------------------------------------------------------------------------- intraday laws


INTRADAY_MOVES = {
    # A3 merge: ZeroCurve(LOG_LINEAR_DF, FLAT_ZERO_RATE) declares the LogLinear law; intraday never saw ZeroCurve
    ("rate", "zero_ll_fzr"),
    # A3 / T3 DIVERGENT: the ForwardCarryCurve view's continuous-KI law; intraday refused it (refusal -> admission)
    ("dividend", "legacy_view_flat"), ("dividend", "legacy_view_flat_zfc"), ("dividend", "legacy_view_loglinear"),
    ("dividend", "legacy_view_ps_loglinear"), ("dividend", "ps_legacy_view_loglinear"),
}


@pytest.mark.parametrize("name", list(_rates()))
def test_intraday_rate_law_asks_the_capability_function(name):
    curve = _rates()[name]
    law = cap.log_discount_law(curve)
    assert _rate_law(curve) == (None if law is None else (tuple(law.knots), law.degree))
    assert (_rate_law(curve) != legacy.rate_law(curve)) is (("rate", name) in INTRADAY_MOVES)


@pytest.mark.parametrize("name", list(_dividends()))
def test_intraday_div_law_asks_the_capability_function(name):
    div = _dividends()[name]
    law = cap.dividend_law(div, None)
    assert _div_law(div) == (None if law is None else (tuple(law.knots), law.degree))
    assert (_div_law(div) != legacy.div_law(div)) is (("dividend", name) in INTRADAY_MOVES)


@pytest.mark.parametrize("name", list(_vols()))
def test_intraday_vol_pillars_ask_the_capability_function(name):
    surface = _vols()[name]
    assert _vol_pillars_in_trading_time(surface) == legacy.vol_pillars_in_trading_time(surface)


def test_intraday_refuses_laws_it_cannot_sample():
    # total variance must be affine between variance breaks; a carry law is sampled at d + 1 = 3 points at most
    cubic_vol = SimpleNamespace(total_variance_law=lambda: CumulativeLaw((1.0,), 3), knots=lambda: (1.0,))
    assert _vol_pillars_in_trading_time(cubic_vol) is None
    cubic_rate = SimpleNamespace(log_discount_law=lambda: CumulativeLaw((1.0,), 3), knots=lambda: (1.0,))
    assert _rate_law(cubic_rate) is None


# --------------------------------------------------------------------------- QUAD V2


def _v2_admits(surface) -> bool:
    product = SimpleNamespace(strike=100.0)
    env = SimpleNamespace(vol_surface=surface, get_vol=lambda strike, t: 0.2)
    contract = SimpleNamespace(events=[SimpleNamespace(time=1.0)])
    try:
        AutocallableQuadEngineV2._validate_market(product, env, contract)
    except NotImplementedError as err:
        assert str(err) == ("QUAD V2 requires a declared deterministic volatility term structure; "
                            "smile/local-vol models are unsupported")
        return False
    return True


def _knot_map():
    cal = create_calendar(CalendarType.CHINA_SSE, year_range=(2026, 2028))
    return DateKnotTimeMap(TradingClock(cal, 244), datetime(2026, 11, 5), datetime(2027, 11, 5))


def _v2_surfaces():
    out = dict(_vols())
    out["calendar_quoted_flat"] = CalendarQuotedVolSurface(FLAT_V, _knot_map())
    out["none"] = None
    return out


@pytest.mark.parametrize("name", list(_v2_surfaces()))
def test_v2_validate_market_asks_deterministic_variance(name):
    surface = _v2_surfaces()[name]
    assert _v2_admits(surface) is legacy.v2_deterministic(surface) is cap.deterministic_variance(surface)


def test_v2_validate_market_keeps_the_strike_probe():
    product = SimpleNamespace(strike=100.0)
    contract = SimpleNamespace(events=[SimpleNamespace(time=1.0)])
    env = SimpleNamespace(vol_surface=FLAT_V, get_vol=lambda strike, t: 0.2 + 1e-3 * (strike > 100.0))
    with pytest.raises(NotImplementedError, match="strike-independent deterministic volatility"):
        AutocallableQuadEngineV2._validate_market(product, env, contract)
    env = SimpleNamespace(vol_surface=FLAT_V, get_vol=lambda strike, t: float("nan"))
    with pytest.raises(ValidationError, match="finite nonnegative volatility"):
        AutocallableQuadEngineV2._validate_market(product, env, contract)


# --------------------------------------------------------------------------- modelvalidation intraday builder


def _homogeneity_markets():
    rolled = dict(rate=ShiftedRateCurve(FLAT_R, 0.1), div=ShiftedDividendYield(ContinuousDividendYield(0.02), 0.1),
                  vol=ShiftedTradingVolSurface(FLAT_V, 0.1))
    return {
        "all_flat": (FLAT_R, None, FLAT_V),
        "continuous": (FLAT_R, ContinuousDividendYield(0.02), FLAT_V),
        "no_dividend": (FLAT_R, NoDividend(), FLAT_V),
        "term_vol": (FLAT_R, None, TS_V),
        "loglinear": (LogLinearRateCurve(P), None, FLAT_V),
        "term_div": (FLAT_R, TermStructureDividendYield(QT, QY), FLAT_V),
        "ps_rate": (ParallelShiftRateCurve(FLAT_R, 0.001), None, FLAT_V),
        "ps_div": (FLAT_R, ParallelShiftDividendYield(ContinuousDividendYield(0.02), 0.001), FLAT_V),
        "ps_vol": (FLAT_R, None, ParallelShiftVolSurface(FLAT_V, 0.01)),
        "rolled_rate": (rolled["rate"], None, FLAT_V),
        "rolled_div": (FLAT_R, rolled["div"], FLAT_V),
        "rolled_vol": (FLAT_R, None, rolled["vol"]),
        "clock_rate": (TradingClockRateCurve(FLAT_R, MAP), None, FLAT_V),
        "clock_vol": (FLAT_R, None, TradingClockVolSurface(FLAT_V, MAP)),
        "native_shifted_flat": (FLAT_R.parallel_shifted(0.001), ContinuousDividendYield(0.02).parallel_shifted(0.001),
                                FLAT_V.parallel_shifted(0.01)),
    }


@pytest.mark.parametrize("name", list(_homogeneity_markets()))
def test_intraday_gaussian_homogeneity_gate_is_unchanged(name):
    rate, div, vol = _homogeneity_markets()[name]
    env = SimpleNamespace(rate_curve=rate, div_yield=div, vol_surface=vol)
    assert _time_homogeneous(env) is legacy.time_homogeneous(env)


def test_intraday_gaussian_homogeneity_gate_requires_an_unadjusted_constant():
    # T4 ruling: a plain constant only. The adjusted (A1 field) flats are what the explicit ParallelShift wrappers
    # become in the switch tasks; they fail the gate as the wrappers do today (the gate only keys a cache).
    def env(rate=FLAT_R, div=None, vol=FLAT_V):
        return SimpleNamespace(rate_curve=rate, div_yield=div, vol_surface=vol)

    assert _time_homogeneous(env(rate=FLAT_R.adjusted(0.001))) is False
    assert _time_homogeneous(env(vol=FLAT_V.adjusted(shift=0.01))) is False
    assert _time_homogeneous(env(div=FlatDividendYield(0.02).adjusted(0.001))) is False
    # the merged flat dividend (replaces ContinuousDividendYield / NoDividend in the carry switch) is a constant
    assert _time_homogeneous(env(div=FlatDividendYield(0.02))) is True
    # a carry-input flat reads the rate for its dividend view: not a stated constant dividend
    assert _time_homogeneous(env(div=FlatCarryYield(0.01))) is False


def test_intraday_gaussian_unclocks_through_the_clock_protocol():
    for surface in (TradingClockVolSurface(FLAT_V, MAP), TradingClockVolSurface(TS_V, MAP), FLAT_V, TS_V):
        env = SimpleNamespace(rate_curve=FLAT_R, div_yield=None, vol_surface=surface)
        assert _unclocked(env).vol_surface is legacy.unclocked_surface(surface)
    quoted = CalendarQuotedVolSurface(FLAT_V, _knot_map())
    env = SimpleNamespace(rate_curve=FLAT_R, div_yield=None, vol_surface=quoted)
    assert _unclocked(env).vol_surface is legacy.unclocked_surface(quoted) is quoted


# --------------------------------------------------------------------------- clock validation


def test_calendar_quoted_wrapper_declares_it_requires_business_days():
    assert CalendarQuotedVolSurface(FLAT_V, _knot_map()).requires_business_days is True
    assert getattr(TradingClockVolSurface(FLAT_V, MAP), "requires_business_days", False) is False
    assert getattr(FLAT_V, "requires_business_days", False) is False


@pytest.mark.parametrize("convention", list(DayCountConvention))
def test_calendar_quoted_refusal_is_unchanged(convention):
    for surface in (CalendarQuotedVolSurface(FLAT_V, _knot_map()), TradingClockVolSurface(FLAT_V, MAP), FLAT_V, None):
        env = SimpleNamespace(vol_surface=surface, day_count_convention=convention)
        refused = legacy.refuses_calendar_quoted_vol(surface) and convention != DayCountConvention.BUSINESS_DAYS
        if refused:
            with pytest.raises(ValidationError, match="vol_surface is a CalendarQuotedVolSurface"):
                _refuse_calendar_quoted_vol_off_business(env)
        else:
            _refuse_calendar_quoted_vol_off_business(env)


# --------------------------------------------------------------------------- dividend extremes (report policy)


def _extreme_cases():
    cont = ContinuousDividendYield(0.02)
    tsdy = TermStructureDividendYield(QT, QY)
    return {
        "continuous": cont,
        "no_dividend": NoDividend(),
        "term_structure": tsdy,
        "ps_continuous": ParallelShiftDividendYield(cont, 0.003),
        "ps_ps_term": ParallelShiftDividendYield(ParallelShiftDividendYield(tsdy, 0.001), -0.004),
        "clock": None,
        "legacy_view": _dividends()["legacy_view_flat"],
        "report_shifted": _dividends()["report_shifted"],
        "tail_stressed": _dividends()["tail_stressed"],
    }


@pytest.mark.parametrize("name", list(_extreme_cases()))
@pytest.mark.parametrize("shift", [0.0, 0.0125, -0.31])
def test_dividend_extremes_reproduce_the_report_policy(name, shift):
    div = _extreme_cases()[name]
    if div is None:
        div = _dividends()["trading_clock"]
    assert cap.dividend_extremes(div, shift) == legacy.carry_extremes(div, shift)


@pytest.mark.parametrize("shift", [0.0, 0.0125, -0.31])
def test_dividend_extremes_for_the_merged_carry_classes(shift):
    # FlatDividendYield / DividendCurve answer what the classes they replace answer; an adjusted one adds its
    # q_shift as the removed ParallelShiftDividendYield did
    assert cap.dividend_extremes(FlatDividendYield(0.02), shift) == legacy.carry_extremes(
        ContinuousDividendYield(0.02), shift)
    assert cap.dividend_extremes(FlatDividendYield(0.0), shift) == legacy.carry_extremes(NoDividend(), shift)
    assert cap.dividend_extremes(FlatDividendYield(0.02).adjusted(0.003), shift) == legacy.carry_extremes(
        ParallelShiftDividendYield(ContinuousDividendYield(0.02), 0.003), shift)
    assert cap.dividend_extremes(DividendCurve(QT, QY), shift) == legacy.carry_extremes(
        TermStructureDividendYield(QT, QY), shift)
    assert cap.dividend_extremes(DividendCurve(QT, QY).adjusted(-0.002), shift) == legacy.carry_extremes(
        ParallelShiftDividendYield(TermStructureDividendYield(QT, QY), -0.002), shift)
    # not linear in q between nodes with a held tail, or a dividend view that reads the rate: no finite description
    other = DividendCurve(QT, QY, interpolation=CurveInterpolation.LOG_LINEAR_DF,
                          extrapolation=CarryExtrapolation.FLAT_FORWARD_CARRY)
    assert cap.dividend_extremes(other, shift) is None
    assert cap.dividend_extremes(FlatCarryYield(0.01), shift) is None
    assert cap.dividend_extremes(CarryCurve([(0.5, -0.004), (1.0, -0.008)]), shift) is None
    assert cap.dividend_extremes(None, shift) is None
