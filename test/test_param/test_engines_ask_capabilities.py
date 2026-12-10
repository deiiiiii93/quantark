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
from test_param._legacy_rate_vol import ShiftedRateCurve, ShiftedTradingVolSurface
from quantark.modelvalidation.builders.intraday_gaussian import _time_homogeneous, _unclocked
from quantark.param import capabilities as cap
from quantark.param.capabilities import CumulativeLaw
from quantark.param.carry import CarryCurve, DividendCurve, FlatCarryYield, FlatDividendYield
from quantark.param.curve.interpolation import CurveInterpolation
from quantark.param.extrapolation import CarryExtrapolation
from quantark.param.rrf.rate_curve import FlatRateCurve
from test_param._legacy_rate_vol import LogLinearRateCurve, ParallelShiftRateCurve
from quantark.param.rrf.trading_clock_curve import TradingClockRateCurve
from quantark.param.vol.trading_clock_surface import CalendarQuotedVolSurface, TradingClockVolSurface
from quantark.param.vol.vol_surface import FlatVolSurface
from test_param._legacy_rate_vol import ParallelShiftVolSurface, TermStructureVolSurface
from quantark.priceenv.clock_validation import _refuse_calendar_quoted_vol_off_business
from quantark.util.calendar import CalendarType, DayCountConvention, create_calendar
from quantark.util.calendar.trading_clock import DateKnotTimeMap, TradingClock
from quantark.util.exceptions import ValidationError
from test_param import _legacy_carry as old
from test_param import _legacy_consumers as legacy
from test_param.test_capabilities import (
    LIN,
    LL,
    _legacy_rates,
    _legacy_vols,
    FLAT_R,
    FLAT_V,
    MAP,
    P,
    QT,
    QY,
    TS_V,
    _dividends,
    _legacy_dividends,
    _rates,
    _vols,
    div_rate,
    legacy_dividend_answers,
)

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
    # T5 (sanctioned move 5): the carry curve itself in div_yield (node knots; the legacy configuration's law)
    # and the report's shift as the flat yield's q_shift (the flat law), argued in the T5 report
    ("dividend", "carry_curve_view"), ("dividend", "carry_curve_view_default"), ("dividend", "report_shifted"),
    # the default ZeroCurve (LOG_LINEAR_DF + FLAT_FORWARD_RATE) declares its exact degree-1 law: exact, same knots
    # (a carry curve read under it too); the refinement nodes it drew under continuous_steps_per_year > 0 go
    ("rate", "zero_default"), ("dividend", "legacy_view_zero_default"),
}


def _ki_cases():
    for name, curve in _rates().items():
        yield "rate", name, _ki_env(rate=curve)
    for name, div in _dividends().items():
        # the params object under the rate it derives from (T5: the old carry views carried it bound inside)
        yield "dividend", name, _ki_env(rate=div_rate(name), div=div)
    for name, surface in _vols().items():
        if name != "declared_double":
            yield "vol", name, _ki_env(vol=surface)


def _before(family, name, env):
    """The pre-T4 consumer's answer: on the same env, or for a dividend configuration on the removed object it
    replaces (frozen copies; ``test_capabilities.legacy_dividend_answers``)."""
    if family == "dividend":
        return legacy_dividend_answers(name)[0]
    if family == "rate":
        return legacy.continuous_coefficient_model(_ki_env(rate=_legacy_rates()[name]))
    return legacy.continuous_coefficient_model(_ki_env(vol=_legacy_vols()[name]))


@pytest.mark.parametrize("family,name,env", list(_ki_cases()), ids=lambda v: v if isinstance(v, str) else "")
def test_continuous_ki_asks_the_capability_functions(family, name, env):
    exact, knots = continuous_coefficient_model(env)
    laws = (cap.log_discount_law(env.rate_curve), cap.dividend_law(env.div_yield, env.rate_curve),
            cap.total_variance_law(env.vol_surface))
    union = (set(cap.rate_knots(env.rate_curve)) | set(cap.dividend_knots(env.div_yield, env.rate_curve))
             | set(cap.vol_knots(env.vol_surface)))
    assert (exact, knots) == (_exact(*laws), union)
    before = _before(family, name, env)
    if (family, name) in KI_MOVES:
        assert (exact, knots) != before, f"{family}/{name} no longer moves: drop it from KI_MOVES"
    else:
        assert (exact, knots) == before


def test_continuous_ki_carry_curve_reads_the_environment_rate():
    # T5 (D6): the carry curve derives q from the environment's rate; the pre-T5 view bound to that same rate is
    # what the frozen consumer saw
    from test_param.test_capabilities import NODES, _legacy_view
    from test_param._legacy_rate_vol import LinearRateCurve

    for rate, old_rate in ((FLAT_R, FLAT_R), (LL, LogLinearRateCurve(P)), (LIN, LinearRateCurve(P))):
        now = continuous_coefficient_model(_ki_env(rate=rate, div=CarryCurve(NODES)))
        exact_before, knots_before = legacy.continuous_coefficient_model(
            _ki_env(rate=FLAT_R, div=_legacy_view(old_rate)))
        assert now[0] is (exact_before and cap.log_discount_law(rate).degree <= 1)
        assert now[1] == knots_before | set(cap.rate_knots(rate))


def test_continuous_ki_new_carry_classes_answer_by_their_laws():
    nodes = [(0.25, -0.003), (1.0, -0.008), (2.0, -0.012)]
    flat_div = continuous_coefficient_model(_ki_env(div=FlatDividendYield(0.02)))
    assert flat_div == (True, set())
    assert continuous_coefficient_model(_ki_env(div=DividendCurve(QT, QY))) == (False, set(QT))
    exact, knots = continuous_coefficient_model(_ki_env(rate=LL, div=CarryCurve(nodes)))
    assert exact is True and knots == {t for t, _ in nodes} | {t for t, _ in P}
    assert continuous_coefficient_model(_ki_env(div=FlatCarryYield(0.01))) == (True, set())


# --------------------------------------------------------------------------- intraday laws


INTRADAY_MOVES = {
    # A3 merge: ZeroCurve(LOG_LINEAR_DF, FLAT_ZERO_RATE) declares the LogLinear law; intraday never saw ZeroCurve
    ("rate", "zero_ll_fzr"),
    # A3 / T3 DIVERGENT: the 0.18 ForwardCarryCurve view's continuous-KI law; intraday refused it (refusal -> admission)
    ("dividend", "legacy_view_flat"), ("dividend", "legacy_view_flat_zfc"), ("dividend", "legacy_view_loglinear"),
    ("dividend", "legacy_view_ps_loglinear"), ("dividend", "ps_legacy_view_loglinear"),
    # T5 (sanctioned move 5): the carry curve in div_yield declares the legacy law; the report's shift is the flat
    # yield's q_shift (flat law) -- both refusals become admissions
    ("dividend", "carry_curve_view_default"), ("dividend", "report_shifted"),
    # the default ZeroCurve declares its degree-1 law: refusal -> admission (rate, and a carry curve read under it)
    ("rate", "zero_default"), ("dividend", "legacy_view_zero_default"),
}


@pytest.mark.parametrize("name", list(_rates()))
def test_intraday_rate_law_asks_the_capability_function(name):
    curve = _rates()[name]
    law = cap.log_discount_law(curve)
    assert _rate_law(curve) == (None if law is None else (tuple(law.knots), law.degree))
    assert (_rate_law(curve) != legacy.rate_law(_legacy_rates()[name])) is (("rate", name) in INTRADAY_MOVES)


@pytest.mark.parametrize("name", list(_dividends()))
def test_intraday_div_law_asks_the_capability_function(name):
    div, rate = _dividends()[name], div_rate(name)
    law = cap.dividend_law(div, rate)
    assert _div_law(div, rate) == (None if law is None else (tuple(law.knots), law.degree))
    before = legacy_dividend_answers(name)[1]
    assert (_div_law(div, rate) != before) is (("dividend", name) in INTRADAY_MOVES)


@pytest.mark.parametrize("name", list(_vols()))
def test_intraday_vol_pillars_ask_the_capability_function(name):
    surface = _vols()[name]
    assert _vol_pillars_in_trading_time(surface) == legacy.vol_pillars_in_trading_time(_legacy_vols()[name])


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


def _v2_surfaces(vols=_vols):
    out = dict(vols())
    out["calendar_quoted_flat"] = CalendarQuotedVolSurface(FLAT_V, _knot_map())
    out["none"] = None
    return out


@pytest.mark.parametrize("name", list(_v2_surfaces()))
def test_v2_validate_market_asks_deterministic_variance(name):
    surface, old_surface = _v2_surfaces()[name], _v2_surfaces(_legacy_vols)[name]
    assert _v2_admits(surface) is legacy.v2_deterministic(old_surface) is cap.deterministic_variance(surface)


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
    """name -> (rate, params dividend now, vol, the removed dividend it replaces (frozen copy))."""
    rolled = dict(rate=FLAT_R.rolled(0.1), vol=FLAT_V.rolled(0.1))
    cont, old_cont = FlatDividendYield(0.02), old.ContinuousDividendYield(0.02)
    return {
        "all_flat": (FLAT_R, None, FLAT_V, None),
        "continuous": (FLAT_R, cont, FLAT_V, old_cont),
        "no_dividend": (FLAT_R, FlatDividendYield(0.0), FLAT_V, old.NoDividend()),
        "term_vol": (FLAT_R, None, TS_V, None),
        "loglinear": (LL, None, FLAT_V, None),
        "term_div": (FLAT_R, DividendCurve(QT, QY), FLAT_V, old.TermStructureDividendYield(QT, QY)),
        "ps_rate": (FLAT_R.adjusted(0.001), None, FLAT_V, None),
        "ps_div": (FLAT_R, cont.adjusted(0.001), FLAT_V, old.ParallelShiftDividendYield(old_cont, 0.001)),
        "ps_vol": (FLAT_R, None, FLAT_V.adjusted(shift=0.01), None),
        "rolled_rate": (rolled["rate"], None, FLAT_V, None),
        "rolled_div": (FLAT_R, cont.rolled(0.1), FLAT_V, old.ShiftedDividendYield(old_cont, 0.1)),
        "rolled_vol": (FLAT_R, None, rolled["vol"], None),
        "clock_rate": (TradingClockRateCurve(FLAT_R, MAP), None, FLAT_V, None),
        "clock_vol": (FLAT_R, None, TradingClockVolSurface(FLAT_V, MAP), None),
        "native_shifted_flat": (FLAT_R.parallel_shifted(0.001), cont.parallel_shifted(0.001),
                                FLAT_V.parallel_shifted(0.01), old_cont.parallel_shifted(0.001)),
    }


@pytest.mark.parametrize("name", list(_homogeneity_markets()))
def test_intraday_gaussian_homogeneity_gate_is_unchanged(name):
    rate, div, vol, old_div = _homogeneity_markets()[name]
    env = SimpleNamespace(rate_curve=rate, div_yield=div, vol_surface=vol)
    old_rate = {"loglinear": LogLinearRateCurve(P), "ps_rate": ParallelShiftRateCurve(FLAT_R, 0.001),
                "rolled_rate": ShiftedRateCurve(FLAT_R, 0.1)}.get(name, rate)
    old_vol = {"ps_vol": ParallelShiftVolSurface(FLAT_V, 0.01),
               "rolled_vol": ShiftedTradingVolSurface(FLAT_V, 0.1)}.get(name, vol)
    before = SimpleNamespace(rate_curve=old_rate, div_yield=old_div, vol_surface=old_vol)
    assert _time_homogeneous(env) is legacy.time_homogeneous(before)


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
    """name -> (params object now, the removed object it replaces (frozen copy))."""
    cont, old_cont = FlatDividendYield(0.02), old.ContinuousDividendYield(0.02)
    tsdy, old_tsdy = DividendCurve(QT, QY), old.TermStructureDividendYield(QT, QY)
    return {
        "continuous": (cont, old_cont),
        "no_dividend": (FlatDividendYield(0.0), old.NoDividend()),
        "term_structure": (tsdy, old_tsdy),
        "ps_continuous": (cont.adjusted(0.003), old.ParallelShiftDividendYield(old_cont, 0.003)),
        "ps_ps_term": (tsdy.adjusted(0.001).adjusted(-0.004),
                       old.ParallelShiftDividendYield(old.ParallelShiftDividendYield(old_tsdy, 0.001), -0.004)),
        "clock": (_dividends()["trading_clock"], None),
        "legacy_view": (_dividends()["legacy_view_flat"], _legacy_dividends()["legacy_view_flat"]),
        "tail_stressed": (_dividends()["tail_stressed"], _legacy_dividends()["tail_stressed"]),
    }


@pytest.mark.parametrize("name", list(_extreme_cases()))
@pytest.mark.parametrize("shift", [0.0, 0.0125, -0.31])
def test_dividend_extremes_reproduce_the_report_policy(name, shift):
    div, old_div = _extreme_cases()[name]
    expected = None if old_div is None else legacy.carry_extremes(old_div, shift)
    assert cap.dividend_extremes(div, shift) == expected


def test_dividend_extremes_of_the_report_shift_are_its_base_plus_the_shift():
    # T5: the report's shift is ``adjusted`` (the q_shift field), whose extremes add to the base; the removed
    # report wrapper had no finite description in the followups policy
    assert cap.dividend_extremes(FlatDividendYield(0.02).adjusted(0.01), 0.0) == (0.02 + (0.0 + 0.01),)


@pytest.mark.parametrize("shift", [0.0, 0.0125, -0.31])
def test_dividend_extremes_for_the_merged_carry_classes(shift):
    # FlatDividendYield / DividendCurve answer what the classes they replace answer; an adjusted one adds its
    # q_shift as the removed ParallelShiftDividendYield did
    assert cap.dividend_extremes(FlatDividendYield(0.02), shift) == legacy.carry_extremes(
        old.ContinuousDividendYield(0.02), shift)
    assert cap.dividend_extremes(FlatDividendYield(0.0), shift) == legacy.carry_extremes(old.NoDividend(), shift)
    assert cap.dividend_extremes(FlatDividendYield(0.02).adjusted(0.003), shift) == legacy.carry_extremes(
        old.ParallelShiftDividendYield(old.ContinuousDividendYield(0.02), 0.003), shift)
    assert cap.dividend_extremes(DividendCurve(QT, QY), shift) == legacy.carry_extremes(
        old.TermStructureDividendYield(QT, QY), shift)
    assert cap.dividend_extremes(DividendCurve(QT, QY).adjusted(-0.002), shift) == legacy.carry_extremes(
        old.ParallelShiftDividendYield(old.TermStructureDividendYield(QT, QY), -0.002), shift)
    # not linear in q between nodes with a held tail, or a dividend view that reads the rate: no finite description
    other = DividendCurve(QT, QY, interpolation=CurveInterpolation.LOG_LINEAR_DF,
                          extrapolation=CarryExtrapolation.FLAT_FORWARD_CARRY)
    assert cap.dividend_extremes(other, shift) is None
    assert cap.dividend_extremes(FlatCarryYield(0.01), shift) is None
    assert cap.dividend_extremes(CarryCurve([(0.5, -0.004), (1.0, -0.008)]), shift) is None
    assert cap.dividend_extremes(None, shift) is None
