"""Tests of the 2Y snowball calendar-vs-trading clock study (``example/case_studies/snowball_2y_clock_match``)."""

from __future__ import annotations

import math
import sys
from datetime import datetime
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[1]
_STUDY = _ROOT / "example" / "case_studies" / "snowball_2y_clock_match"
_S2TS = _ROOT / "example" / "case_studies" / "snowball_2y_tail_stability"
for _p in (str(_STUDY), str(_S2TS)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from quantark.priceenv.date_axis import env_time  # noqa: E402
from quantark.util.exceptions import ValidationError  # noqa: E402
from quantark.util.numerical import is_close  # noqa: E402

from s2cm import CONSTANT, SSE  # noqa: E402
from s2cm.clocks import (  # noqa: E402
    SourceQuotes, futures_dfds, make_env, match, t_cal, t_td, totals, variance_profile,
)

D0 = datetime(2024, 1, 2)          # a Tuesday, an SSE trading day
MAT = datetime(2026, 1, 5)          # an SSE trading day ~2Y later
FRIDAY = datetime(2024, 1, 5)
MONDAY = datetime(2024, 1, 8)


def _pair(quotes=CONSTANT, d=D0, maturity=MAT, spot=6000.0):
    tot = totals(quotes, d, maturity)
    cal, td = match(tot, "cal", d, maturity), match(tot, "td", d, maturity)
    return tot, cal, td, make_env("cal", cal, d, spot), make_env("td", td, d, spot)


# ---------------------------------------------------------------------------
# T1: clock fractions, the match, the environments (AC1, AC3)
# ---------------------------------------------------------------------------


def test_fractions_count_trading_days_after_d():
    assert t_cal(FRIDAY, MONDAY) == 3 / 365
    assert t_td(FRIDAY, MONDAY) == 1 / 244
    assert t_td(FRIDAY, datetime(2024, 1, 6)) == 0.0
    # Spring Festival 2024: last close Feb 8, reopening Feb 19
    assert t_td(datetime(2024, 2, 8), datetime(2024, 2, 19)) == 1 / 244


def test_match_preserves_totals_on_both_arms():
    tot, cal, td, _, _ = _pair(SourceQuotes(vol=0.27, q=0.11, r=0.014))
    tc, tt = t_cal(D0, MAT), t_td(D0, MAT)
    assert is_close(cal.vol ** 2 * tc, td.vol ** 2 * tt, rel_tol=1e-12)
    assert is_close(cal.q * tc, td.q * tt, rel_tol=1e-12)
    assert is_close(cal.r * tc, td.r * tt, rel_tol=1e-12)
    # D3: CAL keeps the calendar-quoted cash inputs, TD keeps the trading-quoted vol
    assert is_close(cal.r, 0.014, rel_tol=1e-14) and is_close(cal.q, 0.11, rel_tol=1e-14)
    assert is_close(td.vol, 0.27, rel_tol=1e-14)
    assert is_close(tot.W, 0.27 ** 2 * tt, rel_tol=1e-15)


def test_match_refuses_valuation_at_or_after_maturity():
    tot = totals(CONSTANT, D0, MAT)
    with pytest.raises(ValidationError):
        match(tot, "cal", MAT, MAT)
    with pytest.raises(ValidationError):
        match(tot, "bogus", D0, MAT)


def test_european_at_maturity_prices_identically_on_both_arms():
    from quantark.asset.equity.engine.analytical import BlackScholesEngine
    from quantark.asset.equity.product.option import EuropeanVanillaOption
    from quantark.util.enum import OptionType

    _, _, _, e_cal, e_td = _pair()
    opt = EuropeanVanillaOption(strike=6100.0, option_type=OptionType.CALL, maturity_date=MAT,
                                initial_date=D0)
    v_cal = BlackScholesEngine().price(opt, e_cal)
    v_td = BlackScholesEngine().price(opt, e_td)
    assert is_close(v_cal, v_td, rel_tol=1e-10)


def _schedule_dates():
    from s2cm.note import build_terms
    terms = build_terms(D0.date())
    return [datetime(x.year, x.month, x.day) for x in (*terms.ko_dates, *terms.ki_dates)]


def test_study_fractions_equal_each_env_axis():
    _, _, _, e_cal, e_td = _pair()
    dates = _schedule_dates() + [FRIDAY, datetime(2024, 1, 6), datetime(2024, 1, 7), MONDAY]
    for x in dates:
        assert t_td(D0, x) == env_time(e_td, x), x
        assert t_cal(D0, x) == env_time(e_cal, x), x


def test_variance_profile_places_weekend_variance_by_clock():
    _, cal, td, e_cal, e_td = _pair()
    days = [FRIDAY, datetime(2024, 1, 6), datetime(2024, 1, 7), MONDAY, MAT]
    w_cal = variance_profile(e_cal, days)
    w_td = variance_profile(e_td, days)
    assert w_td[0] == w_td[1] == w_td[2]
    assert is_close(w_td[3] - w_td[2], td.vol ** 2 / 244, rel_tol=1e-9)
    assert is_close(w_cal[3] - w_cal[0], cal.vol ** 2 * 3 / 365, rel_tol=1e-9)
    assert w_cal[1] > w_cal[0]
    assert is_close(w_cal[-1], w_td[-1], rel_tol=1e-12)


def test_futures_dfds_uses_the_arm_clock():
    _, cal, td, _, _ = _pair()
    exp = datetime(2024, 3, 15)
    assert is_close(futures_dfds("cal", cal, D0, exp), math.exp((cal.r - cal.q) * t_cal(D0, exp)), rel_tol=1e-15)
    assert is_close(futures_dfds("td", td, D0, exp), math.exp((td.r - td.q) * t_td(D0, exp)), rel_tol=1e-15)


def test_sse_calendar_spans_the_last_maturity():
    # 2028 Spring Festival week must be non-trading (a narrow year_range would make it trading)
    assert not SSE.is_business_day(datetime(2028, 1, 27))
    assert SSE.is_business_day(datetime(2028, 1, 24))
