"""Tests of the 2Y snowball calendar-vs-trading clock study (``example/case_studies/snowball_2y_clock_match``)."""

from __future__ import annotations

import math
import sys
from datetime import date, datetime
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
    tot, cal, td, e_cal, e_td = _pair()
    days = [FRIDAY, datetime(2024, 1, 6), datetime(2024, 1, 7), MONDAY, MAT]
    w_cal = variance_profile(e_cal, days)
    w_td = variance_profile(e_td, days)
    assert w_td[0] == w_td[1] == w_td[2]
    assert is_close(w_td[3] - w_td[2], td.vol ** 2 / 244, rel_tol=1e-9)
    assert is_close(w_cal[3] - w_cal[0], cal.vol ** 2 * 3 / 365, rel_tol=1e-9)
    assert w_cal[1] > w_cal[0]
    assert is_close(w_cal[-1], w_td[-1], rel_tol=1e-12)
    assert is_close(w_td[-1], tot.W, rel_tol=1e-12)


def test_futures_dfds_uses_the_arm_clock():
    _, cal, td, _, _ = _pair()
    exp = datetime(2024, 3, 15)
    assert is_close(futures_dfds("cal", cal, D0, exp), math.exp((cal.r - cal.q) * t_cal(D0, exp)), rel_tol=1e-15)
    assert is_close(futures_dfds("td", td, D0, exp), math.exp((td.r - td.q) * t_td(D0, exp)), rel_tol=1e-15)


def test_sse_calendar_spans_the_last_maturity():
    # 2028 Spring Festival week must be non-trading (a narrow year_range would make it trading)
    assert not SSE.is_business_day(datetime(2028, 1, 27))
    assert SSE.is_business_day(datetime(2028, 1, 24))


# ---------------------------------------------------------------------------
# T2: the note, per-arm lifecycle, coupon (AC2, AC4); daily inputs
# ---------------------------------------------------------------------------

S0 = 6000.0


@pytest.fixture(scope="module")
def engine():
    from quantark.asset.equity.engine.quad import SnowballQuadEngineV2
    from quantark.asset.equity.param import QuadV2Params
    return SnowballQuadEngineV2(params=QuadV2Params())


def _env_on(arm, day, spot, quotes=CONSTANT):
    from s2cm.note import build_terms
    mat = build_terms(D0.date()).maturity
    return make_env(arm, match(totals(quotes, day, mat), arm, day, mat), day, spot)


def test_terms_schedule():
    from s2cm.note import build_terms
    t = build_terms(D0.date())
    assert len(t.ko_dates) == 22 and t.ko_dates[-1] == t.maturity
    assert t.ko_dates[0] == date(2024, 4, 2)
    assert all(SSE.is_business_day(datetime(x.year, x.month, x.day)) for x in t.ki_dates)
    assert t.ki_dates[0] > D0.date() and t.ki_dates[-1] == t.maturity
    # a KO anniversary inside Spring Festival 2024 (Fri Feb 9 -> Mon Feb 19, an 10-day roll)
    assert date(2024, 2, 19) in build_terms(date(2023, 10, 9)).ko_dates
    assert date(2027, 2, 15) in build_terms(date(2026, 1, 5)).ko_dates


def test_ko_on_first_date_pays_identical_cash_on_both_arms(engine):
    from s2cm.note import NoteLife, build_note, build_terms, price
    terms = build_terms(D0.date())
    note = build_note(0.20, S0, terms)
    ko_day = terms.ko_dates[0]
    out = {}
    for arm in ("cal", "td"):
        life = NoteLife(note, D0.date())
        nd = life.step(D0.date(), S0, _env_on(arm, D0, S0))
        assert nd.alive
        assert math.isfinite(price(engine, nd, _env_on(arm, D0, S0), life.lifecycle))
        for x in terms.ki_dates:
            if x > ko_day:
                break
            spot = S0 * (1.01 if x == ko_day else 0.97)
            day = datetime(x.year, x.month, x.day)
            nd = life.step(x, spot, _env_on(arm, day, spot))
        assert not nd.alive and nd.end_reason == "ko"
        assert price(engine, nd, _env_on(arm, day, spot), life.lifecycle) == 0.0
        out[arm] = nd.cash
    expected = 0.20 * (ko_day - D0.date()).days / 365 * 1e7
    assert is_close(out["cal"], out["td"], rel_tol=1e-15)
    assert is_close(out["cal"], expected, rel_tol=1e-12)


def test_both_arms_price_a_fresh_note_close_together(engine):
    from s2cm.note import build_note, build_terms
    note = build_note(0.20, S0, build_terms(D0.date()))
    pv = {arm: engine.price(note, _env_on(arm, D0, S0)) for arm in ("cal", "td")}
    assert all(math.isfinite(v) for v in pv.values())
    assert abs(pv["cal"] - pv["td"]) < 0.01 * 1e7
    for arm in ("cal", "td"):
        st = engine.calculate_event_stats(note, _env_on(arm, D0, S0))
        assert 0.0 < st.knock_in.probability < 1.0


def test_coupon_solve_reprices_to_zero(engine):
    from s2cm.note import build_note, build_terms, solve_coupon
    terms = build_terms(D0.date())
    env = _env_on("td", D0, S0)
    c = solve_coupon(terms, S0, env, engine)
    assert 0.0 < c < 1.0
    assert abs(engine.price(build_note(c, S0, terms), env)) <= 1e-6 * 1e7


class _Mo:
    def __init__(self, day, expiry, vol):
        self.expiry, self.tenor, self.vol = expiry, (expiry - day).days / 365, vol
        self.series, self.strike, self.forward, self.call, self.put = "MO2406", 6000.0, 5950.0, 300.0, 350.0


class _Im:
    def __init__(self, day, code, expiry, close):
        self.code, self.expiry, self.tenor = code, expiry, (expiry - day).days / 365
        self.close = self.settle = close


class _Chain:
    """The fields of an ``s2ts.chain.DayChain`` the inputs stage reads."""

    def __init__(self, day, spot):
        self.day, self.spot = day, spot
        self.mo = _Mo(day, date(2024, 6, 21), 0.22)
        self.im = (_Im(day, "IM2401", date(2024, 1, 19), 5980.0), _Im(day, "IM2406", date(2024, 6, 21), 5800.0))
        self.far_carry = math.log(5800.0 / spot) / self.im[-1].tenor


def test_market_quotes_convert_mo_vol_to_trading_quote_and_q_from_far_carry():
    from s2cm.inputs import day_inputs
    dc = _Chain(date(2024, 1, 2), 6000.0)
    di = day_inputs(dc)
    # total variance at the MO expiry is preserved by the quote conversion
    assert is_close(di.quotes["market"].vol ** 2 * t_td(dc.day, dc.mo.expiry), 0.22 ** 2 * dc.mo.tenor,
                    rel_tol=1e-12)
    assert is_close(di.quotes["market"].q, 0.014 - dc.far_carry, rel_tol=1e-12)
    assert di.quotes["market"].r == 0.014
    assert di.quotes["constant"] == CONSTANT
    assert di.far_code == "IM2406" and di.far_expiry == date(2024, 6, 21)
    assert di.im_closes == {"IM2401": 5980.0, "IM2406": 5800.0}


def test_inceptions_are_first_chain_day_of_each_quarter():
    from s2cm.inputs import inception_days
    days = [date(2023, 9, 28), date(2023, 10, 9), date(2023, 10, 10), date(2024, 1, 2), date(2024, 1, 3),
            date(2026, 10, 9), date(2026, 11, 2)]
    assert inception_days(days) == [date(2023, 10, 9), date(2024, 1, 2), date(2026, 10, 9)]


# ---------------------------------------------------------------------------
# T3: static decomposition (AC5)
# ---------------------------------------------------------------------------


def test_day_type_by_step():
    from s2cm.clocks import day_type
    assert day_type(date(2024, 1, 3), date(2024, 1, 4)) == "regular"
    assert day_type(date(2024, 1, 5), date(2024, 1, 8)) == "weekend"
    assert day_type(date(2024, 2, 8), date(2024, 2, 19)) == "holiday"
    # Tue -> Fri around a two-day midweek holiday is not a weekend
    assert day_type(date(2024, 1, 2), date(2024, 1, 5)) == "holiday"
    # Wed -> Mon across Qingming 2024
    assert day_type(date(2024, 4, 3), date(2024, 4, 8)) == "holiday"


def test_greeks_central_bumps_and_vega_rematches_source_vol(engine):
    from s2cm.note import build_note, build_terms
    from s2cm.static import spot_greeks, vega
    terms = build_terms(D0.date())
    note = build_note(0.20, S0, terms)
    g = {arm: spot_greeks(engine, note, arm, CONSTANT, D0.date(), terms.maturity, S0) for arm in ("cal", "td")}
    for arm in ("cal", "td"):
        assert math.isfinite(g[arm]["delta"]) and math.isfinite(g[arm]["gamma"])
        assert g[arm]["pv"] == engine.price(note, _env_on(arm, D0, S0))
    v = {arm: vega(engine, note, arm, CONSTANT, D0.date(), terms.maturity, S0) for arm in ("cal", "td")}
    # the same total-variance bump on both arms: vegas agree to within a few percent
    assert abs(v["cal"] - v["td"]) < 0.05 * abs(v["td"])


def test_theta_strip_places_weekend_decay_by_clock(engine):
    from s2cm.note import build_terms
    from s2cm.static import theta_strip
    terms = build_terms(D0.date())
    strip = theta_strip(engine, terms, 0.20, S0, CONSTANT, max_steps=4)
    for arm in ("cal", "td"):
        rows = strip[arm]
        assert [r["day_type"] for r in rows] == [None, "regular", "regular", "regular", "weekend"]
        assert [r["day"] for r in rows][:2] == ["2024-01-02", "2024-01-03"]
        theta = [r["theta"] for r in rows[1:]]
        assert is_close(sum(theta), rows[-1]["pv"] - rows[0]["pv"], rel_tol=1e-9, abs_tol=1e-6)
    cal = [r["theta"] for r in strip["cal"][1:]]
    td = [r["theta"] for r in strip["td"][1:]]
    cal_regular = sum(abs(x) for x in cal[:3]) / 3
    td_regular = sum(abs(x) for x in td[:3]) / 3
    assert abs(cal[3]) > 1.5 * cal_regular      # Fri -> Mon carries three calendar days
    assert abs(td[3]) < 1.5 * td_regular        # ... but one trading day


# ---------------------------------------------------------------------------
# T4: hedge ledger and the paired daily runner (AC6, AC7)
# ---------------------------------------------------------------------------


def test_target_lots_formula():
    from s2cm.hedge import target_lots
    # holder delta 1000 CNY/pt hedged by a contract with dF/dS 0.98: 1000 / (0.98 * 200) lots
    assert is_close(target_lots(1000.0, 0.98), 1000.0 / (0.98 * 200.0), rel_tol=1e-15)


def test_futures_book_marks_rolls_and_costs():
    from s2cm.hedge import IM_COST_RATE, FuturesBook
    book = FuturesBook()
    pnl0, trades0, cost0 = book.step("IM2406", 5.0, {"IM2406": 5800.0, "IM2403": 5900.0})
    assert pnl0 == 0.0 and trades0 == {"IM2406": 5.0}
    assert is_close(cost0, IM_COST_RATE * 5.0 * 5800.0 * 200.0, rel_tol=1e-15)
    # next day IM2409 lists: the old contract is marked, closed, and the new one opened
    pnl1, trades1, cost1 = book.step("IM2409", 6.0, {"IM2406": 5810.0, "IM2409": 5700.0})
    assert is_close(pnl1, 5.0 * 200.0 * 10.0, rel_tol=1e-15)
    assert trades1 == {"IM2406": -5.0, "IM2409": 6.0}
    assert is_close(cost1, IM_COST_RATE * 200.0 * (5.0 * 5810.0 + 6.0 * 5700.0), rel_tol=1e-15)
    assert book.positions == {"IM2409": 6.0}


def test_futures_book_fails_closed_without_a_mark():
    from s2cm import StudyDataError
    from s2cm.hedge import FuturesBook
    book = FuturesBook()
    book.step("IM2406", 5.0, {"IM2406": 5800.0})
    with pytest.raises(StudyDataError):
        book.step("IM2409", 5.0, {"IM2409": 5700.0})


class _FakeEngine:
    """Deterministic stand-in for QUAD (fast): PV linear in spot and in the env's own scalars."""

    def price(self, product, env, lifecycle_state=None):
        s = float(env.spot_quote.spot)
        return 1000.0 * (s - 6000.0) + 1e6 * float(env.vol_surface.volatility) - 5e4 * s / 6000.0


def _synthetic_inputs(days, spots):
    from s2cm.inputs import DayInputs, MoQuote
    mo = MoQuote("MO2412", date(2024, 12, 20), 6000.0, 5900.0, 400.0, 450.0, 0.22)
    out = []
    for d, s in zip(days, spots):
        far = "IM2406" if d < date(2024, 1, 15) else "IM2409"
        closes = {"IM2406": s * 0.98, "IM2409": s * 0.96}
        out.append(DayInputs(d, s, far, {"IM2406": date(2024, 6, 21), "IM2409": date(2024, 9, 20)}[far],
                             closes[far], closes, {"IM2406": date(2024, 6, 21), "IM2409": date(2024, 9, 20)},
                             mo, {"constant": CONSTANT, "market": CONSTANT}))
    return out


def _ko_path():
    from s2cm.note import build_terms
    terms = build_terms(D0.date())
    days = [D0.date()] + [x for x in terms.ki_dates if x <= terms.ko_dates[0]]
    spots = [S0] + [S0 * (0.97 + 0.01 * (i % 3)) for i in range(len(days) - 2)] + [S0 * 1.02]
    return terms, _synthetic_inputs(days, spots)


def test_run_path_identities_and_ko_day(monkeypatch):
    from s2cm.runner import run_path
    terms, seq = _ko_path()
    run = run_path(D0.date(), "constant", seq, engine=_FakeEngine(), coupon=0.20)
    assert run["status"] == "ko" and run["end_day"] == terms.ko_dates[0].isoformat()
    rows = run["days"]
    assert len(rows) == len(seq)
    assert rows[0]["day_type"] is None and rows[1]["day_type"] == "regular"
    for arm in ("cal", "td"):
        prev = None
        for r in rows:
            a = r[arm]
            if prev is None:
                assert is_close(a["pnl"], -a["pv"] - a["cost"], rel_tol=1e-12, abs_tol=1e-9)
            else:
                d_pv = a["pv"] - prev["pv"]
                assert is_close(a["pnl"], -d_pv - a["cash"] + a["fut_pnl"] - a["cost"], rel_tol=1e-12, abs_tol=1e-6)
                assert is_close(a["note_spot"] + a["note_theta"] + a["note_rest"], -d_pv - a["cash"],
                                rel_tol=1e-12, abs_tol=1e-6)
                assert a["note_theta"] == -prev["theta"]
                assert is_close(a["hedge_spot"] + a["hedge_rest"], a["fut_pnl"], rel_tol=1e-12, abs_tol=1e-6)
            prev = a
        last = rows[-1][arm]
        # KO day: dead note PV 0, the coupon booked once as cash, the hedge closed
        expected = 0.20 * (terms.ko_dates[0] - D0.date()).days / 365 * 1e7
        assert last["pv"] == 0.0 and is_close(last["cash"], expected, rel_tol=1e-12)
        assert last["lots"] == 0.0
        total = sum(r[arm]["pnl"] for r in rows)
        hedge = sum(r[arm]["fut_pnl"] - r[arm]["cost"] for r in rows)
        assert is_close(total, -sum(r[arm]["cash"] for r in rows) + hedge, rel_tol=1e-9, abs_tol=1e-4)
    # the far contract rolled on 2024-01-15
    roll = next(r for r in rows if r["day"] == "2024-01-15")
    assert roll["far_code"] == "IM2409"


def test_run_path_hedges_the_arm_delta_through_the_arm_futures_model():
    from s2cm.clocks import futures_dfds, match, totals
    from s2cm.hedge import target_lots
    from s2cm.runner import run_path
    terms, seq = _ko_path()
    run = run_path(D0.date(), "constant", seq[:3], engine=_FakeEngine(), coupon=0.20)
    r = run["days"][1]
    d = date.fromisoformat(r["day"])
    for arm in ("cal", "td"):
        inputs = match(totals(CONSTANT, d, terms.maturity), arm, d, terms.maturity)
        dfds = futures_dfds(arm, inputs, d, seq[1].far_expiry)
        assert is_close(r[arm]["dfds"], dfds, rel_tol=1e-15)
        assert is_close(r[arm]["lots"], target_lots(r[arm]["delta"], dfds), rel_tol=1e-15)
    assert run["status"] == "truncated"


def test_run_path_theta_is_a_frozen_spot_roll_to_the_next_trading_day():
    """D11b: theta of close t = shadow lifecycle stepped to the next trading day at S_t and Q_t."""
    from s2cm.note import NoteLife, build_note, price
    from s2cm.runner import run_path
    from s2cm.static import arm_env
    terms, seq = _ko_path()
    eng = _FakeEngine()
    run = run_path(D0.date(), "constant", seq[:5], engine=eng, coupon=0.20)
    note = build_note(0.20, S0, terms)
    for arm in ("cal", "td"):
        life = NoteLife(note, D0.date())
        for i in range(4):
            di, nxt = seq[i], seq[i + 1].day
            _, env = arm_env(arm, CONSTANT, di.day, terms.maturity, di.spot)
            nd = life.step(di.day, di.spot, env)
            pv = price(eng, nd, env, life.lifecycle)
            # an independent shadow: a fresh life replayed to day i, then stepped at frozen spot
            shadow = NoteLife(note, D0.date())
            for j in range(i + 1):
                _, ej = arm_env(arm, CONSTANT, seq[j].day, terms.maturity, seq[j].spot)
                shadow.step(seq[j].day, seq[j].spot, ej)
            _, e1 = arm_env(arm, CONSTANT, nxt, terms.maturity, di.spot)
            nd1 = shadow.step(nxt, di.spot, e1)
            theta = price(eng, nd1, e1, shadow.lifecycle) + nd1.cash - pv
            assert is_close(run["days"][i][arm]["theta"], theta, rel_tol=1e-12, abs_tol=1e-9)
    # the frozen-spot roll across a weekend carries three calendar days on CAL, one trading day on TD
    fri = next(i for i, r in enumerate(run["days"]) if r["day"] == "2024-01-05")
    assert run["days"][fri + 1]["day_type"] == "weekend"
