"""The leg builders of RFQ rows against sums written out by hand (spec 2026-12-16 AC8 b, c)."""
import math
import warnings
from dataclasses import replace
from datetime import date, datetime

import numpy as np
import pytest

from quantark.cashleg import (
    AccrualLeg,
    AutocallableLegType,
    BaseAmount,
    BaseAmountMode,
    EventType,
    LegDirection,
    LegSchedule,
    PaymentTrigger,
    SurvivalBasis,
)
from quantark.param import SpotQuote
from quantark.portfolio import EquityPosition
from quantark.rfq.builders import (build_engine_from_termsheet, build_pricing_env_from_market_kwargs,
                                   build_product_from_termsheet)
from quantark.rfq.catalog import PRODUCT_SPECS, row_to_request
from quantark.rfq.legs import event_leg, margin_interest_leg, note_end_leg, premium_leg
from quantark.rfq.schedule import periodic_dates, trading_calendar
from quantark.util.exceptions import ValidationError

PAYS, RECEIVES = LegDirection.BUYER_PAYS, LegDirection.BUYER_RECEIVES
TODAY = date(2026, 12, 16)
R = 0.02
STREAMS = frozenset({EventType.KO, EventType.KI, EventType.MATURITY_NO_KO, EventType.MATURITY_WITH_KI})


@pytest.fixture(autouse=True)
def _quiet():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        yield


class Case:
    """A catalog example built as objects, with its dates and its engine's event distribution."""

    def __init__(self, product_type, **extra):
        spec = PRODUCT_SPECS[product_type]
        sheet = row_to_request(product_type, dict(spec.example, rate=R, **extra), today=TODAY).request.termsheet_input
        self.product = build_product_from_termsheet(sheet)
        self.env = build_pricing_env_from_market_kwargs(sheet.market_kwargs)
        self.engine = build_engine_from_termsheet(sheet)
        self.trade = extra.get("trade_date", TODAY)
        self.end = sheet.product_kwargs["exercise_date"].date()

    def days(self, day):
        return (day - TODAY).days

    def margin_dates(self, frequency):
        return periodic_dates(self.trade, self.end, frequency, 0, trading_calendar("china_sse"))

    def pv(self, leg):
        pos = EquityPosition(product=self.product, quantity=3.0, entry_price=0.0, underlying="U", engine=self.engine,
                             entry_timestamp=datetime(2026, 12, 16), cash_legs=[leg])
        value = pos.get_trade_value_breakdown(self.env).leg_pvs[leg.leg_id].pv
        assert pos.get_trade_value(self.env) == pytest.approx(
            3.0 * self.engine.price(self.product, self.env) + value, abs=1e-9)
        return value

    def endings(self):
        """``(days from the valuation date, probability)`` of every way the note ends."""
        probabilities = self.engine.price_with_events(self.product, self.env, streams=STREAMS).event_distribution
        p = probabilities.probabilities
        ko = [r.observation_date.date() for r in self.product.barrier_config.ko_observation_schedule.records]
        out = [(self.days(d), float(x)) for d, x in zip(ko, p[EventType.KO], strict=True)]
        out.append((self.days(self.end), float(p[EventType.MATURITY_NO_KO])))
        with_ki = p[EventType.MATURITY_WITH_KI]
        if np.ndim(with_ki):
            ki = [r.observation_date.date() for r in self.product.barrier_config.ki_observation_schedule.records]
            out += [(self.days(d), float(x)) for d, x in zip(ki, with_ki, strict=True)]
        else:
            out.append((self.days(self.end), float(with_ki)))
        assert sum(x for _, x in out) == pytest.approx(1.0, abs=1e-6)
        return out


def df(days):
    return math.exp(-R * days / 365.0)


FORWARD = {"trade_date": date(2027, 1, 18)}
NOTES = [("snowball_option", {}), ("phoenix_option", {}), ("snowball_option", FORWARD)]


@pytest.mark.parametrize("product_type,extra", NOTES)
def test_margin_interest_paid_at_the_end_by_hand(product_type, extra):
    case = Case(product_type, **extra)
    leg = margin_interest_leg(RECEIVES, 0.03, 1_000_000.0, case.product, case.env, case.trade, case.end)
    start = case.days(case.trade)
    by_hand = sum(p * 1_000_000.0 * 0.03 * (d - start) / 365.0 * df(d) for d, p in case.endings())
    assert case.pv(leg) == pytest.approx(by_hand, rel=1e-7)


@pytest.mark.parametrize("product_type,extra", NOTES + [("knock_in_termination_snowball_option", {})])
@pytest.mark.parametrize("frequency", ["monthly", "quarterly", "weekly"])
def test_periodic_margin_interest_by_hand(product_type, extra, frequency):
    """Each period pays on its own end date for the days the note was alive in it: full interest inside the two-month
    lock-out, none after the note ends."""
    case = Case(product_type, **extra)
    dates = case.margin_dates(frequency)
    leg = margin_interest_leg(PAYS, 0.03, 1_000_000.0, case.product, case.env, case.trade, case.end, dates)
    edges = [case.days(case.trade), *(case.days(d) for d in dates)]
    by_hand = 0.0
    for end_day, p in case.endings():
        for a, b in zip(edges, edges[1:]):
            by_hand -= p * 1_000_000.0 * 0.03 * max(0, min(end_day, b) - a) / 365.0 * df(b)
    assert case.pv(leg) == pytest.approx(by_hand, rel=1e-6)


def test_margin_interest_inside_a_lockout_is_certain():
    """The interest of the first two months cannot depend on a knock-out that cannot happen yet."""
    case = Case("snowball_option")
    dates = case.margin_dates("monthly")
    leg = margin_interest_leg(RECEIVES, 0.03, 1_000_000.0, case.product, case.env, case.trade, case.end, dates)
    dist = case.engine.price_with_events(case.product, case.env, streams=STREAMS).event_distribution
    alive = [dist.survival_after(t, anchor=leg.survival_until) for t in leg.schedule.period_starts[:3]]
    assert alive == [1.0, 1.0, 1.0]


@pytest.mark.parametrize("product_type", ["snowball_option", "phoenix_option", "knock_in_termination_snowball_option"])
@pytest.mark.parametrize("engine", ["quad", "pde", "mc"])
@pytest.mark.parametrize("basis", list(SurvivalBasis))
def test_a_hand_built_accrual_obeys_the_lockout(product_type, engine, basis):
    """The library's default leg, with periods that are not observation dates, is the sum over the ways the note ends:
    all of the interest before the first observation, and from then on what each ending leaves."""
    engine = next(e for e in PRODUCT_SPECS[product_type].engines if engine in e)
    case = Case(product_type, engine=engine, engine_params="num_paths=4000; seed=7" if "mc" in engine else None)
    edges = [0, 20, 45, 80, 100, 130, 200, 300, 360]                    # days; the first knock-out is on day 90
    times = np.array(edges) / 365.0
    leg = AccrualLeg(RECEIVES, name="funding", rate=0.03, base=BaseAmount(1e6, BaseAmountMode.ABSOLUTE),
                     schedule=LegSchedule(times[:-1], times[1:], times[1:]), survival_basis=basis)
    refs = edges[:-1] if basis is SurvivalBasis.ENTER_PERIOD else edges[1:]
    by_hand = sum(p * 1e6 * 0.03 * (b - a) / 365.0 * df(b)
                  for end_day, p in case.endings() for a, b, ref in zip(edges, edges[1:], refs) if ref < end_day)
    assert case.pv(leg) == pytest.approx(by_hand, rel=1e-7)


@pytest.mark.parametrize("engine", ["quad", "pde", "mc"])
@pytest.mark.parametrize("basis", list(SurvivalBasis))
def test_a_note_ended_by_a_knock_in_today_accrues_no_more(engine, basis):
    """Valued on a knock-in date with the spot below the barrier, a knock-in termination is over: no later
    period pays, although the first knock-out date is weeks away. Today is day 33 of the trade, inside the week of days
    28 to 35, which was entered alive."""
    engine = next(e for e in PRODUCT_SPECS["knock_in_termination_snowball_option"].engines if engine in e)
    case = Case("knock_in_termination_snowball_option", engine=engine,
                engine_params="num_paths=4000; seed=7" if "mc" in engine else None)
    case.env = replace(case.env, valuation_date=datetime(2027, 1, 18),
                       spot_quote=SpotQuote(spot=0.7 * case.env.spot))
    dist = case.engine.price_with_events(case.product, case.env, streams=STREAMS).event_distribution
    assert float(np.sum(dist.probabilities[EventType.MATURITY_WITH_KI])) == pytest.approx(1.0, abs=1e-12)
    assert [dist.survival_at(t) for t in (0.0, 1 / 365, 0.1, 0.9)] == pytest.approx([0.0] * 4, abs=1e-12)
    times = np.arange(0, 12) * 7 / 365.0
    leg = AccrualLeg(RECEIVES, name="funding", rate=0.03, base=BaseAmount(1e6, BaseAmountMode.ABSOLUTE),
                     schedule=LegSchedule(times[:-1], times[1:], times[1:]), survival_basis=basis)
    entered = 1e6 * 0.03 * 7 / 365.0 * df(35 - 33) if basis is SurvivalBasis.ENTER_PERIOD else 0.0
    assert case.pv(leg) == pytest.approx(entered, rel=1e-9, abs=1e-6)


@pytest.mark.parametrize("engine", ["quad", "pde"])
def test_a_knock_in_today_ends_a_note_with_no_knock_out_date_left(engine):
    """The same when the last knock-out date is behind: 2027-06-16 is day 182, where a week ends and the next starts."""
    engine = next(e for e in PRODUCT_SPECS["knock_in_termination_snowball_option"].engines if engine in e)
    case = Case("knock_in_termination_snowball_option", engine=engine)
    case.product.barrier_config.ko_observation_schedule.records = (
        case.product.barrier_config.ko_observation_schedule.records[:2])
    case.env = replace(case.env, valuation_date=datetime(2027, 6, 16),
                       spot_quote=SpotQuote(spot=0.7 * case.env.spot))
    times = np.arange(0, 53) * 7 / 365.0
    for basis in SurvivalBasis:
        leg = AccrualLeg(RECEIVES, name="funding", rate=0.03, base=BaseAmount(1e6, BaseAmountMode.ABSOLUTE),
                         schedule=LegSchedule(times[:-1], times[1:], times[1:]), survival_basis=basis)
        ending_today = 1e6 * 0.03 * 7 / 365.0 if basis is SurvivalBasis.ENTER_PERIOD else 0.0
        assert case.pv(leg) == pytest.approx(ending_today, rel=1e-9, abs=1e-6)


@pytest.mark.parametrize("product_type", ["snowball_option", "phoenix_option", "knock_out_reset_snowball_option",
                                          "knock_in_termination_snowball_option"])
def test_a_flat_note_end_leg_by_hand(product_type):
    case = Case(product_type)
    leg = note_end_leg(PAYS, AutocallableLegType.BACKEND_PREMIUM, 1_000_000.0, 0.01, case.product, case.env,
                       case.trade, case.end, annual=False, name="backend_premium")
    if product_type == "knock_out_reset_snowball_option":          # two knock-out schedules: bound it by its dates
        assert -10_000.0 < case.pv(leg) < -10_000.0 * df(366)
        return
    assert case.pv(leg) == pytest.approx(-sum(p * 10_000.0 * df(d) for d, p in case.endings()), rel=1e-7)


def test_vanilla_premium_and_margin_in_closed_form():
    case = Case("european_vanilla_option", trade_date=date(2027, 1, 18))
    late = premium_leg(PAYS, 500.0, date(2027, 3, 1), case.env)
    assert case.pv(late) == pytest.approx(-500.0 * df(75), rel=1e-12)
    start, end = case.days(case.trade), case.days(case.end)
    once = margin_interest_leg(RECEIVES, 0.03, 1e6, case.product, case.env, case.trade, case.end)
    assert case.pv(once) == pytest.approx(1e6 * 0.03 * (end - start) / 365.0 * df(end), rel=1e-12)
    dates = case.margin_dates("quarterly")
    edges = [start, *(case.days(d) for d in dates)]
    periodic = margin_interest_leg(RECEIVES, 0.03, 1e6, case.product, case.env, case.trade, case.end, dates)
    assert case.pv(periodic) == pytest.approx(
        sum(1e6 * 0.03 * (b - a) / 365.0 * df(b) for a, b in zip(edges, edges[1:])), rel=1e-12)


@pytest.mark.parametrize("trigger,stream", [(PaymentTrigger.AT_KO, "ko"), (PaymentTrigger.AT_MATURITY_ANY, "end")])
def test_event_leg_by_hand(trigger, stream):
    case = Case("snowball_option")
    ends = case.endings()
    rows = ends[:-2] if stream == "ko" else ends[-2:]
    assert case.pv(event_leg(RECEIVES, 700.0, trigger, 5)) == pytest.approx(
        sum(p * 700.0 * df(d + 5) for d, p in rows), rel=1e-7)


def test_refusals():
    two_ends = Case("knock_out_reset_snowball_option", ko_dates="2027-03-16; 2027-06-16; 2027-09-16")
    args = (two_ends.product, two_ends.env, two_ends.trade, two_ends.end)
    with pytest.raises(ValidationError, match="one maturity"):
        note_end_leg(PAYS, AutocallableLegType.REBATE, 1.0, 1.0, *args, annual=False, name="rebate_leg")
    ki_end = Case("knock_in_termination_snowball_option")
    with pytest.raises(ValidationError, match="knock-in termination"):
        margin_interest_leg(PAYS, 0.03, 1.0, ki_end.product, ki_end.env, ki_end.trade, ki_end.end)
    with pytest.raises(ValidationError, match="before the valuation date"):
        premium_leg(PAYS, 1.0, date(2026, 12, 1), ki_end.env)
