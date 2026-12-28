"""Intraday PDE routes for the European and the American vanilla (scenario-grid spec AC4, task T4).

Both products reach the route as a terminal-only contract: one TERMINAL event, monitoring "terminal". The daily
engine is the reference at a close-aligned instant under a uniform variance profile; the tolerance is the intraday
price regression budget (``tolerances.price_budget``: 1e-6 of notional, notional = strike x multiplier).
"""
from copy import deepcopy
from datetime import date, datetime, time, timedelta
from math import erf, exp, log, sqrt

import pytest

from golden_compare import assert_pins_close
from quantark.asset.equity.engine.analytical import BarrierAnalyticalEngine, BlackScholesEngine
from quantark.asset.equity.engine.pde import AmericanPDESolver, BarrierPDESolver, EuropeanPDESolver
from quantark.asset.equity.engine.pde.grid import GridConfig
from quantark.asset.equity.lifecycle import BarrierLifecycleState, ValuationPoint
from quantark.asset.equity.param import PDEParams
from quantark.asset.equity.product.option import AmericanOption, EuropeanVanillaOption
from quantark.asset.equity.product.option.barrier_option import BarrierOption
from quantark.asset.equity.settlement import SettlementConvention, SettlementLagUnit
from quantark.execution import PricingSession
from quantark.execution.errors import CapabilityError
from quantark.intraday import VarianceProfile, value_intraday
from quantark.intraday.context import resolve_context
from quantark.intraday.events import EventKind, monitoring_of
from quantark.intraday.request import IntradayValuationRequest
from quantark.param import FlatDividendYield, FlatRateCurve, FlatVolSurface, SpotQuote
from quantark.priceenv import PricingEnvironment
from quantark.util.enum.option_enums import BarrierType, ObservationType, OptionType

from intraday.conftest import SHANGHAI, flat_env
from intraday.controls import tolerances as budgets

TS = datetime(2026, 9, 15, 10, 0, tzinfo=SHANGHAI)            # Tuesday
EXPIRY = datetime(2026, 10, 15)                               # a trading Thursday
MONDAY_CLOSE = datetime(2026, 9, 14, 15, 0, tzinfo=SHANGHAI)
FRIDAY = datetime(2026, 9, 18)                                # Mon close -> Fri close: 4 uniform days, no weekend
FIVE_PLUS = datetime(2026, 10, 30)                            # crosses weekends and the October holiday


def _european(expiry=EXPIRY, option_type=OptionType.CALL, strike=100.0, **kw):
    return EuropeanVanillaOption(strike=strike, option_type=option_type, exercise_date=expiry, **kw)


def _american(expiry=EXPIRY, option_type=OptionType.PUT, strike=100.0, **kw):
    return AmericanOption(strike=strike, option_type=option_type, exercise_date=expiry, **kw)


def _engine(product):
    return (AmericanPDESolver if isinstance(product, AmericanOption) else EuropeanPDESolver)(PDEParams())


def _req(sessions, profile, product, ts=TS, spot=100.0, **kw):
    return IntradayValuationRequest(product=product, pricing_env=flat_env(ts, spot=spot), session_calendar=sessions,
                                    variance_profile=profile, **kw)


@pytest.fixture
def desk():
    return VarianceProfile("desk", "1", 244, 0.25, (0.35, 0.35), (0.05,))


@pytest.fixture
def uniform(sse_sessions):
    return VarianceProfile.uniform(sse_sessions, 244, reference_date=date(2026, 9, 15))


@pytest.fixture
def sessions_only(sse_sessions):
    return VarianceProfile.sessions_only(sse_sessions, 244)


@pytest.fixture(params=["european", "american"])
def product(request):
    return _european() if request.param == "european" else _american()


# 1 -------------------------------------------------------------------------------------------------------------
def test_prices_through_value_intraday_and_the_session_with_resolution_diagnostics(sse_sessions, desk, product):
    engine = _engine(product)
    request = _req(sse_sessions, desk, product)
    res = value_intraday(engine, request)
    assert res.price > 0.0 and res.numerical["resolution"] in ("resolved", "under_resolved")
    assert res.method != "pde_vanilla_after_ki" and res.method.startswith("pde_")
    assert res.numerical["points"] > 0 and res.numerical["cells_per_layer"] > 0.0
    with PricingSession() as session:
        again = value_intraday(engine, request, session=session)
    assert any(r.startswith("manifest:") for r in again.records)
    assert again.price == pytest.approx(res.price, abs=1e-12, rel=0.0)


def test_the_timeline_is_one_terminal_event_and_the_monitoring_is_terminal(sse_sessions, desk, product):
    ctx = resolve_context(_req(sse_sessions, desk, product))
    assert [e.kind for e in ctx.timeline.events] == [EventKind.TERMINAL] and monitoring_of(ctx.timeline) == "terminal"
    twin = ctx.numerical.product
    assert type(twin) is type(product) and twin.exercise_date is None and twin.maturity == ctx.numerical.maturity_tau


# 2 -------------------------------------------------------------------------------------------------------------
def _daily_env(sigma_calendar, valuation, r=0.03, q=0.01, spot=100.0):
    return PricingEnvironment(rate_curve=FlatRateCurve(r), valuation_date=valuation, spot_quote=SpotQuote(spot),
                              vol_surface=FlatVolSurface(sigma_calendar), div_yield=FlatDividendYield(q))


def _daily_price(product, sigma_calendar, valuation, engine=None):
    return float((engine or _engine(product)).price(product, _daily_env(sigma_calendar, valuation)))


@pytest.mark.parametrize("maker", [_european, _american], ids=["european", "american"])
def test_daily_agreement_at_a_close_under_the_uniform_profile(sse_sessions, uniform, maker):
    # Mon close -> Fri close under the uniform profile is a constant calendar variance rate (4 trading days of 244
    # over 4 calendar days of 365), so the daily engine on a flat calendar vol of 0.2 sqrt(365/244) is the same
    # problem on the same carry. The tolerance is the intraday regression price budget, 1e-6 of notional.
    # The intraday route refines the time grid of a short option (8 steps/day against the daily default's ~5), so
    # the daily reference runs on the params the route solved with (same points and steps per day; the clock-aware
    # time axis still lands 22 steps against the daily 23, a ~1e-5 discretisation difference inside the budget);
    # against the daily DEFAULT grid the two differ by the daily grid's own discretisation error (printed), and the
    # unrefined twin equals the daily engine on the dated contract to the budget.
    from quantark.intraday.engines import route_for
    budget = budgets.price_budget(100.0)
    sigma = 0.20 * sqrt(365.0 / 244.0)
    product = maker(FRIDAY)
    request = _req(sse_sessions, uniform, product, ts=MONDAY_CLOSE)
    res = value_intraday(_engine(product), request)
    ctx = resolve_context(request)
    outcome = route_for(ctx, _engine(product)).price(ctx, _engine(product))
    refined = type(outcome.engine_used)(**deepcopy(outcome.engine_used._constructor_kwargs()))      # a fresh binder
    same_grid = _daily_price(maker(FRIDAY), sigma, datetime(2026, 9, 14), engine=refined)
    default_grid = _daily_price(maker(FRIDAY), sigma, datetime(2026, 9, 14))
    twin_unrefined = float(_engine(product).price(ctx.numerical.product, ctx.pricing_env))
    print(f"AC4 {maker.__name__}: intraday {res.price!r} daily same grid {same_grid!r} (diff {res.price - same_grid:.3e}) "
          f"daily default grid {default_grid!r} (diff {res.price - default_grid:.3e}) budget {budget:.1e}")
    assert res.price == pytest.approx(same_grid, abs=budget, rel=0.0)
    assert twin_unrefined == pytest.approx(default_grid, abs=budget, rel=0.0)        # the twin IS the dated contract
    assert abs(res.price - default_grid) < 1e-3 * res.price                          # grid error of the daily default


def test_european_daily_agreement_across_weekends_via_the_total_variance(sse_sessions, uniform):
    # a European depends on the clock only through total variance and the carry: weekends carry no variance
    product = _european(FIVE_PLUS)
    request = _req(sse_sessions, uniform, product, ts=MONDAY_CLOSE)
    res = value_intraday(_engine(product), request)
    ctx = resolve_context(request)
    tau = ctx.numerical.maturity_tau
    total_variance = 0.04 * float(ctx.time_map.to_trading(tau))
    daily = _daily_price(_european(FIVE_PLUS), sqrt(total_variance / tau), datetime(2026, 9, 14))
    assert res.price == pytest.approx(daily, abs=budgets.price_budget(100.0), rel=0.0)


@pytest.mark.parametrize("expiry", [datetime(2026, 9, 15), datetime(2026, 9, 16), datetime(2026, 9, 18),
                                    datetime(2026, 9, 24)], ids=["today", "1d", "3d", "7d"])
@pytest.mark.parametrize("spot", [99.0, 100.0, 101.0])
def test_a_short_american_put_is_resolved_and_accurate(sse_sessions, desk, expiry, spot):
    """The refined solve marches the last-day steps its search counted. It dropped them, and a put was up to 1.1e-3 off
    (one day and five hours, at the money), some of them reported as resolved. Reference: the same twin on 3,201 and
    6,401 points and 3,000 steps, extrapolated in the cell size (the two differ by at most 2.4e-6)."""
    product = _american(expiry)
    request = _req(sse_sessions, desk, product, spot=spot)
    res = value_intraday(_engine(product), request)
    ctx = resolve_context(request)
    coarse, fine = (float(AmericanPDESolver(PDEParams(grid=GridConfig(points=p, max_points=p, time_steps=3000))).price(
        ctx.numerical.product, ctx.pricing_env)) for p in (3201, 6401))
    assert res.numerical["resolution"] == "resolved"
    assert res.price == pytest.approx(fine + (fine - coarse) / 3.0, abs=7e-5, rel=0.0)


def test_an_american_on_explicit_steps_keeps_the_callers_time_grid(sse_sessions, desk):
    from quantark.intraday.engines import route_for

    product = _american(datetime(2026, 9, 16))
    ctx = resolve_context(_req(sse_sessions, desk, product))
    for grid, split in ((None, True), (GridConfig(points=800), True), (GridConfig(steps_per_day=4), False),
                        (GridConfig(time_steps=8), False)):
        engine = AmericanPDESolver(PDEParams(grid=grid))
        solver = route_for(ctx, engine).price(ctx, engine).engine_used
        assert solver.split_last_day is split and engine.split_last_day is False, grid


# 3 -------------------------------------------------------------------------------------------------------------
def test_point_greeks_are_ok_and_the_desk_bump_greeks_work(sse_sessions, desk, product):
    engine = _engine(product)
    point = value_intraday(engine, _req(sse_sessions, desk, product, greeks=("delta", "gamma"), greek_convention="point"))
    for name in ("delta", "gamma"):
        g = point.greek(name)
        assert g.status == "ok" and g.value is not None
    assert (point.greek("delta").value > 0.0) == isinstance(product, EuropeanVanillaOption) or isinstance(product, AmericanOption)
    assert point.greek("gamma").value > 0.0
    desk_greeks = value_intraday(engine, _req(sse_sessions, desk, product, greeks=("delta", "gamma", "vega", "rho"),
                                              greek_convention="desk_bump"))
    for name in ("delta", "gamma", "vega", "rho"):
        g = desk_greeks.greek(name)
        assert g.status == "ok" and g.value is not None, (name, g)
    assert desk_greeks.greek("vega").value > 0.0
    assert desk_greeks.greek("delta").value == pytest.approx(point.greek("delta").value, rel=5e-2)


# 4 -------------------------------------------------------------------------------------------------------------
def test_an_atm_option_loses_time_value_between_ten_and_two(sse_sessions, sessions_only, product):
    engine = _engine(product)
    morning = value_intraday(engine, _req(sse_sessions, sessions_only, product, ts=TS)).price
    afternoon = value_intraday(engine, _req(sse_sessions, sessions_only, product,
                                            ts=datetime(2026, 9, 15, 14, 0, tzinfo=SHANGHAI))).price
    print(f"time decay {type(product).__name__}: 10:00 {morning!r} 14:00 {afternoon!r}")
    assert afternoon < morning


def _black(spot, strike, total_variance, r, q, tau, is_call):
    def cdf(x):
        return 0.5 * (1.0 + erf(x / sqrt(2.0)))

    fwd = spot * exp((r - q) * tau)
    s = sqrt(total_variance)
    d1 = (log(fwd / strike) + 0.5 * total_variance) / s
    d2 = d1 - s
    df = exp(-r * tau)
    return df * (fwd * cdf(d1) - strike * cdf(d2)) if is_call else df * (strike * cdf(-d2) - fwd * cdf(-d1))


def test_zero_overnight_variance_leaves_only_carry_and_discounting_between_close_and_open(sse_sessions, sessions_only):
    # The overnight carries exactly zero variance, so the diffusion is untouched; the 18.5 clock hours still
    # accrue the forward drift and shorten the discounting, which the Black formula on the SAME total variance
    # and the shorter remaining time prices. Close and open values differ by that carry effect alone.
    close_ts = datetime(2026, 9, 15, 15, 0, tzinfo=SHANGHAI)
    open_ts = datetime(2026, 9, 16, 9, 30, tzinfo=SHANGHAI)
    product = _european()
    engine = _engine(product)
    values, cks = [], []
    for ts in (close_ts, open_ts):
        request = _req(sse_sessions, sessions_only, product, ts=ts)
        ctx = resolve_context(request)
        tau = ctx.numerical.maturity_tau
        values.append((value_intraday(engine, request).price, ctx.time_map.to_trading(tau), tau))
    (v_close, u_close, tau_close), (v_open, u_open, tau_open) = values
    assert float(u_close) == pytest.approx(float(u_open), rel=1e-12, abs=0.0), "zero overnight variance"
    w = 0.04 * float(u_close)
    ref_close = _black(100.0, 100.0, w, 0.03, 0.01, tau_close, True)
    ref_open = _black(100.0, 100.0, w, 0.03, 0.01, tau_open, True)
    print(f"overnight: close {v_close!r} open {v_open!r}; carry-only black {ref_close!r} {ref_open!r}")
    assert v_close == pytest.approx(ref_close, rel=2e-3) and v_open == pytest.approx(ref_open, rel=2e-3)
    assert (v_open - v_close) == pytest.approx(ref_open - ref_close, abs=2e-4)
    assert abs(v_open - v_close) < 1e-3 * v_close          # a carry effect, nothing like a variance-time move


# 5 -------------------------------------------------------------------------------------------------------------
#: The no-arbitrage comparison runs both solvers on one explicit grid (the preset axes). On default grids a short put
#: takes the American solver's near-expiry refinement and the European solver's does not, so the default European
#: carries the larger time error: at spot 130, 1600 points, measured 2026-12-13, A - E = +2.2e-7 at 4 steps/day and
#: +4.2e-7 at 64 steps/day, while the default European (1.0780e-3) sits +3.6e-5 above its 64-steps/day value.
_MATCHED = PDEParams(grid=GridConfig(points=400, steps_per_day=4))


def test_the_american_put_is_never_below_intrinsic_and_not_below_the_european(sse_sessions, desk):
    american = _american(option_type=OptionType.PUT, strike=110.0)
    european = _european(option_type=OptionType.PUT, strike=110.0)
    for spot in (80.0, 100.0, 110.0, 130.0):
        a = value_intraday(_engine(american), _req(sse_sessions, desk, american, spot=spot)).price
        assert a >= max(110.0 - spot, 0.0) - 1e-12, (spot, a)
        a = value_intraday(AmericanPDESolver(_MATCHED), _req(sse_sessions, desk, american, spot=spot)).price
        e = value_intraday(EuropeanPDESolver(_MATCHED), _req(sse_sessions, desk, european, spot=spot)).price
        assert a >= e - 1e-12, (spot, a, e)
    deep = value_intraday(_engine(american), _req(sse_sessions, desk, american, spot=70.0)).price
    assert deep == pytest.approx(40.0, abs=1e-9)           # exercised at once; the obstacle binds at the valuation instant


# 6 -------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("maker", [_european, _american], ids=["european", "american"])
def test_an_engine_outside_the_matrix_is_a_capability_error_naming_alternatives(sse_sessions, desk, maker):
    product = maker()
    with pytest.raises(CapabilityError, match="Intraday alternatives"):
        value_intraday(BlackScholesEngine(), _req(sse_sessions, desk, product))
    with pytest.raises(CapabilityError, match="PDESolver"):
        value_intraday(BarrierAnalyticalEngine(), _req(sse_sessions, desk, product))


def test_a_knocked_in_barrier_keeps_its_label_and_its_price_bit_for_bit(sse_sessions, desk):
    # captured on the unmodified route before T4 (spot 100, 14:00, desk profile)
    ui = BarrierOption(strike=100.0, option_type=OptionType.CALL, barrier=110.0, barrier_type=BarrierType.UP_IN,
                       exercise_date=datetime(2026, 12, 15), initial_date=datetime(2026, 6, 15), rebate=0.0, pay_at_hit=True,
                       observation_type=ObservationType.CONTINUOUS)
    ts = datetime(2026, 9, 15, 14, 0, tzinfo=SHANGHAI)
    cp = BarrierLifecycleState(alive=True, knocked_in=True, hit_date=datetime(2026, 9, 1),
                               valuation_point=ValuationPoint(date=ts.replace(tzinfo=None)))
    res = value_intraday(BarrierPDESolver(PDEParams()), _req(sse_sessions, desk, ui, ts=ts, lifecycle_state=cp))
    assert res.method == "pde_vanilla_after_ki"
    assert_pins_close(res.price, 4.161549840795914)          # frozen literal: cross-arch tolerance


# settlement ----------------------------------------------------------------------------------------------------
def test_a_european_settlement_delay_is_the_terminal_payment_lag(sse_sessions, desk):
    delayed = _european(settlement_date=datetime(2026, 10, 19))
    prompt = _european()
    d = value_intraday(_engine(delayed), _req(sse_sessions, desk, delayed)).price
    p = value_intraday(_engine(prompt), _req(sse_sessions, desk, prompt)).price
    assert d < p and d == pytest.approx(p * exp(-0.03 * 4.0 / 365.0), rel=1e-6)


def test_an_american_whose_early_exercise_pays_by_business_days_is_refused(sse_calendar, sse_sessions, desk):
    # the exercise node has no date on the intraday clock, so a day-based early-exercise lag cannot be applied
    convention = SettlementConvention(lag=2, lag_unit=SettlementLagUnit.BUSINESS_DAYS, calendar=sse_calendar)
    product = _american(settlement_convention=convention)
    with pytest.raises(CapabilityError, match="early exercise"):
        value_intraday(_engine(product), _req(sse_sessions, desk, product))


def test_an_american_with_a_late_terminal_settlement_date_alone_is_refused(sse_sessions, desk):
    # an explicit settlement date delays only the terminal payment; a year-fraction twin would delay every exercise
    product = _american(settlement_date=datetime(2026, 10, 19))
    with pytest.raises(CapabilityError, match="early exercise"):
        value_intraday(_engine(product), _req(sse_sessions, desk, product))


def test_an_american_with_a_year_fraction_lag_keeps_it_on_every_exercise(sse_sessions, desk):
    # a numeric contract (maturity in years from schedule_origin): the lag is the same on the terminal and every node
    lag = 3.0 / 365.0
    delayed = AmericanOption(strike=100.0, option_type=OptionType.PUT, maturity=30.0 / 365.0,
                             settlement_convention=SettlementConvention(lag=lag, lag_unit=SettlementLagUnit.YEAR_FRACTION))
    prompt = AmericanOption(strike=100.0, option_type=OptionType.PUT, maturity=30.0 / 365.0)
    d = value_intraday(_engine(delayed), _req(sse_sessions, desk, delayed, schedule_origin=TS))
    p = value_intraday(_engine(prompt), _req(sse_sessions, desk, prompt, schedule_origin=TS))
    assert d.price < p.price
    twin = resolve_context(_req(sse_sessions, desk, delayed, schedule_origin=TS)).numerical.product
    assert twin.settlement_convention.lag == pytest.approx(lag, abs=1e-12) and twin.maturity == pytest.approx(30.0 / 365.0)
