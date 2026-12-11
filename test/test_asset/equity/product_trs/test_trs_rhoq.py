"""Tests for Equity Swap (TRS) analytical dividend_rho (Rhoq_swap).

Formula:
    Rhoq_swap = -(eta * N / S_0) * D_pay * F * T_q

reported under ``"dividend_rho"`` in standard ``EquityGreek`` units (PV change
per +1% dividend-yield shift, i.e. scaled by ``0.01``).
"""

from __future__ import annotations

from datetime import datetime
import math

import pandas as pd
import pytest

from quantark.asset.equity.engine.analytical import DeltaOneEngine
from quantark.asset.equity.engine.cashflow.trs_valuation import TRSValuationEngine
from quantark.asset.equity.market import IndexFuturesCurve, IndexFuturesQuote
from quantark.asset.equity.product.deltaone import Futures
from quantark.asset.equity.product.swap import (
    AssetParams,
    EventParams,
    FixLegParams,
    FloatLegParams,
    OneAssetTotalReturnSwap,
    PricingParams,
    TRSParams,
)
from quantark.asset.equity.riskmeasures import GreeksCalculator
from quantark.asset.equity.riskmeasures.greeks import bump_envs
from quantark.param import (
    CarryCurve,
    DividendCurve,
    FlatDividendYield,
    FlatRateCurve,
    FlatVolSurface,
    SpotQuote,
    ZeroCurve,
)
from quantark.portfolio import EquityPortfolio, EquitySwapPosition
from quantark.portfolio.equity import valuation as shared_valuation
from quantark.priceenv import CurveQuotingBasis, PricingEnvironment
from quantark.util.calendar import (
    Calendar,
    CalendarType,
    DayCountConvention,
    calculate_year_fraction,
    create_calendar,
)
from quantark.util.exceptions import ValidationError
from quantark.var import EquityRiskFactorConfig, ParametricVaREngine, VaRConfig
from quantark.var.config import VaRMethod

START = "2026-01-05"
VALUATION = "2026-03-02"
END = "2026-09-02"
INITIAL = 100.0
VAL_SPOT = 112.5
NOTIONAL = 1_000_000.0


def _price_path(
    start: str = START,
    end: str = END,
    val_date: str = VALUATION,
    initial: float = INITIAL,
    val_spot: float = VAL_SPOT,
) -> pd.Series:
    days = pd.date_range(start, max(end, val_date), freq="D")
    idx = [d.strftime("%Y-%m-%d") for d in days]
    val_i = max(idx.index(val_date), 1)
    levels = [
        initial + (val_spot - initial) * min(i, val_i) / val_i
        for i in range(len(idx))
    ]
    return pd.Series(levels, index=idx).round(6)


def _make_trs(
    *,
    direction: int = 1,
    notional: float = NOTIONAL,
    initial_price: float = INITIAL,
    start: str = START,
    end: str = END,
    val_date: str = VALUATION,
    payment_lag: int = 0,
    calendar: Calendar | None = None,
    events: EventParams | None = None,
    dividend_deliver_ratio: float = 0.0,
) -> OneAssetTotalReturnSwap:
    # Default 0.0: a PRICE-return swap, so the formula tests see the full forward exposure. The product's own
    # default is 1.0 (total return), covered by test_total_return_default_and_partial_delivery.
    cal = calendar if calendar is not None else Calendar(name="DemoCalendar")
    asset = AssetParams(
        asset_id="IDX",
        asset_initial_price=initial_price,
        asset_prices=_price_path(start, end, val_date, initial=initial_price),
        asset_price_precision=6,
    )
    fix_leg = FixLegParams(
        rate=0.04,
        notional=notional,
        initial_notional=notional,
        start_date=start,
        end_date=end,
        payment_lag=payment_lag,
        payment_calendar=cal,
        direction=-direction,
    )
    float_leg = FloatLegParams(
        notional=notional,
        initial_notional=notional,
        start_date=start,
        end_date=end,
        payment_lag=payment_lag,
        payment_calendar=cal,
        direction=direction,
        dividend_deliver_ratio=dividend_deliver_ratio,
    )
    params = TRSParams(
        contract_id="TRS_RHOQ",
        asset=asset,
        fix_leg=fix_leg,
        float_leg=float_leg,
        events=events or EventParams(),
        pricing=PricingParams(valuation_date=val_date, output_mode="spot"),
    )
    return OneAssetTotalReturnSwap(params)


def _forward_leg_pv(
    env: PricingEnvironment,
    *,
    signed_shares: float,
    s0: float,
    T: float,
    T_pay: float,
) -> float:
    df_end = env.get_discount_factor(T)
    df_pay = env.get_discount_factor(T_pay)
    q = env.get_div_yield(T)
    forward = (env.spot / df_end) * math.exp(-q * T)
    return signed_shares * df_pay * (forward - s0)


def _central_bump_div_rho(
    env: PricingEnvironment,
    *,
    signed_shares: float,
    s0: float,
    T: float,
    T_pay: float,
    h: float = 1e-5,
) -> float:
    env_up = bump_envs.build_div_bumped_env(env, None, 0.0, h, direction=1.0)
    env_dn = bump_envs.build_div_bumped_env(env, None, 0.0, h, direction=-1.0)
    pv_up = _forward_leg_pv(
        env_up, signed_shares=signed_shares, s0=s0, T=T, T_pay=T_pay
    )
    pv_dn = _forward_leg_pv(
        env_dn, signed_shares=signed_shares, s0=s0, T=T, T_pay=T_pay
    )
    return (pv_up - pv_dn) / (2.0 * h) * 0.01


# --------------------------------------------------------------------------- #
# 1. Exact closed-form & central FD parity (long/short, div_yield=None, vol-free)
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("direction", [1, -1])
@pytest.mark.parametrize("q_val", [0.025, None])
@pytest.mark.parametrize("vol", [0.20, None])
def test_exact_formula_and_central_fd_parity(direction, q_val, vol):
    trs = _make_trs(direction=direction)
    val_dt = datetime(2026, 3, 2)
    end_dt = datetime(2026, 9, 2)
    r = 0.035
    env = PricingEnvironment(
        spot_quote=SpotQuote(spot=VAL_SPOT, asset_name="IDX"),
        vol_surface=FlatVolSurface(volatility=vol) if vol is not None else None,
        rate_curve=FlatRateCurve(rate=r),
        div_yield=FlatDividendYield(q_val) if q_val is not None else None,
        valuation_date=val_dt,
    )
    valuator = TRSValuationEngine(trs.params)

    T = (end_dt - val_dt).days / 365.0
    q_eff = 0.0 if q_val is None else q_val
    D_pay = math.exp(-r * T)
    F = VAL_SPOT * math.exp((r - q_eff) * T)
    signed_shares = direction * (NOTIONAL / INITIAL)
    expected = -0.01 * signed_shares * D_pay * F * T

    got_method = valuator.dividend_rho(env)
    got_greeks = valuator.greeks(env)["dividend_rho"]

    assert got_method == pytest.approx(expected, rel=1e-14)
    assert got_greeks == pytest.approx(expected, rel=1e-14)
    assert (got_method < 0) if direction == 1 else (got_method > 0)

    fd = _central_bump_div_rho(
        env, signed_shares=signed_shares, s0=INITIAL, T=T, T_pay=T
    )
    assert got_method == pytest.approx(fd, rel=1e-8)


# --------------------------------------------------------------------------- #
# 2. Payment lag > 0 and term-structure curves
# --------------------------------------------------------------------------- #
def test_payment_lag_and_term_structure_curves():
    cal = create_calendar(CalendarType.CHINA_SSE)
    # 2026-09-04 is Friday; +3 business days crosses weekend to 2026-09-09 (Wed)
    end_str = "2026-09-04"
    trs = _make_trs(direction=1, end=end_str, payment_lag=3, calendar=cal)
    val_dt = datetime(2026, 3, 2)
    end_dt = datetime(2026, 9, 4)
    pay_dt = cal.add_business_days(end_dt, 3)
    assert pay_dt > end_dt

    rate_curve = ZeroCurve(pillars=[(0.25, 0.025), (0.5, 0.032), (1.0, 0.040)])
    div_curve = DividendCurve(
        times=[0.25, 0.5, 1.0], yields=[0.010, 0.018, 0.024]
    )
    env = PricingEnvironment(
        spot_quote=SpotQuote(spot=VAL_SPOT, asset_name="IDX"),
        vol_surface=None,
        rate_curve=rate_curve,
        div_yield=div_curve,
        valuation_date=val_dt,
    )
    valuator = TRSValuationEngine(trs.params)

    T = (end_dt - val_dt).days / 365.0
    T_pay = (pay_dt - val_dt).days / 365.0
    D_pay = env.get_discount_factor(T_pay)
    df_end = env.get_discount_factor(T)
    assert D_pay != pytest.approx(df_end)

    F = (VAL_SPOT / df_end) * math.exp(-env.get_div_yield(T) * T)
    signed_shares = NOTIONAL / INITIAL
    expected = -0.01 * signed_shares * D_pay * F * T

    got = valuator.dividend_rho(env)
    assert got == pytest.approx(expected, rel=1e-14)
    fd = _central_bump_div_rho(
        env, signed_shares=signed_shares, s0=INITIAL, T=T, T_pay=T_pay
    )
    assert got == pytest.approx(fd, rel=1e-8)

    # Longer payment lag reduces D_pay (positive rates), reducing |dividend_rho|.
    trs_no_lag = _make_trs(direction=1, end=end_str, payment_lag=0, calendar=cal)
    assert abs(got) < abs(TRSValuationEngine(trs_no_lag.params).dividend_rho(env))


# --------------------------------------------------------------------------- #
# 3. TradingClock (BUSINESS_DAYS: CALENDAR_YEAR with/without div_yield, TRADING_YEAR)
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("div_val", [0.02, None])
def test_trading_clock_calendar_year_quoting_uses_inner_time(div_val):
    cal = create_calendar(CalendarType.CHINA_SSE)
    val_dt = datetime(2026, 3, 2)
    end_dt = datetime(2026, 9, 2)
    horizon = datetime(2028, 1, 1)

    trs = _make_trs(direction=1, payment_lag=2, calendar=cal)
    env_tc = PricingEnvironment(
        rate_curve=FlatRateCurve(rate=0.03),
        valuation_date=val_dt,
        spot_quote=SpotQuote(spot=VAL_SPOT, asset_name="IDX"),
        vol_surface=None,
        div_yield=FlatDividendYield(div_val) if div_val is not None else None,
        calendar=cal,
        day_count_convention=DayCountConvention.BUSINESS_DAYS,
        bus_days_in_year=244,
        rate_curve_quoting=CurveQuotingBasis.CALENDAR_YEAR,
        div_yield_quoting=CurveQuotingBasis.CALENDAR_YEAR,
        trading_clock_horizon=horizon,
    )
    valuator = TRSValuationEngine(trs.params)

    pay_dt = cal.add_business_days(end_dt, 2)
    T_td = calculate_year_fraction(
        val_dt, end_dt, DayCountConvention.BUSINESS_DAYS, 244, calendar=cal
    )
    T_pay_td = calculate_year_fraction(
        val_dt, pay_dt, DayCountConvention.BUSINESS_DAYS, 244, calendar=cal
    )
    T_cal = env_tc.rate_curve.to_inner_time(T_td)
    assert T_cal != pytest.approx(T_td)

    signed_shares = NOTIONAL / INITIAL
    fd = _central_bump_div_rho(
        env_tc, signed_shares=signed_shares, s0=INITIAL, T=T_td, T_pay=T_pay_td
    )
    got = valuator.dividend_rho(env_tc)
    assert got == pytest.approx(fd, rel=1e-8)

    # Confirm explicit formula with calendar-axis T_q == T_cal
    D_pay = env_tc.get_discount_factor(T_pay_td)
    F = (VAL_SPOT / env_tc.get_discount_factor(T_td)) * math.exp(
        -env_tc.get_div_yield(T_td) * T_td
    )
    assert got == pytest.approx(-0.01 * signed_shares * D_pay * F * T_cal, rel=1e-13)


def test_trading_clock_trading_year_quoting_uses_trading_time():
    cal = create_calendar(CalendarType.CHINA_SSE)
    val_dt = datetime(2026, 3, 2)
    end_dt = datetime(2026, 9, 2)
    trs = _make_trs(direction=1, calendar=cal)

    env_ty = PricingEnvironment(
        rate_curve=FlatRateCurve(rate=0.03),
        valuation_date=val_dt,
        spot_quote=SpotQuote(spot=VAL_SPOT, asset_name="IDX"),
        vol_surface=None,
        div_yield=FlatDividendYield(0.02),
        calendar=cal,
        day_count_convention=DayCountConvention.BUSINESS_DAYS,
        bus_days_in_year=244,
        rate_curve_quoting=CurveQuotingBasis.TRADING_YEAR,
        div_yield_quoting=CurveQuotingBasis.TRADING_YEAR,
    )
    T_td = calculate_year_fraction(
        val_dt, end_dt, DayCountConvention.BUSINESS_DAYS, 244, calendar=cal
    )
    signed_shares = NOTIONAL / INITIAL
    fd = _central_bump_div_rho(
        env_ty, signed_shares=signed_shares, s0=INITIAL, T=T_td, T_pay=T_td
    )
    got = TRSValuationEngine(trs.params).dividend_rho(env_ty)
    assert got == pytest.approx(fd, rel=1e-8)


# --------------------------------------------------------------------------- #
# 4. Futures-built and node-built CarryCurve in div_yield + Maturity / Expiry guards
# --------------------------------------------------------------------------- #
def test_carry_curves_recover_futures_forward_and_guard_expiry():
    val_dt = datetime(2026, 3, 2)
    end_dt = datetime(2026, 9, 2)
    T = (end_dt - val_dt).days / 365.0
    F_target = 114.25
    rate_curve = FlatRateCurve(rate=0.03)

    # 4a. CarryCurve.from_index_futures
    futures_curve = IndexFuturesCurve(
        underlying="IDX",
        spot=VAL_SPOT,
        quotes=[
            IndexFuturesQuote("F1", maturity=0.25, price=113.2, multiplier=200.0),
            IndexFuturesQuote("F2", maturity=T, price=F_target, multiplier=200.0),
            IndexFuturesQuote("F3", maturity=1.0, price=116.0, multiplier=200.0),
        ],
    )
    fc = CarryCurve.from_index_futures(futures_curve, rate_curve)
    env_fc = PricingEnvironment(
        rate_curve=rate_curve,
        valuation_date=val_dt,
        spot_quote=SpotQuote(spot=VAL_SPOT, asset_name="IDX"),
        vol_surface=None,
        div_yield=fc,
    )

    # 4b. CarryCurve from forward nodes
    cc = CarryCurve(
        nodes=[
            (0.25, math.log(113.2 / VAL_SPOT)),
            (T, math.log(F_target / VAL_SPOT)),
            (1.0, math.log(116.0 / VAL_SPOT)),
        ]
    )
    env_cc = PricingEnvironment(
        rate_curve=rate_curve,
        valuation_date=val_dt,
        spot_quote=SpotQuote(spot=VAL_SPOT, asset_name="IDX"),
        vol_surface=None,
        div_yield=cc,
    )

    trs_live = _make_trs(direction=1)
    expected = -0.01 * (NOTIONAL / INITIAL) * math.exp(-0.03 * T) * F_target * T
    for env in (env_fc, env_cc):
        assert TRSValuationEngine(trs_live.params).dividend_rho(env) == pytest.approx(
            expected, rel=1e-12
        )

    # Expiry guard: env at float_leg.end_date and matured contract both return 0.0
    # without calling get_div_yield(0.0) on carry curves.
    for env in (env_fc, env_cc):
        env_exp = PricingEnvironment(
            rate_curve=rate_curve,
            valuation_date=end_dt,
            spot_quote=SpotQuote(spot=VAL_SPOT, asset_name="IDX"),
            vol_surface=None,
            div_yield=env.div_yield,
        )
        assert TRSValuationEngine(trs_live.params).dividend_rho(env_exp) == 0.0

    trs_at_end = _make_trs(direction=1, val_date=END)
    for env in (env_fc, env_cc):
        assert TRSValuationEngine(trs_at_end.params).dividend_rho(env) == 0.0

    trs_matured = _make_trs(direction=1, end="2026-02-27", val_date=VALUATION)
    for env in (env_fc, env_cc):
        assert TRSValuationEngine(trs_matured.params).dividend_rho(env) == 0.0


# --------------------------------------------------------------------------- #
# 5. Intermediate redemption and share dividend (split) schedule awareness
# --------------------------------------------------------------------------- #
def test_partial_redemption_and_share_dividend_scale_dividend_rho():
    env = PricingEnvironment(
        spot_quote=SpotQuote(spot=VAL_SPOT, asset_name="IDX"),
        vol_surface=None,
        rate_curve=FlatRateCurve(rate=0.03),
        div_yield=FlatDividendYield(0.015),
        valuation_date=datetime(2026, 3, 2),
    )
    base_trs = _make_trs(direction=1)
    base_g = TRSValuationEngine(base_trs.params).greeks(env)

    # 40% partial redemption before valuation date -> 60% active shares remain
    redm_events = EventParams(
        redemption_events=[
            {
                "date": "2026-02-02",
                "redeem_notional": 0.4 * NOTIONAL,
                "redeem_price": 105.0,
                "redeem_fee_rate": 0.0,
                "redeem_settle_option": ["asset", "int", "cash_div"],
            }
        ]
    )
    trs_redm = _make_trs(direction=1, events=redm_events)
    redm_g = TRSValuationEngine(trs_redm.params).greeks(env)
    assert redm_g["delta"] == pytest.approx(0.6 * base_g["delta"], rel=1e-6)
    assert redm_g["dividend_rho"] == pytest.approx(
        0.6 * base_g["dividend_rho"], rel=1e-12
    )

    # 50% share dividend (1.5x split) before valuation date -> 1.5x active shares
    split_events = EventParams(
        share_dividend_events=[{"date": "2026-02-02", "share_div_per_share": 0.5}]
    )
    trs_split = _make_trs(direction=1, events=split_events)
    split_g = TRSValuationEngine(trs_split.params).greeks(env)
    assert split_g["delta"] == pytest.approx(1.5 * base_g["delta"], rel=1e-6)
    assert split_g["dividend_rho"] == pytest.approx(
        1.5 * base_g["dividend_rho"], rel=1e-12
    )


# --------------------------------------------------------------------------- #
# 6. EquitySwapPosition, Portfolio(trade_value=True/False) + Futures hedge, VaR
# --------------------------------------------------------------------------- #
def test_position_portfolio_futures_hedge_and_parametric_var():
    val_dt = datetime(2026, 3, 2)
    end_dt = datetime(2026, 9, 2)
    env = PricingEnvironment(
        spot_quote=SpotQuote(spot=VAL_SPOT, asset_name="IDX"),
        vol_surface=FlatVolSurface(volatility=0.20),
        rate_curve=FlatRateCurve(rate=0.03),
        div_yield=FlatDividendYield(0.015),
        valuation_date=val_dt,
    )
    trs = _make_trs(direction=1)
    valuator = TRSValuationEngine(trs.params)
    raw_div_rho = valuator.dividend_rho(env)

    # EquitySwapPosition scales dividend_rho linearly with quantity
    pos_3 = EquitySwapPosition(product=trs, quantity=3.0)
    pos_neg = EquitySwapPosition(product=trs, quantity=-2.0)
    assert pos_3.get_greeks(env)["dividend_rho"] == pytest.approx(3.0 * raw_div_rho)
    assert pos_neg.get_greeks(env)["dividend_rho"] == pytest.approx(-2.0 * raw_div_rho)

    # Portfolio(trade_value=True): short Futures offsets EquitySwap dividend_rho
    calc = GreeksCalculator()
    d1 = DeltaOneEngine()
    M = 200.0
    fut = Futures(underlying="IDX", multiplier=M, maturity_date=end_dt)
    fut_div_rho_ana = d1.calculate_greeks(fut, env)["dividend_rho"]
    fut_div_rho_num = calc.calculate(fut, env, d1, method="numerical")["dividend_rho"]
    T = (end_dt - val_dt).days / 365.0
    D_pay = math.exp(-0.03 * T)
    assert (-raw_div_rho / fut_div_rho_ana) == pytest.approx(
        -(NOTIONAL / INITIAL) * D_pay / M, rel=1e-12
    )

    pf_tv = EquityPortfolio(
        portfolio_name="SwapFutHedge",
        pricing_environments={"IDX": env},
        trade_value=True,
    )
    pf_tv.add_swap_position(product=trs, quantity=1.0)
    pf_tv.add_position(
        product=fut,
        quantity=-raw_div_rho / fut_div_rho_num,
        entry_price=d1.price(fut, env),
        underlying="IDX",
        engine=d1,
    )
    net_tv = pf_tv.get_portfolio_greeks(calc)
    assert net_tv["dividend_rho"] == pytest.approx(0.0, abs=1e-9)

    # When r=0, q=0, payment_lag=0: D_pay == 1 and exp((r-q)T) == 1, so
    # -(N / S_0) / M futures contracts cancel delta exactly and dividend_rho up to
    # the trade-mode one-sided bump truncation (O(div_bump * T) ~ 2.5e-5 relative).
    env_zero = PricingEnvironment(
        spot_quote=SpotQuote(spot=VAL_SPOT, asset_name="IDX"),
        vol_surface=None,
        rate_curve=FlatRateCurve(rate=0.0),
        div_yield=FlatDividendYield(0.0),
        valuation_date=val_dt,
    )
    qty_zero = -(NOTIONAL / INITIAL) / M
    assert valuator.dividend_rho(env_zero) + qty_zero * d1.calculate_greeks(
        fut, env_zero
    )["dividend_rho"] == pytest.approx(0.0, abs=1e-9)

    pf_zero = EquityPortfolio(
        portfolio_name="ZeroRateHedge",
        pricing_environments={"IDX": env_zero},
        trade_value=True,
    )
    pf_zero.add_swap_position(product=trs, quantity=1.0)
    pf_zero.add_position(
        product=fut,
        quantity=qty_zero,
        entry_price=d1.price(fut, env_zero),
        underlying="IDX",
        engine=d1,
    )
    net_zero = pf_zero.get_portfolio_greeks(calc)
    assert net_zero["delta"] == pytest.approx(0.0, abs=1e-6)
    assert abs(net_zero["dividend_rho"]) < 1e-4 * abs(valuator.dividend_rho(env_zero))

    # Product mode (trade_value=False) preserves exact legacy PRODUCT_AGGREGATE_KEYS
    pf_prod = EquityPortfolio(
        portfolio_name="ProdMode",
        pricing_environments={"IDX": env},
        trade_value=False,
    )
    pf_prod.add_swap_position(product=trs, quantity=1.0)
    assert list(pf_prod.get_portfolio_greeks(calc)) == list(
        shared_valuation.PRODUCT_AGGREGATE_KEYS
    )

    # ParametricVaREngine includes TRS dividend_rho / 0.01 in div_yield_shift
    var_cfg = VaRConfig(
        var_method=VaRMethod.PARAMETRIC,
        lookback_days=30,
        confidence_level=0.95,
        equity_factors=EquityRiskFactorConfig(include_div_yield=True),
    )
    sens = ParametricVaREngine(var_cfg)._compute_equity_sensitivities(pf_prod)
    assert sens["div_yield_shift"] == pytest.approx(raw_div_rho / 0.01, rel=1e-12)


# --------------------------------------------------------------------------- #
# 7. Input validation
# --------------------------------------------------------------------------- #
def test_dividend_rho_validation_guards():
    trs = _make_trs(direction=1)
    valuator = TRSValuationEngine(trs.params)

    # Non-positive spot
    env_bad_spot = PricingEnvironment(
        spot_quote=SpotQuote(spot=1.0, asset_name="IDX"),
        vol_surface=None,
        rate_curve=FlatRateCurve(rate=0.03),
        valuation_date=datetime(2026, 3, 2),
    )
    env_bad_spot.spot_quote.spot = 0.0
    with pytest.raises(ValidationError, match="spot"):
        valuator.dividend_rho(env_bad_spot)

    env_ok = PricingEnvironment(
        spot_quote=SpotQuote(spot=VAL_SPOT, asset_name="IDX"),
        vol_surface=None,
        rate_curve=FlatRateCurve(rate=0.03),
        valuation_date=datetime(2026, 3, 2),
    )

    # Non-positive initial price
    bad_s0 = TRSParams(
        contract_id="BAD_S0",
        asset=AssetParams("IDX", 0.0, _price_path()),
        fix_leg=trs.params.fix_leg,
        float_leg=trs.params.float_leg,
        pricing=trs.params.pricing,
    )
    with pytest.raises(ValidationError, match="asset_initial_price"):
        TRSValuationEngine(bad_s0).dividend_rho(env_ok)

    # Negative payment_lag
    bad_lag_float = FloatLegParams(
        notional=NOTIONAL,
        initial_notional=NOTIONAL,
        start_date=START,
        end_date=END,
        payment_lag=-1,
        payment_calendar=trs.params.float_leg.payment_calendar,
        direction=1,
        dividend_deliver_ratio=0.0,
    )
    bad_lag_params = TRSParams(
        contract_id="BAD_LAG",
        asset=trs.params.asset,
        fix_leg=trs.params.fix_leg,
        float_leg=bad_lag_float,
        pricing=trs.params.pricing,
    )
    with pytest.raises(ValidationError, match="payment_lag"):
        TRSValuationEngine(bad_lag_params).dividend_rho(env_ok)

    # Positive payment_lag with no calendar anywhere
    no_cal_fix = FixLegParams(
        rate=0.04,
        notional=NOTIONAL,
        initial_notional=NOTIONAL,
        start_date=START,
        end_date=END,
        payment_calendar=None,
        direction=-1,
    )
    no_cal_float = FloatLegParams(
        notional=NOTIONAL,
        initial_notional=NOTIONAL,
        start_date=START,
        end_date=END,
        payment_lag=2,
        payment_calendar=None,
        direction=1,
        dividend_deliver_ratio=0.0,
    )
    no_cal_params = TRSParams(
        contract_id="NO_CAL",
        asset=trs.params.asset,
        fix_leg=no_cal_fix,
        float_leg=no_cal_float,
        pricing=trs.params.pricing,
    )
    with pytest.raises(ValidationError, match="payment_calendar"):
        TRSValuationEngine(no_cal_params).dividend_rho(env_ok)


# --------------------------------------------------------------------------- #
# 8. Dividend delivery: total-return default, partial delivery, validation
# --------------------------------------------------------------------------- #
def _flat_env(q: float) -> PricingEnvironment:
    return PricingEnvironment(
        spot_quote=SpotQuote(spot=VAL_SPOT, asset_name="IDX"),
        vol_surface=None,
        rate_curve=FlatRateCurve(rate=0.035),
        div_yield=FlatDividendYield(q),
        valuation_date=datetime(2026, 3, 2),
    )


def test_product_default_is_total_return():
    assert FloatLegParams().dividend_deliver_ratio == 1.0


@pytest.mark.parametrize("direction", [1, -1])
def test_total_return_default_and_partial_delivery(direction):
    env = _flat_env(0.025)
    price_return = TRSValuationEngine(_make_trs(direction=direction).params).dividend_rho(env)
    assert price_return != 0.0

    total_return = _make_trs(direction=direction, dividend_deliver_ratio=1.0)
    got = TRSValuationEngine(total_return.params).dividend_rho(env)
    assert got == 0.0 and math.copysign(1.0, got) == 1.0  # exact +0.0, never -0.0
    assert TRSValuationEngine(total_return.params).greeks(env)["dividend_rho"] == 0.0

    after_tax = _make_trs(direction=direction, dividend_deliver_ratio=0.85)
    assert TRSValuationEngine(after_tax.params).dividend_rho(env) == pytest.approx(
        0.15 * price_return, rel=1e-12
    )


@pytest.mark.parametrize("bad", [-0.1, 1.1, float("nan"), float("inf")])
def test_dividend_deliver_ratio_validation(bad):
    with pytest.raises(ValidationError, match="dividend_deliver_ratio"):
        FloatLegParams(dividend_deliver_ratio=bad)


@pytest.mark.parametrize("ratio", [0.0, 0.85, 1.0])
def test_accounting_pv_is_q_flat_while_desk_rho_is_forward(ratio):
    """Pins the dual measure: mark_to_market (spot MTM + accrual) never moves with q,
    while dividend_rho is the desk's forward view. Neither should be 'fixed' to match the other."""
    valuator = TRSValuationEngine(_make_trs(direction=1, dividend_deliver_ratio=ratio).params)
    assert valuator.mark_to_market(_flat_env(0.035)) == valuator.mark_to_market(_flat_env(0.015))
    T = (datetime(2026, 9, 2) - datetime(2026, 3, 2)).days / 365.0
    F = VAL_SPOT * math.exp((0.035 - 0.025) * T)
    expected = -0.01 * (1.0 - ratio) * (NOTIONAL / INITIAL) * math.exp(-0.035 * T) * F * T
    assert valuator.dividend_rho(_flat_env(0.025)) == pytest.approx(expected, rel=1e-12, abs=0.0)


@pytest.mark.parametrize("ratio", [0.0, 0.85])
def test_multi_asset_trs_passes_the_ratio_to_each_asset_leg(ratio):
    from quantark.asset.equity.product.swap.multi_asset_trs import MultiAssetInfo, MultiAssetTRS

    base = _make_trs(direction=1, dividend_deliver_ratio=ratio).params
    assets = [
        MultiAssetInfo("IDX", INITIAL, base.asset.asset_prices, notional=NOTIONAL, long_or_short=1),
        MultiAssetInfo("IDX2", INITIAL, base.asset.asset_prices, notional=NOTIONAL / 2, long_or_short=-1),
    ]
    basket = MultiAssetTRS(base, assets)
    assert [leg.params.float_leg.dividend_deliver_ratio for leg in basket.single_asset_trs_list] == [ratio, ratio]
