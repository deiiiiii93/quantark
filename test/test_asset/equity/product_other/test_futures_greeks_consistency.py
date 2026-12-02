"""Consistency tests for Equity Futures pricing, contract multiplier, and Greeks.

Covers .ship/2026-12-02-futures-greeks/spec.md AC1-AC4:
- AC1: Product contracts (is_linear, contract_multiplier, get_payoff, maturity validation, time_shift)
- AC2: Theoretical Futures per-contract pricing, 10-key DeltaOneEngine Greeks, GreeksCalculator parity,
       higher-order/clock Greeks, and vol_surface=None safety
- AC3: MTM FuturesCarryRiskMode (IMPLIED_FUTURES_CARRY default vs MARKET_PRICE), T==0 guard,
       market_price=None fallback, constructor validation, model_fingerprint, and engine/calc/position parity
- AC4: Integration with EquityPortfolio, pnlexplain Taylor, and HedgeExecutor
"""

from __future__ import annotations

import math
from datetime import datetime, timedelta

import pytest

from quantark.asset.equity.engine.analytical import BlackScholesEngine, DeltaOneEngine
from quantark.asset.equity.product.deltaone import Futures, SpotInstrument
from quantark.asset.equity.product.option import EuropeanVanillaOption
from quantark.asset.equity.riskmeasures import GreeksCalculator
from quantark.asset.equity.riskmeasures.greeks.analytical import BASE_ORDER
from quantark.backtest.equity.hedge_executor import HedgeExecutor
from quantark.backtest.transaction_costs import ZeroCostModel
from quantark.param import (
    ContinuousDividendYield,
    FlatRateCurve,
    FlatVolSurface,
    SpotQuote,
)
from quantark.pnlexplain import ExplainMethod, ValuationSnapshot, explain
from quantark.portfolio import EquityPosition, Portfolio
from quantark.priceenv import PricingEnvironment
from quantark.util.calendar import CalendarType, DayCountConvention, create_calendar
from quantark.util.enum import (
    DeltaOneType,
    FuturesCarryRiskMode,
    GreeksCalculationMode,
    OptionType,
)
from quantark.util.exceptions import ValidationError


VAL_DATE = datetime(2026, 7, 3)


def _env(
    spot: float = 5000.0,
    r: float = 0.03,
    q: float = 0.01,
    vol: float | None = 0.20,
    date: datetime = VAL_DATE,
    calendar=None,
    day_count: DayCountConvention = DayCountConvention.CALENDAR_DAYS,
    bus_days_in_year: int = 252,
) -> PricingEnvironment:
    return PricingEnvironment(
        rate_curve=FlatRateCurve(rate=r),
        valuation_date=date,
        spot_quote=SpotQuote(spot=spot, asset_name="IC"),
        vol_surface=FlatVolSurface(volatility=vol) if vol is not None else None,
        div_yield=ContinuousDividendYield(div_yield=q),
        calendar=calendar,
        day_count_convention=day_count,
        bus_days_in_year=bus_days_in_year,
    )


# ---------------------------------------------------------------------------
# AC1: Product contracts & aging
# ---------------------------------------------------------------------------


def test_ac1_is_linear_and_multiplier_contracts():
    fut = Futures(underlying="IC", multiplier=200.0, maturity=0.5)
    spot = SpotInstrument(underlying="IC", deltaone_type=DeltaOneType.STOCK)

    assert fut.is_linear is False
    assert spot.is_linear is True
    assert fut.contract_multiplier == 200.0
    assert fut.get_payoff(5000.0) == pytest.approx(5000.0 * 200.0)

    env = _env(spot=5000.0)
    pos = EquityPosition(
        product=fut,
        quantity=3.0,
        entry_price=5000.0 * 200.0,
        underlying="IC",
        engine=DeltaOneEngine(),
        entry_timestamp=VAL_DATE,
    )
    assert pos.get_actual_notional(env) == pytest.approx(3.0 * 5000.0 * 200.0)


def test_ac1_maturity_validation_and_expiry():
    with pytest.raises(ValidationError):
        Futures(underlying="IC", maturity=-0.1)

    with pytest.raises(ValidationError):
        Futures(underlying="IC", maturity=0.0, maturity_date=VAL_DATE + timedelta(days=30))

    fut_zero = Futures(underlying="IC", multiplier=200.0, maturity=0.0)
    env = _env()
    assert fut_zero.get_maturity(env) == 0.0

    fut_on_date = Futures(underlying="IC", multiplier=200.0, maturity_date=VAL_DATE)
    assert fut_on_date.get_maturity(env) == 0.0

    fut_past = Futures(
        underlying="IC",
        multiplier=200.0,
        maturity_date=VAL_DATE - timedelta(days=1),
    )
    with pytest.raises(ValidationError):
        fut_past.get_maturity(env)


def test_ac1_time_shift_numeric_and_dated_theta_parity():
    days = 180
    env = _env(spot=5000.0, r=0.03, q=0.01)
    fut_num = Futures(underlying="IC", multiplier=200.0, maturity=days / 365.0, basis=10.0)
    fut_dated = Futures(
        underlying="IC",
        multiplier=200.0,
        maturity_date=VAL_DATE + timedelta(days=days),
        basis=10.0,
    )
    calc = GreeksCalculator()
    eng = DeltaOneEngine()

    g_num = calc.calculate(fut_num, env, eng, greeks=["theta_1d", "delta", "rho", "dividend_rho"])
    g_dated = calc.calculate(fut_dated, env, eng, greeks=["theta_1d", "delta", "rho", "dividend_rho"])

    assert g_num["theta_1d"] != 0.0
    assert g_num["theta_1d"] == pytest.approx(g_dated["theta_1d"], rel=1e-12)
    assert g_num["delta"] == pytest.approx(g_dated["delta"], rel=1e-12)
    assert g_num["rho"] == pytest.approx(g_dated["rho"], rel=1e-12)
    assert g_num["dividend_rho"] == pytest.approx(g_dated["dividend_rho"], rel=1e-12)

    # time_shift snapping near zero
    fut_tiny = Futures(underlying="IC", multiplier=1.0, maturity=1.0 / 365.0)
    fut_tiny.time_shift(1.0 / 365.0, VAL_DATE + timedelta(days=1), env)
    assert fut_tiny.maturity == 0.0


# ---------------------------------------------------------------------------
# AC2: Theoretical Futures per-contract pricing & Greeks parity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("basis", [0.0, 15.0])
def test_ac2_theoretical_pricing_and_engine_greeks(basis):
    S, r, q, T, M, lam = 5000.0, 0.03, 0.01, 0.5, 200.0, 2.0
    env = _env(spot=S, r=r, q=q)
    fut = Futures(
        underlying="IC",
        multiplier=M,
        maturity=T,
        basis=basis,
        basis_decay_rate=lam,
    )
    eng = DeltaOneEngine()
    E = math.exp((r - q) * T)
    B = basis * math.exp(-lam * T)

    price = eng.price(fut, env)
    assert price == pytest.approx(fut.get_theoretical_price(S, r, q, T), rel=1e-15)
    assert price == pytest.approx(M * (S * E + B), rel=1e-15)

    g = eng.calculate_greeks(fut, env)
    assert tuple(g.keys()) == BASE_ORDER
    assert g["price"] == pytest.approx(price, rel=1e-15)
    assert g["delta"] == pytest.approx(M * E, rel=1e-15)
    assert g["gamma"] == 0.0
    assert g["vega"] == 0.0
    assert g["rho"] == pytest.approx(0.01 * M * S * T * E, rel=1e-15)
    assert g["dividend_rho"] == pytest.approx(-0.01 * M * S * T * E, rel=1e-15)
    assert g["r_theta"] == pytest.approx(-M * r * S * E / 365.0, rel=1e-15)
    assert g["q_theta"] == pytest.approx(M * q * S * E / 365.0, rel=1e-15)
    assert g["convexity_theta"] == pytest.approx(M * basis * lam * math.exp(-lam * T) / 365.0, rel=1e-15)
    assert g["theta"] == pytest.approx(g["convexity_theta"] + g["r_theta"] + g["q_theta"], rel=1e-15)
    if basis == 0.0:
        assert g["theta"] < 0.0


def test_ac2_theoretical_at_expiry():
    S, M = 5000.0, 200.0
    env = _env(spot=S)
    fut = Futures(underlying="IC", multiplier=M, maturity=0.0)
    eng = DeltaOneEngine()
    g = eng.calculate_greeks(fut, env)
    assert tuple(g.keys()) == BASE_ORDER
    assert g["price"] == pytest.approx(M * S)
    assert g["delta"] == pytest.approx(M)
    for k in BASE_ORDER[2:]:
        assert g[k] == 0.0


@pytest.mark.parametrize(
    "mode",
    [
        GreeksCalculationMode.BUMP,
        GreeksCalculationMode.AUTO,
        GreeksCalculationMode.ENGINE,
    ],
)
def test_ac2_engine_vs_calculator_parity(mode):
    S, r, q, T, M = 5000.0, 0.03, 0.01, 0.5, 200.0
    env = _env(spot=S, r=r, q=q)
    fut = Futures(underlying="IC", multiplier=M, maturity=T, basis=8.0, basis_decay_rate=1.5)
    eng = DeltaOneEngine()

    g_eng = eng.calculate_greeks(fut, env)
    g_calc = GreeksCalculator(greeks_mode=mode).calculate(fut, env, eng)

    assert g_calc["price"] == pytest.approx(g_eng["price"], rel=1e-12)
    assert g_calc["delta"] == pytest.approx(g_eng["delta"], rel=1e-10)
    assert g_calc["gamma"] == pytest.approx(0.0, abs=1e-8)
    assert g_calc["vega"] == 0.0
    assert g_calc["rho"] == pytest.approx(g_eng["rho"], rel=1e-3)
    assert g_calc["dividend_rho"] == pytest.approx(g_eng["dividend_rho"], rel=1e-3)
    assert g_calc["theta"] == pytest.approx(g_eng["theta"], rel=1e-3)
    assert g_calc["r_theta"] == pytest.approx(g_eng["r_theta"], rel=1e-3)
    assert g_calc["q_theta"] == pytest.approx(g_eng["q_theta"], rel=1e-3)
    assert g_calc["convexity_theta"] == pytest.approx(g_eng["convexity_theta"], rel=1e-2)


def test_ac2_higher_order_clock_and_vol_free_safety():
    S, r, q, T, M = 5000.0, 0.03, 0.01, 0.5, 200.0
    E = math.exp((r - q) * T)
    cal = create_calendar(CalendarType.CHINA_SSE)
    env_no_vol = _env(spot=S, r=r, q=q, vol=None, calendar=cal)
    fut = Futures(underlying="IC", multiplier=M, maturity=T)
    eng = DeltaOneEngine()
    calc = GreeksCalculator()

    all_greeks = [
        "price", "delta", "gamma", "vega", "theta_1d", "theta_1td",
        "rho", "dividend_rho", "delta_q", "dividend_volga",
        "charm_1d", "charm_1td", "color_1d", "speed", "zomma",
        "vanna", "volga", "vega_theta_1d", "gamma_theta_1d",
        "convexity_theta", "r_theta", "q_theta",
    ]
    g = calc.calculate(fut, env_no_vol, eng, greeks=all_greeks)

    assert g["delta_q"] == pytest.approx(-M * T * E, rel=1e-4)
    assert g["dividend_volga"] == pytest.approx(M * S * T**2 * E, rel=1e-3)
    assert g["charm_1d"] == pytest.approx(-M * (r - q) * E / 365.0, rel=1e-3)
    # 2026-07-03 is a Friday; next SSE trading day is Monday 2026-07-06 (3 calendar days)
    assert g["charm_1td"] == pytest.approx(-M * (r - q) * E * (3.0 / 365.0), rel=1e-3)
    for zero_key in ("vega", "volga", "vanna", "zomma", "vega_theta_1d", "gamma_theta_1d"):
        assert g[zero_key] == 0.0
    assert g["speed"] == pytest.approx(0.0, abs=1e-10)
    assert g["color_1d"] == pytest.approx(0.0, abs=1e-10)


# ---------------------------------------------------------------------------
# AC3: MTM FuturesCarryRiskMode & parity
# ---------------------------------------------------------------------------


def test_ac3_mtm_implied_and_market_price_modes():
    S, r, q, T, M, F_mkt = 5000.0, 0.03, 0.01, 0.5, 200.0, 5100.0
    env = _env(spot=S, r=r, q=q)
    fut = Futures(underlying="IC", multiplier=M, maturity=T, market_price=F_mkt)
    calc = GreeksCalculator()

    # Default use_market_price=True -> IMPLIED_FUTURES_CARRY
    eng_impl = DeltaOneEngine(use_market_price=True)
    assert eng_impl.carry_risk_mode is FuturesCarryRiskMode.IMPLIED_FUTURES_CARRY
    assert eng_impl.price(fut, env) == pytest.approx(M * F_mkt)

    g_eng = eng_impl.calculate_greeks(fut, env)
    g_calc = calc.calculate(fut, env, eng_impl)
    pos = EquityPosition(
        product=fut,
        quantity=2.0,
        entry_price=M * F_mkt,
        underlying="IC",
        engine=eng_impl,
        entry_timestamp=VAL_DATE,
    )
    g_pos = pos.get_greeks(env, calc)

    expected_div_rho = -0.01 * M * T * F_mkt
    assert tuple(g_eng.keys()) == BASE_ORDER
    assert g_eng["price"] == pytest.approx(M * F_mkt)
    assert g_eng["delta"] == pytest.approx(M)
    assert g_eng["dividend_rho"] == pytest.approx(expected_div_rho)
    for k in ("gamma", "vega", "theta", "convexity_theta", "r_theta", "q_theta", "rho"):
        assert g_eng[k] == 0.0
    assert g_calc == g_eng
    assert g_pos["delta"] == pytest.approx(2.0 * M)
    assert g_pos["dividend_rho"] == pytest.approx(2.0 * expected_div_rho)
    assert g_pos["market_value"] == pytest.approx(2.0 * M * F_mkt)

    # Explicit MARKET_PRICE mode -> dividend_rho == 0.0
    eng_mkt = DeltaOneEngine(
        use_market_price=True, carry_risk_mode=FuturesCarryRiskMode.MARKET_PRICE
    )
    g_mkt_eng = eng_mkt.calculate_greeks(fut, env)
    g_mkt_calc = calc.calculate(fut, env, eng_mkt)
    pos_mkt = EquityPosition(
        product=fut,
        quantity=2.0,
        entry_price=M * F_mkt,
        underlying="IC",
        engine=eng_mkt,
        entry_timestamp=VAL_DATE,
    )
    g_mkt_pos = pos_mkt.get_greeks(env, calc)

    assert g_mkt_eng["delta"] == pytest.approx(M)
    assert g_mkt_eng["dividend_rho"] == 0.0
    assert g_mkt_calc == g_mkt_eng
    assert g_mkt_pos["delta"] == pytest.approx(2.0 * M)
    assert g_mkt_pos["dividend_rho"] == 0.0

    # Higher-order requests on MTM Futures return 0.0 cleanly
    g_ext = calc.calculate(
        fut, env, eng_impl, greeks=["delta", "dividend_rho", "vanna", "charm_1d", "delta_q"]
    )
    assert g_ext["delta"] == pytest.approx(M)
    assert g_ext["dividend_rho"] == pytest.approx(expected_div_rho)
    assert g_ext["vanna"] == 0.0
    assert g_ext["charm_1d"] == 0.0
    assert g_ext["delta_q"] == 0.0


def test_ac3_mtm_edge_cases_validation_and_fingerprint():
    env = _env(spot=5000.0, r=0.03, q=0.01)

    # T == 0.0 guard (no ZeroDivisionError)
    fut_exp = Futures(underlying="IC", multiplier=200.0, maturity=0.0, market_price=5000.0)
    eng_mtm = DeltaOneEngine(use_market_price=True)
    g_exp = eng_mtm.calculate_greeks(fut_exp, env)
    assert g_exp["delta"] == pytest.approx(200.0)
    assert g_exp["dividend_rho"] == 0.0

    # market_price is None -> falls back cleanly to theoretical
    fut_no_mkt = Futures(underlying="IC", multiplier=200.0, maturity=0.5)
    eng_theo = DeltaOneEngine(use_market_price=False)
    assert eng_mtm.price(fut_no_mkt, env) == pytest.approx(eng_theo.price(fut_no_mkt, env))
    assert eng_mtm.calculate_greeks(fut_no_mkt, env) == eng_theo.calculate_greeks(fut_no_mkt, env)

    # Constructor validation
    with pytest.raises(ValidationError):
        DeltaOneEngine(
            use_market_price=True,
            carry_risk_mode=FuturesCarryRiskMode.THEORETICAL_CARRY,
        )
    with pytest.raises(ValidationError):
        DeltaOneEngine(
            use_market_price=False,
            carry_risk_mode=FuturesCarryRiskMode.MARKET_PRICE,
        )
    with pytest.raises(ValidationError):
        DeltaOneEngine(
            use_market_price=False,
            carry_risk_mode=FuturesCarryRiskMode.IMPLIED_FUTURES_CARRY,
        )
    with pytest.raises(ValidationError):
        DeltaOneEngine(use_market_price=True, carry_risk_mode="market_price")  # type: ignore[arg-type]

    # model_fingerprint distinguishes carry_risk_mode
    fp_impl = DeltaOneEngine(
        use_market_price=True, carry_risk_mode=FuturesCarryRiskMode.IMPLIED_FUTURES_CARRY
    ).model_fingerprint()
    fp_mkt = DeltaOneEngine(
        use_market_price=True, carry_risk_mode=FuturesCarryRiskMode.MARKET_PRICE
    ).model_fingerprint()
    assert fp_impl != fp_mkt


# ---------------------------------------------------------------------------
# AC4: Portfolio, PnL explain, and HedgeExecutor integration
# ---------------------------------------------------------------------------


def test_ac4_portfolio_option_plus_futures_offsets_delta_and_rhoq():
    env = _env(spot=5000.0, r=0.03, q=0.01, vol=0.20)
    opt = EuropeanVanillaOption(
        strike=5000.0, option_type=OptionType.CALL, maturity=0.5, contract_multiplier=100.0
    )
    fut = Futures(underlying="IC", multiplier=200.0, maturity=0.5)
    bs = BlackScholesEngine()
    d1 = DeltaOneEngine()
    calc = GreeksCalculator()

    opt_g = calc.calculate(opt, env, bs)
    opt_g_num = calc.calculate(opt, env, bs, method="numerical")
    fut_g = calc.calculate(fut, env, d1)

    # 1. Product mode (analytical option delta vs futures delta)
    hedge_contracts = -opt_g["delta"] / fut_g["delta"]
    port_prod = Portfolio(portfolio_name="hedge_prod", pricing_environments={"IC": env})
    port_prod.add_position(
        product=opt, quantity=1.0, entry_price=bs.price(opt, env), underlying="IC", engine=bs
    )
    port_prod.add_position(
        product=fut,
        quantity=hedge_contracts,
        entry_price=d1.price(fut, env),
        underlying="IC",
        engine=d1,
    )
    net_prod = port_prod.get_portfolio_greeks(greeks_calculator=calc)
    assert net_prod["delta"] == pytest.approx(0.0, abs=1e-9)
    summed_div_rho = sum(
        p.get_greeks(env, calc)["dividend_rho"] for p in port_prod.positions.values()
    )
    assert abs(summed_div_rho) < abs(opt_g["dividend_rho"])

    # 2. Trade-value mode (numerical option delta vs futures delta; aggregates dividend_rho)
    hedge_contracts_num = -opt_g_num["delta"] / fut_g["delta"]
    port_tv = Portfolio(
        portfolio_name="hedge_tv",
        pricing_environments={"IC": env},
        trade_value=True,
    )
    port_tv.add_position(
        product=opt, quantity=1.0, entry_price=bs.price(opt, env), underlying="IC", engine=bs
    )
    port_tv.add_position(
        product=fut,
        quantity=hedge_contracts_num,
        entry_price=d1.price(fut, env),
        underlying="IC",
        engine=d1,
    )
    net_tv = port_tv.get_portfolio_greeks(greeks_calculator=calc)
    assert net_tv["delta"] == pytest.approx(0.0, abs=1e-9)
    assert abs(net_tv["dividend_rho"]) < abs(opt_g_num["dividend_rho"])


def test_ac4_pnlexplain_taylor_explains_futures_carry_moves():
    t0 = datetime(2026, 6, 26)
    t1 = datetime(2026, 6, 29)
    e0 = _env(spot=5000.0, r=0.03, q=0.01, vol=0.20, date=t0)
    e1 = _env(spot=5050.0, r=0.035, q=0.015, vol=0.25, date=t1)
    p0 = Futures(underlying="IC", multiplier=300.0, maturity=0.5)
    p1 = Futures(underlying="IC", multiplier=300.0, maturity=0.5 - 3.0 / 365.0)
    eng = DeltaOneEngine()

    res = explain(
        ValuationSnapshot(p0, eng, e0, date=t0),
        ValuationSnapshot(p1, eng, e1, date=t1),
    )
    by_taylor = res.by_factor(ExplainMethod.TAYLOR)
    by_wf = res.by_factor(ExplainMethod.WATERFALL)

    assert by_taylor["spot"] == pytest.approx(by_wf["spot"], rel=1e-2)
    assert by_taylor["rate"] != 0.0
    assert by_taylor["dividend"] != 0.0
    assert by_taylor["rate"] == pytest.approx(by_wf["rate"], rel=5e-2)
    assert by_taylor["dividend"] == pytest.approx(by_wf["dividend"], rel=5e-2)
    # Unexplained residual should be tiny (O(move^2)), not the whole rate/div/carry PnL
    assert abs(res.unexplained) < 0.01 * abs(res.total_pnl)


def test_ac4_hedge_executor_futures_uses_engine_price():
    env = _env(spot=5000.0, r=0.03, q=0.01)
    port = Portfolio(portfolio_name="exec", pricing_environments={"IC": env})
    executor = HedgeExecutor(
        portfolio=port,
        transaction_cost_model=ZeroCostModel(),
        hedge_instrument_type="futures",
        futures_maturity=0.25,
        futures_multiplier=200.0,
    )
    eng = DeltaOneEngine()
    expected_fut = Futures(underlying="IC", multiplier=200.0, maturity=0.25)
    expected_open_px = eng.price(expected_fut, env)

    rec_open = executor.execute_hedge(
        underlying="IC", hedge_size=3.0, pricing_env=env, current_time=VAL_DATE
    )
    assert rec_open.price == pytest.approx(expected_open_px)
    # Zero phantom unrealized PnL right after entry
    assert port.get_portfolio_pnl() == pytest.approx(0.0, abs=1e-10)

    # Spot moves up -> close realizes exact (close_px - open_px) * 3
    env2 = _env(spot=5100.0, r=0.03, q=0.01)
    port.pricing_environments["IC"] = env2
    expected_close_px = eng.price(expected_fut, env2)
    rec_close = executor.close_hedge_position(
        underlying="IC", pricing_env=env2, current_time=VAL_DATE
    )
    assert rec_close is not None
    assert rec_close.price == pytest.approx(expected_close_px)
    assert executor.realized_pnl == pytest.approx(
        (expected_close_px - expected_open_px) * 3.0, rel=1e-12
    )
