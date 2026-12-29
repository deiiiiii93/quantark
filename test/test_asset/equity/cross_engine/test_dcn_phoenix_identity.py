"""One contract booked as a DCN and as a Phoenix prices the same through both engine families.

The two products differ in general: a DCN's fixed coupon stops once the note has knocked in, and its knock-out coupon
REPLACES the date's fixed coupon where a Phoenix adds its knock-out amount to it. The second difference is a rate
(``as_phoenix`` subtracts it); the first vanishes when the knock-in is out of reach, when the coupon is zero, and when
a zero-coupon note is already knocked in. On those contracts the families share no payoff code, so agreement checks
schedules, accruals, payment dates, same-date ordering and discounting on both sides.

- flat volatility: Phoenix QUAD V2 = DCN QUAD V2 (which ``engine_quad/test_dcn_quad_v2.py`` holds to the contract's
  exact recursion); both PDEs within their grid error;
- Monte Carlo payoffs: both kernels on the same paths, path by path;
- local volatility and Heston Monte Carlo: both families draw the same Sobol points and step the same scheme, so the
  prices are equal to round-off; the PDE pairs agree within their grid error. Heston ADI needs four steps a day here:
  at one a day the two solvers sit 1-2 bp either side of the converged value.
"""
from datetime import datetime

import numpy as np
import pytest

from dcn_fixtures import SAMPLE_DCN_A, SAMPLE_DCN_B, SSE, make_dcn
from pde_routes.cases import dcn_skew_surface
from quantark.asset.equity.engine.mc import PhoenixMCEngine
from quantark.asset.equity.engine.mc.dcn_payoff import compute_dcn_cashflows
from quantark.asset.equity.engine.mc.dcn_vol_mc_engines import HestonDCNMCEngine, LocalVolDCNMCEngine
from quantark.asset.equity.engine.mc.phoenix_vol_mc_engines import HestonPhoenixMCEngine, LocalVolPhoenixMCEngine
from quantark.asset.equity.engine.pde import DCNPDEEngine, PhoenixPDESolver
from quantark.asset.equity.engine.pde.dcn_vol_pde_solvers import HestonDCNPDESolver, LocalVolDCNPDEEngine
from quantark.asset.equity.engine.pde.phoenix_vol_pde_solvers import HestonPhoenixPDESolver, LocalVolPhoenixPDESolver
from quantark.asset.equity.engine.quad import DCNQuadEngineV2, PhoenixQuadEngineV2
from quantark.asset.equity.param import MCParams
from quantark.asset.equity.product.option.dcn_grid import build_dcn_grid_context
from quantark.asset.equity.product.option.observation_schedule import ObservationRecord, ObservationSchedule
from quantark.asset.equity.product.option.phoenix_config import CouponBarrierConfig
from quantark.asset.equity.product.option.phoenix_option import PhoenixOption
from quantark.asset.equity.product.option.snowball_config import AccrualConfig, BarrierConfig, PayoffConfig
from quantark.param import FlatDividendYield, FlatRateCurve, FlatVolSurface, SpotQuote
from quantark.priceenv import CurveQuotingBasis, PricingEnvironment
from quantark.util.calendar import DayCountConvention
from quantark.util.enum import CouponPayType, ObservationType
from quantark.util.enum.engine_enums import HestonMCScheme, MonteCarloMethod
from quantark.volmodels.heston import HestonParams

HESTON = HestonParams(v0=0.04, kappa=2.0, theta=0.04, sigma=0.3, rho=-0.5)
#: a six-month note with near barriers: every leg carries value, on a quarter of the dates
SHORT = dict(SAMPLE_DCN_A, maturity_date=datetime(2023, 7, 3), tenor_months=6, lock_months=1, ko_lock_months=3,
             settlement_date=datetime(2023, 7, 5), coupon_barrier_ratio=0.95, ko_barrier_ratio=1.03,
             ki_barrier_ratio=0.85, ki_put_strike_ratio=1.0, coupon_rate=0.10, ko_coupon_rate=0.12)
#: the terms on which a DCN is a Phoenix
SAME = {
    "no_reachable_knock_in": dict(ki_barrier_ratio=0.05),
    "zero_coupon": dict(coupon_rate=0.0),
    "carried_knock_in_zero_coupon": dict(coupon_rate=0.0, knocked_in_at_valuation=True),
}
OUT_OF_REACH = 10.0              # x S0: the level of a record without a knock-out (or without a coupon)
PATHS, SEED = 1 << 12, 11


def env_at(spot, day_count=DayCountConvention.ACT_365):
    kw = {}
    if day_count is DayCountConvention.BUSINESS_DAYS:
        kw = dict(calendar=SSE, bus_days_in_year=244, rate_curve_quoting=CurveQuotingBasis.TRADING_YEAR,
                  div_yield_quoting=CurveQuotingBasis.TRADING_YEAR)
    return PricingEnvironment(
        spot_quote=SpotQuote(spot=spot), vol_surface=FlatVolSurface(volatility=0.184),
        rate_curve=FlatRateCurve(rate=0.0356), div_yield=FlatDividendYield(div_yield=0.05),
        valuation_date=datetime(2023, 1, 3), day_count_convention=day_count, **kw)


def as_phoenix(dcn):
    """The dated Phoenix with ``dcn``'s cash flows on every path of the ``SAME`` terms."""
    pay, s0 = dcn.payment_dates(), dcn.initial_price
    per_period = dcn.participation * dcn.accrual_per_period
    records, ko_levels, ko_rates, coupon_levels = [], [], [], []
    for row, coupon_paid, ko_paid in zip(dcn.schedule.monthly, pay.coupon_payment_dates, pay.ko_payment_dates):
        assert coupon_paid == ko_paid and len(row.month_indices) == 1      # one settlement, one period per record
        level = dcn.ko_barrier if row.is_ko_obs else OUT_OF_REACH * s0
        rate = per_period * (dcn.ko_coupon_rate - (dcn.coupon_rate if row.is_coupon_obs else 0.0))
        ko_levels.append(level)
        ko_rates.append(rate)
        coupon_levels.append(dcn.coupon_barrier if row.is_coupon_obs else OUT_OF_REACH * s0)
        records.append(ObservationRecord(observation_date=row.observation_date, settlement_date=ko_paid,
                                         barrier=level, return_rate=rate, is_rate_annualized=False))
    knock_in = [ObservationRecord(observation_date=d, barrier=dcn.ki_barrier) for d in dcn.schedule.daily_ki_dates]
    return PhoenixOption(
        initial_price=s0, strike=dcn.k_loss, contract_multiplier=dcn.notional / s0,
        initial_date=dcn.schedule.spec.initial_date, exercise_date=dcn.schedule.monthly[-1].observation_date,
        settlement_date=pay.loss_payment_date,
        barrier_config=BarrierConfig(
            ko_barrier=ko_levels, ko_rate=ko_rates, ko_observation_schedule=ObservationSchedule(records=records),
            ki_barrier=dcn.ki_barrier, ki_observation_type=ObservationType.DISCRETE,
            ki_observation_schedule=ObservationSchedule(records=knock_in)),
        coupon_config=CouponBarrierConfig(
            coupon_barrier=coupon_levels, coupon_rate=per_period * dcn.coupon_rate,
            coupon_pay_type=CouponPayType.INSTANT, memory_coupon=False),
        accrual_config=AccrualConfig(is_annualized=False, is_annualized_ko=False, is_annualized_coupon=False,
                                     is_annualized_rebate=False),
        payoff_config=PayoffConfig(rebate_rate=0.0, include_principal=False, participation_rate=dcn.participation),
        knocked_in_at_valuation=dcn.knocked_in_at_valuation)


def pair(contract, terms):
    dcn = make_dcn(contract, **SAME[terms])
    return dcn, as_phoenix(dcn), 1e4 / dcn.notional


# --- flat volatility ----------------------------------------------------------------------------------------------

@pytest.mark.parametrize("day_count", [DayCountConvention.ACT_365, DayCountConvention.BUSINESS_DAYS],
                         ids=["calendar", "trading"])
@pytest.mark.parametrize("terms", list(SAME))
@pytest.mark.parametrize("contract", [SAMPLE_DCN_A, SAMPLE_DCN_B], ids=["A", "B"])
def test_quadrature_prices_and_greeks_are_one_value(contract, terms, day_count):
    dcn, phoenix, bp = pair(contract, terms)
    for moneyness in (0.85, 1.0, 1.08):
        env = env_at(moneyness * dcn.initial_price, day_count)
        a = DCNQuadEngineV2().calculate_point_greeks(dcn, env)
        b = PhoenixQuadEngineV2().calculate_point_greeks(phoenix, env)
        move = 0.01 * env.spot
        assert abs(a["price"] - b["price"]) * bp <= 1e-6, moneyness
        # per 1 % move. The Phoenix keeps today's knock-in test as an event at t = 0, so its Greeks read a grid
        # function there (measured 2e-6 bp in gamma); the DCN decides today's row first and reads the Gaussian integral
        assert abs(a["delta"] - b["delta"]) * move * bp <= 1e-5, moneyness
        assert abs(a["gamma"] - b["gamma"]) * move ** 2 * bp <= 1e-5, moneyness


@pytest.mark.parametrize("terms", list(SAME))
def test_pde_pair_within_grid_error(terms):
    dcn, phoenix, bp = pair(SAMPLE_DCN_B, terms)
    env = env_at(dcn.initial_price)
    exact = DCNQuadEngineV2().price(dcn, env)
    assert abs(DCNPDEEngine().price(dcn, env) - exact) * bp <= 0.3          # measured 0.08
    assert abs(PhoenixPDESolver().price(phoenix, env) - exact) * bp <= 0.3  # measured 0.19


def test_a_reachable_knock_in_separates_the_products():
    """The mapping is not an identity in general: the Phoenix keeps paying coupons after a knock-in."""
    dcn = make_dcn(SAMPLE_DCN_A)
    env = env_at(dcn.initial_price)
    gap = PhoenixQuadEngineV2().price(as_phoenix(dcn), env) - DCNQuadEngineV2().price(dcn, env)
    assert gap * 1e4 / dcn.notional == pytest.approx(37.924, abs=0.01)


# --- Monte Carlo --------------------------------------------------------------------------------------------------

class _BothKernels(PhoenixMCEngine):
    """Keeps, per path, the Phoenix kernel's present value and the DCN kernel's on the same paths."""

    def _compute_payoffs(self, product, pricing_env, paths, all_times, *args, **kwargs):
        out = super()._compute_payoffs(product, pricing_env, paths, all_times, *args, **kwargs)
        ctx = build_dcn_grid_context(self.dcn, pricing_env)
        np.testing.assert_allclose(np.r_[0.0, all_times], ctx.times, rtol=0, atol=1e-12)
        self.phoenix_pv = out[0] * self._df(out[1]) + out[5]
        self.dcn_pv = self.dcn.direction_sign * compute_dcn_cashflows(
            paths, self.dcn, ctx, lambda t: float(self._df(np.array([t]))[0])).total_pv
        return out


@pytest.mark.parametrize("terms", list(SAME))
def test_payoff_kernels_agree_on_every_path(terms):
    dcn, phoenix, bp = pair(SAMPLE_DCN_B, terms)
    engine = _BothKernels(params=MCParams(num_paths=PATHS, seed=SEED))
    engine.dcn = dcn
    engine.price(phoenix, env_at(dcn.initial_price))
    assert np.ptp(engine.dcn_pv) > 0.0
    assert np.max(np.abs(engine.phoenix_pv - engine.dcn_pv)) * bp <= 1e-9


def _dcn_mc(cls, *args, **kw):
    return cls(*args, num_paths=PATHS, seed=SEED, num_workers=1, **kw)


def _phoenix_mc(cls, *args, **kw):
    return cls(*args, params=MCParams(num_paths=PATHS, seed=SEED), method=MonteCarloMethod.QUASI, **kw)


@pytest.mark.parametrize("terms", list(SAME))
def test_local_vol_monte_carlo_pair_is_one_price(terms):
    dcn, phoenix, bp = pair(SAMPLE_DCN_A, terms)
    env, surface = env_at(dcn.initial_price), dcn_skew_surface(dcn.initial_price)
    a = _dcn_mc(LocalVolDCNMCEngine, surface).price(dcn, env)
    b = _phoenix_mc(LocalVolPhoenixMCEngine, local_vol_surface=surface).price(phoenix, env)
    assert abs(a - b) * bp <= 1e-8


@pytest.mark.parametrize("scheme, substeps", [
    (HestonMCScheme.EULERLOG, 1), (HestonMCScheme.QUADEXP, 1), (HestonMCScheme.QUADEXP_M, 1),
    (HestonMCScheme.QUADEXP, 2)], ids=lambda v: getattr(v, "name", v))
@pytest.mark.parametrize("terms", list(SAME))
def test_heston_monte_carlo_pair_is_one_price(terms, scheme, substeps):
    dcn, phoenix, bp = pair(SHORT, terms)
    env, kw = env_at(dcn.initial_price), dict(scheme=scheme, substeps_per_interval=substeps)
    a = _dcn_mc(HestonDCNMCEngine, HESTON, **kw).price(dcn, env)
    b = _phoenix_mc(HestonPhoenixMCEngine, HESTON, **kw).price(phoenix, env)
    assert abs(a - b) * bp <= 1e-8


# --- local-vol and Heston PDE ---------------------------------------------------------------------------------------

@pytest.mark.parametrize("terms", list(SAME))
def test_local_vol_pde_pair_within_grid_error(terms):
    dcn, phoenix, bp = pair(SAMPLE_DCN_A, terms)
    env, surface = env_at(dcn.initial_price), dcn_skew_surface(dcn.initial_price)
    a = LocalVolDCNPDEEngine(local_vol_surface=surface).price(dcn, env)
    b = LocalVolPhoenixPDESolver(local_vol_surface=surface).price(phoenix, env)
    assert abs(a - b) * bp <= 0.15                                          # measured 0.057


@pytest.mark.parametrize("terms", list(SAME))
def test_heston_pde_pair_within_grid_error(terms):
    dcn, phoenix, bp = pair(SHORT, terms)
    env = env_at(dcn.initial_price)
    days = build_dcn_grid_context(dcn, env).times.size - 1
    a = HestonDCNPDESolver(HESTON, n_x=241, n_v=41, substeps_per_interval=4).price(dcn, env)
    b = HestonPhoenixPDESolver(HESTON, n_x=241, n_v=41, n_t=4 * days).price(phoenix, env)
    assert abs(a - b) * bp <= 0.75                                          # measured 0.43, 0.04, 0.20
