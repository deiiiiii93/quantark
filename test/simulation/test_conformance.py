from __future__ import annotations

from datetime import date

import pytest

from quantark.backtest.replay import ReplayProduct
from quantark.backtest.simulation.conformance import OracleReport, run_oracle
from quantark.backtest.simulation.paths.gbm import ConstantVol, GBMPaths
from quantark.backtest.simulation.paths.market_path import DEFAULT_TENOR_GRID, StartState, trading_calendar
from quantark.hedging.strategy.futures_delta_strategy import AutocallableDeltaHedgeStrategy

from .conftest import (RATE, SPOT, VOL, ensemble_config, flat_carry, ladder_pricing, pde_engine_config,
                       short_snowball, surface_pricing)

START = date(2024, 1, 2)


def _paths(n_paths: int = 5, n_days: int = 8, sigma: float = 0.6):
    start = StartState(spot=SPOT, atm_vol=VOL, rate=RATE, carry=flat_carry(DEFAULT_TENOR_GRID))
    gen = GBMPaths(start=start, calendar=trading_calendar(START, n_days), mu=0.0, sigma=sigma,
                   vol_rule=ConstantVol(VOL), carry_schedule=None, rate=RATE,
                   tenor_grid=DEFAULT_TENOR_GRID)
    return gen.generate(n_paths, n_days, seed=11)


@pytest.mark.parametrize("path_index", [0, 1, 2, 3, 4])
def test_every_path_matches_the_replay_engine_exactly(path_index):
    report = run_oracle(ensemble_config(), _paths(), path_index)
    assert isinstance(report, OracleReport)
    assert report.passed, report.summary()
    assert report.exact_columns_match
    assert report.trade_mismatches == 0
    assert report.max_pv_gap == 0.0
    assert report.max_delta_gap == 0.0
    assert report.max_total_pnl_gap == 0.0


def test_a_term_dividend_source_also_matches():
    cfg = ensemble_config(engine_config=pde_engine_config(
        dividend_source="futures_curve", futures_curve_extrapolation="flat_q",
        futures_curve_min_tenor_days=1,
    ))
    report = run_oracle(cfg, _paths(n_paths=2), 1)
    assert report.passed, report.summary()


@pytest.mark.parametrize("extrapolation", ["surface_forward_carry", "surface_long_slope_carry", "surface_slope_only_carry"])
def test_a_surface_carry_tail_matches(extrapolation):
    # The simulation takes the tail past the last listed contract from the
    # path's own carry curve; the replay reads it from market_data's surface
    # history, which the oracle's dataset must therefore carry.
    cfg = ensemble_config(engine_config=pde_engine_config(
        dividend_source="futures_curve", futures_curve_extrapolation=extrapolation,
        futures_curve_min_tenor_days=1,
    ))
    report = run_oracle(cfg, _paths(n_paths=2), 1)
    assert report.passed, report.summary()
    assert report.max_pv_gap == 0.0 and report.max_delta_gap == 0.0


def test_a_traded_initial_price_matches():
    cfg = ensemble_config(products=[
        ReplayProduct(product=short_snowball(), quantity=-1000.0, position_id=1,
                      has_lifecycle=True, initial_price=0.0)
    ])
    report = run_oracle(cfg, _paths(n_paths=2), 0)
    assert report.passed, report.summary()


def test_a_two_product_book_matches():
    cfg = ensemble_config(products=[
        ReplayProduct(product=short_snowball(), quantity=-1000.0, position_id=1, has_lifecycle=True),
        ReplayProduct(product=short_snowball(ko_days=(3, 5)), quantity=-2000.0, position_id=2,
                      has_lifecycle=True),
    ])
    report = run_oracle(cfg, _paths(n_paths=2), 0)
    assert report.passed, report.summary()


def test_a_deliberate_disagreement_is_reported_not_hidden():
    # A different hedge ratio in the simulation must show up as a mismatch.
    cfg = ensemble_config(strategy=AutocallableDeltaHedgeStrategy(
        delta_threshold=0.0, hedge_ratio=0.5, target_delta=0.0))
    report = run_oracle(cfg, _paths(n_paths=1), 0, _replay_strategy=AutocallableDeltaHedgeStrategy(
        delta_threshold=0.0, hedge_ratio=1.0, target_delta=0.0))
    assert not report.passed
    assert report.first_mismatch is not None


def test_the_report_summary_names_the_path_and_the_day_count():
    report = run_oracle(ensemble_config(), _paths(n_paths=1), 0)
    text = report.summary()
    assert "path 0" in text and str(report.days) in text


@pytest.mark.parametrize("pricing, pv_bp, delta_hands", [
    (ladder_pricing(spot_step=0.002), 2.0, 0.5),
    (surface_pricing(vol_step=0.0, q_step=0.0), 50.0, 3.0),
])
def test_approximate_providers_match_the_replay_within_their_gate(pricing, pv_bp, delta_hands):
    cfg = ensemble_config(pricing=pricing)
    book_notional = 1000.0 * SPOT
    report = run_oracle(cfg, _paths(n_paths=3), 1,
                        pv_tolerance=pv_bp * 1e-4 * book_notional,
                        delta_tolerance=delta_hands * 200.0, contracts_tolerance=delta_hands)
    assert report.passed, report.summary()
    assert report.exact_columns_match                      # lifecycle flags and the contract never differ
    assert report.max_pv_gap > 0.0                         # it is an approximation, and the report says so


def test_an_approximate_provider_is_not_bit_exact_by_default():
    report = run_oracle(ensemble_config(pricing=ladder_pricing(spot_step=0.002)), _paths(n_paths=2), 0)
    assert not report.passed and report.max_pv_gap > 0.0


def test_sub_tolerance_trades_are_rounding_noise_under_a_contracts_tolerance():
    """A one-hand rebalance that lands a day later on the approximate side is a rounding flip, not a missing trade."""
    import pandas as pd
    from quantark.backtest.simulation.conformance import _compare_trades

    def frame(rows):
        return pd.DataFrame(rows, columns=["date", "trade_type", "contract", "quantity", "price"])

    big = ("2024-01-03", "roll_open", "IM2402", 40.0, 6000.0)
    a = frame([("2024-01-02", "hedge_rebalance", "IM2401", 1.0, 6000.0), big])
    b = frame([("2024-01-03", "hedge_rebalance", "IM2401", 1.0, 6010.0), big])
    exact = []
    assert _compare_trades(a, b, exact) == 1                                    # exact mode: a real mismatch
    loose = []
    assert _compare_trades(a, b, loose, contracts_tolerance=2.0) == 0 and loose == []
    shifted_big = frame([("2024-01-04", "roll_open", "IM2402", 40.0, 6000.0)])
    bad = []
    assert _compare_trades(frame([big]), shifted_big, bad, contracts_tolerance=2.0) >= 1   # a big trade must match
    split = frame([("2024-01-03", "roll_open", "IM2402", 25.0, 6000.0), ("2024-01-03", "roll_open", "IM2402", 15.0, 6000.0)])
    assert _compare_trades(frame([big]), split, [], contracts_tolerance=2.0) == 0          # netted per day and contract
