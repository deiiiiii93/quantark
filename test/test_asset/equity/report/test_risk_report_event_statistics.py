"""The Snowball risk report reads the unified ``EventStatistics`` (unified event statistics T8).

* The engine's statistics are read through the transition module and ``EventStatistics.require``: a field
  the producer flags in ``unavailable`` is shown as "unavailable (<reason>)" (NaN / null in the dashboard
  payload), never as the flagged number;
* "P(KI before any KO)" is ``knock_in.probability`` and "P(matured knocked in)" is ``ki_settlement.probability``;
* an engine without statistics: the report says so and shows no probability.
"""
from __future__ import annotations

from datetime import datetime

import numpy as np
import pytest

from quantark.asset.equity.engine.base_engine import BaseEngine
from quantark.asset.equity.engine.event_stats import (
    EventStatistics,
    KnockInStatistics,
    KnockInTable,
    ObservationTable,
    OutcomeRow,
    ReceivablesTable,
    StatisticsProvenance,
    build_cash_ledger,
)
from quantark.asset.equity.product.option.snowball_helpers import create_standard_snowball
from quantark.asset.equity.report import autocallable_risk_report as report
from quantark.asset.equity.report.surfaces import GridSpec
from quantark.param import FlatRateCurve, FlatVolSurface, SpotQuote
from quantark.param.carry import FlatDividendYield
from quantark.priceenv import PricingEnvironment

REASON = "transition: legacy producer"
KO_CASH = (5.125, 9.875)


def _stats(*, unavailable=(), pv=1.0) -> EventStatistics:
    probability = np.array([0.1, 0.2])
    observations = ObservationTable(
        times=[0.5, 1.0], payment_times=[0.5, 1.0], is_ko_obs=[True, True], is_coupon_obs=[False, False],
        probability=probability, survival=1.0 - np.cumsum(probability), discounted_cash=KO_CASH,
        cash_to_pay=KO_CASH, payment_is_path_dependent=[False, False],
    )
    maturity = OutcomeRow(time=1.0, payment_time=1.0, probability=0.66, discounted_cash=0.0, cash_to_pay=0.0)
    ki_settlement = OutcomeRow(time=1.0, payment_time=1.0, probability=0.04, discounted_cash=-3.5,
                               cash_to_pay=-3.6)
    receivables = ReceivablesTable.empty()
    return EventStatistics(
        product_family="snowball", pv=pv, observations=observations, coupons=None, maturity=maturity,
        ki_settlement=ki_settlement,
        knock_in=KnockInStatistics(probability=0.05, probability_no_ko=0.04, expected_time=0.5, expected_loss=3.5),
        ki_table=KnockInTable(times=[0.5], payment_times=[0.5], probability=[0.05], survival=[0.85],
                              interpolated=[False]),
        receivables=receivables,
        ledger=build_cash_ledger(observations=observations, coupons=None, maturity=maturity,
                                 ki_settlement=ki_settlement, receivables=receivables),
        expected_lifetime=0.9, provenance=StatisticsProvenance("hand_built", "hand_built"),
        unavailable={path: REASON for path in unavailable},
    )


FLAGGED = ("observations.discounted_cash", "knock_in.probability")


class _StatsEngine(BaseEngine):
    def __init__(self, stats) -> None:
        super().__init__()
        self._stats = stats

    def price(self, product, pricing_env) -> float:
        return float(pricing_env.spot) * 0.01

    def calculate_event_stats(self, product, pricing_env):
        return self._stats


class _NoStatsEngine(BaseEngine):
    def price(self, product, pricing_env) -> float:
        return float(pricing_env.spot) * 0.01


def _env() -> PricingEnvironment:
    return PricingEnvironment(
        spot_quote=SpotQuote(spot=100.0), vol_surface=FlatVolSurface(volatility=0.2),
        rate_curve=FlatRateCurve(rate=0.02), div_yield=FlatDividendYield(div_yield=0.01),
        valuation_date=datetime(2024, 1, 1),
    )


def _product():
    return create_standard_snowball(initial_price=100.0, strike=100.0, maturity=1.0, ko_barrier=103.0,
                                    ko_rate=0.15, ki_barrier=75.0, num_observations=4, include_principal=False)


GRID = GridSpec(spot_nodes=5, q_nodes=5, vol_nodes=5, time_bump_years=1.0 / 252.0)


def _report_text(tmp_path, monkeypatch, engine) -> str:
    monkeypatch.setattr(report, "_select_snowball_pricing_engine", lambda **kwargs: (engine, "stub"))
    result = report.generate_snowball_risk_report(product=_product(), pricing_env=_env(), output_dir=tmp_path,
                                                  grid_spec=GRID, engine_preference=["stub"])
    return result.report_path.read_text()


def test_snapshot_conditional_cashflows_show_flagged_ko_cash_as_null():
    snapshot = report.build_snowball_risk_snapshot(product=_product(), pricing_env=_env(),
                                                   engine=_StatsEngine(_stats(unavailable=FLAGGED)),
                                                   label="t", grid_spec=GridSpec(spot_nodes=5, q_nodes=5, vol_nodes=5))
    rows = snapshot["conditional_cashflows"]
    assert [row["p_ko"] for row in rows] == [0.1, 0.2]
    assert all(row["ed_ko_cf"] is None and row["conditional_ed_ko_cf"] is None for row in rows)


def test_snapshot_conditional_cashflows_read_available_ko_cash():
    snapshot = report.build_snowball_risk_snapshot(product=_product(), pricing_env=_env(),
                                                   engine=_StatsEngine(_stats()), label="t",
                                                   grid_spec=GridSpec(spot_nodes=5, q_nodes=5, vol_nodes=5))
    rows = snapshot["conditional_cashflows"]
    assert [row["ed_ko_cf"] for row in rows] == list(KO_CASH)
    assert rows[0]["conditional_ed_ko_cf"] == pytest.approx(KO_CASH[0] / 0.1)


def test_report_shows_flagged_statistics_as_unavailable(tmp_path, monkeypatch):
    content = _report_text(tmp_path, monkeypatch, _StatsEngine(_stats(unavailable=FLAGGED)))
    assert f"P(KI before any KO): unavailable ({REASON})" in content
    assert "P(matured knocked in): 0.040000" in content
    assert f"PV reconciliation error (PV - sum(expected discounted cashflows)): unavailable ({REASON})" in content
    assert f"observations.discounted_cash ({REASON})" in content
    for cash in KO_CASH:
        assert f"{cash}" not in content


def test_report_shows_available_statistics(tmp_path, monkeypatch):
    stats = _stats()
    content = _report_text(tmp_path, monkeypatch, _StatsEngine(stats))
    assert "P(KI before any KO): 0.050000" in content
    assert "P(matured knocked in): 0.040000" in content
    assert f"PV reconciliation error (PV - sum(expected discounted cashflows)): {stats.reconciliation_error:.6g}" \
        in content
    assert "Unavailable statistics" not in content


def test_an_engine_without_statistics_is_reported_as_such(tmp_path, monkeypatch):
    content = _report_text(tmp_path, monkeypatch, _NoStatsEngine())
    assert content.count("No event statistics: `_NoStatsEngine` reports none for this note") == 3
    assert "P(KI before any KO)" not in content and "P(KO before maturity)" not in content


def test_the_report_replays_historical_shocks_with_its_engine(tmp_path, monkeypatch):
    """The stub engine prices 1 % of spot, so a spot move of m pays (m - 1) on a price of 1."""
    monkeypatch.setattr(report, "_select_snowball_pricing_engine", lambda **kwargs: (_StatsEngine(_stats()), "stub"))
    result = report.generate_snowball_risk_report(
        product=_product(), pricing_env=_env(), output_dir=tmp_path, grid_spec=GRID, engine_preference=["stub"],
        historical_spot=[100.0, 110.0, 99.0], historical_q=[0.01, 0.01, 0.02])
    assert "Historical Shock PnL (1-step)" in result.report_path.read_text()
    dist = report.AutocallablePathAnalyzer().historical_shock_pnl(
        1.0, lambda spot_mult, q_shift: spot_mult, spot_series=[100.0, 110.0, 99.0], q_series=[0.01, 0.01, 0.02])
    np.testing.assert_allclose(dist.pnl, [0.10, -0.10], atol=1e-12)


def _with_errors(stats, errors=None, reason=None):
    from dataclasses import replace

    unavailable = dict(stats.unavailable)
    if reason is not None:
        unavailable["standard_errors"] = reason
    return replace(stats, standard_errors=errors, unavailable=unavailable)


def test_report_shows_the_mc_pv_standard_error(tmp_path, monkeypatch):
    """An MC producer's batch-mean standard error of the PV is reported (the base report's "MC PV ± SE" line, lost
    in T8, restored from ``standard_errors``; T22)."""
    stats = _with_errors(_stats(), errors={"total_discounted_cash": 0.012345, "knock_in.probability": 0.001})
    content = _report_text(tmp_path, monkeypatch, _StatsEngine(stats))
    assert "PV standard error (MC, independent batch means): 0.012345" in content


def test_report_states_why_an_mc_standard_error_is_missing(tmp_path, monkeypatch):
    stats = _with_errors(_stats(), reason="undefined: single batch")
    content = _report_text(tmp_path, monkeypatch, _StatsEngine(stats))
    assert "PV standard error: unavailable (undefined: single batch)" in content


def test_a_deterministic_engine_reports_no_standard_error_line(tmp_path, monkeypatch):
    content = _report_text(tmp_path, monkeypatch, _StatsEngine(_stats()))
    assert "PV standard error" not in content


def _migrated(name):
    from quantark.asset.equity.engine.mc.snowball_mc_engine import SnowballMCEngine
    from quantark.asset.equity.engine.pde.snowball_pde_solver import SnowballPDESolver
    from quantark.asset.equity.engine.quad import SnowballQuadEngineV2
    from quantark.asset.equity.engine.quad.v1.snowball import SnowballQuadEngine
    from quantark.util.enum.engine_enums import MonteCarloMethod

    from test_asset.equity.engine_mc import mc_price_path_routes as routes

    return {
        "pde_1d": SnowballPDESolver, "quad_v1": SnowballQuadEngine, "quad_v2": SnowballQuadEngineV2,
        "mc_rqmc": lambda: SnowballMCEngine(params=routes.rqmc_fixed(), method=MonteCarloMethod.RANDOMIZED_QUASI),
    }[name]()


@pytest.mark.parametrize("name", ["pde_1d", "quad_v1", "quad_v2", "mc_rqmc"])
def test_a_migrated_engine_shows_every_statistic(name):
    """Final state (T8 note): a migrated producer's statistics reach the report's event block with nothing
    unavailable and no NaN -- every reported statistic, the reconciliation and the KO table with its cash; an MC
    producer with independent batches adds its PV standard error."""
    stats = _migrated(name).calculate_event_stats(_product(), _env())
    assert report._unavailable_text(stats) == ""
    for path in ("knock_in.probability", "ki_settlement.probability"):
        assert "unavailable" not in report._statistic_text(stats, path)
    assert "unavailable" not in report._reconciliation_text(stats)
    table = report._render_event_stats_table(stats)
    assert not table.isna().any().any(), table
    error_line = report._standard_error_text(stats)
    if name.startswith("mc"):
        assert error_line.startswith("- PV standard error (MC, independent batch means): ")
    else:
        assert error_line == ""


# --- the barrier watch at an instant holding several records (0.16.0 DCN/dated, T5b) --------------------------------
#
# A dated note on a US BUSINESS_DAYS env: the 07-04 holiday's record sits on 07-03's env instant. Valued on 07-02 the
# next observation is that instant; its records are one observation at one spot (zero-gap rule D1/D14), so the next
# knock-out level is the instant's most reachable one -- the step-down's 100, not the 07-03 record's 103 (before: the
# instant's first record); a knock-in pair's is the widest level.

def _dated_snapshot(product, valuation=datetime(2025, 7, 2)):
    from test_asset.equity.engine_pde.test_same_instant_ko import env

    return report.build_snowball_risk_snapshot(product=product, pricing_env=env(valuation),
                                               engine=_StatsEngine(_stats()), label="t",
                                               grid_spec=GridSpec(spot_nodes=5, q_nodes=5, vol_nodes=5))


def test_barrier_watch_reads_the_whole_next_instant():
    from test_asset.equity.engine_pde.test_same_instant_ko import pair, repro, snowball

    step_down = _dated_snapshot(repro())["barrier_watch"]
    assert step_down["ko_level"] == 100.0 and step_down["ko_time"] == pytest.approx(1.0 / 252.0)
    assert _dated_snapshot(repro(103.0, 0.40))["barrier_watch"]["ko_level"] == 103.0      # a duplicate: 103
    # a reverse note breaches at or below: the instant's highest level (97 then 100)
    reverse = snowball(pair(97.0, 100.0), ki=None, reverse=True)
    assert _dated_snapshot(reverse)["barrier_watch"]["ko_level"] == 100.0


def test_barrier_watch_reads_the_widest_knock_in_of_the_next_instant():
    from test_asset.equity.engine_pde.test_same_instant_ki import snow

    for a, b in ((75.0, 80.0), (80.0, 75.0)):
        watch = _dated_snapshot(snow(a, b))["barrier_watch"]
        assert watch["ki_level"] == 80.0 and watch["ki_time"] == pytest.approx(1.0 / 252.0), (a, b, watch)
    assert _dated_snapshot(snow(75.0))["barrier_watch"]["ki_level"] == 75.0


def test_barrier_watch_without_a_shared_instant_is_unchanged():
    """One record per instant: the first future record's level and time, as before (valued 2025-01-03: 03-03)."""
    from test_asset.equity.engine_pde.test_same_instant_ko import env, repro

    watch = _dated_snapshot(repro(), valuation=datetime(2025, 1, 3))["barrier_watch"]
    first = repro().resolve_ko_observations(env())[0]
    assert watch["ko_level"] == first.barrier == 103.0 and watch["ko_time"] == first.observation_time


def test_report_barrier_watch_reads_the_whole_next_instant(tmp_path, monkeypatch):
    from test_asset.equity.engine_pde.test_same_instant_ko import env, repro

    monkeypatch.setattr(report, "_select_snowball_pricing_engine", lambda **kwargs: (_StatsEngine(_stats()), "stub"))
    result = report.generate_snowball_risk_report(product=repro(), pricing_env=env(datetime(2025, 7, 2)),
                                                  output_dir=tmp_path, grid_spec=GRID, engine_preference=["stub"])
    assert "- Next KO: level=100.000000, T=0.004y" in result.report_path.read_text()
