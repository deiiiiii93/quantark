from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from quantark.asset.equity.param import MCParams, QuadParams
from quantark.asset.equity.product.option import create_standard_snowball
from quantark.backtest.replay import (
    AutocallableBacktestConfig,
    AutocallableBacktestDashboard,
    AutocallableBacktestEngine,
    AutocallableDashboardConfig,
    AutocallableDeltaHedgeStrategy,
    AutocallableEngineConfig,
    AutocallableMarketDataSet,
    SurfaceGridConfig,
)
from quantark.backtest.replay.results import AutocallableBacktestResults
from quantark.util.enum import ObservationType
from quantark.util.enum.engine_enums import EngineType
from quantark.util.exceptions import ValidationError


def _snowball_product():
    return create_standard_snowball(
        initial_price=100.0,
        strike=100.0,
        maturity=6.0 / 365.0,
        contract_multiplier=100.0,
        ko_barrier=103.0,
        ki_barrier=97.0,
        ko_rate=0.02,
        num_observations=2,
        ko_observation_dates=[2.0 / 365.0, 5.0 / 365.0],
        ki_observation_type=ObservationType.DISCRETE,
        ki_continuous=False,
        ki_observation_dates=[1.0 / 365.0, 3.0 / 365.0],
        include_principal=True,
    )


def _market_data() -> AutocallableMarketDataSet:
    dates = pd.date_range("2024-01-02", periods=5, freq="D")
    spot_data = pd.DataFrame(
        {"date": dates, "spot": [100.0, 96.0, 104.0, 105.0, 106.0]}
    )
    vol_data = pd.DataFrame({"date": dates, "volatility": [0.22] * len(dates)})
    rate_data = pd.DataFrame({"date": dates, "rate": [0.02] * len(dates)})
    futures_rows = []
    for date, spot in zip(dates, spot_data["spot"]):
        futures_rows.extend(
            [
                {
                    "date": date,
                    "contract": "IF2401",
                    "futures_price": spot * 1.004,
                    "expiry_date": pd.Timestamp("2024-01-07"),
                    "multiplier": 300.0,
                },
                {
                    "date": date,
                    "contract": "IF2402",
                    "futures_price": spot * 1.01,
                    "expiry_date": pd.Timestamp("2024-02-16"),
                    "multiplier": 300.0,
                },
            ]
        )
    return AutocallableMarketDataSet.from_dataframes(
        spot_data=spot_data,
        vol_data=vol_data,
        rate_data=rate_data,
        futures_data=pd.DataFrame(futures_rows),
    )


def _backtest_config() -> AutocallableBacktestConfig:
    return AutocallableBacktestConfig(
        product=_snowball_product(),
        market_data=_market_data(),
        engine_config=AutocallableEngineConfig(
            pricing_engine_type=EngineType.MONTE_CARLO,
            mc_params=MCParams(num_paths=64, time_steps=8, seed=7),
            quad_params=QuadParams(grid_points=101, num_std_devs=4.0),
            # a coarse QUAD V1 grid keeps this HTML-structure test fast (full snapshots on the default QUAD V2:
            # test_full_snapshots_complete_on_the_default_quad_v2 below)
            quad_engine="v1",
        ),
        strategy=AutocallableDeltaHedgeStrategy(
            delta_threshold=0.0,
            round_contracts=False,
        ),
        surface_config=SurfaceGridConfig(spot_nodes=3, q_nodes=3),
        calculate_surfaces=True,
        calculate_event_probabilities=True,
        product_quantity=-1.0,
        underlying="CSI500",
    )


def test_dashboard_html_contains_role_controls_and_surfaces(tmp_path: Path):
    results = AutocallableBacktestEngine(_backtest_config()).run()
    html_path = AutocallableBacktestDashboard(
        results,
        AutocallableDashboardConfig(full_surface_snapshots=False),
    ).write_html(tmp_path / "dashboard.html")

    content = html_path.read_text(encoding="utf-8")

    assert "Executive Report" in content
    assert "Trader Workstation" in content
    assert "Risk Manager" in content
    assert "Quant Explorer" in content
    assert 'id="role-risk-manager"' in content
    assert 'id="risk-manager-warnings"' in content
    assert 'id="surfaceMetric"' in content
    assert 'id="quant-daily-surface-chart"' in content
    assert "Delta Cash Before / After Hedging" in content
    assert "Gamma Cash Before / After Hedging" in content
    assert 'id="trader-delta-cash-chart"' in content
    assert 'id="trader-gamma-cash-chart"' in content
    assert "Delta cash 1% before hedge" in content
    assert "Gamma cash 1% after hedge" in content
    assert "post_hedge_delta_cash_1pct" in content
    assert "delta_cash_1pct" in content
    assert "gamma_cash_1pct" in content
    assert "Lifecycle Probability Watch" in content


def test_dashboard_handles_empty_result_tables(tmp_path: Path):
    config = _backtest_config()
    results = AutocallableBacktestResults(
        config=config,
        states=[],
        greeks=[],
        rebalances=[],
        trades=[],
        actions=[],
        surfaces=[],
        daily_event_summary=[],
        event_probabilities=[],
    )

    html_path = AutocallableBacktestDashboard(
        results,
        AutocallableDashboardConfig(full_surface_snapshots=False),
    ).write_html(tmp_path / "empty_dashboard.html")

    content = html_path.read_text(encoding="utf-8")
    assert "No records available." in content
    assert "No daily backtest surfaces available." in content


# --------------------------------------------------------------------------- full snapshots on the default QUAD V2 (T9)


def _continuous_ki_snowball(maturity: float, ko_dates: list[float], ki_barrier: float):
    return create_standard_snowball(   # the helper's default KI: continuous
        initial_price=100.0, strike=100.0, maturity=maturity, contract_multiplier=100.0, ko_barrier=103.0,
        ki_barrier=ki_barrier, ko_rate=0.02, num_observations=len(ko_dates), ko_observation_dates=ko_dates,
        include_principal=True)


def _default_v2_dashboard(product):
    """MC replay; the snapshot (surface) engine is QUADRATURE, built as QUAD V2 by default (no quad_engine given)."""
    from quantark.asset.equity.engine.quad.v2 import SnowballQuadEngineV2
    from quantark.asset.equity.report.surfaces import GridSpec
    from quantark.backtest.replay.engine_factory import create_surface_engine

    engine_config = AutocallableEngineConfig(
        pricing_engine_type=EngineType.MONTE_CARLO, mc_params=MCParams(num_paths=64, time_steps=8, seed=7))
    assert type(create_surface_engine(product, engine_config)) is SnowballQuadEngineV2
    config = AutocallableBacktestConfig(
        product=product,
        market_data=_market_data(),
        engine_config=engine_config,
        strategy=AutocallableDeltaHedgeStrategy(delta_threshold=0.0, round_contracts=False),
        calculate_surfaces=False,
        calculate_event_probabilities=False,
        product_quantity=-1.0,
        underlying="CSI500",
    )
    results = AutocallableBacktestEngine(config).run()
    dashboard = AutocallableBacktestDashboard(results, AutocallableDashboardConfig(
        include_plotlyjs=False, snapshot_grid_spec=GridSpec(spot_nodes=5, q_nodes=3, vol_nodes=3)))
    return results, dashboard


@pytest.mark.parametrize("make", [
    _snowball_product,
    # 6 days: the default tenor buckets collapse to one bucket end, whose pillar form is the flat q itself
    lambda: _continuous_ki_snowball(6.0 / 365.0, [2.0 / 365.0, 5.0 / 365.0], 97.0),
], ids=["discrete_ki", "continuous_ki_one_bucket"])
def test_full_snapshots_complete_on_the_default_quad_v2(make, tmp_path: Path):
    results, dashboard = _default_v2_dashboard(make())
    snapshots, errors = dashboard._build_risk_snapshots(results.states_df)
    assert errors == [] and len(snapshots) >= 2
    for snapshot in snapshots:
        assert all(np.isfinite(float(snapshot["base"][k])) for k in ("pv", "delta", "gamma", "vega", "rhoq"))
        rows = snapshot["bucketed_greeks"]
        assert rows and all(np.isfinite([r["bucket_vega"], r["bucket_rho_q"]]).all() for r in rows)
        assert all(np.isfinite(np.asarray(s["z"], dtype=float)).all() for s in snapshot["surfaces"])
    html = dashboard.write_html(tmp_path / "dashboard.html").read_text(encoding="utf-8")
    assert '"snapshot_errors": []' in html


def test_full_snapshots_of_a_longer_continuous_ki_snowball_fail_closed_on_v2_naming_the_switch():
    """Past one default tenor bucket the PILLAR rho-q's pillar form of the flat q is a LINEAR_ZERO DividendCurve
    (piecewise-linear forward dividend): V2's exact continuous KI refuses it, and the dashboard fails closed with the
    hint instead of an errors entry (D4)."""
    from quantark.asset.equity.engine.quad.engine_switch import is_quad_v2_refusal

    results, dashboard = _default_v2_dashboard(_continuous_ki_snowball(0.5, [30.0 / 365.0, 0.25, 0.5], 80.0))
    with pytest.raises(ValidationError, match=r"continuous KI with these term curves.*quad_engine='v1'") as info:
        dashboard._build_risk_snapshots(results.states_df)
    assert is_quad_v2_refusal(info.value)
