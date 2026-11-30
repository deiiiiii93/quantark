"""Unsupported event statistics continue the replay (0.18.2, follow-up #14); the MC fallback is gone."""
from __future__ import annotations

import logging
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parents[1]))
from golden.replay_golden import fixtures  # noqa: E402

from quantark.asset.equity.engine.base_engine import BaseEngine  # noqa: E402
from quantark.asset.equity.engine.event_stats import StatisticsRefused  # noqa: E402
from quantark.asset.equity.param import EngineParams  # noqa: E402
from quantark.backtest.replay.config import AutocallableEngineConfig  # noqa: E402
from quantark.backtest.replay.engine import ReplayBacktestEngine  # noqa: E402
from quantark.backtest.replay.single import AutocallableBacktestEngine  # noqa: E402
from quantark.util.enum.engine_enums import EngineType  # noqa: E402
from quantark.util.exceptions import PricingError, ValidationError  # noqa: E402


class NoneStatsEngine(BaseEngine):
    def __init__(self) -> None:
        super().__init__(EngineParams())

    def price(self, product, pricing_env) -> float:
        return 0.0

    def calculate_event_stats(self, product, pricing_env):
        return None


class RefusingStatsEngine(NoneStatsEngine):
    def calculate_event_stats(self, product, pricing_env):
        raise StatisticsRefused("synthetic refusal: flat_vol_surrogate")


class NoMethodEngine:
    """No ``calculate_event_stats`` at all."""


class RaisingStatsEngine(NoneStatsEngine):
    def calculate_event_stats(self, product, pricing_env):
        raise PricingError("synthetic event-stats failure")


class ClockRefusalEngine(NoneStatsEngine):
    def calculate_event_stats(self, product, pricing_env):
        raise ValidationError("clock refusal")


def _engine_with_stub(stub) -> AutocallableBacktestEngine:
    engine = AutocallableBacktestEngine(fixtures.make_scalar_bsm_config())
    engine._inner._replays[0].event_stats_engine = stub
    return engine


@pytest.mark.parametrize(
    "stub, signal",
    [(NoneStatsEngine(), "returned None"), (RefusingStatsEngine(), "synthetic refusal"),
     (NoMethodEngine(), "calculate_event_stats")],
    ids=["returns_none", "refuses", "no_method"],
)
def test_unsupported_stats_continue_with_one_warning_per_product(stub, signal, caplog):
    engine = _engine_with_stub(stub)
    with caplog.at_level(logging.WARNING), warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        results = engine.run()
    engine_name = type(stub).__name__
    log_hits = [r for r in caplog.records if engine_name in r.message and signal in r.message]
    warn_hits = [w for w in caught if issubclass(w.category, UserWarning)
                 and engine_name in str(w.message) and signal in str(w.message)]
    assert len(log_hits) == 1
    assert len(warn_hits) == 1

    daily = results.daily_event_summary_df
    assert len(daily) > 1
    assert (daily["event_stats_engine"] == "unsupported").all()
    for col in ("next_ko_probability", "total_remaining_ko_probability", "ki_probability_to_maturity",
                "survival_probability", "expected_discounted_ko_cashflow",
                "expected_discounted_maturity_cashflow"):
        assert np.isnan(daily[col].astype(float)).all(), col
    assert daily["pv"].notna().all()
    assert results.event_probability_df.empty
    assert results.get_summary()["event_stats_unsupported"] == [0]


def test_a_supported_run_has_no_unsupported_key_in_its_summary():
    config = fixtures.make_scalar_bsm_config()
    config.engine_config.pricing_engine_type = EngineType.QUADRATURE
    config.engine_config.event_stats_engine_type = EngineType.QUADRATURE
    summary = AutocallableBacktestEngine(config).run().get_summary()
    assert "event_stats_unsupported" not in summary


def test_the_book_summary_lists_unsupported_positions_in_book_order():
    engine = ReplayBacktestEngine(fixtures.make_book_config())
    engine._replays[1].event_stats_engine = NoneStatsEngine()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        results = engine.run()
    assert results.get_summary()["event_stats_unsupported"] == [2]


@pytest.mark.parametrize(
    "stub, exc",
    [(RaisingStatsEngine(), PricingError), (ClockRefusalEngine(), ValidationError)],
    ids=["pricing", "clock_validation"],
)
def test_any_other_exception_stops_the_replay(stub, exc):
    with pytest.raises(exc):
        _engine_with_stub(stub).run()


def test_primary_provenance_recorded():
    config = fixtures.make_scalar_bsm_config()
    config.engine_config.pricing_engine_type = EngineType.QUADRATURE
    config.engine_config.event_stats_engine_type = EngineType.QUADRATURE
    daily = AutocallableBacktestEngine(config).run().daily_event_summary_df
    assert (daily["event_stats_engine"] == "primary").all()


def test_event_stats_fallback_is_removed_with_a_clear_error():
    with pytest.raises(ValidationError, match=r"event_stats_fallback=\.\.\.\) was removed in 0\.18\.2"):
        AutocallableEngineConfig(event_stats_fallback="mc")
    with pytest.raises(ValidationError, match="reported as unsupported"):
        AutocallableEngineConfig(event_stats_fallback="none")
