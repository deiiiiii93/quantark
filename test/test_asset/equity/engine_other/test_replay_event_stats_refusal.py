"""A 2D solver's statistics refusal is reported as unsupported and the replay continues (0.19.1; it used to stop, spec 3B decision 8)."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parents[3]))
from golden.replay_golden import fixtures  # noqa: E402

from quantark.asset.equity.engine.pde.snowball_vol_pde_solvers import HestonSnowballPDESolver  # noqa: E402
from quantark.backtest.replay.single import AutocallableBacktestEngine  # noqa: E402
from quantark.volmodels.heston import HestonParams  # noqa: E402

HP = HestonParams(v0=0.04, kappa=2.0, theta=0.04, sigma=0.3, rho=-0.6)


def test_a_2d_refusal_is_reported_unsupported_and_the_replay_continues():
    config = fixtures.make_scalar_bsm_config()
    engine = AutocallableBacktestEngine(config)
    # a 2D solver that refuses statistics (the default became 'native' in 79938a1c, so ask for the refusal)
    engine._inner._replays[0].event_stats_engine = HestonSnowballPDESolver(
        HP, n_x=48, n_v=18, n_t=16, statistics="refuse")
    with pytest.warns(UserWarning, match="flat_vol_surrogate"):
        results = engine.run()
    assert (results.daily_event_summary_df["event_stats_engine"] == "unsupported").all()
    assert results.event_probability_df.empty
    assert results.get_summary()["event_stats_unsupported"] == [0]
