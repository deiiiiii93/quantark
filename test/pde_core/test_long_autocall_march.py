"""The default long-note path must match the scalar march, not just a price tolerance."""
from types import SimpleNamespace

import numpy as np
import pytest

from quantark.asset.equity.engine.pde.core import march as core
from quantark.asset.equity.engine.pde.core.backends import FactorizationCache
from quantark.asset.equity.engine.pde.core.groups import Backend
from quantark.asset.equity.engine.pde.core.march_backend import ENV_VAR
from quantark.asset.equity.engine.pde.core.prepare import Operation, OutputRequest, market_scope, prepare
from quantark.asset.equity.engine.pde.grid.events import project_event_values
from quantark.asset.equity.param import PDEParams
from quantark.param import FlatDividendYield
from quantark.util.enum.engine_enums import EventProjectionMode
from quantark.util.enum.option_enums import CouponPayType
from quantark.util.numerical import Tolerance, same_instant

from pde_core.test_segment_march_autocall import (
    KOResetSnowballPDESolver, PhoenixPDESolver, SnowballPDESolver, _same_result, flat_env, ko_reset, phoenix, snowball,
)
from pde_routes.cases import kinked


@pytest.fixture
def compiled(monkeypatch):
    pytest.importorskip("numba")
    from quantark.asset.equity.engine.pde.core.segment import numba_kernel
    monkeypatch.delenv(ENV_VAR, raising=False)
    return numba_kernel


def _solve(engine, trade, params):
    solver, env = engine(params=params), flat_env()
    problem = prepare(solver, trade, env, OutputRequest(Operation.GREEKS, greeks=True))
    with market_scope(solver, env, problem.market_fps, problem.observation_memo):
        result = core.march(problem)
        return result, problem.adapter.read(problem, result)


@pytest.mark.parametrize("engine,trade,projection", [
    (SnowballPDESolver, lambda: snowball(5), None),
    (SnowballPDESolver, lambda: snowball(3, reverse=True), None),
    (SnowballPDESolver, lambda: snowball(3, ki="daily", reverse=True), None),
    (SnowballPDESolver, lambda: snowball(3, ki="daily"), EventProjectionMode.NODAL),
    (PhoenixPDESolver, lambda: phoenix(3, pay=CouponPayType.EXPIRY), None),
    (PhoenixPDESolver, lambda: phoenix(3, ki="daily"), None),
    (KOResetSnowballPDESolver, lambda: ko_reset(2, 3, ki="continuous"), None),
    (KOResetSnowballPDESolver, lambda: ko_reset(2, 3, ki="daily"), None),
])
def test_default_march_matches_every_cell(compiled, monkeypatch, engine, trade, projection):
    if not compiled.lapack_matches():
        pytest.skip("unmatched LAPACK uses the reference march")
    calls = []
    original = compiled.march_segment_numba

    def record(inputs, high, low):
        calls.append(high - low + 1)
        return original(inputs, high, low)

    monkeypatch.setattr(compiled, "march_segment_numba", record)
    settings = {} if projection is None else {"event_projection": projection}
    expected, greeks = _solve(engine, trade(), PDEParams(march_backend="python", **settings))
    assert not calls
    actual, values = _solve(engine, trade(), PDEParams(**settings))
    assert sum(calls) == next(iter(actual.states.values())).shape[1] - 1
    assert values == greeks
    _same_result(expected, actual)


def test_unmatched_lapack_never_uses_native_arithmetic(compiled, monkeypatch):
    monkeypatch.setattr(compiled, "lapack_matches", lambda: False)
    monkeypatch.setattr(compiled, "march_segment_numba", lambda *args: pytest.fail("unmatched LAPACK"))
    expected = SnowballPDESolver(PDEParams(march_backend="python")).price(snowball(3), flat_env())
    assert SnowballPDESolver(PDEParams()).price(snowball(3), flat_env()) == expected



@pytest.mark.parametrize("broken", ["lapack_matches", "march_segment_numba"])
def test_a_failing_accelerator_leaves_the_reference_march(compiled, monkeypatch, broken):
    """Numba / LLVM failures other than a missing import (probe or first-call compile) price on the reference march."""
    from quantark.asset.equity.engine.pde.core.segment import driver

    def fail(*args):
        raise RuntimeError("LLVM failure")

    monkeypatch.setattr(compiled, broken, fail)
    monkeypatch.setattr(driver, "_WARNED", False)
    if broken == "march_segment_numba" and not compiled.lapack_matches():
        pytest.skip("unmatched LAPACK never reaches the kernel")
    reference = SnowballPDESolver(PDEParams(march_backend="python"))
    candidate = SnowballPDESolver(PDEParams())
    assert candidate.calculate_greeks(snowball(3), flat_env()) == reference.calculate_greeks(snowball(3), flat_env())
    assert driver._WARNED


@pytest.mark.parametrize("engine,trade", [
    (SnowballPDESolver, lambda: snowball(3)),
    (SnowballPDESolver, lambda: snowball(3, reverse=True)),
    (PhoenixPDESolver, lambda: phoenix(3, ki="daily")),
])
def test_valuation_rows_are_recorded_as_on_the_reference_march(compiled, engine, trade):
    """The batch writes every edge row ahead; the valuation column's rows still pass the scalar path, so the
    solver's t = 0 row records match the reference march's."""
    if not compiled.lapack_matches():
        pytest.skip("unmatched LAPACK uses the reference march")
    reference, candidate = engine(PDEParams(march_backend="python")), engine(PDEParams())
    assert candidate.price(trade(), flat_env()) == reference.price(trade(), flat_env())
    expected, actual = reference._rows_v0_stash, candidate._rows_v0_stash
    assert actual[:2] == expected[:2]
    for want, got in zip(expected[4:], actual[4:]):
        assert got.branch == want.branch
        assert np.asarray(got.value).tobytes() == np.asarray(want.value).tobytes()

def test_kinked_market_keeps_each_interval_and_interface_row(compiled):
    trade = snowball(3)
    reference = SnowballPDESolver(PDEParams(march_backend="python"))
    candidate = SnowballPDESolver(PDEParams())
    assert candidate.calculate_greeks(trade, kinked(100.)) == reference.calculate_greeks(trade, kinked(100.))
    for name in ("_grid_v0", "_grid_v1"):
        assert getattr(candidate, name).tobytes() == getattr(reference, name).tobytes()


def test_factor_interval_replay_respects_eviction_and_exact_theta():
    cache = FactorizationCache(banded_max_entries=2)
    intervals = np.array([0.01, 0.02, 0.02, 0.02, np.nextafter(0.01, 1.), 0.01])
    theta = np.full(len(intervals), 0.5)
    theta[2] = np.nextafter(0.5, 1.)
    sets = np.array([0, 0, 0, 1, 0, 0])
    actual = cache.banded_intervals(sets, intervals, theta)
    for step in reversed(range(len(intervals))):
        expected = cache.get(Backend.BANDED, sets[step], intervals[step], theta[step], lambda: intervals[step])
        assert actual[step] == expected


def test_long_schedule_is_not_cached_across_edits(monkeypatch):
    monkeypatch.delenv(ENV_VAR, raising=False)
    solver = SnowballPDESolver(PDEParams())
    trade, env = snowball(3, ki="daily"), flat_env()
    first = solver.price(trade, env)
    trade.barrier_config.ki_observation_schedule.records[9].barrier = 99.5
    updated = solver.price(trade, env)
    assert updated != first
    assert updated == SnowballPDESolver(PDEParams(march_backend="python")).price(trade, flat_env())


def test_edge_discounts_resample_both_curves_and_payments():
    solver, env = SnowballPDESolver(PDEParams()), flat_env()
    solver._total_tau = 3.0
    times = np.array([0., 0.25, 1.5])
    payments = np.array([0.25, 0.5, 2.0])
    discounts = solver._edge_discounts(env, times, payments)
    assert solver._edge_discounts(env, times, payments) is discounts
    env.rate_curve.rate = 0.07
    changed = solver._edge_discounts(env, times, payments)
    assert not np.array_equal(discounts[0], changed[0])
    env.div_yield = FlatDividendYield(0.1)
    carried = solver._edge_discounts(env, times, payments)
    assert not np.array_equal(changed[1], carried[1])
    payments[1] += 0.25
    settled = solver._edge_discounts(env, times, payments)
    assert not np.array_equal(carried[2], settled[2])
    for step, current in enumerate(times):
        assert settled[0, step] == solver._df_between_times(env, current, 3.0)
        assert settled[1, step] == solver._carry_df_between_times(env, current, 3.0)
        assert settled[2, step] == solver._df_between_times(env, current, payments[step])


def test_next_ko_keeps_contract_order_and_same_instant(monkeypatch):
    solver = SnowballPDESolver(PDEParams())
    times = [-1., 0.2, 0.2, 0.4, 0.3, 0.7, 0.5]
    records = [SimpleNamespace(observation_time=time) for time in times]
    monkeypatch.setattr(solver, "_get_cached_ko_records", lambda *_: records)
    for time in times:
        for offset in (-2, -0.5, 0, 0.5, 2):
            now = time + offset * Tolerance.ZERO
            expect = next((record for record in records[1:] if record.observation_time > now
                           or same_instant(record.observation_time, now)), records[-1])
            assert solver._next_ko_record_at_time(None, None, now, 1) is expect


@pytest.mark.parametrize("reverse", [True, False])
def test_ki_projection_matches_straddles_nodes_and_edges(compiled, reverse):
    rng = np.random.default_rng(8932)
    grid = np.cumsum(rng.uniform(0.01, 0.1, size=17))
    alive, partner = rng.normal(size=(2, len(grid)))
    levels = np.concatenate((grid, (grid[1:] + grid[:-1]) / 2, rng.uniform(-0.1, 1.5, size=30)))
    for level in levels:
        expected = project_event_values(grid, level, alive, partner, reverse)
        actual = alive.copy()
        compiled._project_ki(grid, level, actual, partner, reverse)
        assert actual.tobytes() == expected.tobytes()
