"""Scenario-grid fingerprints and what the builder writes for the update (spec 2026-12-07 §Fingerprints, A4, A5,
A8, A9, A10; plan Task 3)."""
import copy
import dataclasses
import json
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import pytest

from quantark.asset.equity.engine.analytical import BlackScholesEngine
from quantark.asset.equity.engine.mc.snowball_mc_engine import SnowballMCEngine
from quantark.asset.equity.engine.pde import EuropeanPDESolver, SnowballPDESolver
from quantark.asset.equity.lifecycle import AutocallableLifecycleState, ValuationPoint
from quantark.asset.equity.param import PDEParams
from quantark.asset.equity.product.option import EuropeanVanillaOption
from quantark.execution import build_scenario_grid
from quantark.execution.scenario_grid.fingerprint import (checkpoint_instant_of, is_provisional, spec_fingerprint,
                                                          state_fingerprint, terms_fingerprint)
from quantark.execution.scenario_grid.query import position_claims
from quantark.intraday import Fixing, IntradayValuationRequest, value_intraday
from quantark.portfolio.equity.portfolio import EquityPortfolio
from quantark.util.enum.option_enums import OptionType
from quantark.util.numerical import is_close

from execution.scenario_grid_helpers import T0, TS, _history, _position, _spec, sse_calendar, sse_sessions
from intraday.conftest import SHANGHAI, dated_snowball, digital, flat_env

EXPIRY = datetime(2026, 10, 15)
STRIKE_DAY = datetime(2026, 9, 15)                       # TS's own date: a same-day note strikes at its close
WORKTREE = Path(__file__).resolve().parents[2]


def _call(multiplier=10.0):
    return EuropeanVanillaOption(strike=100.0, option_type=OptionType.CALL, exercise_date=EXPIRY,
                                 contract_multiplier=multiplier)


def _book_parts():
    """(portfolio, spec) of the module's small book, built from scratch (also in subprocesses)."""
    cal = sse_calendar()
    sessions = sse_sessions(cal)
    snowball = dated_snowball(cal, T0, months=7)
    portfolio = EquityPortfolio("desk", {"IDX": flat_env(TS)})
    for p in (_position("call", _call(), 7.0, EuropeanPDESolver(PDEParams())),
              _position("sb", snowball, -3.0, SnowballPDESolver(PDEParams())),
              _position("same_day", dated_snowball(cal, STRIKE_DAY, months=2), 1.0, SnowballPDESolver(PDEParams())),
              _position("digital", digital(EXPIRY), 1.0, BlackScholesEngine()),
              _position("zero", _call(), 1.0, EuropeanPDESolver(PDEParams()))):
        portfolio.positions[p.position_id] = p
    portfolio.positions["zero"].quantity = 0.0          # a placeholder: EquityPosition refuses 0 at construction
    spec = _spec(sessions, fixings={"sb": _history(snowball, sessions)})
    return portfolio, spec


def _fingerprints_json() -> str:
    """Terms, state and spec fingerprints of a freshly built book, as JSON (run in subprocesses)."""
    portfolio, spec = _book_parts()
    env = portfolio.pricing_environments["IDX"]
    out = {"spec": spec_fingerprint(spec)}
    for pid in ("call", "sb", "same_day"):
        p = portfolio.positions[pid]
        out[pid] = [terms_fingerprint(p, env, spec), state_fingerprint(p, spec, TS)]
    out["zero"] = [state_fingerprint(portfolio.positions["zero"], spec, TS)]    # no unit notional at quantity 0
    return json.dumps(out, sort_keys=True)


def _in_subprocess() -> dict:
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(WORKTREE), str(WORKTREE / "test")]))
    code = ("import quantark; from execution.test_scenario_grid_fingerprint import _fingerprints_json; "
            "print(quantark.__file__); print(_fingerprints_json())")
    done = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=600)
    assert done.returncode == 0, done.stderr
    lines = done.stdout.strip().splitlines()
    assert Path(lines[-2]).resolve().is_relative_to(WORKTREE)          # this checkout's code, not another's
    return json.loads(lines[-1])


@pytest.fixture(scope="module")
def built():
    portfolio, spec = _book_parts()
    return portfolio, spec, build_scenario_grid(portfolio, spec)


def _value_through_intraday(position, env, spec):
    request = IntradayValuationRequest(
        product=position.product, pricing_env=env, session_calendar=spec.session_calendar,
        variance_profile=spec.variance_profile, fixings=tuple(spec.fixings.get(position.position_id, ())))
    return value_intraday(position.engine, request)


def test_terms_fingerprint_ignores_quantity_and_object_identity(built):
    portfolio, spec, _ = built
    env = portfolio.pricing_environments["IDX"]
    cal = spec.session_calendar.calendar
    for pid in ("call", "sb"):
        p = portfolio.positions[pid]
        before = terms_fingerprint(p, env, spec)
        resized = copy.deepcopy(p)
        resized.quantity = 11.0
        assert terms_fingerprint(resized, env, spec) == before
        _value_through_intraday(p, env, spec)                         # pricing must not move the fingerprint
        assert terms_fingerprint(p, env, spec) == before
        assert state_fingerprint(p, spec, TS) == state_fingerprint(resized, spec, TS)
    recreated = _position("sb", dated_snowball(cal, T0, months=7), -1.0, SnowballPDESolver(PDEParams()))
    assert terms_fingerprint(recreated, env, spec) == terms_fingerprint(portfolio.positions["sb"], env, spec)
    assert state_fingerprint(recreated, spec, TS) == state_fingerprint(portfolio.positions["sb"], spec, TS)


def test_fingerprints_are_stable_across_processes(built):
    portfolio, spec, book = built
    here = json.loads(_fingerprints_json())
    first, second = _in_subprocess(), _in_subprocess()
    assert first == second == here
    grid = book["IDX"]                                                # what the build wrote, after its solves
    assert {p.position_id: [p.terms_fingerprint, p.state_fingerprint] for p in grid.positions} == {
        pid: here[pid] for pid in ("call", "sb", "same_day")}
    assert grid.provenance["spec_fingerprint"] == here["spec"]
    assert all(len(v) == 64 for pair in (here[k] for k in ("call", "sb", "same_day", "zero")) for v in pair)


def test_terms_fingerprint_sees_terms_engine_model_and_legs(built):
    portfolio, spec, _ = built
    env = portfolio.pricing_environments["IDX"]
    cal = spec.session_calendar.calendar
    sb = portfolio.positions["sb"]
    base = terms_fingerprint(sb, env, spec)
    moved_ki = _position("sb", dated_snowball(cal, T0, months=7, ki=74.0), -3.0, SnowballPDESolver(PDEParams()))
    assert terms_fingerprint(moved_ki, env, spec) != base
    on_mc = _position("sb", sb.product, -3.0, SnowballMCEngine())
    assert terms_fingerprint(on_mc, env, spec) != base
    with_legs = copy.deepcopy(sb)
    with_legs.cash_legs = [object()]
    assert terms_fingerprint(with_legs, env, spec) != base
    # the map engine of a position booked on another BSM engine is solver_type(spec.pde_params)
    finer = dataclasses.replace(spec, pde_params=PDEParams(accuracy="high"))
    assert terms_fingerprint(on_mc, env, finer) != terms_fingerprint(on_mc, env, spec)
    call = portfolio.positions["call"]
    assert terms_fingerprint(_position("call", _call(multiplier=5.0), 7.0, EuropeanPDESolver(PDEParams())),
                             env, spec) != terms_fingerprint(call, env, spec)


def test_state_fingerprint_reads_only_what_the_build_knew(built):
    portfolio, spec, _ = built
    sb = portfolio.positions["sb"]
    base = state_fingerprint(sb, spec, TS)
    history = spec.fixings["sb"]
    later = dataclasses.replace(spec, fixings={"sb": history + (Fixing(datetime(2026, 9, 16, 15, 0,
                                                                              tzinfo=SHANGHAI), 101.0),)})
    assert state_fingerprint(sb, later, TS) == base
    changed = dataclasses.replace(spec, fixings={"sb": (Fixing(history[0].timestamp, 99.0),) + history[1:]})
    assert state_fingerprint(sb, changed, TS) != base


def _with_checkpoint(position, local):
    out = copy.deepcopy(position)
    out.lifecycle_state = AutocallableLifecycleState(valuation_point=ValuationPoint(date=local))
    return out


def test_state_fingerprint_marks_a_checkpoint_after_the_build_and_never_raises_on_it(built):
    portfolio, spec, _ = built
    sb = portfolio.positions["sb"]
    at = datetime(2026, 9, 15, 13, 30, tzinfo=SHANGHAI)
    assert checkpoint_instant_of(sb, spec, at) is None
    earlier = _with_checkpoint(sb, datetime(2026, 9, 14))            # date-only: after the 09-14 close
    assert checkpoint_instant_of(earlier, spec, at) == spec.session_calendar.close_at(datetime(2026, 9, 14).date())
    assert state_fingerprint(earlier, spec, TS) != state_fingerprint(sb, spec, TS)
    assert state_fingerprint(earlier, spec, TS, at=at) == state_fingerprint(earlier, spec, TS)
    timed = _with_checkpoint(sb, datetime(2026, 9, 15, 11, 0))         # an intraday checkpoint in (TS, at]
    assert checkpoint_instant_of(timed, spec, at) == datetime(2026, 9, 15, 11, 0, tzinfo=SHANGHAI)
    marker = state_fingerprint(timed, spec, TS, at=at)
    assert marker not in (state_fingerprint(sb, spec, TS), state_fingerprint(earlier, spec, TS))
    other = _with_checkpoint(sb, datetime(2026, 9, 15, 13, 0))
    assert state_fingerprint(other, spec, TS, at=at) == marker       # "after-build": the update reads it as state


def test_spec_fingerprint_is_stable_across_processes_and_sees_what_provenance_lacks(built):
    portfolio, spec, _ = built
    here = spec_fingerprint(spec)
    assert _in_subprocess()["spec"] == here
    assert spec_fingerprint(dataclasses.replace(spec, fixings=None)) == here       # fixings are state, not spec
    assert spec_fingerprint(dataclasses.replace(spec, pde_params=PDEParams(accuracy="high"))) != here
    assert spec_fingerprint(dataclasses.replace(spec, shared_mesh_points=301)) != here


def test_is_provisional_compares_the_strike_close_with_the_build_instant(built):
    portfolio, spec, _ = built
    same_day = portfolio.positions["same_day"].product
    pre_open = datetime(2026, 9, 15, 8, 0, tzinfo=SHANGHAI)
    after_close = datetime(2026, 9, 15, 15, 30, tzinfo=SHANGHAI)
    assert is_provisional(same_day, spec, pre_open) is True
    assert is_provisional(same_day, spec, TS) is True
    assert is_provisional(same_day, spec, after_close) is False
    assert is_provisional(portfolio.positions["sb"].product, spec, TS) is False
    assert is_provisional(portfolio.positions["call"].product, spec, TS) is False      # no initial_date


def test_the_builder_writes_fingerprints_opening_values_and_spec_fingerprint(built):
    portfolio, spec, book = built
    env = portfolio.pricing_environments["IDX"]
    grid = book["IDX"]
    assert [p.position_id for p in grid.positions] == ["call", "sb", "same_day"]
    claims = position_claims(grid, grid.spot0, TS)
    there = grid.query(grid.spot0, TS)
    for p in grid.positions:
        source = portfolio.positions[p.position_id]
        assert p.terms_fingerprint == terms_fingerprint(source, env, spec)
        assert p.state_fingerprint == state_fingerprint(source, spec, TS)
        assert p.provisional_terms is (p.position_id == "same_day")
        assert p.opened_at == TS and p.opened_spot == grid.spot0 == 100.0
        assert p.opened_value == claims[p.position_id]
        assert is_close(p.opened_value, there.per_position[p.position_id]["pv"] / p.quantity)
        assert p.added_at is None and p.realized_pnl == 0.0
    by_id = {u.position_id: u for u in grid.uncovered}
    assert set(by_id) == {"digital", "zero"}
    assert by_id["zero"].zero_quantity is True and by_id["digital"].zero_quantity is False
    assert by_id["zero"].terms_fingerprint == terms_fingerprint(portfolio.positions["zero"], env, spec)  # one-lot
    assert by_id["zero"].state_fingerprint == state_fingerprint(portfolio.positions["zero"], spec, TS)
    assert by_id["digital"].terms_fingerprint == ""                  # no 1D BSM PDE solver: not computable
    assert by_id["digital"].state_fingerprint == state_fingerprint(portfolio.positions["digital"], spec, TS)
    assert grid.provenance["spec_fingerprint"] == spec_fingerprint(spec)
    # a never-updated grid: pnl is exactly the claim-value change against the build point
    later = grid.columns[-1].timestamp
    assert grid.pnl(103.0, later).value == grid.query(103.0, later).pv - grid.query(grid.spot0, TS).pv


def test_the_builder_stores_every_axis_instant_with_its_kind(built):
    _, _, book = built
    grid = book["IDX"]
    axis = grid.provenance["axis_instants"]
    assert json.loads(json.dumps(axis)) == axis
    assert all(len(row) == 3 and isinstance(row[0], str) and isinstance(row[2], bool) for row in axis)
    assert {row[1] for row in axis} <= {"now", "intraday", "close", "event"} and axis[0][1] == "now"
    expanded = [datetime.fromisoformat(ts) for ts, _, paired in axis for _ in range(2 if paired else 1)]
    assert expanded == [c.timestamp for c in grid.columns]


@pytest.mark.parametrize("price, multiplier", [(6123.45, 1.0), (3871.17, 200.0), (5555.55, 300.0)])
def test_a_resize_never_changes_the_terms_fingerprint(price, multiplier):
    """(q x p x m) / q is not p x m bit for bit (CP1 finding 1): the fingerprint must not read a quantity-scaled
    notional, or a resize would read as an amendment and re-solve."""
    cal = sse_calendar()
    sessions = sse_sessions(cal)
    snowball = dated_snowball(cal, T0, months=7)
    snowball.initial_price = price
    snowball.contract_multiplier = multiplier
    spec, env = _spec(sessions), flat_env(TS)
    base = _position("sb", snowball, 3.0, SnowballPDESolver(PDEParams()))
    expected = terms_fingerprint(base, env, spec)
    for quantity in (13.0, -7.0, 0.37, 1e6, 0.0):
        resized = copy.copy(base)
        resized.quantity = quantity
        assert terms_fingerprint(resized, env, spec) == expected, quantity
