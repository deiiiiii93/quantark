"""Incremental scenario-grid update (spec 2026-12-07; plan Tasks 4-6): refusals, resizes, unwinds, adds, state."""
import dataclasses
import json
import math
from datetime import datetime, timedelta

import numpy as np
import pytest

from quantark.asset.equity.engine.pde import EuropeanPDESolver, SnowballPDESolver
from quantark.asset.equity.param import PDEParams
from quantark.asset.equity.product.option import EuropeanVanillaOption
from quantark.execution import build_scenario_grid, update_scenario_grid
from quantark.execution.scenario_grid import builder as builder_mod
from quantark.execution.scenario_grid.contracts import ColumnSide, ScenarioGridBook
from quantark.execution.scenario_grid.query import position_claims
from quantark.portfolio.equity.portfolio import EquityPortfolio
from quantark.util.enum.option_enums import OptionType
from quantark.util.exceptions import ValidationError

from execution.scenario_grid_helpers import T0, TS, _history, _position, _spec, sse_calendar, sse_sessions
from intraday.conftest import dated_snowball, flat_env

EXPIRY = datetime(2026, 10, 15)
AT = TS + timedelta(hours=1)
S1 = 101.0
QUANTITIES = {"call": 7.0, "put": -4.0, "sb": -3.0}


def _option(kind, strike=100.0):
    return EuropeanVanillaOption(strike=strike, option_type=kind, exercise_date=EXPIRY, contract_multiplier=10.0)


def _portfolio(quantities=None, env=None, extra=()):
    """Today's book, built from scratch each time (fresh objects, same terms as the build's)."""
    quantities = dict(QUANTITIES if quantities is None else quantities)
    cal = sse_calendar()
    snowball = dated_snowball(cal, T0, months=7)
    make = {"call": lambda q: _position("call", _option(OptionType.CALL), q, EuropeanPDESolver(PDEParams())),
            "put": lambda q: _position("put", _option(OptionType.PUT), q, EuropeanPDESolver(PDEParams())),
            "sb": lambda q: _position("sb", snowball, q, SnowballPDESolver(PDEParams()))}
    portfolio = EquityPortfolio("desk", {"IDX": flat_env(TS) if env is None else env})
    for pid, q in quantities.items():
        position = make[pid](1.0)
        position.quantity = float(q)                     # EquityPosition refuses 0 at construction
        portfolio.positions[pid] = position
    for position in extra:
        portfolio.positions[position.position_id] = position
    return portfolio


def _spec_for():
    cal = sse_calendar()
    sessions = sse_sessions(cal)
    return _spec(sessions, fixings={"sb": _history(dated_snowball(cal, T0, months=7), sessions)})


@pytest.fixture(scope="module")
def built():
    spec = _spec_for()
    return spec, build_scenario_grid(_portfolio(), spec)


def _no_solve(monkeypatch):
    def refuse(*a, **k):
        raise AssertionError("the update solved something")
    monkeypatch.setattr(builder_mod, "_solve_position", refuse)
    monkeypatch.setattr(builder_mod, "_prepare", refuse)


def _manifest(book, tmp_path, name):
    path = book.save(tmp_path / f"{name}.npz")
    with np.load(path, allow_pickle=False) as npz:
        return json.loads(str(npz["manifest"])), {k: npz[k].tobytes() for k in npz.files if k != "manifest"}


def _strip(tree, keys=("updates", "updated_at")):
    if isinstance(tree, dict):
        return {k: _strip(v, keys) for k, v in tree.items() if k not in keys}
    if isinstance(tree, list):
        return [_strip(v, keys) for v in tree]
    return tree


def _by_id(grid):
    return {p.position_id: p for p in grid.positions}


# --- Task 4: refusals, resizes, unwinds -----------------------------------------------------------------------------

def test_a_no_op_update_solves_nothing_and_keeps_every_byte(built, monkeypatch, tmp_path):
    spec, book = built
    _no_solve(monkeypatch)
    new_book, report = update_scenario_grid(book, _portfolio(), spec, at=AT, spots={})
    old, new = book["IDX"], new_book["IDX"]
    assert [p.position_id for p in new.positions] == [p.position_id for p in old.positions]
    for a, b in zip(old.positions, new.positions):
        assert all(a.values[s].tobytes() == b.values[s].tobytes() for s in a.states)
        assert a.live.tobytes() == b.live.tobytes() and a.quantity == b.quantity
    update = report.underlyings["IDX"]
    assert set(update.unchanged) == {"call", "put", "sb"} and not (update.added or update.amended or update.resized
                                                                  or update.unwound or update.state_changed)
    assert update.realized == 0.0 and new.updated_at == AT
    (m_old, a_old), (m_new, a_new) = _manifest(book, tmp_path, "old"), _manifest(new_book, tmp_path, "new")
    assert _strip(m_old) == _strip(m_new) and a_old == a_new
    assert new.provenance["updates"][-1]["at"] == AT.isoformat()


def test_a_resize_reweights_only_from_the_update(built, monkeypatch):
    spec, book = built
    _no_solve(monkeypatch)
    old = book["IDX"]
    v = position_claims(old, S1, AT)["put"]
    opened = _by_id(old)["put"].opened_value
    new_book, report = update_scenario_grid(book, _portfolio({**QUANTITIES, "put": -6.0}), spec, at=AT,
                                            spots={"IDX": S1})
    put = _by_id(new_book["IDX"])["put"]
    assert report.underlyings["IDX"].resized == {"put": (-4.0, -6.0)}
    assert put.quantity == -6.0 and put.realized_pnl == -4.0 * (v - opened)
    assert (put.opened_at, put.opened_spot, put.opened_value) == (AT, S1, v)
    assert put.values["alive"] is _by_id(old)["put"].values["alive"]          # arrays shared, never copied
    assert report.underlyings["IDX"].realized == -4.0 * (v - opened)
    # P&L is continuous across a resize at the update point
    assert math.isclose(new_book["IDX"].pnl(S1, AT).value, old.pnl(S1, AT).value, rel_tol=1e-12, abs_tol=1e-9)
    later = old.columns[-1].timestamp
    total = new_book["IDX"].total()
    assert total is not None and new_book["IDX"].query(S1, later).per_position["put"]["pv"] == \
        -6.0 * position_claims(new_book["IDX"], S1, later)["put"]


def test_an_unwind_keeps_its_pnl_to_the_update(built, monkeypatch):
    spec, book = built
    _no_solve(monkeypatch)
    old = book["IDX"]
    v = position_claims(old, S1, AT)["put"]
    new_book, report = update_scenario_grid(book, _portfolio({"call": 7.0, "sb": -3.0}), spec, at=AT,
                                            spots={"IDX": S1})
    grid = new_book["IDX"]
    assert "put" not in _by_id(grid) and report.underlyings["IDX"].unwound == ("put",)
    (closed,) = grid.realized
    assert closed.position_id == "put" and closed.closed_at == AT
    assert closed.amount == -4.0 * (v - _by_id(old)["put"].opened_value)
    assert math.isclose(grid.pnl(S1, AT).value, old.pnl(S1, AT).value, rel_tol=1e-12, abs_tol=1e-9)


def test_a_zero_quantity_in_the_book_is_an_unwind(built, monkeypatch):
    spec, book = built
    _no_solve(monkeypatch)
    new_book, report = update_scenario_grid(book, _portfolio({**QUANTITIES, "put": 0.0}), spec, at=AT,
                                            spots={"IDX": S1})
    assert report.underlyings["IDX"].unwound == ("put",) and "put" not in _by_id(new_book["IDX"])


def test_every_position_unwound_leaves_an_empty_grid(built, monkeypatch):
    spec, book = built
    _no_solve(monkeypatch)
    new_book, report = update_scenario_grid(book, _portfolio({}), spec, at=AT, spots={"IDX": S1})
    grid = new_book["IDX"]
    assert grid.positions == () and len(grid.realized) == 3
    assert set(report.underlyings["IDX"].unwound) == {"call", "put", "sb"}
    assert grid.query(S1, AT).delta == 0.0
    assert math.isclose(grid.pnl(S1, AT).value, book["IDX"].pnl(S1, AT).value, rel_tol=1e-12, abs_tol=1e-9)


def _refuses(book, portfolio, spec, match, **kw):
    kw.setdefault("at", AT)
    kw.setdefault("spots", {"IDX": S1})
    before = book["IDX"]
    with pytest.raises(ValidationError, match=match):
        update_scenario_grid(book, portfolio, spec, **kw)
    assert book["IDX"] is before


def test_refusals(built):
    spec, book = built
    grid = book["IDX"]
    resized = _portfolio({**QUANTITIES, "put": -6.0})
    _refuses(book, resized, spec, "aware", at=AT.replace(tzinfo=None))
    _refuses(book, resized, spec, "before the build", at=TS - timedelta(minutes=1))
    _refuses(book, resized, spec, "after the grid's last column", at=grid.columns[-1].timestamp + timedelta(minutes=1))
    _refuses(book, _portfolio({**QUANTITIES, "put": -6.0}, env=flat_env(TS + timedelta(minutes=1))), spec,
             "valuation")
    _refuses(book, _portfolio({**QUANTITIES, "put": -6.0}, env=flat_env(TS, vol=0.21)), spec, "market")
    _refuses(book, resized, dataclasses.replace(spec, vol_bump=spec.vol_bump * 2.0), "spec")
    no_fp = ScenarioGridBook(grids={"IDX": dataclasses.replace(
        grid, provenance={k: v for k, v in grid.provenance.items() if k != "spec_fingerprint"})})
    _refuses(no_fp, resized, spec, "rebuild once with this version")
    blank = ScenarioGridBook(grids={"IDX": dataclasses.replace(
        grid, positions=tuple(dataclasses.replace(p, terms_fingerprint="") for p in grid.positions))})
    _refuses(blank, resized, spec, "rebuild once with this version")
    _refuses(book, resized, spec, "spot", spots={})
    _refuses(book, resized, spec, "spot axis", spots={"IDX": float(grid.spots[-1]) * 1.01})
    later, _ = update_scenario_grid(book, _portfolio(), spec, at=AT, spots={})
    _refuses(later, resized, spec, "last update", at=AT - timedelta(minutes=5))


def test_an_update_at_a_close_reads_the_before_side(built, monkeypatch):
    spec, book = built
    _no_solve(monkeypatch)
    grid = book["IDX"]
    close = next(c.timestamp for c in grid.columns if c.side is ColumnSide.AFTER)
    before = position_claims(grid, S1, close, side="before")["put"]
    new_book, _ = update_scenario_grid(book, _portfolio({**QUANTITIES, "put": -6.0}), spec, at=close,
                                       spots={"IDX": S1})
    put = _by_id(new_book["IDX"])["put"]
    assert put.opened_value == before
    assert put.realized_pnl == -4.0 * (before - _by_id(grid)["put"].opened_value)


def test_spots_rules(built, monkeypatch):
    spec, book = built
    _no_solve(monkeypatch)
    update_scenario_grid(book, _portfolio(), spec, at=AT, spots={})                       # no change: no spot needed
    new_book, _ = update_scenario_grid(book, _portfolio({**QUANTITIES, "put": -6.0}), spec, at=AT,
                                       spots={"IDX": S1, "ELSEWHERE": 5.0})              # an extra key is ignored
    assert _by_id(new_book["IDX"])["put"].quantity == -6.0
