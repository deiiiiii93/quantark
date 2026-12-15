"""Incremental scenario-grid update (spec 2026-12-07; plan Tasks 4-6): refusals, resizes, unwinds, adds, state."""
import dataclasses
import json
import math
from datetime import datetime, timedelta
from pathlib import Path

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


# --- Task 5: added, amended, provisional, new underlying ----------------------------------------------------------

from quantark.asset.equity.engine.analytical import BlackScholesEngine  # noqa: E402
from quantark.execution import load_scenario_grid  # noqa: E402
from quantark.execution.scenario_grid import update as update_mod  # noqa: E402
from quantark.execution.scenario_grid.builder import _axes_of  # noqa: E402
from quantark.execution.scenario_grid.update import missing_event_columns  # noqa: E402
from quantark.intraday import Fixing  # noqa: E402

from intraday.conftest import digital  # noqa: E402

STRIKE_DAY = datetime(2026, 9, 15)                     # TS's own date: struck at its close, after the build


def _sb2(ko=104.0, ki=75.0):
    return _position("sb2", dated_snowball(sse_calendar(), T0, months=7, ko=ko, ki=ki), -2.0,
                     SnowballPDESolver(PDEParams()))


def _with_fixings(spec, **fixings):
    return dataclasses.replace(spec, fixings={**dict(spec.fixings or {}), **fixings})


def _sb2_history(spec):
    return _history(dated_snowball(sse_calendar(), T0, months=7, ko=104.0), spec.session_calendar)


def _lone_solve(grid, position, env, spec):
    cand = builder_mod._prepare(position, env, spec)
    return builder_mod._solve_position(cand, None, False, **_axes_of(grid), spec=spec)


def test_an_added_snowball_is_solved_alone_and_equals_a_lone_solve(built):
    spec, book = built
    spec2 = _with_fixings(spec, sb2=_sb2_history(spec))
    portfolio = _portfolio(extra=(_sb2(),))
    env = portfolio.pricing_environments["IDX"]
    new_book, report = update_scenario_grid(book, portfolio, spec2, at=AT, spots={"IDX": S1})
    grid, old = new_book["IDX"], book["IDX"]
    assert report.underlyings["IDX"].added == ("sb2",) and report.underlyings["IDX"].solve_seconds > 0.0
    assert [p.position_id for p in grid.positions] == ["call", "put", "sb", "sb2"]
    added = _by_id(grid)["sb2"]
    lone = _lone_solve(old, _sb2(), env, spec2)
    assert added.states == lone.states and all(added.values[s].tobytes() == lone.values[s].tobytes()
                                               for s in lone.states)
    assert added.gate.samples and added.mesh == "own" and added.added_at == AT
    assert (added.opened_at, added.opened_spot) == (AT, S1)
    assert added.opened_value == position_claims(grid, S1, AT)["sb2"]
    for p in old.positions:
        assert all(p.values[s] is _by_id(grid)[p.position_id].values[s] for s in p.states)
    assert math.isclose(grid.pnl(S1, AT).value, old.pnl(S1, AT).value, rel_tol=1e-12, abs_tol=1e-9)


def test_an_amended_trade_is_resolved_and_its_old_pnl_kept(built):
    spec, book = built
    old = book["IDX"]
    v_old = position_claims(old, S1, AT)["sb"]
    amended = _position("sb", dated_snowball(sse_calendar(), T0, months=7, ki=74.0), -3.0,
                        SnowballPDESolver(PDEParams()))
    new_book, report = update_scenario_grid(book, _portfolio(extra=(amended,)), spec, at=AT, spots={"IDX": S1})
    grid = new_book["IDX"]
    assert report.underlyings["IDX"].amended == ("sb",) and report.underlyings["IDX"].added == ()
    (closed,) = grid.realized
    assert closed.position_id == "sb" and closed.amount == -3.0 * (v_old - _by_id(old)["sb"].opened_value)
    assert [p.position_id for p in grid.positions] == ["call", "put", "sb"]
    new_sb = _by_id(grid)["sb"]
    assert new_sb.added_at == AT and new_sb.values["alive"].tobytes() != _by_id(old)["sb"].values["alive"].tobytes()
    assert math.isclose(grid.pnl(S1, AT).value, old.pnl(S1, AT).value, rel_tol=1e-12, abs_tol=1e-9)


def test_a_fixing_off_the_columns_leaves_the_trade_uncovered_and_applies_the_rest(built, monkeypatch):
    spec, book = built
    spec2 = _with_fixings(spec, sb2=_sb2_history(spec))
    off = TS.replace(hour=10, minute=45) + timedelta(days=1)
    original = update_mod._event_timestamps
    monkeypatch.setattr(update_mod, "_event_timestamps", lambda cand: tuple(original(cand)) + (off,))
    new_book, report = update_scenario_grid(book, _portfolio({**QUANTITIES, "put": -6.0}, extra=(_sb2(),)), spec2,
                                            at=AT, spots={"IDX": S1})
    update = report.underlyings["IDX"]
    assert "not a column" in update.newly_uncovered["sb2"] and update.resized == {"put": (-4.0, -6.0)}
    assert _by_id(new_book["IDX"])["put"].quantity == -6.0
    assert new_book["IDX"].query(S1, AT).complete is False


def test_missing_event_columns(built):
    _, book = built
    grid = book["IDX"]
    paired = [c.timestamp for c in grid.columns if c.side is ColumnSide.AFTER]
    assert missing_event_columns(grid, paired) == ()
    off = TS.replace(hour=10, minute=45) + timedelta(days=1)
    assert missing_event_columns(grid, paired + [off]) == (off,)
    beyond = grid.columns[-1].timestamp + timedelta(days=30)
    before = TS - timedelta(days=30)
    assert missing_event_columns(grid, [beyond, before]) == ()


def test_rebuilt_axes_equal_the_builders(monkeypatch, tmp_path):
    seen = {}
    original = builder_mod._solve_position

    def capture(cand, layout, shared_failed, **kw):
        seen.update(kw)
        return original(cand, layout, shared_failed, **kw)

    monkeypatch.setattr(builder_mod, "_solve_position", capture)
    spec = _spec_for()
    book = build_scenario_grid(_portfolio({"call": 7.0}), spec)
    for grid in (book["IDX"], load_scenario_grid(book.save(tmp_path / "axes.npz"))["IDX"]):
        axes = _axes_of(grid)
        assert list(axes["instants"]) == list(seen["instants"])
        assert [i.kind for i in axes["instants"]] == [i.kind for i in seen["instants"]]
        assert tuple(axes["taus"]) == tuple(seen["taus"])                               # bitwise floats
        assert np.array_equal(axes["col_instant"], seen["col_instant"])
        assert np.array_equal(axes["after"], seen["after"])
        assert axes["spots"].tobytes() == seen["spots"].tobytes()


def test_an_add_with_a_fixing_after_the_build_is_prepared_on_build_time_inputs(built):
    spec, book = built
    sessions = spec.session_calendar
    observed = sessions.close_at(datetime(2026, 9, 16).date())                       # sb2's next KO observation
    at = datetime(2026, 9, 17, 10, 0, tzinfo=TS.tzinfo)
    history = _sb2_history(spec)
    spec_now = _with_fixings(spec, sb2=history + (Fixing(observed, 100.0),))
    portfolio = _portfolio(extra=(_sb2(),))
    new_book, report = update_scenario_grid(book, portfolio, spec_now, at=at, spots={"IDX": S1})
    assert report.underlyings["IDX"].added == ("sb2",), report.underlyings["IDX"].newly_uncovered
    lone = _lone_solve(book["IDX"], _sb2(), portfolio.pricing_environments["IDX"], _with_fixings(spec, sb2=history))
    assert _by_id(new_book["IDX"])["sb2"].values["alive"].tobytes() == lone.values["alive"].tobytes()


def test_a_zero_quantity_placeholder_is_solved_once_it_has_quantity_and_a_hopeless_entry_stays_put():
    spec = _spec_for()
    hopeless = _position("dig", digital(EXPIRY), 1.0, BlackScholesEngine())
    book = build_scenario_grid(_portfolio({"call": 7.0, "put": 0.0}, extra=(hopeless,)), spec)
    entries = {u.position_id: u for u in book["IDX"].uncovered}
    assert entries["put"].zero_quantity and set(entries) == {"put", "dig"}
    same, report = update_scenario_grid(book, _portfolio({"call": 7.0, "put": 0.0}, extra=(hopeless,)), spec,
                                        at=AT, spots={})
    assert set(report.underlyings["IDX"].unchanged) == {"call", "put", "dig"}
    assert report.underlyings["IDX"].newly_uncovered == {}
    new_book, report = update_scenario_grid(book, _portfolio({"call": 7.0, "put": -2.0}, extra=(hopeless,)), spec,
                                            at=AT, spots={"IDX": S1})
    assert report.underlyings["IDX"].added == ("put",) and _by_id(new_book["IDX"])["put"].quantity == -2.0
    assert [u.position_id for u in new_book["IDX"].uncovered] == ["dig"]


def test_a_same_day_note_is_provisional_and_resolved_when_its_terms_move(built):
    spec, book = built

    def fresh(initial_price):
        note = dated_snowball(sse_calendar(), STRIKE_DAY, months=2)
        note.initial_price = initial_price
        return _position("fresh", note, 1.0, SnowballPDESolver(PDEParams()))

    first, report = update_scenario_grid(book, _portfolio(extra=(fresh(100.0),)), spec, at=AT, spots={"IDX": S1})
    assert report.underlyings["IDX"].added == ("fresh",) and report.underlyings["IDX"].provisional == ("fresh",)
    assert _by_id(first["IDX"])["fresh"].provisional_terms and first["IDX"].query(S1, AT).complete is False
    later = AT + timedelta(minutes=30)
    second, report = update_scenario_grid(first, _portfolio(extra=(fresh(101.0),)), spec, at=later,
                                          spots={"IDX": S1})
    assert report.underlyings["IDX"].amended == ("fresh",)


def test_a_trade_on_a_new_underlying_builds_that_grid(built):
    spec, book = built
    other = _position("call2", _option(OptionType.CALL), 5.0, EuropeanPDESolver(PDEParams()), underlying="IDX2")
    portfolio = _portfolio(extra=(other,))
    portfolio.pricing_environments["IDX2"] = flat_env(TS, spot=50.0)
    new_book, report = update_scenario_grid(book, portfolio, spec, at=AT, spots={"IDX": S1, "IDX2": 50.5})
    grid = new_book["IDX2"]
    assert report.underlyings["IDX2"].added == ("call2",) and grid.updated_at == AT
    call2 = _by_id(grid)["call2"]
    assert (call2.opened_at, call2.opened_spot, call2.added_at) == (AT, 50.5, AT)
    assert call2.opened_value == position_claims(grid, 50.5, AT)["call2"]
    assert math.isclose(grid.pnl(50.5, AT).value, 0.0, abs_tol=1e-9)
    assert set(report.underlyings["IDX"].unchanged) == {"call", "put", "sb"}
    portfolio.pricing_environments["IDX2"] = flat_env(TS + timedelta(minutes=1), spot=50.0)
    with pytest.raises(ValidationError, match="build instant"):
        update_scenario_grid(book, portfolio, spec, at=AT, spots={"IDX": S1, "IDX2": 50.5})


def test_an_id_moving_underlying_is_an_unwind_and_an_add(built):
    spec, book = built
    moved = _position("call", _option(OptionType.CALL), 7.0, EuropeanPDESolver(PDEParams()), underlying="IDX2")
    portfolio = _portfolio({"put": -4.0, "sb": -3.0}, extra=(moved,))
    portfolio.pricing_environments["IDX2"] = flat_env(TS)
    new_book, report = update_scenario_grid(book, portfolio, spec, at=AT, spots={"IDX": S1, "IDX2": S1})
    assert report.underlyings["IDX"].unwound == ("call",) and report.underlyings["IDX2"].added == ("call",)
    assert "call" not in _by_id(new_book["IDX"]) and "call" in _by_id(new_book["IDX2"])


def test_two_updates_through_save_and_load(built, tmp_path):
    spec, book = built
    call3 = _position("call3", _option(OptionType.CALL, strike=102.0), 2.0, EuropeanPDESolver(PDEParams()))
    portfolio = _portfolio({**QUANTITIES, "put": -6.0}, extra=(call3,))
    first, _ = update_scenario_grid(book, _portfolio({"call": 7.0, "sb": -3.0}, extra=(call3,)), spec, at=AT,
                                    spots={"IDX": S1})                                   # unwinds the put
    first, _ = update_scenario_grid(first, portfolio, spec, at=AT, spots={"IDX": S1})    # and books it again
    path = first.save(tmp_path / "first.npz")
    jsonschema = pytest.importorskip("jsonschema")
    schema = json.loads((Path(__file__).resolve().parents[2] / "docs" / "execution" / "schemas"
                         / "scenario-grid.v1.schema.json").read_text())
    with np.load(path, allow_pickle=False) as npz:
        manifest = json.loads(str(npz["manifest"]))
    assert manifest["underlyings"][0]["realized"] and manifest["underlyings"][0]["updated_at"]
    jsonschema.validate(manifest, schema)
    loaded = load_scenario_grid(path)
    later = AT + timedelta(minutes=30)
    second, report = update_scenario_grid(loaded, portfolio, spec, at=later, spots={"IDX": 99.0})
    update = report.underlyings["IDX"]
    assert set(update.unchanged) == {"call", "put", "sb", "call3"} and not (update.added or update.amended)
    for s, t in ((99.0, later), (102.5, first["IDX"].columns[-1].timestamp)):
        assert math.isclose(second["IDX"].pnl(s, t).value, first["IDX"].pnl(s, t).value, rel_tol=1e-12,
                            abs_tol=1e-9)
    assert len(second["IDX"].provenance["updates"]) == 3


# --- Task 6: intraday lifecycle events as state changes (O5) -----------------------------------------------------

from quantark.asset.equity.lifecycle import AutocallableLifecycleState, ValuationPoint  # noqa: E402

TIMED = ValuationPoint(date=datetime(2026, 9, 15, 10, 30))         # an explicit intraday checkpoint in (TS, AT]
TODAY = ValuationPoint(date=datetime(2026, 9, 15))                 # date-only: covers 09-15's close, after AT
NEXT_MORNING = datetime(2026, 9, 16, 10, 0, tzinfo=TS.tzinfo)


def _with_state(pid, state, quantity=None):
    """The book's position ``pid`` carrying ``state`` (a lifecycle checkpoint recorded after the build)."""
    position = _portfolio().positions[pid]
    if quantity is not None:
        position.quantity = float(quantity)
    position.lifecycle_state = state
    return position


def _knocked_in(point=TIMED):
    return AutocallableLifecycleState(knocked_in=True, ki_date=datetime(2026, 9, 15), valuation_point=point)


def _ki_value(grid, spot, t):
    return grid.query(spot, t, states={"sb": "ki"}).per_position["sb"]["pv"] / QUANTITIES["sb"]


@pytest.mark.parametrize("point, at", [(TIMED, AT), (TODAY, NEXT_MORNING)], ids=["timed-intraday", "date-only"])
def test_a_recorded_knock_in_switches_to_the_ki_branch_without_a_solve(built, monkeypatch, point, at):
    spec, book = built
    _no_solve(monkeypatch)
    old = book["IDX"]
    assert "ki" in _by_id(old)["sb"].states and _by_id(old)["sb"].default_state == "alive"
    new_book, report = update_scenario_grid(book, _portfolio(extra=(_with_state("sb", _knocked_in(point)),)), spec,
                                            at=at, spots={"IDX": S1})
    grid = new_book["IDX"]
    sb = _by_id(grid)["sb"]
    assert report.underlyings["IDX"].state_changed == {"sb": "ki"} and sb.default_state == "ki"
    assert sb.values["ki"] is _by_id(old)["sb"].values["ki"]
    q, v_alive = QUANTITIES["sb"], position_claims(old, S1, at)["sb"]
    jump = q * (_ki_value(old, S1, at) - v_alive)                    # the event's P&L (spec A1)
    assert math.isclose(grid.pnl(S1, at).value - old.pnl(S1, at).value, jump, rel_tol=1e-9, abs_tol=1e-9)
    later = old.columns[-1].timestamp
    for s in (97.0, 103.5):                                          # telescoping: q x (V_ki(s, t) - v0)
        assert math.isclose(grid.pnl(s, later).value, old.pnl(s, later, states={"sb": "ki"}).value,
                            rel_tol=1e-9, abs_tol=1e-9)


def test_a_knock_in_after_the_build_still_says_which_levels_are_knock_in_levels(built, monkeypatch):
    """What a reader needs to drop the KI barrier (75) of a note that knocked in after the build, without a re-solve:
    the grid records it as a knock-in level, and the note's state. quantark-workstation tests its ladder on this."""
    spec, book = built
    _no_solve(monkeypatch)
    old = book["IDX"]
    assert _by_id(old)["sb"].ki_levels == (75.0,)
    new_book, _ = update_scenario_grid(book, _portfolio(extra=(_with_state("sb", _knocked_in()),)), spec,
                                       at=AT, spots={"IDX": S1})
    sb = _by_id(new_book["IDX"])["sb"]
    levels = {level for at in sb.event_levels.values() for level in at} | set(sb.continuous_levels)
    assert sb.default_state == "ki" and sb.ki_levels == (75.0,) and levels >= {75.0, 103.0}


def test_a_routine_checkpoint_roll_is_not_a_change(built, monkeypatch):
    spec, book = built
    _no_solve(monkeypatch)
    rolled = _with_state("sb", AutocallableLifecycleState(valuation_point=TIMED))
    new_book, report = update_scenario_grid(book, _portfolio(extra=(rolled,)), spec, at=AT, spots={})
    assert "sb" in report.underlyings["IDX"].unchanged and report.underlyings["IDX"].state_changed == {}
    assert _by_id(new_book["IDX"])["sb"] is _by_id(book["IDX"])["sb"]


def test_a_knock_out_closes_at_zero_claim_and_flags_cash(built, monkeypatch):
    spec, book = built
    _no_solve(monkeypatch)
    out = AutocallableLifecycleState(alive=False, knocked_out=True, ko_date=datetime(2026, 9, 15),
                                     valuation_point=TIMED)
    new_book, report = update_scenario_grid(book, _portfolio(extra=(_with_state("sb", out),)), spec, at=AT,
                                            spots={"IDX": S1})
    grid = new_book["IDX"]
    assert report.underlyings["IDX"].state_changed == {"sb": "ended"} and "sb" not in _by_id(grid)
    (closed,) = grid.realized
    assert closed.cash_outside and closed.amount == QUANTITIES["sb"] * (0.0 - _by_id(book["IDX"])["sb"].opened_value)
    assert grid.pnl(S1, AT).cash_events_between is True


def test_an_amended_trade_that_knocked_out_after_the_build_closes_at_zero_claim_without_a_solve(built, monkeypatch):
    """A7 edge: new terms AND a knock-out checkpoint after the build in one update. The claim after a knock-out is 0
    whatever the terms say, so the old segment closes at 0 with the cash flag and nothing is solved."""
    spec, book = built
    _no_solve(monkeypatch)
    amended = _position("sb", dated_snowball(sse_calendar(), T0, months=7, ki=74.0), QUANTITIES["sb"],
                        SnowballPDESolver(PDEParams()))
    amended.lifecycle_state = AutocallableLifecycleState(alive=False, knocked_out=True,
                                                         ko_date=datetime(2026, 9, 15), valuation_point=TIMED)
    new_book, report = update_scenario_grid(book, _portfolio(extra=(amended,)), spec, at=AT, spots={"IDX": S1})
    grid = new_book["IDX"]
    update = report.underlyings["IDX"]
    assert update.state_changed == {"sb": "ended"} and update.amended == () and "sb" not in _by_id(grid)
    (closed,) = grid.realized
    assert closed.cash_outside and closed.amount == QUANTITIES["sb"] * (0.0 - _by_id(book["IDX"])["sb"].opened_value)


def test_a_knocked_in_barrier_without_a_ki_branch_is_uncovered(built, monkeypatch):
    spec, book = built
    _no_solve(monkeypatch)
    assert "ki" not in _by_id(book["IDX"])["call"].states
    new_book, report = update_scenario_grid(book, _portfolio(extra=(_with_state("call", _knocked_in()),)), spec,
                                            at=AT, spots={"IDX": S1})
    assert "rebuild" in report.underlyings["IDX"].newly_uncovered["call"]
    assert "call" not in _by_id(new_book["IDX"]) and new_book["IDX"].query(S1, AT).complete is False
    # CP2 finding 2: the entry settles -- the next update solves nothing and needs no spot
    again, report = update_scenario_grid(new_book, _portfolio(extra=(_with_state("call", _knocked_in()),)), spec,
                                         at=AT + timedelta(minutes=30), spots={})
    assert "call" in report.underlyings["IDX"].unchanged and report.underlyings["IDX"].newly_uncovered == {}


def test_a_date_only_checkpoint_for_today_is_uncovered_rebuild(built, monkeypatch):
    spec, book = built
    _no_solve(monkeypatch)
    new_book, report = update_scenario_grid(book, _portfolio(extra=(_with_state("sb", _knocked_in(TODAY)),)), spec,
                                            at=AT, spots={"IDX": S1})
    assert "rebuild" in report.underlyings["IDX"].newly_uncovered["sb"]
    assert [u.position_id for u in new_book["IDX"].uncovered] == ["sb"]
    again, report = update_scenario_grid(new_book, _portfolio(extra=(_with_state("sb", _knocked_in(TODAY)),)), spec,
                                         at=AT + timedelta(minutes=30), spots={})
    assert "sb" in report.underlyings["IDX"].unchanged and report.underlyings["IDX"].newly_uncovered == {}


def test_a_ki_branch_whose_booking_later_says_not_knocked_in_is_uncovered(built, monkeypatch):
    spec, book = built
    _no_solve(monkeypatch)
    switched, _ = update_scenario_grid(book, _portfolio(extra=(_with_state("sb", _knocked_in()),)), spec, at=AT,
                                       spots={"IDX": S1})
    corrected = _with_state("sb", AutocallableLifecycleState(valuation_point=TIMED))
    _, report = update_scenario_grid(switched, _portfolio(extra=(corrected,)), spec, at=AT + timedelta(minutes=30),
                                     spots={"IDX": S1})
    assert "rebuild" in report.underlyings["IDX"].newly_uncovered["sb"]


def test_an_untouched_underlying_past_its_last_column_does_not_refuse_the_update(built, monkeypatch):
    spec, book = built
    _no_solve(monkeypatch)
    grid = book["IDX"]
    short = dataclasses.replace(grid, underlying="IDX2", positions=(), uncovered=(), columns=grid.columns[:2])
    two = ScenarioGridBook(grids={"IDX": grid, "IDX2": short})
    portfolio = _portfolio({**QUANTITIES, "put": -6.0})
    portfolio.pricing_environments["IDX2"] = flat_env(TS)
    new_book, report = update_scenario_grid(two, portfolio, spec, at=AT, spots={"IDX": S1})
    assert report.underlyings["IDX"].resized == {"put": (-4.0, -6.0)}
    # a populated, unchanged grid past its last column, with its spot supplied anyway (CP2 re-review)
    expired = grid.columns[-1].timestamp + timedelta(days=1)
    _, report = update_scenario_grid(book, _portfolio(), spec, at=expired, spots={"IDX": S1})
    assert set(report.underlyings["IDX"].unchanged) == {"call", "put", "sb"}


def test_an_uncovered_trade_that_later_ends_is_dropped(built, monkeypatch):
    spec, book = built
    _no_solve(monkeypatch)
    first, _ = update_scenario_grid(book, _portfolio(extra=(_with_state("call", _knocked_in()),)), spec, at=AT,
                                    spots={"IDX": S1})
    out = AutocallableLifecycleState(alive=False, knocked_out=True, ko_date=datetime(2026, 9, 15),
                                     valuation_point=TIMED)
    second, report = update_scenario_grid(first, _portfolio(extra=(_with_state("call", out),)), spec,
                                          at=AT + timedelta(minutes=30), spots={})
    assert "call" in report.underlyings["IDX"].unwound and second["IDX"].uncovered == ()


def test_closed_ids_stay_closed_on_the_next_update(built, monkeypatch):
    spec, book = built
    _no_solve(monkeypatch)
    out = AutocallableLifecycleState(alive=False, knocked_out=True, ko_date=datetime(2026, 9, 15),
                                     valuation_point=TIMED)

    def today():
        return _portfolio({**QUANTITIES, "put": 0.0}, extra=(_with_state("sb", out),))

    first, report = update_scenario_grid(book, today(), spec, at=AT, spots={"IDX": S1})
    assert report.underlyings["IDX"].unwound == ("put",) and report.underlyings["IDX"].state_changed == {"sb": "ended"}
    second, report = update_scenario_grid(first, today(), spec, at=AT + timedelta(minutes=30), spots={})
    update = report.underlyings["IDX"]
    assert not (update.added or update.unwound or update.newly_uncovered or update.state_changed)
    assert second["IDX"].uncovered == () and [r.position_id for r in second["IDX"].realized] == ["put", "sb"]


def test_a_trade_added_already_knocked_in_opens_on_ki_and_one_knocked_out_never_lands(built):
    spec, book = built
    spec2 = _with_fixings(spec, sb2=_sb2_history(spec))
    entered_ki = _sb2()
    entered_ki.lifecycle_state = _knocked_in()
    new_book, report = update_scenario_grid(book, _portfolio(extra=(entered_ki,)), spec2, at=AT, spots={"IDX": S1})
    sb2 = _by_id(new_book["IDX"])["sb2"]
    assert report.underlyings["IDX"].added == ("sb2",) and sb2.default_state == "ki"
    assert sb2.opened_value == position_claims(new_book["IDX"], S1, AT)["sb2"]       # opened on the ki branch
    assert math.isclose(new_book["IDX"].pnl(S1, AT).value, book["IDX"].pnl(S1, AT).value, rel_tol=1e-12,
                        abs_tol=1e-9)
    gone = _sb2()
    gone.lifecycle_state = AutocallableLifecycleState(alive=False, knocked_out=True, ko_date=datetime(2026, 9, 15),
                                                      valuation_point=TIMED)
    # CP2 finding 3: a trade booked already knocked out holds no claim -- never solved, no spot needed, every time
    with pytest.MonkeyPatch.context() as mp:
        _no_solve(mp)
        new_book, report = update_scenario_grid(book, _portfolio(extra=(gone,)), spec2, at=AT, spots={})
        again, report2 = update_scenario_grid(new_book, _portfolio(extra=(gone,)), spec2,
                                              at=AT + timedelta(minutes=30), spots={})
    for r in (report, report2):
        assert r.underlyings["IDX"].added == () and "sb2" in r.underlyings["IDX"].unchanged
    assert "sb2" not in _by_id(new_book["IDX"]) and new_book["IDX"].realized == ()


def test_a_new_underlying_applies_recorded_outcomes_on_arrival(built):
    spec, book = built
    cal = sse_calendar()

    def on_idx2(pid, state):
        position = _position(pid, dated_snowball(cal, T0, months=7), -2.0, SnowballPDESolver(PDEParams()),
                             underlying="IDX2")
        position.lifecycle_state = state
        return position

    out = AutocallableLifecycleState(alive=False, knocked_out=True, ko_date=datetime(2026, 9, 15),
                                     valuation_point=TIMED)
    history = _history(dated_snowball(cal, T0, months=7), spec.session_calendar)
    spec2 = _with_fixings(spec, kin=history, kout=history)
    portfolio = _portfolio(extra=(on_idx2("kin", _knocked_in()), on_idx2("kout", out)))
    portfolio.pricing_environments["IDX2"] = flat_env(TS)
    new_book, report = update_scenario_grid(book, portfolio, spec2, at=AT, spots={"IDX": S1, "IDX2": S1})
    grid = new_book["IDX2"]
    assert [p.position_id for p in grid.positions] == ["kin"] and _by_id(grid)["kin"].default_state == "ki"
    assert report.underlyings["IDX2"].added == ("kin",) and report.underlyings["IDX2"].state_changed == {"kin": "ki"}
    assert "kout" in report.underlyings["IDX2"].unchanged             # booked already ended: never built
    assert _by_id(grid)["kin"].opened_value == position_claims(grid, S1, AT)["kin"]          # opened on ki
    assert math.isclose(grid.pnl(S1, AT).value, 0.0, abs_tol=1e-9)
