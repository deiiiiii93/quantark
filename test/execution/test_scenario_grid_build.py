"""Scenario-grid builder (spec D6-D11, A1, A2, A5, A6, A11, A12, A14; AC6, AC7 d/g, AC8, AC13)."""
import dataclasses
from datetime import datetime

import numpy as np
import pytest

from quantark.asset.equity.engine.analytical import BlackScholesEngine
from quantark.asset.equity.engine.pde import (AmericanPDESolver, BarrierPDESolver, EuropeanPDESolver,
                                              SnowballPDESolver)
from quantark.asset.equity.param import PDEParams
from quantark.asset.equity.product.option import AmericanOption, EuropeanVanillaOption
from quantark.asset.equity.product.option.barrier_option import BarrierOption
from quantark.asset.equity.product.option.observation_schedule import ObservationRecord, ObservationSchedule
from quantark.execution import PricingSession, ScenarioGridBook, ScenarioGridSpec, build_scenario_grid
from quantark.execution.scenario_grid import MEASURES, ColumnSide, GridGate
from quantark.intraday import Fixing, IntradayValuationRequest, VarianceProfile, value_intraday
from quantark.intraday.events import resolve_timeline
from quantark.param import GridVolSurface
from quantark.portfolio.equity.portfolio import EquityPortfolio
from quantark.portfolio.equity.position import EquityPosition
from quantark.util.enum.option_enums import BarrierType, ObservationType, OptionType
from quantark.util.exceptions import ValidationError

from intraday.conftest import SHANGHAI, dated_snowball, digital, flat_env

T0 = datetime(2026, 3, 16)
TS = datetime(2026, 9, 15, 10, 0, tzinfo=SHANGHAI)            # Tuesday morning; the snowball observes on 09-16
EXPIRY = datetime(2026, 10, 15)
DESK = VarianceProfile("desk", "1", 244, 0.25, (0.35, 0.35), (0.05,))
PV, DELTA, GAMMA, THETA, VEGA = range(5)
WEEKLY = [datetime(2026, 9, 18), datetime(2026, 9, 24), datetime(2026, 10, 9), datetime(2026, 10, 15)]


@pytest.fixture(scope="module")
def sse_calendar():
    from quantark.util.calendar import CalendarType, create_calendar

    return create_calendar(CalendarType.CHINA_SSE, year_range=(2026, 2028))


@pytest.fixture(scope="module")
def sse_sessions(sse_calendar):
    from datetime import time

    from quantark.intraday import TradingSession, TradingSessionCalendar

    return TradingSessionCalendar(name="SSE", tz=SHANGHAI, calendar=sse_calendar,
                                  sessions=(TradingSession(time(9, 30), time(11, 30)),
                                            TradingSession(time(13, 0), time(15, 0))))


def _position(pid, product, quantity, engine, underlying="IDX"):
    return EquityPosition(product=product, quantity=quantity, entry_price=0.0, underlying=underlying, engine=engine,
                          entry_timestamp=TS, position_id=pid)


def _history(product, sessions, level=100.0):
    timeline = resolve_timeline(product, sessions, flat_env(TS))
    return tuple(Fixing(t, level) for t in sorted({e.timestamp for e in timeline.events if e.timestamp < TS}))


def _barrier(kind, observation, barrier=110.0):
    schedule = (ObservationSchedule(records=[ObservationRecord(observation_date=d, barrier=barrier) for d in WEEKLY])
                if observation is ObservationType.DISCRETE else None)
    return BarrierOption(strike=100.0, option_type=OptionType.CALL, barrier=barrier, barrier_type=kind,
                         exercise_date=EXPIRY, observation_type=observation, observation_schedule=schedule)


def _vanilla(strike, option_type, multiplier=1.0):
    return EuropeanVanillaOption(strike=strike, option_type=option_type, exercise_date=EXPIRY,
                                 contract_multiplier=multiplier)


def _spec(sessions, fixings=None, **kw):
    kw.setdefault("horizon_trading_days", 3)
    kw.setdefault("spot_step", 0.01)
    return ScenarioGridSpec(session_calendar=sessions, variance_profile=DESK, fixings=fixings, **kw)


@pytest.fixture(scope="module")
def book(sse_calendar, sse_sessions):
    snowball = dated_snowball(sse_calendar, T0, months=7)
    smile_env = flat_env(TS)
    smile_env.vol_surface = GridVolSurface(strikes=[80.0, 100.0, 120.0], maturities=[0.1, 1.0],
                                           iv_grid=np.array([[0.25, 0.20, 0.22], [0.24, 0.20, 0.21]]))
    portfolio = EquityPortfolio("desk", {"IDX": flat_env(TS), "SMILE": smile_env})
    positions = [
        _position("call", _vanilla(100.0, OptionType.CALL, multiplier=10.0), 7.0, EuropeanPDESolver(PDEParams())),
        _position("put", _vanilla(98.0, OptionType.PUT), -4.0, BlackScholesEngine()),
        _position("amer", AmericanOption(strike=102.0, option_type=OptionType.CALL, exercise_date=EXPIRY), 2.0,
                  AmericanPDESolver(PDEParams())),
        _position("digital", digital(EXPIRY), 1.0, BlackScholesEngine()),
        _position("sb", snowball, -3.0, SnowballPDESolver(PDEParams())),
        _position("ko_cont", _barrier(BarrierType.UP_OUT, ObservationType.CONTINUOUS, barrier=115.0), 1.0,
                  BarrierPDESolver(PDEParams())),
        _position("ki", _barrier(BarrierType.UP_IN, ObservationType.DISCRETE), 5.0, BarrierPDESolver(PDEParams())),
        _position("legs", _vanilla(101.0, OptionType.CALL), 1.0, EuropeanPDESolver(PDEParams())),
        _position("smiled", _vanilla(100.0, OptionType.CALL), 1.0, EuropeanPDESolver(PDEParams()), underlying="SMILE"),
    ]
    positions[-2].cash_legs = [object()]
    for p in positions:
        portfolio.positions[p.position_id] = p
    spec = _spec(sse_sessions, fixings={"sb": _history(snowball, sse_sessions)})
    return portfolio, spec, build_scenario_grid(portfolio, spec)


def _reference(portfolio, spec, pid, engine=None):
    p = portfolio.positions[pid]
    request = IntradayValuationRequest(
        product=p.product, pricing_env=portfolio.pricing_environments[p.underlying],
        session_calendar=spec.session_calendar, variance_profile=spec.variance_profile,
        fixings=spec.fixings.get(pid, ()), greeks=("delta", "gamma"), greek_convention="point")
    return value_intraday(engine or p.engine, request)


def test_the_book_has_one_grid_per_underlying_with_covered_and_uncovered_positions(book):
    portfolio, spec, built = book
    assert isinstance(built, ScenarioGridBook) and built.underlyings == ("IDX", "SMILE")
    grid = built["IDX"]
    assert [p.position_id for p in grid.positions] == ["call", "put", "amer", "sb", "ko_cont", "ki", "legs"]
    assert [(u.position_id, u.product_type) for u in grid.uncovered] == [("digital", "CashOrNothingDigitalOption")]
    assert "1D" in grid.uncovered[0].reason
    assert grid.built_at == TS and grid.spot0 == 100.0 and len(grid.spots) == 21 and grid.spots[10] == 100.0
    assert grid.measures == MEASURES and grid.build_seconds > 0.0
    shape = (5, len(grid.columns), 21)
    for p in grid.positions:
        assert p.live.shape == (len(grid.columns),) and p.default_state == "alive"
        for state in p.states:
            assert p.values[state].shape == shape
    by_id = {p.position_id: p for p in grid.positions}
    assert by_id["call"].quantity == 7.0 and by_id["call"].contract_multiplier == 10.0
    assert by_id["call"].unit_notional == 1000.0 and by_id["sb"].unit_notional == 100.0
    assert by_id["sb"].quantity == -3.0 and by_id["sb"].states == ("alive", "ki")
    assert by_id["ki"].states == ("alive", "ki") and by_id["call"].states == ("alive",)
    assert by_id["legs"].legs_excluded and not by_id["call"].legs_excluded
    # the smile underlying: every position uncovered, the grid still exists and totals zero
    smile = built["SMILE"]
    assert smile.positions == () and "strike-dependent" in smile.uncovered[0].reason
    assert np.array_equal(smile.total(), np.zeros((5, len(smile.columns), 21)))


def test_smooth_positions_share_a_mesh_and_bounded_or_composite_ones_solve_on_their_own(book):
    _, _, built = book
    mesh = {p.position_id: p.mesh for p in built["IDX"].positions}
    assert mesh == {"call": "shared", "put": "shared", "amer": "shared", "sb": "shared", "legs": "shared",
                    "ko_cont": "own", "ki": "own"}
    assert built["IDX"].provenance["shared_mesh"]["members"] == ["call", "put", "amer", "sb", "legs"]


def test_every_position_is_inside_the_gate_and_the_recorded_gaps_are_the_measured_ones(book):
    portfolio, spec, built = book
    grid = built["IDX"]
    j0 = 10
    for p in grid.positions:
        record = p.gate
        print(f"GATE {p.position_id}: mesh {p.mesh} samples {len(record.samples)} skipped {record.skipped} "
              f"max |dPV| {record.max_pv_gap_bp:.4f} bp max |dDelta| {record.max_delta_gap:.3e} passed {record.passed}")
        assert record.passed and record.samples and not record.shared_mesh_failed, p.position_id
        for s in record.samples:
            assert s.passed and s.pv_gap_bp <= spec.gate.pv_bp
            assert s.pv_gap_bp == abs(s.pv_grid - s.pv_ref) / p.unit_notional * 1e4
            if not np.isnan(s.delta_ref):
                assert s.delta_gap == abs(s.delta_grid - s.delta_ref)
                assert s.delta_tol == max(0.01 * abs(s.delta_ref), 1e-3 * p.contract_multiplier)
        instants = {s.timestamp for s in record.samples}
        assert TS in instants and len(instants) >= 3
        spots = {round(s.spot / 100.0, 4) for s in record.samples}
        assert spots <= {0.90, 0.95, 1.00, 1.05, 1.10} and 1.0 in spots
        # the (spot0, now) sample is the independently recomputed route value
        here = next(s for s in record.samples if s.timestamp == TS and s.spot == 100.0)
        engine = EuropeanPDESolver(PDEParams()) if p.position_id == "put" else None
        ref = _reference(portfolio, spec, p.position_id, engine)
        assert here.pv_ref == ref.contingent_pv and here.delta_ref == ref.greek("delta").value
        assert here.pv_grid == p.values["alive"][PV, 0, j0] and here.delta_grid == p.values["alive"][DELTA, 0, j0]


def test_totals_at_spot0_now_are_the_quantity_weighted_route_values(book):
    portfolio, spec, built = book
    grid = built["IDX"]
    total = grid.total()
    pv = delta = pv_tol = delta_tol = 0.0
    for p in grid.positions:
        engine = EuropeanPDESolver(PDEParams()) if p.position_id == "put" else None
        ref = _reference(portfolio, spec, p.position_id, engine)
        pv += p.quantity * ref.contingent_pv
        delta += p.quantity * ref.greek("delta").value
        pv_tol += abs(p.quantity) * spec.gate.pv_bp * 1e-4 * p.unit_notional
        delta_tol += abs(p.quantity) * max(0.01 * abs(ref.greek("delta").value), 1e-3 * p.contract_multiplier)
    print(f"TOTAL pv {total[PV, 0, 10]!r} ref {pv!r} (tol {pv_tol:.3e}); delta {total[DELTA, 0, 10]!r} ref {delta!r} "
          f"(tol {delta_tol:.3e})")
    assert abs(total[PV, 0, 10] - pv) <= pv_tol
    assert abs(total[DELTA, 0, 10] - delta) <= delta_tol
    # signs and multipliers: the long x10 call dominates the delta, the short snowball is short the claim
    call = next(p for p in grid.positions if p.position_id == "call")
    assert call.values["alive"][DELTA, 0, 10] > 4.0          # ~0.5 x multiplier 10, per contract
    explicit = np.zeros_like(total)
    for p in grid.positions:
        explicit = explicit + p.quantity * p.values[p.default_state]
    assert np.array_equal(total, explicit, equal_nan=True)
    assert np.isnan(total[THETA]).any() and not np.isnan(total[[PV, DELTA, GAMMA, VEGA]]).any()


def test_query_on_the_built_book_matches_the_route_per_position(book):
    portfolio, spec, built = book
    grid = built["IDX"]
    got = grid.query(100.0, TS)
    total = grid.total()
    assert got.pv == total[PV, 0, 10] and got.delta == total[DELTA, 0, 10] and got.gamma == total[GAMMA, 0, 10]
    assert not got.complete and got.uncovered_positions == ("digital",) and got.legs_excluded_positions == ("legs",)
    assert got.gate_failed_positions == ()
    for pid in ("call", "put"):                      # smooth fixtures: x10 multiplier long, short put
        p = next(q for q in grid.positions if q.position_id == pid)
        ref = _reference(portfolio, spec, pid, EuropeanPDESolver(PDEParams()) if pid == "put" else None)
        mine = got.per_position[pid]
        print(f"QUERY {pid}: pv {mine['pv']!r} vs {p.quantity * ref.contingent_pv!r}; delta {mine['delta']!r} vs "
              f"{p.quantity * ref.greek('delta').value!r}; gamma {mine['gamma']!r} vs "
              f"{p.quantity * ref.greek('gamma').value!r}")
        assert abs(mine["pv"] - p.quantity * ref.contingent_pv) <= abs(p.quantity) * 1e-4 * p.unit_notional
        assert mine["delta"] == pytest.approx(p.quantity * ref.greek("delta").value, rel=0.01)
        assert mine["gamma"] == pytest.approx(p.quantity * ref.greek("gamma").value, rel=0.05)
        assert mine["delta"] > 0.0                                           # long call; short put is long delta
    assert got.per_position["call"]["delta"] > 25.0                          # 7 contracts x multiplier 10 x ~0.5
    assert got.per_position["sb"]["pv"] == -3.0 * next(q for q in grid.positions
                                                       if q.position_id == "sb").values["alive"][PV, 0, 10]
    pnl = grid.pnl(101.0, TS)
    assert pnl.value == grid.query(101.0, TS).pv - got.pv and not pnl.cash_events_between
    assert grid.pnl(101.0, grid.columns[-1].timestamp).cash_events_between   # the snowball observes on the way


def test_columns_theta_and_before_after_sides(book):
    _, _, built = book
    grid = built["IDX"]
    cols = grid.columns
    assert cols[0].timestamp == TS and cols[0].side is ColumnSide.AT and cols[0].tau == 0.0
    stamp = lambda c: c.timestamp.astimezone(SHANGHAI).strftime("%m-%d %H:%M")      # noqa: E731
    closes = [stamp(c) for c in cols if c.side is ColumnSide.AFTER]
    assert closes == ["09-15 15:00", "09-16 15:00", "09-17 15:00", "09-18 15:00"]
    by_id = {p.position_id: p for p in grid.positions}
    instants = sorted({c.timestamp for c in cols})
    next_before = {}                                     # column -> the next instant's before/at column
    for k, c in enumerate(cols):
        later = [i for i, d in enumerate(cols) if d.timestamp > c.timestamp and d.side is not ColumnSide.AFTER]
        next_before[k] = later[0] if later else None
    gaps = grid.theta_gap_seconds
    assert gaps[0] == 1800.0 and np.isnan(gaps[-1]) and np.isnan(gaps[-2])
    assert gaps[[stamp(c) for c in cols].index("09-15 11:30")] == 5400.0             # the lunch break

    call = by_id["call"].values["alive"]
    for k, c in enumerate(cols):
        if next_before[k] is None:
            assert np.all(np.isnan(call[THETA, k]))
        else:
            assert np.array_equal(call[THETA, k], call[PV, next_before[k]] - call[PV, k])
        if c.side is ColumnSide.AFTER:                    # no event of the call at any close in the horizon
            assert np.array_equal(call[:, k], call[:, k - 1], equal_nan=True)
    assert np.all(by_id["call"].live) and by_id["call"].event_levels == {}

    # the snowball observes on 09-16: theta is NaN there (both sides), the after column knocks out above 103
    sb = by_id["sb"]
    obs = [k for k, c in enumerate(cols) if stamp(c) == "09-16 15:00"]
    assert len(obs) == 2 and set(obs) <= set(sb.event_levels) and 103.0 in sb.event_levels[obs[0]]
    values = sb.values["alive"]
    assert np.all(np.isnan(values[THETA, obs]))
    other = [k for k in range(len(cols)) if k not in obs and next_before[k] is not None]
    assert not np.any(np.isnan(values[THETA, other]))
    above = grid.spots >= 104.0
    before, after = values[PV, obs[0]], values[PV, obs[1]]
    assert np.allclose(after[above], after[above][0], rtol=1e-12, atol=0.0) and after[above][0] > 0.0   # the KO cash
    assert np.all(values[DELTA, obs[1]][above] == 0.0) or np.allclose(values[DELTA, obs[1]][above], 0.0, atol=1e-9)
    assert not np.allclose(before[above], after[above], rtol=1e-6, atol=0.0)
    assert np.array_equal(before[grid.spots <= 100.0], after[grid.spots <= 100.0])
    # vega is finite everywhere live, per +1 vol point: the long call's is positive
    assert np.all(np.isfinite(call[VEGA])) and call[VEGA, 0, 10] > 0.0
    assert len(instants) == len(cols) - len(closes)


def test_american_columns_never_fall_below_the_exercise_value(book):
    _, _, built = book
    grid = built["IDX"]
    amer = next(p for p in grid.positions if p.position_id == "amer").values["alive"]
    intrinsic = np.maximum(grid.spots - 102.0, 0.0)
    assert np.all(amer[PV] >= intrinsic[None, :] - 1e-12)


def test_a_coarse_shared_mesh_fails_the_gate_and_the_positions_end_on_their_own(sse_sessions):
    portfolio = EquityPortfolio("desk", {"IDX": flat_env(TS)})
    for p in (_position("a", _vanilla(100.0, OptionType.CALL), 1.0, EuropeanPDESolver(PDEParams())),
              _position("b", _vanilla(97.0, OptionType.PUT), -1.0, EuropeanPDESolver(PDEParams()))):
        portfolio.positions[p.position_id] = p
    spec = _spec(sse_sessions, horizon_trading_days=1, shared_mesh_points=21,
                 gate=GridGate(sample_spots=(0.95, 1.0, 1.05)))
    grid = build_scenario_grid(portfolio, spec)["IDX"]
    for p in grid.positions:
        print(f"COARSE {p.position_id}: mesh {p.mesh} shared failed {p.gate.shared_mesh_failed} passed {p.gate.passed} "
              f"max {p.gate.max_pv_gap_bp:.4f} bp")
        assert p.mesh == "own" and p.gate.shared_mesh_failed and p.gate.passed
    unshared = build_scenario_grid(portfolio, dataclasses.replace(spec, shared_mesh=False, shared_mesh_points=None))["IDX"]
    for p, q in zip(grid.positions, unshared.positions):
        assert q.mesh == "own" and not q.gate.shared_mesh_failed
        assert np.array_equal(p.values["alive"], q.values["alive"], equal_nan=True)


def test_session_entry_point_underlying_filter_and_bad_inputs(book, sse_sessions):
    portfolio, spec, _ = book
    with PricingSession() as session:
        only = session.build_scenario_grid(portfolio, spec, underlyings=["SMILE"])
    assert only.underlyings == ("SMILE",)
    with pytest.raises(ValidationError):
        build_scenario_grid(portfolio, spec, underlyings=["NOPE"])
    with pytest.raises(ValidationError):
        build_scenario_grid(portfolio, object())
    naive = EquityPortfolio("desk", {"IDX": flat_env(datetime(2026, 9, 15, 10, 0))})
    p = _position("a", _vanilla(100.0, OptionType.CALL), 1.0, EuropeanPDESolver(PDEParams()))
    naive.positions[p.position_id] = p
    with pytest.raises(ValidationError):
        build_scenario_grid(naive, _spec(sse_sessions))
