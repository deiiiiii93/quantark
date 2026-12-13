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
from quantark.execution import PricingSession, ScenarioGridBook, build_scenario_grid
from quantark.execution.scenario_grid import MEASURES, ColumnSide, GridGate
from quantark.intraday import IntradayValuationRequest, solve_value_surfaces, value_intraday
from quantark.param import GridVolSurface
from quantark.portfolio.equity.portfolio import EquityPortfolio
from quantark.util.enum.option_enums import BarrierType, ObservationType, OptionType
from quantark.util.exceptions import ValidationError

from execution.scenario_grid_helpers import DESK, T0, TS, _history, _position, _spec  # noqa: F401
from execution.scenario_grid_helpers import sse_calendar as _sse_calendar
from execution.scenario_grid_helpers import sse_sessions as _sse_sessions
from intraday.conftest import SHANGHAI, dated_snowball, digital, flat_env

EXPIRY = datetime(2026, 10, 15)
PV, DELTA, GAMMA, THETA, VEGA = range(5)
WEEKLY = [datetime(2026, 9, 18), datetime(2026, 9, 24), datetime(2026, 10, 9), datetime(2026, 10, 15)]


@pytest.fixture(scope="module")
def sse_calendar():
    return _sse_calendar()


@pytest.fixture(scope="module")
def sse_sessions(sse_calendar):
    return _sse_sessions(sse_calendar)


def _barrier(kind, observation, barrier=110.0):
    schedule = (ObservationSchedule(records=[ObservationRecord(observation_date=d, barrier=barrier) for d in WEEKLY])
                if observation is ObservationType.DISCRETE else None)
    return BarrierOption(strike=100.0, option_type=OptionType.CALL, barrier=barrier, barrier_type=kind,
                         exercise_date=EXPIRY, observation_type=observation, observation_schedule=schedule)


def _vanilla(strike, option_type, multiplier=1.0):
    return EuropeanVanillaOption(strike=strike, option_type=option_type, exercise_date=EXPIRY,
                                 contract_multiplier=multiplier)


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


# --- CP3: the aggregation paths on real data (arrears, knocked-in default, a maturity inside the horizon) -----------

SHORT_EXPIRY = datetime(2026, 9, 17)


@pytest.fixture(scope="module")
def risk_book(sse_calendar, sse_sessions):
    from quantark.asset.equity.engine.mc.snowball_vol_mc_engines import LocalVolSnowballMCEngine
    from quantark.asset.equity.engine.pde import PhoenixPDESolver

    from intraday.conftest import dated_phoenix

    phoenix = dated_phoenix(sse_calendar, T0, memory=True, fixed_fraction=1.0 / 12.0)
    knocked = dated_snowball(sse_calendar, T0, months=7)
    short = EuropeanVanillaOption(strike=100.0, option_type=OptionType.CALL, exercise_date=SHORT_EXPIRY)
    portfolio = EquityPortfolio("desk", {"IDX": flat_env(TS)})
    positions = [
        _position("ph", phoenix, -2.0, PhoenixPDESolver(PDEParams())),
        _position("sb_ki", knocked, 3.0, SnowballPDESolver(PDEParams())),
        _position("short", short, 4.0, EuropeanPDESolver(PDEParams())),
        # booked on a local-vol MC engine: another model, never mapped under BSM (the instance is never priced)
        _position("lv", dated_snowball(sse_calendar, T0, months=7), 1.0, object.__new__(LocalVolSnowballMCEngine)),
    ]
    for p in positions:
        portfolio.positions[p.position_id] = p
    fixings = {"ph": _history(phoenix, sse_sessions, overrides={4: 78.0}),       # the August coupon is missed
               "sb_ki": _history(knocked, sse_sessions, overrides={2: 70.0})}     # knocked in in June
    spec = _spec(sse_sessions, fixings=fixings, gate=GridGate(sample_spots=(0.95, 1.0, 1.05)))
    return portfolio, spec, build_scenario_grid(portfolio, spec)["IDX"]


def test_a_position_booked_on_another_model_is_uncovered_and_bsm_desk_engines_are_mapped(risk_book):
    import importlib
    import inspect
    import pkgutil

    import quantark.asset.equity.engine as engines
    from quantark.asset.equity.engine.mc.snowball_mc_engine import SnowballMCEngine
    from quantark.asset.equity.engine.pde.barrier_vol_pde_solvers import HestonBarrierPDESolver
    from quantark.execution.scenario_grid import builder

    _, _, grid = risk_book
    assert [(u.position_id, u.product_type) for u in grid.uncovered] == [("lv", "SnowballOption")]
    assert "LocalVolSnowballMCEngine is not a Black-Scholes engine" in grid.uncovered[0].reason
    assert builder._is_bsm_desk_engine(object.__new__(SnowballMCEngine))
    assert not builder._is_bsm_desk_engine(object.__new__(HestonBarrierPDESolver))

    impostor = type("SnowballMCEngine", (), {})           # the right name from the wrong package is not the engine
    assert not builder._is_bsm_desk_engine(impostor())
    # every allowlisted name is a real engine class, and none of them is a vol-model engine
    defined = set()
    for info in pkgutil.walk_packages(engines.__path__, engines.__name__ + "."):
        try:
            module = importlib.import_module(info.name)
        except ModuleNotFoundError as exc:   # the optional `accel` extra: only a NUMBA march loads numba
            if exc.name != "numba":
                raise
            continue
        defined |= {name for name, kind in inspect.getmembers(module, inspect.isclass)
                    if kind.__module__ == module.__name__}
    assert builder._BSM_DESK_ENGINES <= defined, sorted(builder._BSM_DESK_ENGINES - defined)
    other_models = ("LocalVol", "Heston", "QE", "SABR", "Coupled", "TwoSurface")
    assert not [name for name in builder._BSM_DESK_ENGINES if name.startswith(other_models)]
    by_id = {p.position_id: p for p in grid.positions}
    assert by_id["ph"].desk_engine == by_id["ph"].map_engine == "PhoenixPDESolver"


def test_a_memory_phoenix_with_arrears_carries_them_once_in_every_measure(risk_book):
    portfolio, spec, grid = risk_book
    ph = next(p for p in grid.positions if p.position_id == "ph")
    j0 = int(np.argmin(np.abs(grid.spots - 100.0)))
    assert ph.arrears_count0 == 1 and ph.arrears0 > 0.0 and ph.arrears_unit is not None
    assert ph.arrears0 == pytest.approx(ph.arrears_period_cash, rel=1e-15)
    ref = _reference(portfolio, spec, "ph")
    claim, unit = ph.values[ph.default_state], ph.arrears_unit[ph.default_state]
    pv_tol = 1e-4 * ph.unit_notional
    print(f"PHOENIX arrears: grid pv {claim[PV, 0, j0]!r} ref {ref.contingent_pv!r}; delta {claim[DELTA, 0, j0]!r} "
          f"ref {ref.greek('delta').value!r}; arrears cash {ph.arrears0!r} x unit {unit[PV, 0, j0]!r}")
    assert abs(claim[PV, 0, j0] - ref.contingent_pv) <= pv_tol
    assert abs(claim[DELTA, 0, j0] - ref.greek("delta").value) <= max(0.01 * abs(ref.greek("delta").value), 1e-3)
    # applied exactly once: neither the zero-arrears slab nor a doubled addition is inside the gate
    once = ph.arrears0 * unit[PV, 0, j0]
    assert abs(once) > 10.0 * pv_tol
    assert abs(claim[PV, 0, j0] - once - ref.contingent_pv) > pv_tol
    assert abs(claim[PV, 0, j0] + once - ref.contingent_pv) > pv_tol
    assert ph.gate.passed and ph.gate.samples
    # the same addition in delta, gamma and vega; theta is the roll of the final pv
    cleared = grid.total(arrears={"ph": 0}) - grid.total()
    for m in (PV, DELTA, GAMMA, VEGA):
        assert np.allclose(cleared[m], -ph.quantity * ph.arrears0 * unit[m], rtol=1e-9, atol=1e-12)
    k = 1                                                    # a plain intraday column
    assert np.array_equal(claim[THETA, k], claim[PV, k + 1] - claim[PV, k])
    here = grid.query(100.0, TS)
    assert here.per_position["ph"]["pv"] == -2.0 * claim[PV, 0, j0]
    assert grid.query(100.0, TS, arrears={"ph": 0}).pv == pytest.approx(here.pv + 2.0 * once, rel=1e-12)


def test_a_knocked_in_position_defaults_to_its_ki_slab_in_totals_and_lookups(risk_book):
    portfolio, spec, grid = risk_book
    sb = next(p for p in grid.positions if p.position_id == "sb_ki")
    j0 = int(np.argmin(np.abs(grid.spots - 100.0)))
    assert sb.default_state == "ki" and "ki" in sb.states
    ref = _reference(portfolio, spec, "sb_ki")
    assert abs(sb.values["ki"][PV, 0, j0] - ref.contingent_pv) <= 1e-4 * sb.unit_notional
    assert abs(sb.values["ki"][DELTA, 0, j0] - ref.greek("delta").value) <= 0.01 * abs(ref.greek("delta").value)
    assert sb.gate.passed and sb.gate.samples
    got = grid.query(100.0, TS)
    assert got.per_position["sb_ki"]["pv"] == 3.0 * sb.values["ki"][PV, 0, j0]
    explicit = np.zeros_like(grid.total())
    for p in grid.positions:
        explicit = explicit + p.quantity * p.values[p.default_state]
    assert np.array_equal(grid.total(), explicit, equal_nan=True)
    if "alive" in sb.states:
        assert not np.array_equal(sb.values["ki"][PV], sb.values["alive"][PV])


def test_a_position_maturing_inside_the_horizon_has_no_theta_on_its_last_live_instant(risk_book):
    portfolio, spec, grid = risk_book
    short = next(p for p in grid.positions if p.position_id == "short")
    j0 = int(np.argmin(np.abs(grid.spots - 100.0)))
    values, live, cols = short.values["alive"], short.live, grid.columns
    assert live[0] and not live[-1]
    last = max(k for k in range(len(cols)) if live[k])
    last_instant = cols[last].timestamp
    assert last_instant.astimezone(SHANGHAI).date() == SHORT_EXPIRY.date()
    for k, c in enumerate(cols):
        if c.timestamp == last_instant:
            assert np.all(np.isnan(values[THETA, k]))                       # A2: no next live instant
        elif not live[k]:
            assert np.all(values[:, k] == 0.0)                              # past maturity: nothing left
        elif cols[k + 1].timestamp < last_instant:
            assert np.all(np.isfinite(values[THETA, k]))
    ref = _reference(portfolio, spec, "short")
    assert abs(values[PV, 0, j0] - ref.contingent_pv) <= 1e-4 * short.unit_notional
    print(f"SHORT gate: passed {short.gate.passed} max |dPV| {short.gate.max_pv_gap_bp:.4f} bp "
          f"max |dDelta| {short.gate.max_delta_gap:.3e}")
    # the total past the maturity is the other positions alone
    others = np.zeros_like(grid.total())
    for p in grid.positions:
        if p.position_id != "short":
            others = others + p.quantity * p.values[p.default_state]
    assert np.array_equal(grid.total()[PV, -1], others[PV, -1])
    # a stored grid is read-only
    with pytest.raises(ValueError):
        values[PV, 0, 0] = 1.0


def test_the_gate_measures_a_basis_point_against_each_family_s_own_notional(sse_calendar, sse_sessions):
    """Final review: a DCN's notional is its ``notional`` (not initial price), a one-touch's is its payout."""
    from quantark.asset.equity.engine.pde import OneTouchPDESolver
    from quantark.asset.equity.engine.pde.dcn_pde_solver import DCNPDEEngine
    from quantark.asset.equity.product.option.one_touch_option import OneTouchOption
    from quantark.util.enum.option_enums import BarrierDirection

    from intraday.test_route_pde_dcn import _three_month_request

    request = _three_month_request(sse_calendar, sse_sessions, DESK)
    assert request.pricing_env.valuation_date == TS
    touch = OneTouchOption(
        barrier=104.0, barrier_direction=BarrierDirection.UP, rebate=1.0, exercise_date=EXPIRY,
        observation_type=ObservationType.DISCRETE,
        observation_schedule=ObservationSchedule(records=[ObservationRecord(observation_date=d, barrier=104.0)
                                                          for d in WEEKLY]))
    portfolio = EquityPortfolio("desk", {"IDX": flat_env(TS)})
    dcn = _position("dcn", request.product, 2.0, DCNPDEEngine(PDEParams()))
    dcn.lifecycle_state = request.lifecycle_state
    for p in (dcn, _position("touch", touch, -50.0, OneTouchPDESolver(PDEParams()))):
        portfolio.positions[p.position_id] = p
    spec = _spec(sse_sessions, fixings={"dcn": tuple(request.fixings or ())}, horizon_trading_days=1,
                 gate=GridGate(sample_spots=(0.95, 1.0, 1.05)))
    # three days from maturity the DCN's own mesh was [90.65, 110.31], narrower than a +-10% axis (uncovered; on a
    # +-5% axis it read 58 bp at 95) and inside its knock-in barrier's edge row (delta 206.98 against 195.1 at spot0).
    # The route's domain now reaches past its barriers and the surface's past the axis: covered and inside the gate
    for axis in ((0.90, 1.10), (0.95, 1.05)):
        built = build_scenario_grid(portfolio, dataclasses.replace(spec, spot_range=axis))["IDX"]
        assert built.uncovered == (), axis
        dcn_grid = next(p for p in built.positions if p.position_id == "dcn")
        assert dcn_grid.gate.passed and dcn_grid.gate.max_pv_gap_bp < 0.01, axis
        assert "dcn" not in built.query(100.0, TS).gate_failed_positions
    # a wider solver mesh (spec.min_num_std) widens the route too: the full axis inside the gate
    grid = build_scenario_grid(portfolio, dataclasses.replace(spec, min_num_std=8.0))["IDX"]
    assert grid.uncovered == (), grid.uncovered
    by_id = {p.position_id: p for p in grid.positions}
    assert by_id["dcn"].unit_notional == 1_000_000.0 and by_id["touch"].unit_notional == 1.0
    assert by_id["dcn"].gate.passed and by_id["dcn"].gate.max_pv_gap_bp < 0.01
    # the discrete one-touch sits at the 1 bp-of-payout line (measured 0.04-1.03 bp over 12 samples): the gate
    # reports it either way; against spot x 100 it would have looked 100x better than it is
    assert by_id["touch"].gate.max_pv_gap_bp < 2.0
    assert by_id["touch"].gate.max_pv_gap_bp > 0.02
    for pid, p in by_id.items():
        record = p.gate
        print(f"NOTIONAL {pid}: unit {p.unit_notional:g} samples {len(record.samples)} skipped {record.skipped} "
              f"max |dPV| {record.max_pv_gap_bp:.4f} bp passed {record.passed}")
        assert record.samples
        for s in record.samples:
            assert s.pv_gap_bp == abs(s.pv_grid - s.pv_ref) / p.unit_notional * 1e4
        here = [s for s in record.samples if s.timestamp == TS]
        assert here and all(s.pv_gap_bp <= 1.0 for s in here)
    # the notional is the gate's scale only: totals are quantity x per-contract value
    j0 = int(np.argmin(np.abs(grid.spots - 100.0)))
    explicit = sum(p.quantity * p.values[p.default_state][PV, 0, j0] for p in grid.positions)
    assert grid.total()[PV, 0, j0] == pytest.approx(explicit, rel=1e-15)
    assert abs(by_id["dcn"].values[by_id["dcn"].default_state][PV, 0, j0]) > 1e3      # priced on its 1e6 notional


def test_an_unexpected_error_on_the_shared_mesh_falls_back_to_the_own_mesh(sse_sessions, monkeypatch):
    from quantark.execution.scenario_grid import builder

    portfolio = EquityPortfolio("desk", {"IDX": flat_env(TS)})
    for p in (_position("a", _vanilla(100.0, OptionType.CALL), 1.0, EuropeanPDESolver(PDEParams())),
              _position("b", _vanilla(97.0, OptionType.PUT), -1.0, EuropeanPDESolver(PDEParams()))):
        portfolio.positions[p.position_id] = p
    real = builder._solve_position

    def flaky(cand, layout, shared_failed, **kw):
        if layout is not None and cand.position.position_id == "a":
            raise KeyError("step_of")
        return real(cand, layout, shared_failed, **kw)

    monkeypatch.setattr(builder, "_solve_position", flaky)
    grid = build_scenario_grid(portfolio, _spec(sse_sessions, horizon_trading_days=1,
                                                gate=GridGate(sample_spots=(1.0,))))["IDX"]
    a, b = grid.positions
    assert grid.uncovered == () and a.mesh == "own" and a.gate.shared_mesh_failed and a.gate.passed
    assert "KeyError" in a.gate.shared_mesh_note and b.mesh == "shared" and b.gate.shared_mesh_note == ""


# --- columns just before an event inside the horizon (2026-12-11 investigation) -----------------------------------

def _one_position_grid(sse_sessions, position):
    portfolio = EquityPortfolio("one", {"IDX": flat_env(TS)})
    portfolio.positions[position.position_id] = position
    spec = _spec(sse_sessions, horizon_trading_days=21, gate=GridGate(sample_spots=(1.0,)))
    return build_scenario_grid(portfolio, spec)["IDX"], spec


def _gate_reference(position, spec, timestamp, spot):
    """The gate's own reference at a later column: the intraday PDE route at ``timestamp`` with the spot at ``spot``."""
    from quantark.execution.scenario_grid.builder import _prepare
    from quantark.execution.scenario_grid.gate import _scenario

    cand = _prepare(position, flat_env(TS), spec)
    return value_intraday(cand.engine, _scenario(cand.plan, cand.request, timestamp, spot, at_build=False))


def _close_column(grid, day):
    return next(k for k, c in enumerate(grid.columns)
                if c.side is not ColumnSide.AFTER and c.timestamp.strftime("%m-%d %H:%M") == f"{day} 15:00")


def test_a_vanilla_expiring_inside_the_horizon_passes_the_gate_at_its_last_close(sse_sessions):
    # 4 steps/day across the day before expiry left 1.58 bp at the 10-14 close (spot 100)
    position = _position("v", _vanilla(100.0, OptionType.CALL), 1.0, EuropeanPDESolver(PDEParams()))
    grid, _ = _one_position_grid(sse_sessions, position)
    record = grid.positions[0].gate
    last = [s for s in record.samples if s.timestamp.strftime("%m-%d %H:%M") == "10-14 15:00"]
    assert last and all(s.pv_gap_bp <= 1.0 for s in last)
    assert record.passed


def test_a_discrete_barrier_passes_at_the_close_before_an_observation_inside_the_horizon(sse_sessions):
    # 8 steps/day across 10-08 -> 10-09 (observation at 112) left 1.87 bp and 1.34x the delta tolerance at spot 110
    schedule = ObservationSchedule(records=[ObservationRecord(observation_date=d, barrier=112.0)
                                            for d in (datetime(2026, 10, 9), EXPIRY)])
    product = BarrierOption(strike=100.0, option_type=OptionType.CALL, barrier=112.0, barrier_type=BarrierType.UP_OUT,
                            exercise_date=EXPIRY, observation_type=ObservationType.DISCRETE,
                            observation_schedule=schedule)
    position = _position("b", product, 1.0, BarrierPDESolver(PDEParams()))
    grid, spec = _one_position_grid(sse_sessions, position)
    k = _close_column(grid, "10-08")
    i = int(np.argmin(np.abs(grid.spots - 110.0)))
    ref = _gate_reference(position, spec, grid.columns[k].timestamp, float(grid.spots[i]))
    values = grid.positions[0].values["alive"]
    assert abs(values[PV, k, i] - ref.contingent_pv) / 100.0 * 1e4 <= 1.0
    delta_ref = ref.greek("delta").value
    assert abs(values[DELTA, k, i] - delta_ref) <= max(0.01 * abs(delta_ref), 1e-3)


def _intermediate_barrier():
    schedule = ObservationSchedule(records=[ObservationRecord(observation_date=d, barrier=112.0)
                                            for d in (datetime(2026, 10, 9), EXPIRY)])
    product = BarrierOption(strike=100.0, option_type=OptionType.CALL, barrier=112.0, barrier_type=BarrierType.UP_OUT,
                            exercise_date=EXPIRY, observation_type=ObservationType.DISCRETE,
                            observation_schedule=schedule)
    return _position("b", product, 1.0, BarrierPDESolver(PDEParams()))


def test_sample_instants_adds_the_close_before_each_event_only_when_asked():
    from quantark.execution.scenario_grid.axis import AxisInstant
    from quantark.execution.scenario_grid.gate import sample_instants

    days = [datetime(2026, 10, d, 15, 0, tzinfo=SHANGHAI) for d in (8, 9, 12, 13, 14, 15)]
    instants = ([AxisInstant(TS, "now", False), AxisInstant(TS.replace(hour=10, minute=30), "intraday", False)]
                + [AxisInstant(t, "close", False) for t in days])
    live = np.array([True] * 7 + [False])
    # events at 10-09 (index 3) and 10-14 (index 6): the closes before them are 10-08 (2) and 10-13 (5)
    assert sample_instants(instants, live, {3, 6}) == (0, 1, 5)
    assert sample_instants(instants, live, {3, 6}, pre_event_closes=True) == (0, 1, 2, 5)
    assert sample_instants(instants, live, set(), pre_event_closes=True) == sample_instants(instants, live, set())


def test_sampling_the_closes_before_events_flags_a_failure_the_default_samples_miss(sse_sessions, monkeypatch):
    # seeded: only the columns before the maturity refined, not those before the 10-09 observation (the 2026-12-11
    # defect: 1.87 bp and 1.34x the delta tolerance at the 10-08 close). The default samples (now, first / last
    # intraday, latest close) never read 10-08 and pass; sample_pre_event_closes reads it and fails
    import quantark.intraday.surface as surface

    every = surface._pre_event_intervals

    def before_maturity_only(plan, solved):
        observation = sorted(float(e.tau) for e in plan.events)[-2]
        return tuple(interval for interval in every(plan, solved) if interval[0] >= observation)

    monkeypatch.setattr(surface, "_pre_event_intervals", before_maturity_only)
    position = _intermediate_barrier()
    portfolio = EquityPortfolio("one", {"IDX": flat_env(TS)})
    portfolio.positions[position.position_id] = position
    records = {}
    for flag in (False, True):
        spec = _spec(sse_sessions, horizon_trading_days=21,
                     gate=GridGate(sample_spots=(1.0, 1.10), sample_pre_event_closes=flag))
        records[flag] = build_scenario_grid(portfolio, spec)["IDX"].positions[0].gate
    stamps = {flag: {s.timestamp.strftime("%m-%d %H:%M") for s in r.samples} for flag, r in records.items()}
    assert "10-08 15:00" not in stamps[False] and records[False].passed
    assert "10-08 15:00" in stamps[True] and not records[True].passed
    assert any(not s.passed and s.timestamp.strftime("%m-%d %H:%M") == "10-08 15:00" for s in records[True].samples)


def test_pre_event_refinement_keeps_column_zero_and_untouched_positions_byte_identical(sse_sessions):
    from quantark.execution.scenario_grid.builder import _axes_of, _prepare
    from quantark.intraday.surface import _solve_surfaces

    expiring = _position("v", _vanilla(100.0, OptionType.CALL), 1.0, EuropeanPDESolver(PDEParams()))
    later = _position("w", EuropeanVanillaOption(strike=100.0, option_type=OptionType.CALL,
                                                 exercise_date=datetime(2026, 11, 16)),
                      1.0, EuropeanPDESolver(PDEParams()))
    grid, spec = _one_position_grid(sse_sessions, expiring)
    axes = _axes_of(grid)
    for position, touched in ((expiring, True), (later, False)):
        plan = _prepare(position, flat_env(TS), spec).plan
        base = _solve_surfaces(plan, axes["taus"], axes["spots"], vol_bump=0.01)
        refined = solve_value_surfaces(plan, axes["taus"], axes["spots"], vol_bump=0.01)
        for side in ("pre", "post", "vega_pre", "vega_post"):
            b, r = getattr(base, side)["alive"], getattr(refined, side)["alive"]
            assert b[..., 0, :].tobytes() == r[..., 0, :].tobytes()            # the build instant is the route's grid
            assert (b.tobytes() == r.tobytes()) is not touched
        assert refined.solve_seconds >= base.solve_seconds or not touched


# --- the reporting axis inside the route's reach (2026-12-12) --------------------------------------------------------

def test_two_short_snowballs_share_a_mesh_that_reaches_past_the_reporting_axis(sse_calendar, sse_sessions):
    # 7 weeks left: the build instant's anchors put the mesh edge at 73.9, and the shared mesh read 5.7 bp and 27x the
    # delta tolerance under the route at (S=90, now); both positions then failed the gate on their own meshes too
    portfolio = EquityPortfolio("desk", {"IDX": flat_env(TS)})
    fixings = {}
    for pid, ko in (("s1", 103.0), ("s2", 104.0)):
        product = dated_snowball(sse_calendar, datetime(2026, 3, 6), months=8, ko=ko)
        portfolio.positions[pid] = _position(pid, product, 1.0, SnowballPDESolver(PDEParams()))
        fixings[pid] = _history(product, sse_sessions)
    grid = build_scenario_grid(portfolio, _spec(sse_sessions, fixings=fixings))["IDX"]
    assert [p.mesh for p in grid.positions] == ["shared", "shared"]
    for p in grid.positions:
        print(f"SHORT {p.position_id}: passed {p.gate.passed} max {p.gate.max_pv_gap_bp:.4f} bp "
              f"samples {len(p.gate.samples)}")
        assert p.gate.passed and not p.gate.shared_mesh_failed
        assert any(s.spot == 90.0 and s.timestamp == TS for s in p.gate.samples)


@pytest.mark.slow
def test_mixed_book_shares_barrier_mesh_through_the_last_pre_expiry_close():
    from execution.benchmark_scenario_grid import build_book
    from quantark.execution import ScenarioGridSpec
    from quantark.intraday import VarianceProfile

    book, fixings, sessions = build_book(20)
    spec = ScenarioGridSpec(session_calendar=sessions, horizon_trading_days=21, fixings=fixings,
                            variance_profile=VarianceProfile("desk", "1", 244, 0.25, (0.35, 0.35), (0.05,)))
    grid = build_scenario_grid(book, spec)["IDX"]
    assert len(grid.positions) == 20
    for position in grid.positions:
        assert position.mesh == "shared" and position.gate.passed, position.position_id
        if position.position_id in ("p006", "p015"):
            assert any(sample.timestamp.strftime("%Y-%m-%d %H:%M") == "2026-10-14 15:00"
                       and np.isclose(sample.spot, 110.0) and sample.passed for sample in position.gate.samples)
