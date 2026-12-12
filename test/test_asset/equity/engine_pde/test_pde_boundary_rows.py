"""Far-field rows from forward discount and carry factors over [t, T] (spec 3A §5.10, decision 13)."""
import json
from math import exp
from pathlib import Path

import pytest

from golden_compare import assert_close
from quantark.asset.equity.engine.pde import AmericanPDESolver, BarrierPDESolver, EuropeanPDESolver
from quantark.asset.equity.param import PDEParams
from quantark.asset.equity.product.option import AmericanOption, BarrierOption, EuropeanVanillaOption
from quantark.asset.equity.settlement import SettlementConvention, SettlementLagUnit
from quantark.util.enum import BarrierType, ObservationType, OptionType

from term_structure_benchmarks import make_term_env

REF = json.loads((Path(__file__).parents[3] / "pde_3a" / "fixtures" / "term_curve_reference.json").read_text())
OBS = [k / 12.0 for k in range(1, 13)]


def _lag(lag):
    return dict(settlement_convention=SettlementConvention(lag=lag, lag_unit=SettlementLagUnit.YEAR_FRACTION)) if lag else {}


def _product(name, lag):
    if name == "european_put":
        return EuropeanVanillaOption(strike=100.0, option_type=OptionType.PUT, maturity=1.0, **_lag(lag))
    return BarrierOption(strike=100.0, option_type=OptionType.PUT, barrier=130.0, barrier_type=BarrierType.UP_OUT,
                         observation_type=ObservationType.DISCRETE, observation_dates=OBS, maturity=1.0, **_lag(lag))


@pytest.mark.parametrize("row", [r for r in REF if r["product"] in ("european_put", "up_and_out_put_130")],
                         ids=lambda r: f"{r['product']}|{r['shape']}|{r['spot']}|{r['lag']}")
def test_puts_meet_their_references(row):
    cls = EuropeanPDESolver if row["product"] == "european_put" else BarrierPDESolver
    g = cls(params=PDEParams()).calculate_greeks(_product(row["product"], row["lag"]),
                                                 make_term_env(row["shape"], spot=row["spot"]))
    pv_tol, delta_tol = (3e-4, 2e-5) if row["product"] == "european_put" else (2e-4, None)
    assert abs(g["price"] - row["reference"][0]) <= pv_tol
    if delta_tol is not None:
        assert abs(g["delta"] - row["reference"][1]) <= delta_tol


def _rows_at(cls, product, env, edge):
    """{t: (row value, edge price)} for every step of a solve: the boundary row as the solver wrote it."""
    seen = {}
    orig = cls.set_boundary_conditions

    def spy(self, grid, x, s, t_idx, tau, prod, e):
        orig(self, grid, x, s, t_idx, tau, prod, e)
        seen[1.0 - tau] = (float(grid[edge, t_idx]), float(s[edge]))

    cls.set_boundary_conditions = spy
    try:
        cls(params=PDEParams()).price(product, env)
    finally:
        cls.set_boundary_conditions = orig
    return seen


def _factors(env, t):
    df = env.get_discount_factor(1.0) / env.get_discount_factor(t)
    cf = exp(-(env.get_div_yield(1.0) * 1.0 - env.get_div_yield(t) * t))
    remaining = exp(-env.get_div_yield(1.0 - t) * (1.0 - t))       # the remaining-time reading
    return df, cf, remaining


@pytest.mark.parametrize("case", ["european_put_lower", "barrier_call_upper"])
def test_the_rows_are_the_forward_formulas(case):
    env = make_term_env("kinked")
    if case == "european_put_lower":
        cls, product, edge = EuropeanPDESolver, _product("european_put", 0.0), 0
        formula = lambda df, cf, s_edge: max(100.0 * df - s_edge * cf, 0.0)          # noqa: E731
    else:
        cls, edge = BarrierPDESolver, -1
        product = BarrierOption(strike=100.0, option_type=OptionType.CALL, barrier=85.0,
                                barrier_type=BarrierType.DOWN_OUT, observation_type=ObservationType.DISCRETE,
                                observation_dates=OBS, maturity=1.0)
        formula = lambda df, cf, s_edge: max(s_edge * cf - 100.0 * df, 0.0)          # noqa: E731
    seen = _rows_at(cls, product, env, edge)
    t = min(seen, key=lambda u: abs(u - 0.5))                                         # an interior time near 0.5
    row, s_edge = seen[t]
    df, cf, remaining = _factors(env, t)
    assert row == pytest.approx(formula(df, cf, s_edge), rel=1e-14, abs=1e-12)
    assert abs(remaining - cf) > 1e-6                     # the kinked curve separates the two readings
    assert abs(row - formula(df, remaining, s_edge)) > 1e-8


BEFORE_G = json.loads((Path(__file__).parents[3] / "pde_3a" / "fixtures" / "far_field_before_g.json").read_text())


def _unmoved_cases(shape):
    env = make_term_env(shape)
    return env, {
        "european_call": (EuropeanPDESolver, EuropeanVanillaOption(strike=100.0, option_type=OptionType.CALL,
                                                                   maturity=1.0)),
    }


@pytest.mark.parametrize("shape", ["flat", "up", "down", "kinked"])
def test_calls_do_not_move(shape):
    import platform
    env, cases = _unmoved_cases(shape)
    for name, (cls, product) in cases.items():
        got = cls(PDEParams()).price(product, env)
        banked = float.fromhex(BEFORE_G["values"][shape][name])
        assert_close(got, banked)
        if platform.machine() == BEFORE_G["machine"]:
            assert got == banked                           # same machine: exact (F5)


#: The American put's lower row became the exercise envelope at the mesh edge (2026-12-11; the S -> 0 limit K sat
#: ~S_min too high there, test_american_put_far_field.py). On these 1y ATM cells the edge is deep in the exercise
#: region, where the obstacle already overwrote most of the old row: measured moves -8.5e-13 (flat), -3.9e-11 (up),
#: -1.3e-6 (down), -1.8e-15 (kinked). Short tenors moved by up to 5e-3, toward an independent tree.
AMERICAN_PUT_ENVELOPE_MOVE = 2e-6


#: Then each step's exercise became its LCP (2026-12-12, test_american_exercise_lcp.py): the projection after the
#: step exercised only at its end, -3.3e-4 on a flat 1y ATM put. Measured moves from the banked value: +2.395e-4
#: (flat), +2.041e-4 (up), +1.766e-4 (down), +4.802e-4 (kinked), all upward (the projection under-priced).
AMERICAN_PUT_LCP_MOVE = {"flat": 2.395e-4, "up": 2.041e-4, "down": 1.766e-4, "kinked": 4.802e-4}


@pytest.mark.parametrize("shape", ["flat", "up", "down", "kinked"])
def test_the_american_put_moves_only_by_its_envelope_row(shape, monkeypatch):
    """The projection arm (the exercise LCP stubbed out) is the far-field change alone."""
    from quantark.asset.equity.engine.pde.core.adapters.american import AmericanAdapter

    monkeypatch.setattr(AmericanAdapter, "_solve_exercise_lcp", lambda *a: None)
    env = make_term_env(shape)
    got = AmericanPDESolver(PDEParams()).price(AmericanOption(100.0, OptionType.PUT, maturity=1.0), env)
    before = float.fromhex(BEFORE_G["values"][shape]["american_put"])
    assert got <= before + 1e-12                          # the envelope never exceeds the old (too high) row
    assert abs(got - before) <= AMERICAN_PUT_ENVELOPE_MOVE


@pytest.mark.parametrize("shape", ["flat", "up", "down", "kinked"])
def test_the_american_put_moves_up_by_its_exercise_lcp(shape):
    env = make_term_env(shape)
    got = AmericanPDESolver(PDEParams()).price(AmericanOption(100.0, OptionType.PUT, maturity=1.0), env)
    move = got - float.fromhex(BEFORE_G["values"][shape]["american_put"])
    assert move == pytest.approx(AMERICAN_PUT_LCP_MOVE[shape], abs=2e-6)


def test_a_flat_barrier_call_moves_by_rounding_only():
    product = BarrierOption(strike=100.0, option_type=OptionType.CALL, barrier=85.0, barrier_type=BarrierType.DOWN_OUT,
                            observation_type=ObservationType.DISCRETE, observation_dates=OBS, maturity=1.0)
    got = BarrierPDESolver(PDEParams()).price(product, make_term_env("flat"))
    assert_close(got, float.fromhex(BEFORE_G["values"]["flat"]["barrier_call"]))            # F2
