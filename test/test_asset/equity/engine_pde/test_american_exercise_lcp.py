"""American exercise: each step solves its linear complementarity problem, not a projection after the step.

Crank-Nicolson followed by ``max(V, exercise)`` (operator splitting) is the exercise right at the time nodes only, a
first-order-in-dt approximation of continuous exercise: a one-year ATM put sat -3.25e-4 below the reference at the
default grid (400 points, 4 steps a day), a gap that did not shrink with points (-3.34e-4 at 800, -3.83e-4 at 3200)
and halved with each doubling of steps a day (measured 2026-12-12). Each eligible step now solves

    min(M2 x - b, x - g) = 0,    M2 = I - theta dt A, b the step's right-hand side, g the exercise value,

exactly (policy iteration), so the constraint holds over the step, not only at its end.

References (frozen, 2026-12-12, independent of quantark): Leisen-Reimer trees N = 8001 / 16001 Richardson-extrapolated
in 1/N; Broadie-Detemple binomial Black-Scholes with Richardson (N = 8000 / 16000) agrees within 5.6e-6 on every cell,
and on the 1y ATM put a CN + exact-LCP PDE (uniform S grid to 16000 intervals, Aitken) and CRR extrapolated in 1/N
agree within 2e-6. The far-field test's CRR 6000/6001 average is itself +8.5e-5 high on that cell.
"""
from datetime import datetime

import numpy as np
import pytest

from golden_compare import assert_pins_close
from quantark.asset.equity.engine.pde import AmericanPDESolver, GridConfig
from quantark.asset.equity.engine.pde.core import march as march_mod
from quantark.asset.equity.param import PDEParams
from quantark.asset.equity.product.option import AmericanOption
from quantark.param import FlatDividendYield, FlatRateCurve, FlatVolSurface, SpotQuote
from quantark.priceenv import PricingEnvironment
from quantark.util.enum import OptionType

SPOT, VOL = 100.0, 0.22
VALUATION = datetime(2026, 1, 5)
PUT, CALL = OptionType.PUT, OptionType.CALL


def _env(r, q):
    return PricingEnvironment(spot_quote=SpotQuote(spot=SPOT, asset_name="X"), vol_surface=FlatVolSurface(VOL),
                              rate_curve=FlatRateCurve(rate=r), div_yield=FlatDividendYield(q),
                              valuation_date=VALUATION)


def _option(kind, strike, maturity):
    return AmericanOption(strike=strike, maturity=maturity, option_type=kind)


# (r, q, K, T): reference put value (frozen, see the module docstring), default-grid tolerance. Before the fix (default
# grid): -3.26e-4, -2.07e-4, -6.98e-4, -1.10e-4 on the 1y cells, -3.74e-4 on the 1m ATM; after: +1.2e-5, -8.8e-5,
# -7.3e-5, +4.0e-5, -1.2e-4. What remains off the ATM cell is the 400-point mesh: at 16 steps a day the K=85 / 115 errors
# stay -6.4e-5 / -4.7e-5, and the r = -1% put (never exercised early, the European value) is +1.06e-4 at 400 points.
REFERENCE_PUTS = [
    ((0.03, 0.00, 100.0, 1.0), 7.5151425, 5e-5),
    ((0.03, 0.00, 85.0, 1.0), 2.1494821, 1e-4),
    ((0.03, 0.00, 115.0, 1.0), 17.0812151, 1e-4),
    ((0.03, 0.02, 100.0, 1.0), 8.1834686, 1e-4),
    ((0.03, 0.00, 100.0, 1 / 12), 2.4232486, 1e-5),
]


@pytest.mark.parametrize("cell, reference, tol", REFERENCE_PUTS, ids=lambda c: str(c))
def test_put_at_spot_matches_the_reference(cell, reference, tol):
    r, q, strike, maturity = cell
    pde = AmericanPDESolver(PDEParams()).price(_option(PUT, strike, maturity), _env(r, q))
    assert_pins_close(pde, reference, rel_tol=0.0, abs_tol=tol, msg=f"{cell}: {pde - reference:+.3e}")


def test_one_year_put_converges_in_time_not_only_in_space():
    """The splitting error was O(dt): doubling the points at 4 steps a day moved nothing toward the reference."""
    ref = REFERENCE_PUTS[0][1]
    errors = [AmericanPDESolver(PDEParams(grid=GridConfig(points=pts))).price(_option(PUT, 100.0, 1.0), _env(0.03, 0.0))
              - ref for pts in (800, 1600)]
    assert max(abs(e) for e in errors) < 5e-5, errors


@pytest.mark.parametrize("maturity", [1.0, 1 / 12])
def test_continuous_put_numba_solves_the_exercise_steps(maturity):
    pytest.importorskip("numba")
    product, market = _option(PUT, 100.0, maturity), _env(0.03, 0.0)
    reference = AmericanPDESolver(PDEParams(march_backend="python")).price(product, market)
    compiled = AmericanPDESolver(PDEParams(march_backend="numba"))
    assert compiled.price(product, market) == pytest.approx(reference, rel=0.0, abs=1e-10)
    assert compiled.last_march_info.native_steps > 0
    assert compiled.last_march_info.python_steps == 1


@pytest.mark.parametrize("grid, points, steps", [
    (GridConfig(points=400, steps_per_day=4), 400, 85),
    (GridConfig(points=400), 400, 102),
    (GridConfig(time_steps=64), 800, 65),
    (GridConfig(max_steps=90), 800, 85),
])
def test_short_put_keeps_explicit_grid_axes(grid, points, steps):
    from quantark.asset.equity.engine.pde.core.prepare import Operation, OutputRequest, prepare

    solver = AmericanPDESolver(PDEParams(grid=grid))
    problem = prepare(solver, _option(PUT, 100.0, 1 / 12), _env(0.03, 0.0), OutputRequest(Operation.PRICE))
    assert problem.layout.spatial.s.size == points
    assert problem.layout.time.dt.size == steps


def test_short_put_omits_refinement_indistinguishable_from_expiry():
    option = _option(PUT, 100.0, 1e-9)
    market = _env(0.03, 0.0)
    unrefined = AmericanPDESolver(PDEParams(grid=GridConfig(steps_per_day=4)))
    assert AmericanPDESolver().price(option, market) == unrefined.price(option, market)


def test_every_exercise_step_solves_its_complementarity_problem(monkeypatch):
    """At every eligible step the stored column x and the unconstrained solve x_u = M2^-1 b satisfy
    M2 x - b >= 0, x >= g, (M2 x - b)(x - g) = 0 (to round-off). A projection max(x_u, g) leaves M2 x - b < 0 beside
    the exercise region."""
    steps = {}
    advance = march_mod.sparse_lu_advance

    def spy_advance(state, s, dt, theta, boundaries):
        out = advance(state, s, dt, theta, boundaries)
        steps[state.j] = (s.l, s.c, s.u, float(dt), float(theta), out[:, 0].copy())
        return out

    final = {}
    original = AmericanPDESolver._apply_step_modifications

    def spy_stage(self, grid, x_vec, s_vec, t_idx, tau, product, env):
        original(self, grid, x_vec, s_vec, t_idx, tau, product, env)
        final[t_idx] = (np.array(grid[1:-1, t_idx]), np.maximum(100.0 - np.asarray(s_vec[1:-1]), 0.0))

    monkeypatch.setattr(march_mod, "sparse_lu_advance", spy_advance)
    monkeypatch.setattr(AmericanPDESolver, "_apply_step_modifications", spy_stage)
    AmericanPDESolver(PDEParams()).price(_option(PUT, 100.0, 1 / 12), _env(0.03, 0.0))
    assert set(steps) == set(final) and len(steps) > 50
    worst_residual, worst_complementarity, active_steps = 0.0, 0.0, 0
    for j, (l, c, u, dt, theta, x_u) in steps.items():
        x, g = final[j]
        sub, dia, sup = -theta * dt * l[2:-1], 1.0 - theta * dt * c[1:-1], -theta * dt * u[1:-2]

        def m2(v):
            y = dia * v
            y[1:] += sub * v[:-1]
            y[:-1] += sup * v[1:]
            return y

        residual = m2(x) - m2(x_u)          # M2 x - b
        assert np.all(x - g >= -1e-12)
        worst_residual = min(worst_residual, float(residual.min()))
        worst_complementarity = max(worst_complementarity, float(np.max(np.minimum(np.abs(residual), x - g))))
        active_steps += bool(np.any(x == g))
    assert active_steps > 50
    assert worst_residual > -1e-10, worst_residual
    assert worst_complementarity < 1e-10, worst_complementarity


@pytest.mark.parametrize("maturity", [1 / 12, 1.0])
@pytest.mark.parametrize("strike", [85.0, 100.0, 115.0])
def test_a_call_never_exercised_early_is_the_plain_solve(maturity, strike, monkeypatch):
    """q = 0, r > 0: the unconstrained solve is above the exercise value at every step, so the LCP has no active
    node and the call is bitwise the solve without it (price and greeks)."""
    from quantark.asset.equity.engine.pde.core.adapters.american import AmericanAdapter

    product, env = _option(CALL, strike, maturity), _env(0.03, 0.0)
    live = (AmericanPDESolver(PDEParams()).price(product, env),
            AmericanPDESolver(PDEParams()).calculate_greeks(product, env))
    calls = []
    monkeypatch.setattr(AmericanAdapter, "_solve_exercise_lcp", lambda *a: calls.append(a))
    plain = (AmericanPDESolver(PDEParams()).price(product, env),
             AmericanPDESolver(PDEParams()).calculate_greeks(product, env))
    assert not calls
    assert float(live[0]).hex() == float(plain[0]).hex()
    assert {k: float(v).hex() for k, v in live[1].items() if isinstance(v, float)} == \
        {k: float(v).hex() for k, v in plain[1].items() if isinstance(v, float)}


class _Coefficients:
    """One flat stencil: the slice of ``CoefficientsInForce`` the LCP reads."""

    def __init__(self, l, c, u):
        self._lcu = (l, c, u)

    def set_at(self, j):
        return 0

    def is_zero_diffusion(self, k):
        return False

    def lcu(self, k):
        return self._lcu


@pytest.mark.parametrize("is_call", [False, True])
@pytest.mark.parametrize("pivot_free", [True, False])
def test_policy_iteration_finishes_an_exercise_region_brennan_schwartz_does_not_see(is_call, pivot_free, monkeypatch):
    """Two exercise blocks (a strangle-like obstacle): the Brennan-Schwartz start finds only the block at its end, and
    policy iteration finishes the exact solution; with the start unavailable (an LU that would pivot) it gets there
    from the unconstrained solve's violations."""
    from types import SimpleNamespace

    from quantark.asset.equity.engine.pde.core.adapters import american as am
    from quantark.asset.equity.engine.pde.core.groups import VALUE, Backend, ColumnGroup

    n = 120
    x = np.linspace(-1.0, 1.0, n + 2)
    h = x[1] - x[0]
    l = np.full(n + 2, 0.5 * 0.04 / h ** 2 - 0.01 / (2 * h))
    u = np.full(n + 2, 0.5 * 0.04 / h ** 2 + 0.01 / (2 * h))
    c = -(l + u) - 0.03
    dt, theta = 0.01, 0.5
    if not pivot_free:
        monkeypatch.setattr(am, "_GTTRF", lambda dl, d, du: (dl, d, du, du, np.arange(n, 0, -1), 0))
    s = np.exp(x[1:-1])
    obstacle = np.maximum(np.maximum(0.8 - s, s - 1.25), 0.0) * 100.0
    grid = np.zeros((n + 2, 2))
    grid[1:-1, 0] = 0.5 * obstacle + 2.0 * np.exp(-x[1:-1] ** 2)     # under g at both ends: x_u < g there
    x_u = grid[1:-1, 0].copy()
    prepared = SimpleNamespace(coefficients=_Coefficients(l, c, u), theta_schedule=np.array([theta]),
                               layout=SimpleNamespace(time=SimpleNamespace(dt=np.array([dt]))),
                               product=SimpleNamespace(is_call=lambda: is_call))
    group = ColumnGroup("value", ("value",), Backend.SPARSE_LU, VALUE)
    am.AmericanAdapter.__new__(am.AmericanAdapter)._solve_exercise_lcp(prepared, group, grid, 0, obstacle, 1e-12)
    got = grid[1:-1, 0]
    mat = am._StepMatrix(l, c, u, dt, theta, not is_call)
    residual = am._apply_m2(mat.sub, mat.dia, mat.sup, got) - am._apply_m2(mat.sub, mat.dia, mat.sup, x_u)
    on = got == obstacle
    assert on[: n // 4].any() and on[-n // 4:].any()                  # both blocks exercised
    assert np.all(got - obstacle >= -1e-12) and np.all(residual >= -1e-10)
    assert np.max(np.minimum(np.abs(residual), got - obstacle)) < 1e-10
