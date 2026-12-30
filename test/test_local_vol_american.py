"""LocalVolAmericanPDESolver: American vanillas under a Dupire local vol, on the shared 1D core.

On a flat local vol the solver must agree with ``AmericanPDESolver`` (calls and puts with q > 0, where early exercise
matters on both sides) within the PDE's discretisation tolerance, and with the frozen independent reference of
``test_american_exercise_lcp.py``. On a smile it must run, stay above the intrinsic value and above the local-vol
European, and keep the local-vol solvers' Greek set (price, delta, gamma, rho, theta).
"""
from datetime import datetime

import numpy as np
import pytest

from golden_compare import GOLDEN_REL_TOL

from quantark.asset.equity.engine.pde import AmericanPDESolver, GridConfig, LocalVolPDESolver
from quantark.asset.equity.param import PDEParams
from quantark.asset.equity.product.option import AmericanOption, EuropeanVanillaOption
from quantark.param import FlatDividendYield, FlatRateCurve, FlatVolSurface, GridVolSurface, SpotQuote
from quantark.priceenv import PricingEnvironment
from quantark.util.enum import OptionType
from quantark.util.exceptions import PricingError
from quantark.util.numerical import is_close, is_greater_than_or_close
from quantark.volmodels.localvol import LocalVolSurface, build_dupire_local_vol

SPOT, VOL, RATE = 100.0, 0.22, 0.03
VALUATION = datetime(2026, 1, 5)

#: Flat local vol against AmericanPDESolver on the same grid preset: the two march the same Black-Scholes operator
#: (one sampled local-vol row per step against the scalar stencil) on the same layout, so they differ by round-off
#: only (measured 2026-12-21: at most 3.8e-12 over FLAT_CELLS). The PDE's own discretisation error on these cells is
#: ~1e-4 (test_american_exercise_lcp.REFERENCE_PUTS); this bound sits far inside it.
FLAT_AGREEMENT_TOL = 1e-9
#: The PDE's discretisation tolerance against the frozen independent reference (test_american_exercise_lcp.py's
#: (0.03, 0.02, 100, 1y) cell: 8.1834686 within 1e-4 at the default grid).
REFERENCE_PUT_Q = 0.02
REFERENCE_PUT_VALUE = 8.1834686
REFERENCE_TOL = 1e-4
#: A Dupire surface built from a flat GridVolSurface is flat up to its finite differences (measured 8e-14).
DUPIRE_FLAT_TOL = 1e-6
#: Grid delta / gamma of the two solvers on a flat vol (same layout, same readout; measured 2.6e-14).
GREEK_AGREEMENT_TOL = 1e-9


def _env(q, vol_surface=None):
    return PricingEnvironment(spot_quote=SpotQuote(spot=SPOT, asset_name="X"),
                              vol_surface=vol_surface if vol_surface is not None else FlatVolSurface(VOL),
                              rate_curve=FlatRateCurve(rate=RATE), div_yield=FlatDividendYield(q),
                              valuation_date=VALUATION)


def _flat_lv(vol=VOL):
    return LocalVolSurface(strike_grid=np.array([1.0, 1.0e4]), time_grid=np.array([1.0]),
                           lv_grid=np.full((1, 2), float(vol)))


def _american(kind, strike=100.0, maturity=1.0):
    return AmericanOption(strike=strike, maturity=maturity, option_type=kind)


def _steep_surface():
    """An equity skew with term decay: iv = 0.22 - a(T) k + 0.10 k^2, k = ln(K/100)."""
    k = np.linspace(-0.6, 0.6, 13)
    times = np.array([0.1, 0.25, 0.5, 1.0, 1.5, 2.0])
    a = 0.18 / np.maximum(times, 0.25) ** 0.25
    iv = 0.22 - a[:, None] * k[None, :] + 0.10 * k[None, :] ** 2
    return GridVolSurface(list(100.0 * np.exp(k)), list(times), iv)


# --- flat local vol = AmericanPDESolver ---------------------------------------------------------------------------

FLAT_CELLS = [
    (OptionType.PUT, 0.02, 100.0, 1.0),
    (OptionType.PUT, 0.02, 90.0, 0.5),
    (OptionType.PUT, 0.01, 110.0, 0.25),
    (OptionType.CALL, 0.06, 100.0, 1.0),     # q > r: the call is exercised early
    (OptionType.CALL, 0.08, 90.0, 0.5),
]


@pytest.mark.parametrize("kind, q, strike, maturity", FLAT_CELLS, ids=lambda c: str(c))
def test_flat_local_vol_agrees_with_american_pde(kind, q, strike, maturity):
    from quantark.asset.equity.engine.pde import LocalVolAmericanPDESolver

    product, env = _american(kind, strike, maturity), _env(q)
    got = LocalVolAmericanPDESolver(local_vol_surface=_flat_lv()).price(product, env)
    want = AmericanPDESolver().price(product, env)
    assert is_close(got, want, rel_tol=0.0, abs_tol=FLAT_AGREEMENT_TOL), (got, want, got - want)


def test_flat_local_vol_call_has_early_exercise_premium():
    """The call cells above exercise early: the American sits above the European on the same flat local vol."""
    from quantark.asset.equity.engine.pde import LocalVolAmericanPDESolver

    env = _env(0.06)
    american = LocalVolAmericanPDESolver(local_vol_surface=_flat_lv()).price(_american(OptionType.CALL), env)
    european = LocalVolPDESolver(local_vol_surface=_flat_lv()).price(
        EuropeanVanillaOption(strike=100.0, option_type=OptionType.CALL, maturity=1.0), env)
    assert american > european + REFERENCE_TOL, (american, european)


def test_flat_local_vol_put_matches_the_independent_reference():
    from quantark.asset.equity.engine.pde import LocalVolAmericanPDESolver

    got = LocalVolAmericanPDESolver(local_vol_surface=_flat_lv()).price(_american(OptionType.PUT), _env(REFERENCE_PUT_Q))
    assert is_close(got, REFERENCE_PUT_VALUE, rel_tol=0.0, abs_tol=REFERENCE_TOL), got


def test_dupire_from_a_flat_grid_surface_agrees():
    """No prebuilt surface: the solver builds Dupire from the environment's GridVolSurface."""
    from quantark.asset.equity.engine.pde import LocalVolAmericanPDESolver

    flat_grid = GridVolSurface(list(100.0 * np.exp(np.linspace(-0.6, 0.6, 9))), list(np.linspace(0.1, 2.0, 6)),
                               np.full((6, 9), VOL))
    product = _american(OptionType.PUT)
    got = LocalVolAmericanPDESolver().price(product, _env(REFERENCE_PUT_Q, flat_grid))
    want = AmericanPDESolver().price(product, _env(REFERENCE_PUT_Q))
    assert is_close(got, want, rel_tol=0.0, abs_tol=DUPIRE_FLAT_TOL), (got, want)


def test_flat_greeks_agree_and_keep_rho_theta():
    from quantark.asset.equity.engine.pde import LocalVolAmericanPDESolver

    product, env = _american(OptionType.PUT), _env(REFERENCE_PUT_Q)
    got = LocalVolAmericanPDESolver(local_vol_surface=_flat_lv()).calculate_greeks(product, env)
    want = AmericanPDESolver().calculate_greeks(product, env)
    assert set(got) == {"price", "delta", "gamma", "rho", "theta"}
    for key in ("delta", "gamma"):
        assert is_close(got[key], want[key], rel_tol=0.0, abs_tol=GREEK_AGREEMENT_TOL), (key, got[key], want[key])
    assert got["delta"] < 0.0 and got["gamma"] > 0.0
    assert got["rho"] < 0.0                    # a put loses value as rates rise
    assert got["theta"] < 0.0                  # and as time passes


# --- a smile ------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("strike", [90.0, 100.0, 110.0])
def test_smile_case_runs_above_intrinsic_and_european(strike):
    from quantark.asset.equity.engine.pde import LocalVolAmericanPDESolver

    env = _env(0.01, _steep_surface())
    surface = build_dupire_local_vol(env.vol_surface, spot=env.spot, rate_curve=env.rate_curve,
                                     div_yield=env.get_div_yield)
    american = LocalVolAmericanPDESolver(local_vol_surface=surface).price(_american(OptionType.PUT, strike), env)
    european = LocalVolPDESolver(local_vol_surface=surface).price(
        EuropeanVanillaOption(strike=strike, option_type=OptionType.PUT, maturity=1.0), env)
    assert np.isfinite(american)
    assert is_greater_than_or_close(american, max(strike - SPOT, 0.0))
    assert american > european, (american, european)
    # the skew is not the flat vol: the smile changes the price
    flat = LocalVolAmericanPDESolver(local_vol_surface=_flat_lv()).price(_american(OptionType.PUT, strike), _env(0.01))
    assert not is_close(american, flat, rel_tol=0.0, abs_tol=REFERENCE_TOL)


def test_smile_greeks_run():
    from quantark.asset.equity.engine.pde import LocalVolAmericanPDESolver

    env = _env(0.01, _steep_surface())
    g = LocalVolAmericanPDESolver().calculate_greeks(_american(OptionType.PUT), env)
    assert set(g) == {"price", "delta", "gamma", "rho", "theta"}
    assert all(np.isfinite(v) for v in g.values())
    assert -1.0 < g["delta"] < 0.0


# --- the contract -------------------------------------------------------------------------------------------------

def test_refuses_a_non_american_product():
    from quantark.asset.equity.engine.pde import LocalVolAmericanPDESolver

    with pytest.raises(PricingError):
        LocalVolAmericanPDESolver(local_vol_surface=_flat_lv()).price(
            EuropeanVanillaOption(strike=100.0, option_type=OptionType.PUT, maturity=1.0), _env(0.02))


def test_exported_beside_local_vol_pde_solver():
    import quantark.asset.equity.engine as engine_pkg
    import quantark.asset.equity.engine.pde as pde_pkg

    assert "LocalVolAmericanPDESolver" in pde_pkg.__all__
    assert "LocalVolAmericanPDESolver" in engine_pkg.__all__
    assert engine_pkg.LocalVolAmericanPDESolver is pde_pkg.LocalVolAmericanPDESolver


def test_explicit_grid_and_session_parity():
    """An explicit 800-point daily grid prices; a pricing session returns the direct price."""
    from quantark.asset.equity.engine.pde import LocalVolAmericanPDESolver
    from quantark.execution import PricingRequest, PricingSession

    solver = LocalVolAmericanPDESolver(PDEParams(grid=GridConfig(points=800, steps_per_day=1.0)),
                                       local_vol_surface=_flat_lv())
    product, env = _american(OptionType.PUT, 100.0, 0.5), _env(0.02)
    direct = solver.price(product, env)
    assert np.isfinite(direct)
    with PricingSession() as session:
        outcome = session.execute(solver, PricingRequest(product=product, pricing_env=env))
    assert outcome.value == direct
    assert outcome.manifest.adapter_id != "legacy-price"


# --- memory -------------------------------------------------------------------------------------------------------

#: What a 1-year smile put may still hold after its solve with the cyclic collector off (measured 2026-12-22 at the
#: default grid: 0.3 MB, the solver and its adapter, which refer to each other; it was 60 MB: the prepared problem,
#: every step's coefficients and ~1,000 exercise LCP matrices, kept by a cycle through the problem's identity).
HELD_AFTER_SOLVE_MB = 5.0


def _held_after(solve):
    """The memory ``solve()`` leaves allocated, in MB, with the cyclic collector off (reference counting alone)."""
    import gc
    import tracemalloc

    solve()                                       # imports and module caches first
    gc.collect()
    gc.disable()
    tracemalloc.start()
    try:
        before = tracemalloc.get_traced_memory()[0]
        value = solve()
        held = tracemalloc.get_traced_memory()[0] - before
    finally:
        tracemalloc.stop()
        gc.enable()
    return value, held / 1e6


def test_a_smile_solve_is_freed_by_reference_counting():
    """A local vol's coefficients change every step, so each step's exercise LCP has its own matrix: none is kept
    past its step, and the prepared problem (its coefficients, its factorizations) goes when the solve returns, the
    cyclic collector off. The price is the one the kept matrices gave."""
    from quantark.asset.equity.engine.pde import LocalVolAmericanPDESolver
    from quantark.asset.equity.engine.pde.core.adapters import american

    env = _env(0.01, _steep_surface())
    surface = build_dupire_local_vol(env.vol_surface, spot=env.spot, rate_curve=env.rate_curve,
                                     div_yield=env.get_div_yield)
    price, held = _held_after(lambda: LocalVolAmericanPDESolver(local_vol_surface=surface).price(
        _american(OptionType.PUT), env))
    # recorded on arm64 with the kept matrices' price (d772ce19), then moved by the Dupire first row (2026-12-28) and by the
    # grid-reach check (2026-12-29: 7.8435886 before, 7.8435176 on a 1900-node, 6-deviation grid)
    assert price == pytest.approx(7.843478131855743, rel=GOLDEN_REL_TOL)
    assert held < HELD_AFTER_SOLVE_MB, held
    assert len(american._STEP_MATRICES) == 0                 # the coefficients went, and their entry with them


def test_a_step_matrix_is_kept_only_for_a_set_other_steps_use():
    """``_step_matrix`` keeps a set's matrix when more than one step uses the set (a flat stencil: one set for the
    whole march), and builds a set one step uses alone (a local vol's) for that step only."""
    from types import SimpleNamespace

    from quantark.asset.equity.engine.pde.core.adapters.american import _STEP_MATRICES, _step_matrix
    from quantark.asset.equity.engine.pde.core.coefficients import CoefficientsInForce

    n = 6
    lcu = (np.full(n, 0.5), np.full(n, -1.0), np.full(n, 0.5))
    flat = CoefficientsInForce(flat=lcu, sets=None, num_x=n)
    assert _step_matrix(flat, 0, 0.01, 0.5, True) is _step_matrix(flat, 0, 0.01, 0.5, True)
    sets = SimpleNamespace(lcu_sets=[lcu, lcu, lcu], set_index=np.array([0, 1, 2, 2]), n_unique=3)
    stepwise = CoefficientsInForce(flat=lcu, sets=sets, num_x=n)
    once = _step_matrix(stepwise, 1, 0.01, 0.5, True)
    assert _step_matrix(stepwise, 1, 0.01, 0.5, True) is not once          # set 1: step 1 alone
    assert _step_matrix(stepwise, 2, 0.01, 0.5, True) is _step_matrix(stepwise, 2, 0.01, 0.5, True)
    assert np.array_equal(once.banded, _step_matrix(stepwise, 1, 0.01, 0.5, True).banded)
    assert [key for key in _STEP_MATRICES[stepwise] if key != "uses"] == [(2, 0.01, 0.5, True)]
