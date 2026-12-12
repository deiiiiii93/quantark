"""The 0.17.0 QUAD V1 performance levers (spec D6) reproduce the operators they replace, bit for bit.

Each test runs the fast path against a reference copy of the code it replaced (the 0.16.0 / T6 arithmetic) on
harness-like and random inputs.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from quantark.asset.equity.engine.quad.v1 import first_step as fs


# --- L7: the exact first step's shared-node weights ------------------------------------------------------------------


def _reference_on_node_rows(q, w, gx, n_whole, cell, whole):
    """The T6 on-node fill of ``GaussianFirstStep._shared_nodes``: a gathered ``centres x nodes`` table per block."""
    W = np.zeros((q.centres.size, q.y.size))
    on_node = np.flatnonzero(np.isin(q.centres, q.grid))
    off_node = np.setdiff1d(np.arange(q.centres.size), on_node)
    node_cell = np.repeat(cell[whole], gx.size)
    node_point = np.tile(np.arange(gx.size), int(whole.sum()))
    if on_node.size:
        index = np.searchsorted(q.grid, q.centres[on_node])
        reach_cells = int(math.ceil((fs._SUPPORT * q.std + abs(q.mean)) / q.h)) + 2
        offsets = np.arange(-reach_cells, reach_cells + 1)
        xi = 0.5 * q.h * (1.0 + gx)
        z = (offsets[:, None] * q.h + xi[None, :] - q.mean) / q.std
        table = np.where(np.abs(z) <= fs._SUPPORT, fs._phi(z) / q.std, 0.0)
        k = node_cell[None, :] - index[:, None]
        rows = np.where(np.abs(k) <= reach_cells,
                        table[np.clip(k + reach_cells, 0, offsets.size - 1), node_point[None, :]], 0.0)
        W[on_node, :n_whole] = q.disc * w[None, :n_whole] * rows
        W[on_node, n_whole:] = q.disc * w[None, n_whole:] * q._density(q.y[None, n_whole:], q.centres[on_node, None])
    W[off_node] = q.disc * w[None, :] * q._density(q.y[None, :], q.centres[off_node, None])
    return W


def _layouts():
    rng = np.random.default_rng(1)
    for _ in range(60):
        n, h = 401, 0.01
        grid = (np.arange(n) - 200) * h + rng.uniform(-0.004, 0.004)
        k, start = int(rng.integers(5, 40)), int(rng.integers(150, 200))
        centres = [0.0] if rng.random() < 0.7 else []
        centres += list(grid[start:start + k])
        if rng.random() < 0.3:
            centres += list(grid[start + k + 50:start + k + 55])          # a second, disjoint run of centres
        if rng.random() < 0.2:
            rng.shuffle(centres)
        breaks = sorted(rng.uniform(-0.5, 0.5, int(rng.integers(0, 4))))   # off-node breaks split whole-cell runs
        yield dict(grid=grid, h=h, mean=rng.uniform(-0.01, 0.01), std=h * rng.uniform(1.0, 6.0), disc=0.97,
                   centres=np.array(centres), breakpoints=breaks)


@pytest.mark.parametrize("layout", list(_layouts()))
def test_shared_node_weights_equal_the_gathered_table_bitwise(layout):
    q = fs.GaussianFirstStep(**layout)
    if q.std < q.h:
        pytest.skip("sub-cell kernel: own-node layout")
    grid, n = q.grid, q.grid.size
    pieces_a, pieces_b = _pieces_of(q)
    cell = np.clip(np.searchsorted(grid, pieces_a, side="right") - 1, 0, n - 2)
    whole = (pieces_a == grid[cell]) & (pieces_b == grid[cell + 1])
    gx, gw = (fs._GL_LONG if q.h > 0.5 * q.std else fs._GL_SHORT if q.h > 0.25 * q.std
              else fs._GL_CELL if q.h > q.std / 6.0 else fs._GL_FINE)
    aw, bw = pieces_a[whole], pieces_b[whole]
    w_whole = ((0.5 * (bw - aw))[:, None] * gw[None, :]).ravel()
    _, w_part = q._gauss_legendre(pieces_a[~whole], pieces_b[~whole])
    w = np.concatenate([w_whole, w_part])
    expected = _reference_on_node_rows(q, w, gx, w_whole.size, cell, whole)
    assert np.array_equal(q.W, expected)


def _pieces_of(q):
    """The merged support's pieces, as ``_shared_nodes`` cuts them (T6 spelling)."""
    reach = fs._SUPPORT * q.std
    mus = q.centres + q.mean
    merged = []
    for lo, hi in sorted(zip(mus - reach, mus + reach)):
        if merged and lo <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], hi)
        else:
            merged.append([lo, hi])
    a_all, b_all = [], []
    for lo, hi in merged:
        cuts = [lo, hi] + [float(b) for b in q._breaks if lo < b < hi]
        cuts += [float(g) for g in q.grid[(q.grid > lo) & (q.grid < hi)]]
        a, b = q._pieces(cuts)
        a_all.append(a)
        b_all.append(b)
    return np.concatenate(a_all), np.concatenate(b_all)


# --- L6a: the adjoint's banded event maps ------------------------------------------------------------------------


def _reference_apply(banded, responses, v):
    """The T6 ``_BandedEvent._apply``: per colour, ``out[valid] += r[c][valid] * v[j[valid]]``."""
    from quantark.asset.equity.engine.quad.v1 import adjoint
    out = np.zeros(banded.n)
    index = np.arange(banded.n)
    for c in range(adjoint._COLOURS):
        j = index + ((c - index + adjoint._HALF_BAND) % adjoint._COLOURS) - adjoint._HALF_BAND
        valid = (j >= 0) & (j < banded.n)
        out[valid] += responses[c][valid] * v[j[valid]]
    return out


def _reference_transpose(banded, state, target, dual):
    """The T6 ``_BandedEvent.transpose``: per colour, ``np.bincount`` of the products onto their input nodes."""
    from quantark.asset.equity.engine.quad.v1 import adjoint
    responses = banded.blocks[(state, target)]
    out = np.zeros(banded.n)
    index = np.arange(banded.n)
    for c in range(adjoint._COLOURS):
        j = index + ((c - index + adjoint._HALF_BAND) % adjoint._COLOURS) - adjoint._HALF_BAND
        valid = (j >= 0) & (j < banded.n)
        out += np.bincount(j[valid], weights=responses[c][valid] * dual[valid], minlength=banded.n)
    return out


@pytest.mark.parametrize("n", [7, 9, 10, 101, 1001, 1165])
def test_banded_event_apply_and_transpose_equal_the_colour_loops_bitwise(n):
    from quantark.asset.equity.engine.quad.v1 import adjoint
    rng = np.random.default_rng(n)
    blocks = {}
    for key in ("oo", "oi", "io", "ii"):
        m = np.zeros((n, n))
        for d in range(-adjoint._HALF_BAND, adjoint._HALF_BAND + 1):
            m += np.diag(rng.standard_normal(n - abs(d)) * (rng.random() < 0.8), d)
        blocks[key] = m

    def event(v_out, v_in, key):
        return v_out @ blocks["oo"].T + v_in @ blocks["io"].T, v_out @ blocks["oi"].T + v_in @ blocks["ii"].T

    banded = adjoint._BandedEvent(event, n, 0.5)
    for _ in range(4):
        dual = rng.standard_normal(n)
        for state in ("out", "in"):
            for target in ("out", "in"):
                responses = banded.blocks[(state, target)]
                assert np.array_equal(banded.transpose(state, target, dual),
                                      _reference_transpose(banded, state, target, dual))
                assert np.array_equal(banded._apply(responses, dual), _reference_apply(banded, responses, dual))


# --- L1 / L2: per-solve step caches on the lattice -------------------------------------------------------------------


def _lattice(rule="trapezoid", alpha=0.0):
    from quantark.asset.equity.engine.quad.v1.quad_math import QuadratureMath
    return QuadratureMath(1001, 100.0, 1.0, 0.25, 10.0, integration_rule=rule, fft_padding_factor=2,
                          fft_filter_alpha=alpha)


@pytest.mark.parametrize("rule, filt", [("trapezoid", 0.0), ("trapezoid", 1e-3), ("simpson", 0.0)])
def test_cached_step_kernel_and_tail_equal_uncached_bitwise(rule, filt):
    """A diffusion on the cached kernel (its transform found by identity, the tail's erfc vectors cached) equals the
    same diffusion on an unregistered copy of the kernel with the tail rebuilt from scratch; the adjoint likewise."""
    from scipy.special import erfc

    from quantark.asset.equity.engine.quad import SnowballQuadEngine
    from quantark.asset.equity.engine.quad.v1 import adjoint, kernels
    from quantark.asset.equity.param import QuadParams

    engine = SnowballQuadEngine(QuadParams())
    rng = np.random.default_rng(7)
    for tau, alpha, beta in ((0.004, 0.31, 0.03), (0.02, -0.12, 0.01)):
        mu = _lattice(rule, filt)
        omega = kernels._step_omega(mu, tau, alpha)
        assert kernels._step_omega(mu, tau, alpha) is omega                   # one array per (tau, alpha)
        z = mu.z_grid
        plain = np.exp(-(z ** 2) / (4.0 * tau) - alpha * z)
        assert np.array_equal(omega, plain)
        for values in (rng.standard_normal(mu.grid.size), rng.standard_normal((3, mu.grid.size))):
            fast = engine._diffuse_fft(values, mu, omega, 0.4, alpha, beta, tau)
            slow_mu = _lattice(rule, filt)
            slow = engine._diffuse_fft(values, slow_mu, plain.copy(), 0.4, alpha, beta, tau)
            assert np.array_equal(fast, slow)
            grid = mu.grid
            u_left = (grid - grid[0] + 2.0 * tau * alpha) / (2.0 * math.sqrt(tau))
            u_right = (grid - grid[-1] + 2.0 * tau * alpha) / (2.0 * math.sqrt(tau))
            scale = 0.5 * math.exp(tau * (alpha * alpha - beta))
            v = np.atleast_2d(values)
            tail = v[:, :1] * scale * erfc(u_left) + v[:, -1:] * scale * erfc(-u_right)
            assert np.array_equal(np.atleast_2d(engine._tail_correction(values, mu, alpha, beta, tau)), tail)
            duals = np.atleast_2d(values)
            assert np.array_equal(adjoint.diffuse_transpose(duals, mu, omega, 0.4, alpha, beta, tau),
                                  adjoint.diffuse_transpose(duals, _lattice(rule, filt), plain.copy(), 0.4, alpha,
                                                            beta, tau))


def test_step_cache_is_bounded():
    from quantark.asset.equity.engine.quad.v1 import kernels
    mu = _lattice()
    for k in range(3 * kernels._STEP_CACHE_MAX):
        kernels._step_omega(mu, 0.01 + 1e-6 * k, 0.1)
    assert len(mu.step_cache) <= kernels._STEP_CACHE_MAX + 1


# --- L3: stacked rows ------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("filt", [0.0, 1e-3])
def test_convolution_rows_equal_the_one_dimensional_convolution_bitwise(filt):
    """``convolution_fft_many`` multiplies the spectra in ``convolution_fft``'s operand order (numpy's complex multiply
    is not bitwise commutative), so a stacked row is the 1-D convolution of that row."""
    mu = _lattice("trapezoid", filt)
    rng = np.random.default_rng(11)
    omega = np.exp(-(mu.z_grid ** 2) / 0.016 - 0.2 * mu.z_grid)
    rows = rng.standard_normal((5, mu.z_grid.size))
    many = mu.convolution_fft_many(omega, rows)
    for r in range(rows.shape[0]):
        assert np.array_equal(many[r], mu.convolution_fft(omega, rows[r]))


@pytest.mark.parametrize("bridge", [None, (float(np.log(0.75)), False)])
def test_stacked_two_state_step_equals_row_by_row(bridge):
    """Phoenix's memory states (and any pair) rolled back as the rows of one two-state step equal the row-by-row
    steps (T8 L3a/L3b); without a bridge both states also ride one diffusion."""
    from quantark.asset.equity.engine.quad import SnowballQuadEngine
    from quantark.asset.equity.engine.quad.v1.kernels import StepKernel, _step_omega
    from quantark.asset.equity.param import QuadParams

    engine = SnowballQuadEngine(QuadParams())
    mu = _lattice()
    tau, alpha, beta = 0.004, 0.31, 0.03
    step = StepKernel(tau=tau, alpha=alpha, beta=beta, vol=0.22, dt=1.0 / 12.0, prefactor=0.4,
                      omega=_step_omega(mu, tau, alpha))
    rng = np.random.default_rng(13)
    v_out = np.maximum(rng.standard_normal((4, mu.grid.size)), 0.0)
    v_in = np.maximum(rng.standard_normal((4, mu.grid.size)), 0.0)
    v_out[2] = v_in[2] = 0.0                                                  # an identically zero state row
    out, inn = engine._diffuse_two_state(v_out, v_in, step, mu, bridge)
    for r in range(v_out.shape[0]):
        o, i = engine._diffuse_two_state(v_out[r], v_in[r], step, mu, bridge)
        assert np.array_equal(out[r], o) and np.array_equal(inn[r], i)
        assert np.array_equal(i, engine._diffuse_fft(v_in[r], mu, step.omega, 0.4, alpha, beta, tau))


# --- L5: one-threshold event geometry kept on the engine ------------------------------------------------------------


def test_event_projection_on_cached_geometry_equals_the_jump_quadrature_bitwise():
    # was the dual-cell ``project_event_values``; since the jump quadrature (CHANGELOG [Unreleased]) the projection is
    # ``V_s + (V_b - V_s) q``, ``q = breach_quadrature_weights`` -- the cached geometry replays it bit for bit
    from quantark.asset.equity.engine.pde.grid.events import breach_fractions
    from quantark.asset.equity.engine.quad.v1.bridge_endpoint import breach_quadrature_weights
    from quantark.asset.equity.engine.quad import SnowballQuadEngine
    from quantark.asset.equity.param import QuadParams

    engine = SnowballQuadEngine(QuadParams())
    grid = _lattice().grid
    rng = np.random.default_rng(17)
    for barrier in (103.0, 75.0, 100.0 * math.exp(grid[400])):            # off-node levels and one on a node
        b_x = math.log(barrier / 100.0)
        for up in (True, False):
            for shape in ((grid.size,), (3, grid.size)):
                v_s, v_b = rng.standard_normal(shape), rng.standard_normal(shape)
                for _ in range(2):                                         # a miss, then a hit
                    got = engine._project_quad_event(grid, barrier, 100.0, v_survive=v_s, v_breach=v_b, breach_up=up)
                    q = breach_quadrature_weights(grid, b_x, up, "trapezoid")
                    assert np.array_equal(got, v_s + (v_b - v_s) * q)
            weight = engine._event_weight(grid, barrier, 100.0, 0.0, trigger_is_down=not up)
            assert np.array_equal(weight, breach_fractions(grid, b_x, up))
            weight[:] = -1.0                                               # a caller may write its copy
            assert np.array_equal(engine._event_weight(grid, barrier, 100.0, 0.0, trigger_is_down=not up),
                                  breach_fractions(grid, b_x, up))
    assert 0 < len(engine._event_geometry_cache) <= engine._EVENT_GEOMETRY_MAX_ENTRIES


def test_clones_start_with_empty_solve_caches(monkeypatch):
    from quantark.asset.equity.engine.quad import SnowballQuadEngine
    from quantark.asset.equity.param import QuadParams

    engine = SnowballQuadEngine(QuadParams())
    engine._event_geometry(_lattice().grid, 0.03, True)
    engine._bridge_kernel_cache["x"] = 1
    monkeypatch.setattr(SnowballQuadEngine, "_base_sizing", lambda self, product, env: object())
    monkeypatch.setattr(SnowballQuadEngine, "_contract_key", staticmethod(lambda product: ()))
    clone = engine.create_bump_context(object(), None)
    for name, empty in SnowballQuadEngine._fresh_solve_caches().items():
        assert getattr(clone, name) == empty
        assert empty is None or getattr(clone, name) is not getattr(engine, name)


# --- L8: one statistics call sweeps each terminal redemption once ---------------------------------------------------


def _monthly_snowball():
    from datetime import datetime

    from quantark.asset.equity.product.option import SnowballOption
    from quantark.asset.equity.product.option.snowball_config import AccrualConfig, BarrierConfig, PayoffConfig
    from quantark.param import FlatDividendYield, FlatRateCurve, FlatVolSurface, SpotQuote
    from quantark.priceenv import PricingEnvironment
    from quantark.util.enum import ObservationType

    months = [round(i / 12.0, 12) for i in range(1, 13)]
    product = SnowballOption(
        initial_price=100.0, strike=100.0, maturity=1.0, contract_multiplier=1.0,
        barrier_config=BarrierConfig(ko_barrier=103.0, ko_rate=0.15, ko_observation_type=ObservationType.DISCRETE,
                                     ko_observation_dates=months, ki_barrier=75.0,
                                     ki_observation_type=ObservationType.DISCRETE, ki_observation_dates=months),
        payoff_config=PayoffConfig(rebate_rate=0.05, include_principal=True), accrual_config=AccrualConfig())
    env = PricingEnvironment(spot_quote=SpotQuote(spot=100.0), vol_surface=FlatVolSurface(volatility=0.22),
                             rate_curve=FlatRateCurve(rate=0.03), div_yield=FlatDividendYield(div_yield=0.01),
                             valuation_date=datetime(2026, 1, 1))
    return product, env


def test_statistics_call_reuses_its_terminal_sweeps_and_matches_unmemoised_bitwise(monkeypatch):
    import contextlib
    import dataclasses

    from quantark.asset.equity.engine.quad import SnowballQuadEngine
    from quantark.asset.equity.param import QuadParams

    product, env = _monthly_snowball()
    calls = []
    original = type(product).get_maturity_payoff_v0
    monkeypatch.setattr(type(product), "get_maturity_payoff_v0",
                        lambda self, *a, **k: calls.append(1) or original(self, *a, **k))
    engine = SnowballQuadEngine(QuadParams())
    memoised = engine.calculate_event_stats(product, env)
    with_memo = len(calls)
    assert engine._terminal_memo is None                                     # dropped on exit
    calls.clear()
    monkeypatch.setattr(SnowballQuadEngine, "_terminal_memo_scope", lambda self: contextlib.nullcontext())
    plain = SnowballQuadEngine(QuadParams()).calculate_event_stats(product, env)
    assert with_memo < len(calls)                                            # price and statistics share the sweep
    for field in dataclasses.fields(plain):
        a, b = getattr(plain, field.name), getattr(memoised, field.name)
        assert repr(a) == repr(b), field.name


# --- 0.17.1: a statistics call leaves no step kernels behind --------------------------------------------------------


def _ko_reset_note():
    from datetime import datetime

    from quantark.modelvalidation.builders.equity_ko_reset import make_ko_reset
    from quantark.param import FlatDividendYield, FlatRateCurve, FlatVolSurface, SpotQuote
    from quantark.priceenv import PricingEnvironment

    product = make_ko_reset(dict(initial_price=100.0, strike=100.0, maturity_pre=1.0, maturity_post=2.0,
                                 pre_ko_barrier=103.0, pre_ko_rate=0.15, post_ko_barrier=95.0, post_ko_rate=0.03,
                                 ki_barrier=80.0, ki_continuous=False, contract_multiplier=1.0))
    env = PricingEnvironment(spot_quote=SpotQuote(100.0), vol_surface=FlatVolSurface(0.22),
                             rate_curve=FlatRateCurve(0.025), div_yield=FlatDividendYield(0.03),
                             valuation_date=datetime(2026, 9, 11))
    return product, env


@pytest.mark.parametrize("family, auto_converge", [("snowball", False), ("snowball", True), ("ko_reset", False)])
def test_statistics_call_releases_the_step_cache_of_the_log_it_keeps(family, auto_converge):
    """The march log ``calculate_event_stats`` keeps (``_last_v1_march``) holds its lattice for inspection; the solve's
    step kernels (``step_cache``, up to 128 grid-length vectors) are released when the call returns."""
    import dataclasses

    from quantark.asset.equity.engine.quad import KOResetSnowballQuadEngine, SnowballQuadEngine
    from quantark.asset.equity.param import QuadParams

    engine_type, (product, env) = ((SnowballQuadEngine, _monthly_snowball()) if family == "snowball"
                                   else (KOResetSnowballQuadEngine, _ko_reset_note()))
    engine = engine_type(QuadParams(auto_converge=auto_converge))
    first = engine.calculate_event_stats(product, env)
    log = engine._last_v1_march
    assert log is not None and log.math_utils.step_cache == {}
    again = engine.calculate_event_stats(product, env)                       # rebuilt kernels: the same numbers
    for field in dataclasses.fields(first):
        assert repr(getattr(first, field.name)) == repr(getattr(again, field.name)), field.name


def test_forward_pass_on_a_released_log_rebuilds_the_same_kernels_bitwise():
    from quantark.asset.equity.engine.quad import SnowballQuadEngine
    from quantark.asset.equity.engine.quad.v1.adjoint import forward_pass
    from quantark.asset.equity.param import QuadParams

    product, env = _monthly_snowball()
    engine = SnowballQuadEngine(QuadParams(auto_converge=False))
    engine.calculate_event_stats(product, env)
    log = engine._last_v1_march
    cold = forward_pass(log)                                                  # empty cache: rebuilt on the way
    assert log.math_utils.step_cache
    warm = forward_pass(log)
    assert repr(cold.sources) == repr(warm.sources) and repr(cold.terminal) == repr(warm.terminal)
