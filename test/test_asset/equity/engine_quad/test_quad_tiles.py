"""Compare the long-schedule operators with the original full convolutions."""

import numpy as np
import pytest

from example.asset.equity.engines.benchmark_quad_autocall import case
from quantark.asset.equity.engine.quad import (
    PhoenixQuadEngine, PhoenixQuadEngineV2, SnowballQuadEngine, SnowballQuadEngineV2,
)
from quantark.asset.equity.engine.quad.v1 import adjoint, kernels
from quantark.asset.equity.engine.quad.v1.quad_math import QuadratureMath
from quantark.asset.equity.engine.quad.v2.basis import Mesh
from quantark.asset.equity.engine.quad.v2.contract import Action, Event, grid_function
from quantark.asset.equity.engine.quad.v2.operator import Operator
from quantark.asset.equity.param.quad_v2_params import QuadV2Params


@pytest.mark.parametrize("strength", [0.0, 12.0, 24.0])
def test_v1_filtered_stencil_and_adjoint_match_full_fft(strength, monkeypatch):
    lattice = QuadratureMath(grid_x=2137, spot=100.0, maturity=3.0, vol_max=0.22,
                             integration_rule="trapezoid", fft_padding_factor=2, fft_filter_alpha=strength)
    engine = SnowballQuadEngine()
    tau = 0.5 * (2.5 * lattice.h) ** 2
    alpha, beta = -1.3, 2.8
    prefactor = np.exp(-beta * tau) / np.sqrt(4 * np.pi * tau)
    omega = kernels._step_omega(lattice, tau, alpha)
    args = lattice, omega, prefactor, alpha, beta, tau
    rng = np.random.default_rng(42)
    values, dual = rng.normal(size=(2, 3, lattice.grid_x))
    assert kernels._short_kernel(lattice, omega, alpha, beta, tau, prefactor)
    fast = engine._diffuse_fft(values, *args)
    transpose = adjoint.diffuse_transpose(dual, *args, engine=engine)
    np.testing.assert_allclose(np.sum(dual * fast), np.sum(transpose * values), atol=1e-12, rtol=0)
    monkeypatch.setattr(kernels, "_short_kernel", lambda *args: None)
    monkeypatch.setattr(adjoint, "_short_kernel", lambda *args: None)
    np.testing.assert_allclose(fast, engine._diffuse_fft(values, *args), atol=3e-14, rtol=0)
    np.testing.assert_allclose(transpose, adjoint.diffuse_transpose(dual, *args, engine=engine), atol=3e-14, rtol=0)


def test_v1_long_filter_tail_stays_on_fft():
    lattice = QuadratureMath(grid_x=2001, spot=100.0, maturity=3.0, vol_max=0.22,
                             integration_rule="trapezoid", fft_padding_factor=2, fft_filter_alpha=12,
                             fft_filter_power=1)
    tau = 0.5 * (2.5 * lattice.h) ** 2
    omega = kernels._step_omega(lattice, tau, 0.0)
    assert not kernels._short_kernel(lattice, omega, 0.0, 0.0, tau, 1.0)


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("barrier", [-0.29, 0.13])
def test_v1_bridge_block_matches_full_offset_sum(reverse, barrier):
    lattice = QuadratureMath(grid_x=1001, spot=100.0, maturity=5.0, vol_max=0.22,
                             integration_rule="trapezoid", fft_padding_factor=2, fft_filter_alpha=12)
    engine = SnowballQuadEngine()
    vol, dt, alpha, beta = 0.22, 1 / 12, -3.2, 12.0
    tau = 0.5 * vol**2 * dt
    prefactor = np.exp(-beta * tau) / np.sqrt(4 * np.pi * tau)
    omega = kernels._step_omega(lattice, tau, alpha)
    args = lattice, omega, prefactor, barrier, alpha, beta, vol, dt, tau, reverse
    alive, hit = np.random.default_rng(42).normal(size=(2, lattice.grid_x))
    unsafe = lattice.grid >= barrier if reverse else lattice.grid <= barrier
    alive[unsafe] = hit[unsafe]
    fast = engine._diffuse_with_bridge(alive, hit, *args)
    assert any(key[0] == "bridge" for key in lattice.step_cache)
    full = engine._diffuse_with_bridge(alive[None], hit[None], *args)
    np.testing.assert_allclose(fast, full[0], atol=2e-14, rtol=0)


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("coordinate", [2.4, 288.0, 313.71, 527.75])
def test_v2_switch_matches_full_piecewise_fft(reverse, coordinate):
    mesh = Mesh(1.0, 0.01, 529, 8)
    op = Operator(mesh, QuadV2Params())
    reference = Operator(mesh, QuadV2Params(backend="fft"))
    rng = np.random.default_rng(340)
    states = rng.normal(size=(2, 3, mesh.cells, mesh.order))
    barrier = mesh.lo + coordinate * mesh.h
    alive, hit = [Action(((state, 1.0),), (0.0,) * 3, (0.0,) * 3) for state in range(2)]
    event = Event(0.5, (barrier,), ((alive, hit) if reverse else (hit, alive), (hit, hit)))
    pairs = ((0, 1),)
    assert event.is_switch(pairs, reverse)
    functions = event.apply(tuple(grid_function(mesh, values) for values in states))
    for mean, variance in [(0.0007, 0.0004), (-0.0009, 0.00042), (0.0001, 0.000015)]:
        moments = mean, variance, 0.997
        expected = [reference.integrate(function, *moments) for function in functions]
        got = op.switch(states, pairs, reverse, barrier, *moments)
        np.testing.assert_allclose(got, expected, rtol=0, atol=4e-14)
    assert op.bases is not None
    assert op.switch(states, pairs, reverse, mesh.lo, *moments) is None


@pytest.mark.parametrize("phoenix", [False, True])
def test_v1_long_note_retains_fft_price_and_grid(phoenix, monkeypatch):
    product, market = case(3, phoenix, "daily")
    engine = PhoenixQuadEngine() if phoenix else SnowballQuadEngine()
    price = engine.price(product, market)
    spots, values = engine._last_spot_greeks_grid
    monkeypatch.setattr(kernels, "_short_kernel", lambda *args: None)
    assert price == pytest.approx(engine.price(product, market), abs=1e-9, rel=0)
    np.testing.assert_array_equal(spots, engine._last_spot_greeks_grid[0])
    np.testing.assert_allclose(values, engine._last_spot_greeks_grid[1], atol=1e-9, rtol=0)


@pytest.mark.parametrize("phoenix", [False, True])
def test_v2_long_note_reprices_across_spots_and_compiles_once(phoenix, monkeypatch):
    product, market = case(3, phoenix, "daily")
    kind = PhoenixQuadEngineV2 if phoenix else SnowballQuadEngineV2
    engine = kind()
    compile_once = engine._compile
    calls = []

    def count(*args, **kwargs):
        calls.append(1)
        return compile_once(*args, **kwargs)

    monkeypatch.setattr(engine, "_compile", count)
    engine.price(product, market)
    assert len(calls) == 1
    spots = [98.1, 100.0, 101.9]
    fast = engine._prepared.evaluate(spots)
    full = kind(QuadV2Params(backend="fft")).prepare(product, market).evaluate(spots)
    for field in ("price", "delta", "gamma"):
        np.testing.assert_allclose(fast[field], full[field], rtol=0, atol=1e-9)
