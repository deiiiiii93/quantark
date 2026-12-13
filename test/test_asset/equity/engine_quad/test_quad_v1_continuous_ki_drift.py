"""QUAD V1 continuous knock-in where the step's drift is large against its diffusion (low vol, high carry).

The Brownian-bridge correction sums the step kernel ``exp(-z^2 / (4 tau) - alpha z)`` over a band of lattice offsets.
That kernel peaks at ``z = -2 alpha tau`` (the step's drift), not at ``z = 0``. A band centred on zero with half-width
``num_std_devs`` step deviations misses the peak once the drift exceeds it: at vol 2 %, carry 30 %, annual steps the
peak sits 61 cells out against a 44-cell band, the bridge keeps ~4e-6 of its mass, and the knock-in the bridge should
have carried is decided by the step-end mask instead and dated at the step end (E[t_KI] 1.998 against 1.814).

Continuous knock-in steps are also sized by the same diffusion-cells rule as discrete knock-in steps
(``min_diffusion_stddev_cells``); before, a continuous-KI lattice ignored its own steps (monthly at vol 2 %: 1.26 cells
per step deviation).

The bridge's survival weight ``1 - exp(-lambda u)`` (``u`` the distance past the barrier, ``lambda = 2 d0 / (vol^2 dt)``)
rises over ``1 / lambda`` -- at vol 2 % / carry 30 % a fifth of a cell (``lambda h = 2 |mu| h / vol^2 = 6.4`` at the
default 1001 nodes), so the step's trapezoid sampled that layer at the nodes and missed it: -26.85 bp of notional at
default params, converging only O(h^2) in the grid. The bridge kernel now carries the trapezoid's exact endpoint
correction at the barrier (the layer integrated in closed form against a cubic through the first four alive nodes).
"""
import math

import numpy as np
import pytest

from quantark.asset.equity.engine.quad import SnowballQuadEngine, SnowballQuadEngineV2
from quantark.asset.equity.param import QuadParams
from golden_compare import assert_pins_close
from test_asset.equity.product_other.test_quad_v2_engine import environment, snowball

ANNUAL = (1.0, 2.0)
MONTHLY = tuple(np.arange(1, 25) / 12.0)


def _bad_cell(times):
    return snowball(times=times, continuous=True, ki=60.0), environment(vol=0.02, q=0.30, r=0.02)


def test_annual_low_vol_high_carry_first_knock_in_time_matches_v2():
    """The bridge carries the interval's crossings, so their dates follow the first-passage law (was 1.998)."""
    p, e = _bad_cell(ANNUAL)
    v1 = SnowballQuadEngine().calculate_event_stats(p, e)
    v2 = SnowballQuadEngineV2().calculate_event_stats(p, e)
    assert v1.knock_in.expected_time == pytest.approx(v2.knock_in.expected_time, abs=1e-3)


def test_annual_low_vol_high_carry_refines_to_v2():
    """With the band missing the kernel peak V1 refined to a price ~+14 bp off V2 (cross-and-recover paths lost) and
    ``auto_converge`` failed at 64001 points; with the peak covered it converges onto V2."""
    p, e = _bad_cell(ANNUAL)
    v2 = SnowballQuadEngineV2().price(p, e)
    assert SnowballQuadEngine(QuadParams(auto_converge=True)).price(p, e) == pytest.approx(v2, abs=0.01)


def test_annual_low_vol_high_carry_default_price_matches_v2():
    """At the default 1001 nodes the trapezoid missed the bridge's survival layer at the barrier: -26.85 bp of notional
    (-8.97 / -2.31 / -0.63 / -0.155 bp at 2001 / 4001 / 8001 / 16001 nodes). With the layer integrated exactly the
    default lattice prices +0.026 bp from V2 (0.1 bp = 1e-3 here)."""
    p, e = _bad_cell(ANNUAL)
    assert SnowballQuadEngine().price(p, e) == pytest.approx(SnowballQuadEngineV2().price(p, e), abs=3e-4)


@pytest.mark.parametrize("vol", [0.15, 0.20, 0.25])
@pytest.mark.parametrize("dividend", [0.0, 0.05])
@pytest.mark.parametrize("barrier", [60.0, 75.0])
def test_annual_readout_and_forward_reconciliation(vol, dividend, barrier):
    product = snowball(times=ANNUAL, continuous=True, ki=barrier)
    market = environment(vol=vol, q=dividend, r=0.02)
    reference = SnowballQuadEngineV2().price(product, market)
    engine = SnowballQuadEngine()
    value = engine.price(product, market)
    assert abs(value - reference) * 100 < 0.015
    statistics = engine.calculate_event_stats(product, market)
    assert statistics.pv == value
    assert abs(statistics.reconciliation_error) < 1e-10


def test_monthly_low_vol_high_carry_price_is_sized_on_its_steps():
    """Monthly steps at vol 2 % were 1.26 cells per deviation (+16.26 bp of notional); sized on the steps the lattice
    takes 1979 nodes, and with the survival layer integrated exactly the price sits -0.0001 bp from V2 (-3.53 bp
    with the layer sampled at the nodes)."""
    p, e = _bad_cell(MONTHLY)
    assert SnowballQuadEngine().price(p, e) == pytest.approx(SnowballQuadEngineV2().price(p, e), abs=1e-3)


def test_reverse_low_vol_high_carry_default_price_matches_v2():
    """The mirrored cell (reverse snowball, up-and-in continuous KI 166.67, carry -28 %): -22.82 bp of notional with
    the survival layer sampled at the nodes, +0.023 bp integrated exactly."""
    p = snowball(times=ANNUAL, continuous=True, ki=100.0 / 0.6, ko=97.0, reverse=True)
    e = environment(vol=0.02, q=0.02, r=0.30)
    assert SnowballQuadEngine().price(p, e) == pytest.approx(SnowballQuadEngineV2().price(p, e), abs=1e-3)


def test_bridge_kernel_integrates_the_survival_layer_across_the_barrier(monkeypatch):
    """Kernel level, on the annual bad cell's bridged step: with ``Delta = 1`` on the alive side the bridge stack must
    give ``T_alive[K] - INT_{u>0} K (1 - p)``. Sampling ``p`` at the nodes was 3.1e-2 of the kernel's mass off (the
    layer is a fifth of a cell wide); the exact endpoint correction leaves 1.5e-4 (the cubic model of K at the cut)."""
    from scipy.integrate import quad

    captured = {}
    original = SnowballQuadEngine._bridge_kernels

    def spy(self, *args):
        captured.setdefault("args", args)
        return original(self, *args)

    monkeypatch.setattr(SnowballQuadEngine, "_bridge_kernels", spy)
    SnowballQuadEngine().price(*_bad_cell(ANNUAL))
    math_utils, band, tau, alpha, denom, log_barrier, is_reverse = captured["args"]
    kernels = SnowballQuadEngine()._bridge_kernels(math_utils, band, tau, alpha, denom, log_barrier, is_reverse)
    grid = math_utils.grid
    weights = math_utils.simpson_weight_vector()
    alive = grid > log_barrier
    stacked = np.zeros(grid.size)
    for source, target, kernel in kernels:
        stacked[target] += kernel * alive[source]

    def k(x, y):
        return math.exp(-((x - y) ** 2) / (4.0 * tau) - alpha * (x - y))

    mass = math.sqrt(4.0 * math.pi * tau) * math.exp(alpha * alpha * tau)
    std = math.sqrt(2.0 * tau)
    errors = []
    for i in np.flatnonzero(alive & (np.abs(grid + 2.0 * alpha * tau - log_barrier) < 6.0 * std)):
        x = float(grid[i])
        lam = 2.0 * (x - log_barrier) / denom
        trapezoid = sum(weights[j] * k(x, grid[j]) for j in np.flatnonzero(alive))
        layer = quad(lambda y: k(x, y) * -math.expm1(-lam * (y - log_barrier)), log_barrier,
                     log_barrier + 30.0 * std, points=[log_barrier + 1e-4, x + 2.0 * alpha * tau],
                     limit=400, epsabs=1e-15, epsrel=1e-12)[0]
        errors.append(abs(stacked[i] - (trapezoid - layer)) / mass)
    assert len(errors) > 40
    assert max(errors) < 1e-3


@pytest.mark.parametrize(
    "vol, q, times, ki, price, p_ki, t_ki",
    [
        # annual, vol 20 %: the kernel peak is 5 cells out, so the centred band is a shifted window (bitwise); the
        # bridge endpoint moved it -0.6864099524976865 -> -0.6873957678471604 (V2 -0.68668), P(KI) 0.4065865448867926
        # -> 0.4066076526128028, E[t_KI] 1.0180646547008076 -> 1.0180392914441927
        (0.20, 0.05, ANNUAL, 75.0, -0.6869778066980471, 0.406600554148852, 1.018031716472699),
        # monthly, vol 15 %: the continuous-KI sizing leaves 1001 nodes (477 required); the bridge endpoint moved it
        # 8.125426691891935 -> 8.125580863781186 (V2 8.13079), P(KI) 0.03063657508971804 -> 0.030633816994298485,
        # E[t_KI] 1.566143270793304 -> 1.5661626202325438
        (0.15, 0.05, MONTHLY, 60.0, 8.13073604151852, 0.030637246778947504, 1.566183552120015),
    ],
)
def test_ordinary_continuous_knock_in_cells_are_pinned(vol, q, times, ki, price, p_ki, t_ki):
    """An ordinary cell's band already covered the kernel and its lattice already resolved its steps, so the drift
    centring and the continuous-KI sizing left it bitwise; the exact survival layer at the barrier moves it by its
    old kink error (re-pinned, moves above)."""
    p, e = snowball(times=times, continuous=True, ki=ki), environment(vol=vol, q=q, r=0.02)
    engine = SnowballQuadEngine(QuadParams(readout="legacy_linear"))
    assert_pins_close(engine.price(p, e), price)              # frozen literals: cross-arch tolerance
    stats = engine.calculate_event_stats(p, e)
    assert_pins_close(stats.knock_in.probability, p_ki)
    assert_pins_close(stats.knock_in.expected_time, t_ki)
