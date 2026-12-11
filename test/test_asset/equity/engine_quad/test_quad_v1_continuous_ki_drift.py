"""QUAD V1 continuous knock-in where the step's drift is large against its diffusion (low vol, high carry).

The Brownian-bridge correction sums the step kernel ``exp(-z^2 / (4 tau) - alpha z)`` over a band of lattice offsets.
That kernel peaks at ``z = -2 alpha tau`` (the step's drift), not at ``z = 0``. A band centred on zero with half-width
``num_std_devs`` step deviations misses the peak once the drift exceeds it: at vol 2 %, carry 30 %, annual steps the
peak sits 61 cells out against a 44-cell band, the bridge keeps ~4e-6 of its mass, and the knock-in the bridge should
have carried is decided by the step-end mask instead and dated at the step end (E[t_KI] 1.998 against 1.814).

Continuous knock-in steps are also sized by the same diffusion-cells rule as discrete knock-in steps
(``min_diffusion_stddev_cells``); before, a continuous-KI lattice ignored its own steps (monthly at vol 2 %: 1.26 cells
per step deviation).
"""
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


def test_annual_low_vol_high_carry_default_price_residual():
    """Open item, pinned so it cannot grow: at the default 1001 nodes the bridged annual step has 4.4 cells per
    deviation and the barrier kink costs an O(h^2) error of -26.85 bp of notional (-8.97 / -2.31 / -0.63 / -0.155 bp
    at 2001 / 4001 / 8001 / 16001 nodes). No diffusion-cells floor up to 20 brings it within 1 bp."""
    p, e = _bad_cell(ANNUAL)
    assert SnowballQuadEngine().price(p, e) == pytest.approx(SnowballQuadEngineV2().price(p, e), abs=0.28)


def test_monthly_low_vol_high_carry_price_is_sized_on_its_steps():
    """Monthly steps at vol 2 % were 1.26 cells per deviation (+16.26 bp of notional); sized on the steps the lattice
    takes 1979 nodes and the price sits -3.53 bp from V2."""
    p, e = _bad_cell(MONTHLY)
    assert SnowballQuadEngine().price(p, e) == pytest.approx(SnowballQuadEngineV2().price(p, e), abs=0.04)


@pytest.mark.parametrize(
    "vol, q, times, ki, price, p_ki, t_ki",
    [
        # annual, vol 20 %: the kernel peak is 5 cells out, so the centred band is a shifted window (still bitwise)
        (0.20, 0.05, ANNUAL, 75.0, -0.6864099524976865, 0.4065865448867926, 1.0180646547008076),
        # monthly, vol 15 %: the continuous-KI sizing leaves 1001 nodes (477 required)
        (0.15, 0.05, MONTHLY, 60.0, 8.125426691891935, 0.03063657508971804, 1.566143270793304),
    ],
)
def test_ordinary_continuous_knock_in_cells_are_bitwise(vol, q, times, ki, price, p_ki, t_ki):
    """Values pinned before the fix: an ordinary cell's band already covers the kernel and its lattice already
    resolves its steps, so neither change may move it."""
    p, e = snowball(times=times, continuous=True, ki=ki), environment(vol=vol, q=q, r=0.02)
    engine = SnowballQuadEngine()
    assert_pins_close(engine.price(p, e), price)              # frozen literals: cross-arch tolerance
    stats = engine.calculate_event_stats(p, e)
    assert_pins_close(stats.knock_in.probability, p_ki)
    assert_pins_close(stats.knock_in.expected_time, t_ki)
