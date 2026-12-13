import numpy as np
import pytest
from scipy.sparse import csr_matrix
from scipy.special import log_ndtr, ndtr, roots_legendre

from quantark.asset.equity.engine.pde import SnowballPDESolver
from quantark.asset.equity.engine.quad import SnowballQuadEngineV2
from quantark.asset.equity.engine.quad.v2 import adapters
from quantark.asset.equity.param import PDEParams
from test_asset.equity.product_other.test_quad_v2_engine import environment, snowball


def _first_exit(lower, continuous):
    """Propagate raw GBM density inside (lower, KO) on Gauss panels, with optional lower bridge killing.

    Return first KI mass and total exit mass. With lower at -3.6 log units, the lower exit is negligible
    and the total measures KO regardless of KI history. The test market has 1% carry and 20% volatility.
    """
    upper = np.log(1.03)
    drift, deviation = (0.01 - 0.20 ** 2 / 2) / 252, 0.20 / np.sqrt(252)
    edges = np.linspace(lower, upper, int(np.ceil((upper - lower) / deviation)) + 1)
    nodes, weights = roots_legendre(8)
    half_width = np.diff(edges)[:, None] / 2
    grid = (edges[:-1, None] + (1 + nodes) * half_width).ravel()
    starts = np.r_[0.0, grid]
    standardized = (grid - starts[:, None] - drift) / deviation
    kernel = (weights * half_width).ravel() * np.exp(-0.5 * standardized ** 2) / (deviation * np.sqrt(2 * np.pi))
    hit = ndtr((lower - starts - drift) / deviation)
    if continuous:
        hit += np.exp(2 * drift * (lower - starts) / deviation ** 2) * ndtr((lower - starts + drift) / deviation)
        kernel *= -np.expm1(-2 * (starts[:, None] - lower) * (grid - lower) / deviation ** 2)
    mass, total = kernel[0], hit[0]
    transition = csr_matrix(np.where(kernel[1:] > 1e-27, kernel[1:], 0.0).T)
    for _ in range(1, 504):
        total += mass @ hit[1:]
        mass = transition @ mass
    return total, 1 - mass.sum()


@pytest.mark.parametrize("continuous", [False, True])
def test_two_year_daily_ko_under_default_budget(continuous):
    times = np.arange(1, 505) / 252
    product = snowball(times=times, continuous=continuous)
    market = environment(r=0.02, q=0.01)
    engine = SnowballQuadEngineV2()
    stats = engine.calculate_event_stats(product, market)
    np.testing.assert_array_equal(stats.observations.times, times)
    assert stats.pv == SnowballQuadEngineV2().price(product, market)
    assert stats.observations.probability.sum() + stats.ki_settlement.probability + stats.maturity.probability \
        == pytest.approx(1.0, abs=1e-10)
    assert stats.observations.discounted_cash.sum() + stats.ki_settlement.discounted_cash \
        + stats.maturity.discounted_cash == pytest.approx(stats.pv, abs=1e-10)
    assert stats.ki_table is not None
    assert stats.knock_in.probability == pytest.approx(_first_exit(np.log(0.75), continuous)[0], abs=1e-10)
    assert stats.observations.probability.sum() == pytest.approx(_first_exit(-3.6, False)[1], abs=1e-10)
    assert len(engine._prepared.channels) == 7


@pytest.mark.parametrize("continuous", [False, True])
def test_forward_ko_matches_each_backward_row(monkeypatch, continuous):
    product = snowball(times=np.arange(1, 13) / 84, continuous=continuous, ki=98.0)
    market = environment()
    reference = SnowballQuadEngineV2().calculate_event_stats(product, market)
    monkeypatch.setattr(adapters, "_FORWARD_KO_THRESHOLD", 1)
    actual = SnowballQuadEngineV2().calculate_event_stats(product, market)
    for field in ("probability", "discounted_cash", "survival"):
        np.testing.assert_allclose(getattr(actual.observations, field), getattr(reference.observations, field),
                                   atol=1e-12, rtol=0)
    assert actual.knock_in.probability == pytest.approx(reference.knock_in.probability, abs=1e-12)


@pytest.mark.parametrize("count", [6, 126])
def test_drift_dominated_continuous_ki_against_first_passage(count):
    market = environment(vol=0.02, q=0.30, r=0.02)
    product = snowball(times=np.arange(1, count + 1) / (2 * count), continuous=True, ki=90.0)
    distance = np.log(100 / 90)
    drift = 0.30 - 0.02 + 0.02 ** 2 / 2
    deviation = 0.02 * np.sqrt(0.5)
    expected = ndtr((drift * 0.5 - distance) / deviation) + np.exp(
        2 * drift * distance / 0.02 ** 2 + log_ndtr((-drift * 0.5 - distance) / deviation))
    assert np.exp(-2 * drift * np.log(103 / 100) / 0.02 ** 2) < 1e-16
    for engine, tolerance in ((SnowballQuadEngineV2(), 1e-9), (SnowballPDESolver(PDEParams()), 5e-5)):
        stats = engine.calculate_event_stats(product, market)
        assert abs(stats.observations.probability.sum()) < 1e-12
        assert stats.knock_in.probability == pytest.approx(expected, abs=tolerance)
        assert stats.ki_settlement.probability == pytest.approx(expected, abs=tolerance)
        assert stats.pv == engine.price(product, market)
