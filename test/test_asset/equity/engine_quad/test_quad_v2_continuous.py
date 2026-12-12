"""Continuous-barrier controls independent of the product recursion."""
import numpy as np
import pytest
from scipy.special import ndtr

from quantark.asset.equity.param import QuadV2Params
from quantark.asset.equity.engine.quad.v2.contract import affine
from quantark.asset.equity.engine.quad.v2.continuous import continuous_readout
from test_asset.equity.product_other.test_quad_v2_engine import snowball, environment
from quantark.asset.equity.engine.quad import SnowballQuadEngineV2


@pytest.mark.parametrize("mean", [-0.05, 0.0, 0.08])
@pytest.mark.parametrize("reverse", [False, True])
def test_survival_probability_and_complete_derivatives(mean, reverse):
    barrier = np.log(120.0 if reverse else 75.0)
    x = np.log([90.0, 100.0, 110.0])
    variance = 0.04
    sd = np.sqrt(variance)

    def survival(points):
        d = (barrier - points) if reverse else (points - barrier)
        m = -mean if reverse else mean
        return ndtr((d + m) / sd) - np.exp(-2 * m * d / variance) * ndtr((m - d) / sd)

    got = continuous_readout(
        affine([1.0]),
        affine([0.0]),
        x,
        mean,
        variance,
        0.97,
        barrier,
        reverse,
        QuadV2Params(),
    )[:, 0]
    np.testing.assert_allclose(got[0], 0.97 * survival(x), atol=2e-14)
    h = 2e-5
    expected1 = 0.97 * (survival(x + h) - survival(x - h)) / (2 * h)
    expected2 = 0.97 * (survival(x + h) - 2 * survival(x) + survival(x - h)) / h**2
    np.testing.assert_allclose(got[1], expected1, atol=2e-8)
    np.testing.assert_allclose(got[2], expected2, atol=3e-6)


def test_extreme_drift_does_not_overflow_reflection_multiplier():
    got = continuous_readout(
        affine([1.0]),
        affine([0.0]),
        np.log([100.0]),
        -0.37,
        0.005**2,
        1.0,
        np.log(75.0),
        False,
        QuadV2Params(),
    )
    assert np.isfinite(got).all()
    assert abs(got[0, 0, 0]) < 1e-12


@pytest.mark.parametrize("reverse", [False, True])
def test_continuous_boundary_has_same_undefined_greeks_in_scalar_and_batch(reverse):
    barrier = np.log(100.0)

    def evaluate(points):
        return continuous_readout(
            affine([1.0]),
            affine([0.0]),
            np.asarray(points),
            0.01,
            0.04,
            1.0,
            barrier,
            reverse,
            QuadV2Params(),
        )

    scalar = evaluate([barrier])[:, 0, 0]
    batch = evaluate([barrier, np.log(90.0), np.log(110.0)])[:, 0, 0]
    assert scalar[0] == 0.0
    assert np.isnan(scalar[1:]).all()
    np.testing.assert_allclose(scalar, batch, equal_nan=True)


def test_continuous_price_refines_and_greeks_match_bumps():
    p = snowball(times=(0.25, 0.5, 0.75, 1.0), continuous=True)
    e = environment()
    standard = SnowballQuadEngineV2().calculate_point_greeks(p, e)
    fine = SnowballQuadEngineV2(QuadV2Params(order=10, cells_per_sd=3.0))
    reference = fine.calculate_point_greeks(p, e)
    assert standard["price"] == pytest.approx(reference["price"], abs=1e-5)
    assert standard["delta"] == pytest.approx(reference["delta"], abs=1e-5)
    context = fine._prepared
    s, b = 100.0, 1e-4
    prices = context.evaluate([s * (1 - b), s, s * (1 + b)])["price"]
    assert (prices[2] - prices[0]) / (2 * s * b) == pytest.approx(
        reference["delta"], abs=2e-6
    )
    assert (prices[2] - 2 * prices[1] + prices[0]) / (s * b) ** 2 == pytest.approx(
        reference["gamma"], abs=2e-6
    )


# --- low volatility, high carry: the reflection multiplier amplifies the image's round-off ----------------------------
#
# A month of KI monitoring at sigma 6 % and q 25 % has c = -2 mean / variance ~ 129: the reflection weight
# exp(c (x - B)) reaches e^40 within 0.3 of the barrier in log spot, where the mirrored Gaussian tail it multiplies is
# known only to round-off. The closed-form survival is evaluated in log space so the reference itself never forms it.


def _survival(points, mean, variance, barrier, reverse):
    """Survival probability and its first two log-spot derivatives, closed form (the image term in log space; its
    density part uses e^{-2md/v} phi((m-d)/sd) = phi((d+m)/sd))."""
    from scipy.special import log_ndtr

    sd = np.sqrt(variance)
    d = (barrier - points) if reverse else (points - barrier)
    m = -mean if reverse else mean
    u = (d + m) / sd
    image = np.exp(-2 * m * d / variance + log_ndtr((m - d) / sd))
    density = np.exp(-0.5 * u * u) / np.sqrt(2 * np.pi)
    k = 2 * m / variance
    first = 2 * density / sd + k * image
    second = -2 * u * density / variance - k * density / sd - k * k * image
    return ndtr(u) - image, (-first if reverse else first), second


def _low_vol_case(vol, q, months, reverse, cash, asset):
    """A barrier-aligned mesh carrying ``alive = cash + asset e^y`` (as the recursion hands it to the readouts) and
    the nodes whose Gaussian window stays inside the mesh (the grid extends its edge cells, the closed form not)."""
    from quantark.asset.equity.engine.quad.v2.basis import make_mesh
    from quantark.asset.equity.engine.quad.v2.contract import grid_function

    params = QuadV2Params()
    barrier = np.log(125.0 if reverse else 75.0)
    mean = (0.02 - q - 0.5 * vol**2) / 12
    mean = -mean if reverse else mean
    variance = vol**2 / 12
    mesh = make_mesh(np.log([100.0]), np.r_[0.0, [mean] * months], np.r_[0.0, [variance] * months], params,
                     align=barrier)
    alive = grid_function(mesh, (cash + asset * np.exp(mesh.nodes))[None])
    x = mesh.nodes
    reach = 12 * np.sqrt(variance)
    keep = (x < barrier) & (x + mean - reach > mesh.lo) if reverse else (x > barrier) & (x + mean + reach < mesh.hi)
    return params, mesh, alive, barrier, mean, variance, x[keep], keep


def _expected(x, mean, variance, barrier, reverse, cash, asset, discount):
    """Closed form of ``discount E[(cash + asset e^X) 1(no hit)]``; the asset part by Girsanov (the drift raised by
    the variance), with its two log-spot derivatives."""
    s = _survival(x, mean, variance, barrier, reverse)
    g = _survival(x, mean + variance, variance, barrier, reverse)
    e = np.exp(x + mean + variance / 2)
    return (discount * (cash * s[0] + asset * e * g[0]),
            discount * (cash * s[1] + asset * e * (g[0] + g[1])),
            discount * (cash * s[2] + asset * e * (g[0] + 2 * g[1] + g[2])))


_LOW_VOL_CASES = pytest.mark.parametrize("vol, q, months", [(0.05, 0.30, 12), (0.06, 0.25, 24)])
_PAYOFFS = pytest.mark.parametrize("cash, asset", [(1.0, 0.0), (-1.0, 1 / 75), (0.3, -0.002)])


@_LOW_VOL_CASES
@pytest.mark.parametrize("reverse", [False, True])
@_PAYOFFS
def test_low_vol_high_carry_pointwise_survival_is_exact(vol, q, months, reverse, cash, asset):
    params, mesh, alive, barrier, mean, variance, x, _ = _low_vol_case(vol, q, months, reverse, cash, asset)
    got = continuous_readout(alive, affine([0.0]), x[::7], mean, variance, 0.97, barrier, reverse, params)[:, 0]
    value, first, second = _expected(x[::7], mean, variance, barrier, reverse, cash, asset, 0.97)
    np.testing.assert_allclose(got[0], value, rtol=0, atol=1e-9)
    # the derivatives reach 1/sd ~ 70 and 1/variance ~ 5000
    np.testing.assert_allclose(got[1], first, rtol=0, atol=1e-7)
    np.testing.assert_allclose(got[2], second, rtol=0, atol=1e-5)


@_LOW_VOL_CASES
@pytest.mark.parametrize("reverse", [False, True])
@_PAYOFFS
def test_low_vol_high_carry_grid_survival_is_exact(vol, q, months, reverse, cash, asset):
    """The barrier-aligned grid readout (value only) against the same closed form."""
    from quantark.asset.equity.engine.quad.v2.continuous import continuous_grid_readout
    from quantark.asset.equity.engine.quad.v2.operator import Operator

    params, mesh, alive, barrier, mean, variance, x, keep = _low_vol_case(vol, q, months, reverse, cash, asset)
    got = continuous_grid_readout(alive, affine([0.0]), mean, variance, 0.97, barrier, reverse, Operator(mesh, params))
    value = _expected(x, mean, variance, barrier, reverse, cash, asset, 0.97)[0]
    np.testing.assert_allclose(got[0][keep], value, rtol=0, atol=1e-9)


def test_low_vol_high_carry_snowball_price_is_finite_and_refines():
    times = tuple(i / 12 for i in range(1, 13))
    p = snowball(times=times, continuous=True)
    e = environment(vol=0.05, q=0.30, r=0.02)
    standard = SnowballQuadEngineV2().calculate_point_greeks(p, e)
    fine = SnowballQuadEngineV2(QuadV2Params(order=10, cells_per_sd=3.0)).calculate_point_greeks(p, e)
    for greek, tolerance in (("price", 1e-8), ("delta", 1e-8), ("gamma", 1e-8)):
        assert np.isfinite(standard[greek])
        assert standard[greek] == pytest.approx(fine[greek], abs=tolerance)
    # independent: QUAD V1 at its default resolution (it has no reflection readout)
    from quantark.asset.equity.engine.quad import SnowballQuadEngine

    assert standard["price"] == pytest.approx(SnowballQuadEngine().price(p, e), abs=0.03)


def test_low_vol_high_carry_event_statistics_are_defined_and_refine():
    """The forward adjoint pass transposes every grid regime (reflection, forward only, survival integral): the
    statistics exist where the reflection grid used to overflow, close their partition, reconcile with the price to
    the reflection tolerance, and agree with refined QUAD V2 and with QUAD V1 (no reflection; 16001 points, where its
    own refinement step is ~3e-6 in P(KI))."""
    from quantark.asset.equity.engine.quad import SnowballQuadEngine
    from quantark.asset.equity.param.engine_params import QuadParams

    p = snowball(times=tuple(i / 12 for i in range(1, 13)), continuous=True)
    e = environment(vol=0.05, q=0.30, r=0.02)
    stats = SnowballQuadEngineV2().calculate_event_stats(p, e)
    fine = SnowballQuadEngineV2(QuadV2Params(order=10, cells_per_sd=3.0)).calculate_event_stats(p, e)
    assert stats.pv == SnowballQuadEngineV2().price(p, e)
    assert stats.knock_in.probability is not None
    assert abs(stats.probability_residual) <= 1e-11
    assert abs(stats.reconciliation_error) <= 1e-10 * max(1.0, abs(stats.pv))
    assert stats.knock_in.probability == pytest.approx(fine.knock_in.probability, abs=1e-9)
    assert stats.knock_in.expected_time == pytest.approx(fine.knock_in.expected_time, abs=1e-9)
    v1 = SnowballQuadEngine(QuadParams(grid_points=16001)).calculate_event_stats(p, e)
    assert stats.knock_in.probability == pytest.approx(v1.knock_in.probability, abs=1e-5)
    assert stats.knock_in.expected_time == pytest.approx(v1.knock_in.expected_time, abs=1e-5)


def test_low_vol_high_carry_phoenix_shares_the_grid_readout():
    """Phoenix continuous KI runs through the same grid readout (it overflowed to ~-1e168 here)."""
    from quantark.asset.equity.engine.quad.v2.engine import PhoenixQuadEngineV2
    from quantark.asset.equity.product.option.phoenix_helpers import create_standard_phoenix

    phoenix = create_standard_phoenix(initial_price=100.0, strike=100.0, maturity=1.0, ko_barrier=100.0,
                                      ki_barrier=70.0, coupon_barrier=80.0, coupon_rate=0.008, num_observations=12,
                                      memory_coupon=False)
    e = environment(vol=0.05, q=0.30, r=0.02)
    stats = PhoenixQuadEngineV2().calculate_event_stats(phoenix, e)
    fine = PhoenixQuadEngineV2(QuadV2Params(order=10, cells_per_sd=3.0)).calculate_event_stats(phoenix, e)
    assert np.isfinite(stats.pv)
    assert stats.pv == pytest.approx(fine.pv, abs=1e-8)
    assert stats.knock_in.probability == pytest.approx(fine.knock_in.probability, abs=1e-9)
    assert abs(stats.probability_residual) <= 1e-11
    assert abs(stats.reconciliation_error) <= 1e-10 * max(1.0, abs(stats.pv))


@pytest.mark.parametrize("reverse", [False, True])
def test_long_interval_kinked_payoff_matches_brute_force_survival(reverse):
    """One year of KI monitoring at sigma 5 %, q 30 % (|mean| / sd ~ 5.6): near the barrier the image weight is ~e^66
    while the barrier lies more than ``tail_sd`` SDs from the mirrored start, so a reflected image read inside its
    Gaussian window misses all of it (it was 4e-3 off here). Both readouts must equal the survival integral itself
    (adaptive quadrature cut at the payoff's break and the mesh edges) on a kinked, broken grid payoff."""
    from scipy.integrate import quad

    from quantark.asset.equity.engine.quad.v2.basis import make_mesh
    from quantark.asset.equity.engine.quad.v2.continuous import _difference, continuous_grid_readout
    from quantark.asset.equity.engine.quad.v2.contract import Function, Grid, Piece, Source
    from quantark.asset.equity.engine.quad.v2.operator import Operator

    params = QuadV2Params()
    barrier = np.log(125.0 if reverse else 75.0)
    mean = (0.02 - 0.30 - 0.5 * 0.05**2) * (-1.0 if reverse else 1.0)
    variance = 0.05**2
    sd = np.sqrt(variance)
    mesh = make_mesh(np.log([100.0]), np.r_[0.0, mean, mean], np.r_[0.0, variance, variance], params, align=barrier)
    spots = np.exp(mesh.nodes)
    kinked = (0.5 * np.maximum(0, 1 - spots / 100) + 0.1 * np.maximum(0, spots / 95 - 1))[None]
    source = (Source(Grid(mesh, kinked)),)
    split = np.log(110.0 if reverse else 90.0)
    alive = Function((Piece(-np.inf, split, np.array([1.0]), np.array([0.0]), source),
                      Piece(split, np.inf, np.array([0.7]), np.array([0.001]), source)))
    hit = affine([0.2])
    x = mesh.nodes.ravel()
    d = (barrier - x) if reverse else (x - barrier)
    near = x[(d > 0.25) & (d < 0.33)][::3]
    diff = _difference(alive, hit, barrier, reverse)

    def survival(xi):
        def integrand(y):
            density = np.exp(-0.5 * ((y - xi - mean) / sd) ** 2) / (sd * np.sqrt(2 * np.pi))
            return diff.evaluate(np.array([y]))[0, 0] * density * -np.expm1(-2 * (xi - barrier) * (y - barrier) / variance)

        lo, hi = (xi + mean - 12 * sd, barrier) if reverse else (barrier, xi + mean + 12 * sd)
        cuts = [lo] + sorted(c for c in {split, *mesh.edges} if lo < c < hi) + [hi]
        return 0.97 * (0.2 + sum(quad(integrand, a, b, epsabs=1e-15, epsrel=1e-13, limit=200)[0]
                                 for a, b in zip(cuts[:-1], cuts[1:])))

    expected = np.array([survival(xi) for xi in near])
    pointwise = continuous_readout(alive, hit, near, mean, variance, 0.97, barrier, reverse, params)[0, 0]
    grid = continuous_grid_readout(alive, hit, mean, variance, 0.97, barrier, reverse, Operator(mesh, params)).ravel()
    np.testing.assert_allclose(pointwise, expected, rtol=0, atol=1e-9)
    np.testing.assert_allclose(grid[np.isin(x, near)], expected, rtol=0, atol=1e-9)


@pytest.mark.parametrize("times", [(1.0,), (1.0, 2.0)])
@pytest.mark.parametrize("reverse", [False, True])
def test_spot_in_the_survival_regime_has_exact_statistics(times, reverse):
    """A one-year first KI interval at sigma 5 % and a 30 % carry against the barrier: the spot readout takes the
    survival integral (one observation: no mesh at all; two: panels cut at the continuation mesh), and the forward
    pass transposes it: the statistics reconcile to round-off and refine (QUAD V1 too, on the down note)."""
    from quantark.asset.equity.engine.quad import SnowballQuadEngine
    from quantark.asset.equity.engine.quad.v2.continuous import pointwise_regimes
    from quantark.asset.equity.param.engine_params import QuadParams

    ki, q = (125.0, -0.26) if reverse else (75.0, 0.30)
    p = snowball(times=times, continuous=True, ki=ki, reverse=reverse, ko=97.0 if reverse else 103.0)
    e = environment(vol=0.05, q=q, r=0.02)
    mean, variance = (0.02 - q - 0.5 * 0.05**2), 0.05**2
    assert pointwise_regimes(np.log([100.0]), mean, variance, np.log(ki), reverse, QuadV2Params())[2][0]
    stats = SnowballQuadEngineV2().calculate_event_stats(p, e)
    fine = SnowballQuadEngineV2(QuadV2Params(order=10, cells_per_sd=3.0)).calculate_event_stats(p, e)
    assert stats.pv == SnowballQuadEngineV2().price(p, e)
    assert abs(stats.reconciliation_error) <= 1e-12 * max(1.0, abs(stats.pv))
    assert abs(stats.probability_residual) <= 1e-12
    assert stats.knock_in.probability == pytest.approx(fine.knock_in.probability, abs=1e-9)
    if not reverse:
        v1 = SnowballQuadEngine(QuadParams(grid_points=16001)).calculate_event_stats(p, e)
        assert stats.knock_in.probability == pytest.approx(v1.knock_in.probability, abs=1e-5)


def test_crossing_law_stays_finite_where_the_image_weight_overflows():
    """``crossed_by`` (the first-passage law splitting each interval's crossing mass into days, QUAD V1 and V2) forms
    the image term in log space: equal to the direct closed form where that is finite, a probability where the
    weight alone overflows (it was inf * 0 = nan, and the statistics raised)."""
    from scipy.special import ndtr

    from quantark.asset.equity.engine.quad.continuous_ki_days import crossed_by

    fractions = np.array([0.25, 0.5, 1.0])
    x, barrier = np.array([np.log(100.0)]), np.log(80.0)
    for mean, variance in ((-0.05, 0.04), (0.02, 0.01)):
        got = crossed_by(((x, np.ones(1)), mean, variance, barrier, False), fractions)
        m, v = mean * fractions, variance * fractions
        d = barrier - x[0]
        direct = ndtr((d - m) / np.sqrt(v)) + np.exp(2 * m * d / v) * ndtr((d + m) / np.sqrt(v))
        np.testing.assert_allclose(got, direct, rtol=1e-13, atol=0)
    # drift 28 % a year away from a barrier 51 % below, sigma 2 %: 2 m d / v ~ 715 at the full interval
    got = crossed_by(((np.array([np.log(100.0)]), np.ones(1)), -0.2802, 0.0004, np.log(60.0), False), fractions)
    assert np.all(np.isfinite(got)) and np.all((got >= 0.0) & (got <= 1.0)) and np.all(np.diff(got) >= 0.0)


@pytest.mark.parametrize("times", [(1.0,), (1.0, 2.0)])
def test_spot_in_the_forward_only_regime_has_exact_statistics(times):
    """sigma 2 %, q 30 %, KI 60 %: at the spot the reflection weight is e^716 and the image term is provably
    negligible, so the readout takes the forward term alone; the statistics exist (the crossing law no longer
    overflows), reconcile to round-off and refine. (On (1, 2) MC with 400k paths gives P(KI) 0.96215 and E[t]
    1.8165 against 0.96244 and 1.8145 here.)"""
    from quantark.asset.equity.engine.quad.v2.continuous import pointwise_regimes

    p = snowball(times=times, continuous=True, ki=60.0)
    e = environment(vol=0.02, q=0.30, r=0.02)
    assert pointwise_regimes(np.log([100.0]), (0.02 - 0.30 - 0.5 * 0.02**2), 0.02**2, np.log(60.0), False,
                             QuadV2Params())[1][0]
    stats = SnowballQuadEngineV2().calculate_event_stats(p, e)
    fine = SnowballQuadEngineV2(QuadV2Params(order=10, cells_per_sd=3.0)).calculate_event_stats(p, e)
    assert stats.pv == SnowballQuadEngineV2().price(p, e)
    assert stats.knock_in.probability is not None
    assert abs(stats.reconciliation_error) <= 1e-12 * max(1.0, abs(stats.pv))
    assert abs(stats.probability_residual) <= 1e-12
    assert stats.knock_in.probability == pytest.approx(fine.knock_in.probability, abs=1e-9)


def test_monthly_knock_out_extreme_drift_statistics_split_an_underflowed_crossing_law():
    """sigma 2 %, q 30 %, KI 60 %, KO 103 % monthly over 2Y: the first months' crossing mass is the forward pass's
    round-off (|m| ~ 1e-16, base - diff of two O(1) masses) while the not-knocked-in nodes sit 40-70 interval sds
    above the barrier, so the interval's first-passage law underflows to exactly 0 in linear space (true value
    ~e^-800 .. e^-2500). The law's day ratios are evaluated in log space there (``log_crossed_by``); the statistics
    exist (they raised "crossing mass but no crossing law"), close their partition, reconcile and refine.
    Here P(KI) 0.962441, E[t] 1.81449; PDE (standard / high) 0.962452 / 0.962664, 1.81452 / 1.81456; MC 800k paths
    0.96261 +- 0.00035, E[t] 1.81637 +- 0.00010 on day ends (1.81439 at day midpoints, V2's convention)."""
    p = snowball(times=tuple(np.arange(1, 25) / 12.0), continuous=True, ki=60.0)
    e = environment(vol=0.02, q=0.30, r=0.02)
    stats = SnowballQuadEngineV2().calculate_event_stats(p, e)
    fine = SnowballQuadEngineV2(QuadV2Params(order=10, cells_per_sd=3.0)).calculate_event_stats(p, e)
    assert stats.pv == SnowballQuadEngineV2().price(p, e)
    assert stats.knock_in.probability is not None and stats.knock_in.expected_time is not None
    assert abs(stats.reconciliation_error) <= 1e-12 * max(1.0, abs(stats.pv))
    assert abs(stats.probability_residual) <= 1e-12
    assert np.sum(stats.ki_table.probability) == pytest.approx(stats.knock_in.probability, abs=1e-12)
    assert stats.knock_in.probability == pytest.approx(fine.knock_in.probability, abs=1e-9)
    assert stats.knock_in.expected_time == pytest.approx(fine.knock_in.expected_time, abs=1e-9)
    # the round-off months carry round-off on their days
    early = np.asarray(stats.ki_table.times) <= 1.0
    assert np.max(np.abs(np.asarray(stats.ki_table.probability)[early])) <= 1e-15
    # knock-out never happens at 103 % against a 28 % drift: the annual schedule has the same knock-in statistics
    annual = SnowballQuadEngineV2().calculate_event_stats(snowball(times=(1.0, 2.0), continuous=True, ki=60.0), e)
    assert stats.knock_in.probability == pytest.approx(annual.knock_in.probability, abs=1e-9)
    assert stats.knock_in.expected_time == pytest.approx(annual.knock_in.expected_time, abs=1e-9)


def test_monthly_knock_out_without_knock_in_mass_reports_a_zero_probability():
    """q 15 %: the barrier is ~9 two-year sds away, every interval's crossing mass is round-off and its law underflows;
    P(KI) is zero to round-off (PDE 0, MC 0 of 800k paths) and E[t_KI] is unavailable with that reason (it raised)."""
    p = snowball(times=tuple(np.arange(1, 25) / 12.0), continuous=True, ki=60.0)
    stats = SnowballQuadEngineV2().calculate_event_stats(p, environment(vol=0.02, q=0.15, r=0.02))
    assert abs(stats.knock_in.probability) <= 1e-14
    assert stats.knock_in.expected_time is None and "knock_in.expected_time" in stats.unavailable
    assert np.max(np.abs(stats.ki_table.probability)) <= 1e-15
    assert abs(stats.probability_residual) <= 1e-12


# ordinary continuous-KI cells (vol 15-25 %, q 0-5 %, KI 75 %, KO 103 % monthly): bitwise before the underflowed-law
# fix (captured at 2d0e38ab): P(KI), E[t_KI], Σ KI rows, Σ k * row_k, max row, Σ P(KO), P(KO_1), P(KO_n), pv
_ORDINARY_PINS = [
    (0.15, 0.0, 12, ('0x1.30ebcd6551b2cp-5', '0x1.705b17c712bc9p-1', '0x1.30ebcd6551b2cp-5', '0x1.aeb38dbaf85f2p+2',
                     '0x1.2be4c32483350p-12', '0x1.7dc49f89c0085p-1', '0x1.092d7eed2a40ep-2', '0x1.964776eea28dcp-7',
                     '0x1.06d6582b865dfp+2')),
    (0.2, 0.03, 12, ('0x1.0f0db750e1374p-3', '0x1.36de8df680a37p-1', '0x1.0f0db750e1374p-3', '0x1.42f29978637bcp+4',
                     '0x1.aba385462dbe8p-11', '0x1.716733ecd115bp-1', '0x1.2d5f3b7711389p-2', '0x1.5165573defc26p-7',
                     '0x1.5cb397c245c84p-1')),
    (0.25, 0.05, 24, ('0x1.06732f73780fdp-2', '0x1.447036e1aa184p-1', '0x1.06732f73780fdp-2', '0x1.4663ec3c3e708p+5',
                      '0x1.85d64f229851cp-10', '0x1.8e1d1526825bap-1', '0x1.474ae2cee5b15p-2', '0x1.a0caf1839ea4cp-9',
                      '-0x1.c43ce7e48b0e4p+1')),
]


@pytest.mark.parametrize("vol, q, months, golden", _ORDINARY_PINS)
def test_ordinary_continuous_ki_statistics_are_pinned(vol, q, months, golden):
    from golden_compare import assert_pins_close

    p = snowball(times=tuple(np.arange(1, months + 1) / 12.0), continuous=True, ki=75.0)
    s = SnowballQuadEngineV2().calculate_event_stats(p, environment(vol=vol, q=q))
    ki = np.asarray(s.ki_table.probability, dtype=float)
    ko = np.asarray(s.observations.probability, dtype=float)
    live = tuple(float(v).hex() for v in (s.knock_in.probability, s.knock_in.expected_time, np.sum(ki),
                                          np.dot(np.arange(ki.size), ki), np.max(ki), np.sum(ko), ko[0], ko[-1],
                                          s.pv))
    assert_pins_close(live, golden, msg=f"vol {vol} q {q} months {months}")
