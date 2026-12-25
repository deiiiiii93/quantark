"""Raw-SVI slice fit tests (spec WP4.2)."""
import numpy as np
import pytest

from quantark.param.vol.svi import SVIParams, fit_svi_slice
from quantark.param.vol.svi.svi_fit import DENSE_Y, _butterfly_and_jacobian
from quantark.util.exceptions import NumericalError, ValidationError

TRUE = SVIParams(a=0.02, b=0.4, rho=-0.3, m=0.05, sigma=0.2)
Y = np.linspace(-0.6, 0.6, 15)


def test_exact_recovery():
    w = TRUE.total_variance(Y)
    fit = fit_svi_slice(Y, w, None, expiry_t=0.5)
    assert fit.rmse < 1e-6
    assert fit.params.a == pytest.approx(TRUE.a, abs=2e-3)
    assert fit.params.b == pytest.approx(TRUE.b, abs=2e-3)
    assert fit.params.rho == pytest.approx(TRUE.rho, abs=5e-3)
    assert fit.params.m == pytest.approx(TRUE.m, abs=5e-3)
    assert fit.params.sigma == pytest.approx(TRUE.sigma, abs=5e-3)
    assert not fit.refit_applied


def test_butterfly_positive_on_dense_grid():
    fit = fit_svi_slice(Y, TRUE.total_variance(Y), None, expiry_t=0.5)
    dense = np.arange(-1.5, 1.5, 0.01)
    assert float(np.min(fit.params.g(dense))) > -1e-8


def test_noisy_fit():
    rng = np.random.default_rng(7)
    w = TRUE.total_variance(Y) + rng.normal(0.0, 1e-4, Y.size)
    fit = fit_svi_slice(Y, w, None, expiry_t=0.5)
    assert fit.rmse < 5e-4


def test_lee_wing_bound_enforced():
    # target data with wing slopes well beyond the Lee bound (b=3): the
    # optimizer must return a constrained fit or fail loudly - never emit
    # params violating b(1+|rho|) <= 2
    steep = SVIParams(a=0.001, b=3.0, rho=0.0, m=0.0, sigma=0.05)
    try:
        fit = fit_svi_slice(Y, steep.total_variance(Y), None, expiry_t=0.5)
        assert fit.params.b * (1 + abs(fit.params.rho)) <= 2.0 + 1e-9
    except NumericalError:
        pass  # loud failure is an acceptable outcome per the no-arb policy


def test_analytic_g_matches_finite_differences():
    p = TRUE
    y = np.linspace(-0.8, 0.8, 33)
    h = 1e-5
    w = p.total_variance(y)
    w1_fd = (p.total_variance(y + h) - p.total_variance(y - h)) / (2 * h)
    w2_fd = (
        p.total_variance(y + h) - 2 * w + p.total_variance(y - h)
    ) / (h * h)
    term = 1.0 - y * w1_fd / (2.0 * w)
    g_fd = term ** 2 - (w1_fd ** 2 / 4.0) * (1.0 / w + 0.25) + w2_fd / 2.0
    assert np.allclose(p.g(y), g_fd, atol=1e-6)


def test_deterministic():
    w = TRUE.total_variance(Y)
    f1 = fit_svi_slice(Y, w, None, expiry_t=0.5)
    f2 = fit_svi_slice(Y, w, None, expiry_t=0.5)
    assert f1.params == f2.params


def test_to_dict_json_safe():
    import json
    fit = fit_svi_slice(Y, TRUE.total_variance(Y), None, expiry_t=0.5)
    json.dumps(fit.to_dict())


def _vol_miss(p, y, T):
    fit = fit_svi_slice(y, p.total_variance(y), None, T)
    got = np.sqrt(fit.params.total_variance(y) / T)
    return float(np.max(np.abs(got - np.sqrt(p.total_variance(y) / T)))), fit


def test_short_expiry_slice_is_recovered_without_refit():
    """An 18-day, butterfly-free slice (total variance ~5e-4): the optimiser must not stop in a far local minimum
    because the objective is tiny in absolute terms."""
    p = SVIParams(a=0.0005, b=0.04, rho=-0.7, m=0.0, sigma=0.05)
    miss, fit = _vol_miss(p, np.linspace(-0.12, 0.08, 9), 18 / 365)
    assert miss < 1e-4 and not fit.refit_applied


def _exact_slices():
    """Exact arbitrage-free slices from 10 days to a year, ATM vol 12-35% (deterministic draws): (params, y, T)."""
    rng = np.random.default_rng(7)
    out = []
    for _ in range(100):
        T = rng.choice([10, 18, 30, 60, 90, 180, 365]) / 365
        atm, sig = rng.uniform(0.12, 0.35), rng.uniform(0.02, 0.3)
        rho, m = rng.uniform(-0.9, 0.2), rng.uniform(-0.05, 0.05)
        b = rng.uniform(0.02, 0.4) * np.sqrt(T)
        p = SVIParams(atm * atm * T - b * (-rho * m + np.sqrt(m * m + sig * sig)), b, rho, m, sig)
        if p.total_variance(DENSE_Y).min() <= 0 or p.g(DENSE_Y).min() < -1e-8:
            continue
        width = 0.5 * np.sqrt(T) + 0.05
        out.append((p, np.linspace(-width, 0.7 * width, 9), T))
    return out


def test_arbitrage_free_slices_across_expiries_are_recovered():
    """Every exact slice is recovered to round-off without a refit. The 0.20.5 fitter stopped where the CPU's
    rounding left it: 0.07 vol point off here, and 0.29 on another machine."""
    fits = [_vol_miss(p, y, T) for p, y, T in _exact_slices()]
    assert len(fits) > 60
    assert max(miss for miss, _ in fits) < 1e-8
    assert not any(fit.refit_applied for _, fit in fits)


def test_quotes_moved_by_a_few_ulp_do_not_move_the_fit():
    """The 0.20.5 fitter missed 0.1 vol point on a few of these; which ones depended on the last bit of the quotes."""
    rng = np.random.default_rng(5)
    for p, y, T in _exact_slices():
        w = p.total_variance(y)
        for _ in range(3):
            moved = w * (1.0 + rng.integers(-3, 4, w.size) * 2.2e-16)
            fit = fit_svi_slice(y, moved, None, T)
            assert np.max(np.abs(np.sqrt(fit.params.total_variance(y) / T) - np.sqrt(w / T))) < 1e-8


def _sse(fit, y, w):
    return float(np.mean((fit.params.total_variance(y) - w) ** 2)) / float(np.mean(w)) ** 2


#: noisy slices (9-11 quotes): expiry, log-moneyness, implied vols and the scaled squared error the 0.20.5 fitter reached
#: (arm64, 2026-12-25). The first optimum of each breaks the butterfly condition or sits on the sigma floor.
_NOISY = [
    (10 / 365, [-0.1016, -0.0765, -0.0683, -0.0447, -0.0204, 0.0032, 0.004],
     [0.4397, 0.3706, 0.3616, 0.3196, 0.2772, 0.284, 0.2844], 0.000716308405, True),
    (180 / 365, [-0.3243, -0.2086, -0.1467, -0.1232, 0.1765, 0.1927, 0.2617],
     [0.3266, 0.3242, 0.3176, 0.3128, 0.3094, 0.3046, 0.312], 0.000209986387, True),
    (60 / 365, [-0.1827, -0.1592, -0.1506, -0.1329, -0.0725, 0.0743, 0.0895, 0.1202],
     [0.3808, 0.3593, 0.3528, 0.3435, 0.3035, 0.2481, 0.2446, 0.2396], 7.91225145e-05, True),
    (60 / 365, [-0.1443, -0.0703, 0.0157, 0.0439, 0.0529, 0.1147, 0.1385],
     [0.2177, 0.1966, 0.185, 0.1666, 0.1778, 0.1621, 0.1689], 0.00200132705, True),
    (10 / 365, [-0.1096, -0.1052, -0.1003, -0.0786, -0.0629, -0.0564, -0.0439, 0.0155, 0.0668],
     [0.3031, 0.2844, 0.2947, 0.2586, 0.263, 0.2507, 0.2454, 0.2733, 0.3202], 0.00157548533, True),
    (90 / 365, [-0.2591, -0.2391, -0.1296, -0.0961, -0.0903, -0.0686, -0.0537, 0.0292, 0.0425, 0.1046, 0.1414],
     [0.2815, 0.2864, 0.2709, 0.2699, 0.2689, 0.2643, 0.2655, 0.2649, 0.2664, 0.2647, 0.2671], 0.000175121691, False),
    (365 / 365, [-0.5341, -0.4525, -0.4089, -0.2674, -0.2186, -0.0337, 0.2642],
     [0.3614, 0.3515, 0.346, 0.3266, 0.3201, 0.3051, 0.3238], 1.11723725e-06, False),
]


@pytest.mark.parametrize("case", range(len(_NOISY)))
def test_noisy_slices_fit_no_worse_than_before(case):
    T, y, iv, before, refit = _NOISY[case]
    y, w = np.array(y), np.array(iv) ** 2 * T
    fit = fit_svi_slice(y, w, None, T)
    assert _sse(fit, y, w) <= before * (1.0 + 1e-6)
    assert float(np.min(fit.params.g(DENSE_Y))) >= -1e-8
    assert fit.refit_applied is refit


def test_butterfly_derivatives_match_finite_differences():
    x = np.array([0.02, 0.4, -0.3, 0.05, 0.2])
    y = np.linspace(-1.2, 1.2, 41)
    g, jac = _butterfly_and_jacobian(x, y)
    assert np.allclose(g, SVIParams(*x).g(y), rtol=1e-13)
    for k, h in enumerate(np.maximum(np.abs(x), 0.1) * 1e-6):
        up, down = x.copy(), x.copy()
        up[k] += h
        down[k] -= h
        assert np.allclose(jac[:, k], (SVIParams(*up).g(y) - SVIParams(*down).g(y)) / (2 * h), rtol=1e-6, atol=1e-7)


def test_a_smile_steeper_than_the_lee_bound_gets_the_best_admissible_fit():
    steep = SVIParams(a=0.001, b=3.0, rho=0.0, m=0.0, sigma=0.05)
    fit = fit_svi_slice(Y, steep.total_variance(Y), None, expiry_t=0.5)
    assert fit.refit_applied
    assert fit.params.b * (1 + abs(fit.params.rho)) <= 2.0 + 1e-9
    assert float(np.min(fit.params.g(DENSE_Y))) >= -1e-8


def test_a_flat_slice_and_unsorted_quotes_fit():
    y = np.array([0.1, -0.2, 0.0, 0.2, -0.1])
    fit = fit_svi_slice(y, np.full(5, 0.04), None, expiry_t=1.0)
    assert np.allclose(fit.params.total_variance(y), 0.04, rtol=1e-10)
    order = np.argsort(Y)[::-1]
    a = fit_svi_slice(Y, TRUE.total_variance(Y), None, 0.5).params
    b = fit_svi_slice(Y[order], TRUE.total_variance(Y)[order], None, 0.5).params
    assert np.allclose(a.total_variance(Y), b.total_variance(Y), rtol=1e-10)


def test_refit_on_the_positivity_edge_is_accepted():
    """One-sided quotes whose best admissible slice touches zero variance: round-off below zero there is not a
    violation (the refit must beat a flat slice by far)."""
    y = np.array([-0.2125, -0.1969, -0.1833, -0.1749, -0.1474, -0.1221, -0.088])
    w = np.array([0.1933, 0.1809, 0.1802, 0.1716, 0.1619, 0.1521, 0.1391]) ** 2 * 90 / 365
    fit = fit_svi_slice(y, w, None, 90 / 365)
    assert fit.refit_applied
    assert _sse(fit, y, w) < 0.00056


@pytest.mark.parametrize("field, value", [
    ("y", np.nan), ("y", np.inf), ("w", np.nan), ("w", np.inf), ("weights", np.nan), ("weights", np.inf),
    ("weights", -1.0), ("weights", "all zero"), ("weights", "short"),
])
def test_bad_quotes_and_weights_are_refused(field, value):
    y = np.linspace(-0.2, 0.2, 7)
    data = {"y": y, "w": 0.02 + 0.05 * y * y, "weights": np.ones(7)}
    if value == "all zero":
        data[field] = np.zeros(7)
    elif value == "short":
        data[field] = np.ones(6)
    else:
        data[field][2] = value
    with pytest.raises(ValidationError):
        fit_svi_slice(data["y"], data["w"], data["weights"], 0.25)
