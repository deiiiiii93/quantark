"""The local-vol PDE's per-step work, done once for all steps (T11 speed): the same numbers, bit for bit.

What is pinned:

* ``LocalVolSurface.local_vol_rows(spot, times)`` is ``[local_vol(spot, t) for t in times]`` exactly (both strike
  interpolations, a one-time surface, spots and times beyond the grid), and ``sample_local_vol`` asks a
  ``LocalVolSurface`` for its rows in one call (a surface of another type is still asked step by step);
* ``nodal_stencil_rows`` is ``nodal_stencil`` row by row exactly (uniform and non-uniform spacing), and the nodal step
  sets are built from it;
* ``first_at_or_after`` finds what a scan for the first time ``> t`` or ``same_instant`` with it finds, without the
  scan (the barrier solvers ask it at every step for the next observation).
"""
from datetime import datetime

import numpy as np
import pytest

from quantark.asset.equity.engine.pde.core import components, samples
from quantark.asset.equity.engine.pde.core.components import nodal_stencil, nodal_stencil_rows
from quantark.asset.equity.engine.pde.core.samples import sample_local_vol
from quantark.param import FlatDividendYield, FlatRateCurve, FlatVolSurface, SpotQuote
from quantark.priceenv import PricingEnvironment
from quantark.util.exceptions import ValidationError
from quantark.util.numerical import time_nodes
from quantark.util.numerical.time_nodes import first_at_or_after, same_instant
from quantark.volmodels.localvol import LocalVolSurface

RNG = np.random.default_rng(11)


def _surface(n_t=7, n_k=30, interp="linear_s"):
    strikes = np.sort(RNG.uniform(20.0, 400.0, n_k))
    times = np.sort(RNG.uniform(0.01, 2.0, n_t)) if n_t > 1 else np.array([0.5])
    return LocalVolSurface(strike_grid=strikes, time_grid=times, lv_grid=RNG.uniform(0.05, 0.8, (n_t, n_k)),
                           interp=interp)


def _spots():
    # beyond both ends of the strike grid, on its nodes, and between them
    return np.concatenate(([1.0, 20.0], np.exp(np.linspace(np.log(5.0), np.log(900.0), 301)), [400.0, 1e4]))


def _times():
    return np.concatenate(([0.0, 1e-4], np.linspace(0.0, 2.5, 257), [3.0]))


@pytest.mark.parametrize("n_t, interp", [(7, "linear_s"), (7, "linear_logs"), (1, "linear_s"), (2, "linear_logs")])
def test_local_vol_rows_are_the_rows_of_each_time_bit_for_bit(n_t, interp):
    surface, spots, times = _surface(n_t, interp=interp), _spots(), _times()
    want = np.array([surface.local_vol(spots, float(t)) for t in times])
    got = surface.local_vol_rows(spots, times)
    assert got.shape == want.shape and np.array_equal(got, want)


def test_local_vol_rows_in_chunks_are_the_same():
    surface, spots, times = _surface(), _spots(), _times()
    assert np.array_equal(surface.local_vol_rows(spots, times, chunk=10), surface.local_vol_rows(spots, times))


def test_local_vol_rows_refuse_what_local_vol_refuses():
    with pytest.raises(ValidationError):
        _surface().local_vol_rows(np.array([1.0, np.nan]), np.array([0.5]))
    with pytest.raises(ValidationError):
        _surface().local_vol_rows(np.array([1.0, 2.0]), np.array([np.inf]))


def _env():
    return PricingEnvironment(spot_quote=SpotQuote(spot=100.0, asset_name="X"), vol_surface=FlatVolSurface(0.2),
                              rate_curve=FlatRateCurve(rate=0.02), div_yield=FlatDividendYield(0.01),
                              valuation_date=datetime(2026, 1, 5))


def _t_vec(n=400):
    return np.concatenate(([0.0], np.cumsum(RNG.uniform(0.0005, 0.002, n))))


def test_sample_local_vol_asks_a_local_vol_surface_once_for_every_row(monkeypatch):
    surface, spots, t_vec = _surface(), np.exp(np.linspace(np.log(10.0), np.log(700.0), 200)), _t_vec()
    want = np.array([surface.local_vol(spots, float(t_vec[j] + 0.5 * (t_vec[j + 1] - t_vec[j])))
                     for j in range(len(t_vec) - 1)])
    asked = []
    real = LocalVolSurface.local_vol
    monkeypatch.setattr(LocalVolSurface, "local_vol", lambda self, s, t: asked.append(t) or real(self, s, t))
    got = sample_local_vol(_env(), t_vec, spots, surface, ref_strike=100.0)
    assert np.array_equal(got.vol_rows, want)
    assert asked == []


class _Duck:
    """A local vol that is not a ``LocalVolSurface`` (only ``local_vol``): sampled step by step as before."""

    def __init__(self, inner):
        self.inner, self.asked = inner, 0

    def local_vol(self, s, t):
        self.asked += 1
        return self.inner.local_vol(s, t)


def test_another_kind_of_surface_is_still_sampled_step_by_step():
    inner, spots, t_vec = _surface(), np.linspace(50.0, 200.0, 50), _t_vec(40)
    duck = _Duck(inner)
    got = sample_local_vol(_env(), t_vec, spots, duck, ref_strike=100.0)
    assert duck.asked == len(t_vec) - 1
    assert np.array_equal(got.vol_rows, sample_local_vol(_env(), t_vec, spots, inner, ref_strike=100.0).vol_rows)


def test_a_row_at_or_below_zero_is_refused_as_before():
    duck = _Duck(_surface())
    duck.local_vol = lambda s, t: np.where(np.asarray(s) > 100.0, -1.0, 0.2)
    with pytest.raises(ValidationError, match="non-positive or non-finite"):
        sample_local_vol(_env(), _t_vec(5), np.linspace(50.0, 200.0, 9), duck, ref_strike=100.0)


@pytest.mark.parametrize("uniform", [True, False])
def test_nodal_stencil_rows_are_nodal_stencil_of_each_row_bit_for_bit(uniform):
    n, num_x = 60, 81
    x = np.linspace(-1.5, 1.5, num_x) if uniform else np.sort(RNG.uniform(-1.5, 1.5, num_x))
    dx = np.diff(x)
    r, q, vols = RNG.uniform(-0.01, 0.05, n), RNG.uniform(-0.02, 0.08, n), RNG.uniform(0.05, 0.9, (n, num_x))
    l, c, u = nodal_stencil_rows(r, q, vols, dx, num_x)
    for j in range(n):
        want = nodal_stencil(float(r[j]), float(q[j]), vols[j], dx, num_x)
        for got_part, want_part in zip((l[j], c[j], u[j]), want):
            assert np.array_equal(got_part, np.broadcast_to(want_part, (num_x,)))


def test_the_nodal_step_sets_are_built_from_the_rows(monkeypatch):
    n, num_x = 30, 41
    x = np.sort(RNG.uniform(-1.0, 1.0, num_x))
    made = samples.MarketSamples(kind=samples.SampleKind.NODAL, t=np.linspace(0.0, 0.3, n + 1),
                                 fwd_rates=RNG.uniform(0.0, 0.03, n), fwd_carry=RNG.uniform(0.0, 0.03, n),
                                 ref_strike=1.0, vol_rows=RNG.uniform(0.1, 0.5, (n, num_x)))
    want = [nodal_stencil(float(made.fwd_rates[j]), float(made.fwd_carry[j]), made.vol_rows[j], np.diff(x), num_x)
            for j in range(n)]
    monkeypatch.setattr(components, "nodal_stencil", lambda *a: pytest.fail("one stencil a step"))
    sets = components._nodal_step_sets(made, np.diff(x), num_x)
    assert sets.n_unique == n and list(sets.set_index) == list(range(n))
    for got, expected in zip(sets.lcu_sets, want):
        assert all(np.array_equal(a, b) for a, b in zip(got, expected))


def _scan(times, t):
    for i, s in enumerate(times):
        if s > t or same_instant(s, t):
            return i
    return len(times)


def test_first_at_or_after_is_the_scans_answer():
    times = sorted(set(np.round(np.sort(RNG.uniform(0.0, 1.0, 300)), 6).tolist()))
    asks = list(times) + [t + 5e-11 for t in times] + [t - 5e-11 for t in times] + [t - 2e-10 for t in times]
    asks += [t + 2e-10 for t in times] + [-1.0, 0.0, 2.0] + RNG.uniform(-0.1, 1.1, 500).tolist()
    for t in asks:
        assert first_at_or_after(times, t) == _scan(times, t), t
    assert first_at_or_after((), 0.3) == 0


def test_first_at_or_after_does_not_scan(monkeypatch):
    times = np.linspace(0.0, 1.0, 2001).tolist()
    checked = []
    real = time_nodes.same_instant
    monkeypatch.setattr(time_nodes, "same_instant", lambda a, b, *k: checked.append(a) or real(a, b, *k))
    assert first_at_or_after(times, 0.9) == 1800
    assert len(checked) <= 4


def test_the_barrier_solvers_find_the_scans_next_observation_at_every_step():
    """After a discretely monitored solve, the double's hit-paid settlement and the single's next observation at
    every grid time (and on and next to each observation) are what scanning their timelines gives."""
    from quantark.util.enum import BarrierType
    from test_local_vol_double_barrier import OBS, T, _double, _env, _lv_double, _lv_single, _single

    double = _lv_double()
    double.price(_double(True, 100.0, 80.0, 120.0, rebate=3.0, at_hit=True, discrete=True), _env())
    product = _double(True, 100.0, 80.0, 120.0, rebate=3.0, at_hit=True, discrete=True)
    single = _lv_single()
    single.price(_single(BarrierType.UP_OUT, True, 100.0, 120.0, rebate=3.0, at_hit=True, discrete=True), _env())
    asks = sorted(set(np.linspace(0.0, T, 977).tolist() + [t + d for t in OBS for d in (-5e-11, 0.0, 5e-11, -1e-6)]))
    rebates, far = double._rebate_timeline, single._far_field_timeline
    assert len(rebates) > 100 and len(far) > 100
    for t in asks:
        i = _scan([r[0] for r in rebates], t)
        want = rebates[i][1] if i < len(rebates) else double._terminal_payment_time(product, _env())
        assert double._rebate_settlement_time(product, _env(), t) == want, t
        j = _scan([f[0] for f in far], t)
        assert single._next_observation(t) == (far[j][1:] if j < len(far) else None), t
