"""The 0.18.1 QUAD V1 speedups reproduce what they replace, bit for bit.

* H1a/H1b: the lattice event projections replay a cached plan (``quad.v1.projection_plans``) instead of re-deriving
  it per call. ``pl_plan`` is checked against the shared ``pde.grid.events._pl_integral``; the one-threshold and
  piecewise projections -- the jump quadrature since CHANGELOG [Unreleased] (were the shared dual-cell
  ``project_event_values`` / ``project_piecewise_event``) -- against a direct evaluation of their definition.
* H2: ``adjoint._BandedEvent`` builds its probe surfaces and gather tables once per lattice size. Checked against a
  copy of the 0.18.0 per-instance construction.
* H5: the per-node maturity payoff sweep checks the product's accrual staleness once per sweep
  (``accrual.accrual_guard_once``); a stale product still raises.

Every equality is ``np.array_equal`` on the bits (no tolerance).
"""
from __future__ import annotations

import numpy as np
import pytest

from quantark.asset.equity.engine.pde.grid import events as shared
from quantark.asset.equity.engine.quad.v1 import adjoint
from quantark.asset.equity.engine.quad.v1 import projection_plans as plans
from quantark.asset.equity.engine.quad.v1.snowball import SnowballQuadEngine
from quantark.asset.equity.param import QuadParams
from quantark.asset.equity.product.option import accrual
from quantark.util.exceptions import ValidationError

from test_asset.equity.engine_quad.test_quad_r6_consistency import env, snowball, MONTHLY


def _lattice(n=401, lo=-1.3, hi=1.1):
    return np.linspace(lo, hi, n)


def _jump_quadrature(x, breaks, branches, rule="trapezoid"):
    """The piecewise event's definition, evaluated directly: each node's region branch, plus each break's jump times
    the quadrature weights' departure from the indicator on the nodes where they depart."""
    from quantark.asset.equity.engine.quad.v1.bridge_endpoint import breach_quadrature_weights

    arrs = [np.asarray(v, dtype=float) for v in branches]
    if all(a.ndim == 0 for a in arrs):
        arrs = [np.full(x.size, float(a)) for a in arrs]
    else:
        arrs = list(np.broadcast_arrays(*arrs))
    region = np.searchsorted(breaks, x, side="right")
    out = np.array(np.stack(arrs)[region, np.arange(x.size)], dtype=float)
    for k, b in enumerate(breaks):
        delta = breach_quadrature_weights(x, float(b), True, rule) - (region > k)
        nodes = np.flatnonzero(delta)
        jump = arrs[k + 1][nodes] - arrs[k][nodes]
        out[nodes] = out[nodes] + jump * (delta[nodes] if jump.ndim == 1 else delta[nodes][:, None])
    return out


def _bits_equal(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return a.shape == b.shape and a.dtype == b.dtype and np.array_equal(a.view(np.uint64), b.view(np.uint64))


# --- H1a: PL integral plans ------------------------------------------------------------------------------------------


@pytest.mark.parametrize("shape", [(401,), (401, 3)])
def test_pl_plan_replays_pl_integral_bitwise(shape):
    rng = np.random.default_rng(7)
    x = _lattice()
    values = rng.normal(size=shape)
    for a, b in [(-0.4031, -0.3987), (x[100], x[101]), (x[100] - 1e-9, x[103] + 3e-7), (0.2, 0.2), (0.3, 0.1),
                 (-1.3, -1.29), (1.0999, 1.1)]:
        assert _bits_equal(plans.pl_eval(plans.pl_plan(x, a, b), values), shared._pl_integral(x, values, a, b))


@pytest.mark.parametrize("breach_up", [True, False])
@pytest.mark.parametrize("case", ["arrays", "rows", "scalar_breach", "scalars"])
def test_project_event_on_geometry_is_the_jump_quadrature_bitwise(breach_up, case):
    from quantark.asset.equity.engine.quad.v1.bridge_endpoint import breach_quadrature_weights

    rng = np.random.default_rng(11)
    x = _lattice()
    engine = SnowballQuadEngine(QuadParams())
    survive = {"arrays": rng.normal(size=401), "rows": rng.normal(size=(401, 4)),
               "scalar_breach": rng.normal(size=401), "scalars": 0.7}[case]
    breach = {"arrays": rng.normal(size=401), "rows": rng.normal(size=(401, 4)),
              "scalar_breach": 1.25, "scalars": -0.3}[case]
    for b_x in (0.0371, float(x[200]), 0.5 * (x[50] + x[51]), -1.2999):
        q = breach_quadrature_weights(x, b_x, breach_up, "trapezoid")
        v_s = np.full(401, survive) if np.ndim(survive) == 0 else np.asarray(survive)
        jump = np.asarray(breach, dtype=float) - v_s
        expected = v_s + jump * (q if v_s.ndim == 1 else q[:, None])
        for _ in range(2):  # the miss, then the cached plan
            assert _bits_equal(engine._project_event_on_geometry(x, b_x, survive, breach, breach_up), expected)


# --- H1b: piecewise projection plans ---------------------------------------------------------------------------------


@pytest.mark.parametrize("breaks", [[0.0371], [-0.2, 0.31], [0.1001, 0.1002, 0.1003], [-0.5, -0.5, 0.4]])
@pytest.mark.parametrize("case", ["arrays", "rows", "mixed", "scalars"])
def test_project_piecewise_event_is_the_jump_quadrature_bitwise(breaks, case):
    rng = np.random.default_rng(13)
    x = _lattice()
    k = len(breaks) + 1
    branches = {
        "arrays": [rng.normal(size=401) for _ in range(k)],
        "rows": [rng.normal(size=(401, 3)) for _ in range(k)],
        "mixed": [rng.normal(size=401) if j % 2 else float(j) for j in range(k)],
        "scalars": [float(j) - 0.5 for j in range(k)],
    }[case]
    expected = _jump_quadrature(x, breaks, branches)
    for _ in range(2):
        assert _bits_equal(plans.project_piecewise_event(x, breaks, branches, integration_rule="trapezoid"), expected)


def test_project_piecewise_event_keeps_the_shared_refusals():
    x = _lattice()
    with pytest.raises(ValueError, match="sorted ascending"):
        plans.project_piecewise_event(x, [0.2, 0.1], [0.0, 1.0, 2.0], integration_rule="trapezoid")
    with pytest.raises(ValueError, match="len\\(breaks\\) \\+ 1"):
        plans.project_piecewise_event(x, [0.1], [0.0], integration_rule="trapezoid")


def test_project_piecewise_event_with_more_branches_than_choose_takes():
    rng = np.random.default_rng(17)
    x = _lattice()
    breaks = sorted(rng.uniform(-1.0, 1.0, size=40))
    branches = [rng.normal(size=401) for _ in range(41)]
    assert _bits_equal(plans.project_piecewise_event(x, breaks, branches, integration_rule="trapezoid"),
                       _jump_quadrature(x, breaks, branches))


def test_piecewise_plans_follow_a_new_lattice():
    x1, x2 = _lattice(), _lattice(lo=-1.0)
    branches = [np.ones(401), np.zeros(401)]
    for x in (x1, x2, x1):
        assert _bits_equal(plans.project_piecewise_event(x, [0.05], branches, integration_rule="trapezoid"),
                           _jump_quadrature(x, [0.05], branches))


# --- H2: banded event tables -----------------------------------------------------------------------------------------


def _reference_transpose(blocks, n, dual):
    """The 0.18.0 ``_BandedEvent.transpose`` gather, per instance."""
    p, hb = adjoint._COLOURS, adjoint._HALF_BAND
    index = np.arange(n)
    i = index[None, :] + np.arange(-hb, hb + 1)[:, None]
    valid = (i >= 0) & (i < n)
    rows = np.where(valid, i, 0)
    responses = blocks[np.broadcast_to(index % p, i.shape), rows]
    return np.add.reduce(np.where(valid, responses * dual[rows], 0.0), axis=0)


def _tridiagonal_event(v_out, v_in, _):
    """A banded two-state map that writes its inputs in place (the probes must not leak between instances)."""
    out = 0.25 * np.roll(v_out, 1, axis=-1) + 0.5 * v_out + 0.2 * np.roll(v_in, -1, axis=-1)
    inn = 0.6 * v_in + 0.1 * v_out
    v_out *= 0.0
    v_in += 1.0
    out[..., 0] = v_out[..., 0]
    out[..., -1] = 0.5 * v_in[..., -1] - 0.5
    return out, inn


def test_banded_event_tables_are_built_once_per_size_and_reproduce_the_transpose():
    n = 257
    rng = np.random.default_rng(19)
    first = adjoint.probe_event(_tridiagonal_event, n, 0.5)
    second = adjoint.probe_event(_tridiagonal_event, n, 0.75)
    assert adjoint._banded_tables(n) is adjoint._banded_tables(n)
    for name in ("v_out", "v_in", "apply_cols", "transpose_flat"):
        assert not adjoint._banded_tables(n)[name].flags.writeable
    for banded in (first, second):
        for key, block in banded.blocks.items():
            dual = rng.normal(size=n)
            assert _bits_equal(banded.transpose(*key, dual), _reference_transpose(block, n, dual))
    for key in first.blocks:  # an in-place event cannot alter the next instance's probes
        assert _bits_equal(first.blocks[key], second.blocks[key])


# --- H5: one accrual staleness check per sweep ------------------------------------------------------------------------


def test_accrual_guard_once_checks_until_the_first_pass(monkeypatch):
    calls = []
    verdicts = iter([True, True, False])  # stale, stale, then current

    def stale(product):
        calls.append(product)
        return next(verdicts, False)

    monkeypatch.setattr(accrual, "_stale", stale)
    product, other = object(), object()
    with accrual.accrual_guard_once(product):
        for _ in range(2):
            with pytest.raises(ValidationError, match="accrual terms changed"):
                accrual._guard_current(product, None)
        for _ in range(5):
            accrual._guard_current(product, None)
        accrual._guard_current(other, None)
        accrual._guard_current(other, None)
    accrual._guard_current(product, None)
    assert calls == [product, product, product, other, other, product]


def test_accrual_guard_once_scopes_nest(monkeypatch):
    calls = []
    monkeypatch.setattr(accrual, "_stale", lambda p: calls.append(p) or False)
    outer, inner = object(), object()
    with accrual.accrual_guard_once(outer):
        accrual._guard_current(outer, None)
        with accrual.accrual_guard_once(inner):
            accrual._guard_current(inner, None)
            accrual._guard_current(inner, None)
            accrual._guard_current(outer, None)  # not the inner scope's product: checked
        accrual._guard_current(outer, None)      # the outer scope already passed
    assert calls == [outer, inner, outer]


def test_maturity_sweep_checks_staleness_once_and_prices_bitwise(monkeypatch):
    product, market = snowball(MONTHLY), env()
    base_price = SnowballQuadEngine(QuadParams()).price(product, market)
    calls = []
    original = accrual._stale
    monkeypatch.setattr(accrual, "_stale", lambda p: calls.append(p) or original(p))
    engine = SnowballQuadEngine(QuadParams())
    nodes = np.linspace(80.0, 120.0, 41)
    v0 = engine._maturity_payoff_v0_cash(product, market, nodes)
    assert len(calls) <= 1
    expected = np.array([product.get_maturity_payoff_v0(s, pricing_env=market) for s in nodes], dtype=float)
    assert _bits_equal(v0, expected)
    assert engine.price(product, market) == base_price
