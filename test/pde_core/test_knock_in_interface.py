"""The continuous knock-in interface of the 1D march (spec 2026-12-08 pde-1d-continuous-ki-interface, T1).

The alive surface is solved on the live side: identity rows ``V0 = V1`` on the breached nodes, the Shortley-Weller
row at the first live node (its barrier-side neighbour the barrier itself, carrying ``V1(b)``), every other row the
step's own. Checked independently of the stencil algebra: with ``r = 0`` a three-point stencil differentiates a line
exactly, so one CN step from ``V0 = V1 = alpha + beta x`` gives ``alpha + beta x + dt mu beta`` on every node, for any
barrier offset inside its cell.
"""
import numpy as np
import pytest

from quantark.asset.equity.engine.pde.core.backends import FactorizationCache, banded_advance, operator_matrix
from quantark.asset.equity.engine.pde.core.coefficients import StepSet
from quantark.asset.equity.engine.pde.core.components import scalar_stencil
from quantark.asset.equity.engine.pde.core.groups import VALUE, Backend, ColumnGroup, GroupState
from quantark.asset.equity.engine.pde.core.knock_in_interface import KnockInInterface

SIGMA, R, Q = 0.25, 0.0, 0.03
MU = R - Q - 0.5 * SIGMA ** 2
DT, THETA = 1.0 / 252.0, 0.5
ALPHA, BETA = 3.0, 2.0


def _mesh(n=41, seed=3):
    rng = np.random.default_rng(seed)
    dx = 0.01 * (0.6 + 0.8 * rng.random(n - 1))            # non-uniform
    return np.log(80.0) + np.concatenate([[0.0], np.cumsum(dx)])


def _step_set(x, *, zero_diffusion=False, sigma=SIGMA, r=R, q=Q):
    if zero_diffusion:
        mu = r - q
        l, c, u = np.zeros(len(x)), np.zeros(len(x)), np.zeros(len(x))
        h_m, h_p = np.diff(x)[:-1], np.diff(x)[1:]
        if mu >= 0.0:
            u[1:-1], c[1:-1] = mu / h_p, -mu / h_p - r
        else:
            l[1:-1], c[1:-1] = -mu / h_m, mu / h_m - r
    else:
        l, c, u = scalar_stencil(r, q, sigma, np.diff(x), len(x))
    return StepSet(index=0, l=l, c=c, u=u, operator=lambda: operator_matrix(l, c, u, len(x)),
                   factorizations=FactorizationCache(), zero_diffusion=zero_diffusion)


def _advance(x, barrier, reverse, s, mu, theta=THETA):
    """One step of the (alive, ki) group from the line, the interface on; returns the two new interior columns."""
    line = ALPHA + BETA * x
    interface = KnockInInterface(x=x, s=np.exp(x), barrier=float(np.exp(barrier)), reverse=reverse,
                                 pairs=(("alive", "ki"),))
    group = ColumnGroup("value", ("alive", "ki"), Backend.BANDED, VALUE, interface=interface)
    v_next = np.column_stack([line, line])
    edge = ALPHA + BETA * x[[0, -1]] + DT * mu * BETA       # the exact new boundary rows
    out = banded_advance(GroupState(group, v_next, 7), s, DT, theta, (np.full(2, edge[0]), np.full(2, edge[1])))
    return out, line[1:-1] + DT * mu * BETA


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("offset", [0.0, 1e-9, 0.13, 0.5, 0.87, 1.0 - 1e-9])
def test_one_step_is_exact_on_a_line_for_any_barrier_offset(reverse, offset):
    x = _mesh()
    k = 17
    b = x[k] + offset * (x[k + 1] - x[k])
    out, exact = _advance(x, b, reverse, _step_set(x), MU)
    np.testing.assert_allclose(out[:, 1], exact, rtol=0, atol=1e-12)       # ki: the plain rows
    np.testing.assert_allclose(out[:, 0], exact, rtol=0, atol=1e-12)       # alive: identity + Shortley-Weller rows


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("mu_sign", [1.0, -1.0])
def test_zero_diffusion_step_is_exact_on_a_line(reverse, mu_sign):
    x = _mesh()
    b = x[20] + 0.31 * (x[21] - x[20])
    q = R - mu_sign * 0.2                                   # mu = r - q on a zero-diffusion step
    out, exact = _advance(x, b, reverse, _step_set(x, zero_diffusion=True, q=q), R - q, theta=1.0)
    np.testing.assert_allclose(out[:, 0], exact, rtol=0, atol=1e-12)


def test_breached_nodes_take_the_knocked_in_column_and_the_live_side_differs():
    """A kinked ki column: the breached nodes copy its new values; the live side is the alive surface's own."""
    x = _mesh()
    b = x[15] + 0.4 * (x[16] - x[15])
    s = _step_set(x)
    interface = KnockInInterface(x=x, s=np.exp(x), barrier=float(np.exp(b)), reverse=False, pairs=(("alive", "ki"),))
    group = ColumnGroup("value", ("alive", "ki"), Backend.BANDED, VALUE, interface=interface)
    ki = np.maximum(np.exp(x) - 100.0, 0.0)
    alive = np.full(len(x), 5.0)
    out = banded_advance(GroupState(group, np.column_stack([alive, ki]), 3), s, DT, THETA,
                         (np.array([5.0, ki[0]]), np.array([5.0, ki[-1]])))
    breached = np.flatnonzero(np.exp(x[1:-1]) <= np.exp(b))
    assert breached.size and np.array_equal(out[breached, 0], out[breached, 1])
    assert np.all(out[breached[-1] + 2:, 0] != out[breached[-1] + 2:, 1])


def test_the_knocked_in_column_is_the_plain_step_bitwise():
    """The interface touches the alive column only: ki is the step without an interface, bit for bit."""
    x = _mesh()
    s = _step_set(x)
    v = np.column_stack([np.cos(x), np.sin(x)])
    rows = (np.array([v[0, 0], v[0, 1]]), np.array([v[-1, 0], v[-1, 1]]))
    plain = banded_advance(GroupState(ColumnGroup("value", ("alive", "ki"), Backend.BANDED, VALUE), v, 3), s, DT,
                           THETA, rows)
    interface = KnockInInterface(x=x, s=np.exp(x), barrier=float(np.exp(x[12] + 0.002)), reverse=False,
                                 pairs=(("alive", "ki"),))
    with_interface = banded_advance(
        GroupState(ColumnGroup("value", ("alive", "ki"), Backend.BANDED, VALUE, interface=interface), v, 3), s, DT,
        THETA, rows)
    assert np.array_equal(plain[:, 1], with_interface[:, 1])


def test_the_alive_systems_are_kept_as_long_as_the_factorizations_and_rebuild_bitwise(monkeypatch):
    """A local-vol march has a step set per step: the interface keeps as many alive systems as the banded
    factorization cache (an evicted factorization comes back as a new array, so an older system could never hit),
    and a system rebuilt after eviction gives the same step, bit for bit."""
    from quantark.asset.equity.engine.pde.core import knock_in_interface as module

    monkeypatch.setattr(module, "BANDED_CACHE_MAX_ENTRIES", 3)
    x = _mesh()
    cache = FactorizationCache(banded_max_entries=3)
    sets = []
    for i in range(6):
        l, c, u = scalar_stencil(R, Q, SIGMA * (1.0 + 0.05 * i), np.diff(x), len(x))
        sets.append(StepSet(index=i, l=l, c=c, u=u, operator=lambda l=l, c=c, u=u: operator_matrix(l, c, u, len(x)),
                            factorizations=cache, zero_diffusion=False))
    interface = KnockInInterface(x=x, s=np.exp(x), barrier=float(np.exp(x[12] + 0.002)), reverse=False,
                                 pairs=(("alive", "ki"),))
    group = ColumnGroup("value", ("alive", "ki"), Backend.BANDED, VALUE, interface=interface)
    v = np.column_stack([np.cos(x), np.sin(x)])
    rows = (np.array([v[0, 0], v[0, 1]]), np.array([v[-1, 0], v[-1, 1]]))
    first = [banded_advance(GroupState(group, v, 3), s, DT, THETA, rows) for s in sets]
    assert len(interface._systems) == 3
    assert np.array_equal(banded_advance(GroupState(group, v, 3), sets[0], DT, THETA, rows), first[0])
    assert len(interface._systems) == 3


def test_inactive_steps_take_the_plain_rows():
    """``last_active`` (the KO-reset seed): a step producing a later column takes the plain rows, bitwise."""
    x = _mesh()
    s = _step_set(x)
    v = np.column_stack([np.cos(x), np.sin(x)])
    rows = (np.array([v[0, 0], v[0, 1]]), np.array([v[-1, 0], v[-1, 1]]))
    interface = KnockInInterface(x=x, s=np.exp(x), barrier=float(np.exp(x[12] + 0.002)), reverse=False,
                                 pairs=(("alive", "ki"),), last_active=5)
    group = ColumnGroup("value", ("alive", "ki"), Backend.BANDED, VALUE, interface=interface)
    plain = banded_advance(GroupState(ColumnGroup("value", ("alive", "ki"), Backend.BANDED, VALUE), v, 9), s, DT,
                           THETA, rows)
    assert np.array_equal(banded_advance(GroupState(group, v, 9), s, DT, THETA, rows), plain)
    assert not np.array_equal(banded_advance(GroupState(group, v, 5), s, DT, THETA, rows), plain)


@pytest.mark.parametrize("reverse", [False, True])
def test_a_barrier_beyond_the_live_edge_is_inert_and_beyond_the_breached_edge_knocks_in_everywhere(reverse):
    """The auto-bounds drop a barrier the spot cannot reach: no node is breached, the plain rows (bitwise). A barrier
    beyond the other edge breaches the whole interior: alive is the knocked-in column."""
    x = _mesh()
    s = _step_set(x)
    v = np.column_stack([np.cos(x), np.sin(x)])
    rows = (np.array([v[0, 0], v[0, 1]]), np.array([v[-1, 0], v[-1, 1]]))
    plain = banded_advance(GroupState(ColumnGroup("value", ("alive", "ki"), Backend.BANDED, VALUE), v, 3), s, DT,
                           THETA, rows)
    below, above = float(np.exp(x[0] - 0.1)), float(np.exp(x[-1] + 0.1))
    for barrier, everywhere in ((below, reverse), (above, not reverse)):
        interface = KnockInInterface(x=x, s=np.exp(x), barrier=barrier, reverse=reverse, pairs=(("alive", "ki"),))
        out = banded_advance(GroupState(ColumnGroup("value", ("alive", "ki"), Backend.BANDED, VALUE,
                                                    interface=interface), v, 3), s, DT, THETA, rows)
        if everywhere:
            assert np.array_equal(out[:, 0], out[:, 1])
        else:
            assert np.array_equal(out, plain)


@pytest.mark.parametrize("reverse", [False, True])
def test_the_interface_row_is_the_shortley_weller_stencil_and_exact_on_quadratics(reverse):
    """With r != 0 the row's (mu, D, r) are backed out of the node's stencil: applied to a quadratic sampled at the
    barrier and the node's live neighbours it gives the operator exactly."""
    r, q, sigma = 0.03, 0.07, 0.4
    mu, d = r - q - 0.5 * sigma ** 2, 0.5 * sigma ** 2
    x = _mesh()
    b = x[22] + 0.37 * (x[23] - x[22])
    interface = KnockInInterface(x=x, s=np.exp(x), barrier=float(np.exp(b)), reverse=reverse, pairs=(("alive", "ki"),))
    l2, c2, u2 = interface.row(_step_set(x, sigma=sigma, r=r, q=q))
    g = interface.g
    f = lambda y: 1.5 - 0.7 * y + 2.3 * y * y                           # noqa: E731
    exact = d * 4.6 + mu * (-0.7 + 4.6 * x[g]) - r * f(x[g])
    left, right = (x[g - 1], b) if reverse else (b, x[g + 1])
    assert (g == 23) if not reverse else (g == 22)
    np.testing.assert_allclose(l2 * f(left) + c2 * f(x[g]) + u2 * f(right), exact, rtol=1e-10)


@pytest.mark.parametrize("reverse", [False, True])
def test_the_alive_solve_against_a_dense_assembly(reverse):
    """The whole alive step against the system written out densely: identity rows, the Shortley-Weller row with
    V1(b) at both levels, the plain rows with their boundary injection."""
    r, q, sigma, theta = 0.02, 0.05, 0.3, 0.5
    x = _mesh(n=23, seed=11)
    s = _step_set(x, sigma=sigma, r=r, q=q)
    n = len(x)
    b = x[9] + 0.61 * (x[10] - x[9])
    interface = KnockInInterface(x=x, s=np.exp(x), barrier=float(np.exp(b)), reverse=reverse, pairs=(("alive", "ki"),))
    group = ColumnGroup("value", ("alive", "ki"), Backend.BANDED, VALUE, interface=interface)
    rng = np.random.default_rng(5)
    v = rng.random((n, 2))
    lo, up = rng.random(2), rng.random(2)
    out = banded_advance(GroupState(group, v, 4), s, DT, theta, (lo, up))
    ki_new = np.concatenate([[lo[1]], out[:, 1], [up[1]]])
    a_new = np.concatenate([[lo[0]], np.zeros(n - 2), [up[0]]])
    # dense: unknowns are interior nodes 1..n-2
    A, rhs = np.zeros((n - 2, n - 2)), np.zeros(n - 2)
    g = interface.g
    k0 = 9
    w = (b - x[k0]) / (x[k0 + 1] - x[k0])
    vb_old = (1 - w) * v[k0, 1] + w * v[k0 + 1, 1]
    vb_new = (1 - w) * ki_new[k0] + w * ki_new[k0 + 1]
    l2, c2, u2 = interface.row(s)
    for node in range(1, n - 1):
        i = node - 1
        if (reverse and x[node] >= b) or (not reverse and x[node] <= b):
            A[i, i], rhs[i] = 1.0, ki_new[node]
            continue
        if node == g:
            ll, cc, uu = l2, c2, u2
            near, far = (node + 1, node - 1) if reverse else (node - 1, node + 1)
        else:
            ll, cc, uu = s.l[node], s.c[node], s.u[node]
        A[i, i] = 1 - theta * DT * cc
        rhs[i] = (1 + (1 - theta) * DT * cc) * v[node, 0]
        for nb, coef in ((node - 1, ll), (node + 1, uu)):
            if node == g and nb == near:
                rhs[i] += DT * coef * ((1 - theta) * vb_old + theta * vb_new)
                continue
            rhs[i] += (1 - theta) * DT * coef * v[nb, 0]
            if 1 <= nb <= n - 2:
                A[i, nb - 1] = -theta * DT * coef
            else:
                rhs[i] += theta * DT * coef * a_new[nb]
    np.testing.assert_allclose(out[:, 0], np.linalg.solve(A, rhs), rtol=1e-12, atol=1e-14)
