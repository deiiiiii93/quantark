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
