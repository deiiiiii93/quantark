"""The numba segment kernel (adopt-numba spec D8, A5 (i), A7, A9, A13; AC4, AC6).

``march_segment_numba`` is checked against the NumPy reference kernel (``march_segment_reference``), the oracle of
spec D13:

- on synthetic inputs: every op kind (NaN through MAX_COLUMN, signed zeros through ADD_ZERO), several groups and
  coefficient sets, the ``group_lu`` error mapping, a singular pivot's return code, and the exact-key factorization
  slots (two intervals that share the march cache's ``round(dt, 12)`` key factor separately);
- on the recorded inputs of every planned route: each kernel call of a march gets the very inputs the reference
  kernel gets, and the columns it advances are compared;
- through the solvers: price and engine greeks against the reference driver and against the PYTHON march.

Bitwise where both kernels factor the same system: the numba port of LAPACK ``dgtsv`` reproduces the platform
LAPACK's arithmetic (``lapack_matches()``), and the march cache's ``round(dt, 12)`` key holds a single exact
interval for every step. Elsewhere (a key split: the reference reuses the first interval's factorization for an
interval a ULP away, the native kernel factors each exactly) within the D5 gate (``is_close`` rel 1e-9, abs 1e-12 x
notional scale). Against PYTHON: D5 on every route (the SPARSE_LU groups are solved on the banded system, D8).

Without numba the module skips with the install command, unless ``QUANTARK_REQUIRE_NUMBA_MARCH=1`` (the accel CI
job, spec A13): then a missing numba fails the run.
"""
import dataclasses
import os
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.linalg import LinAlgError

if os.environ.get("QUANTARK_REQUIRE_NUMBA_MARCH") == "1":
    import numba  # noqa: F401  (spec A13: a missing numba fails here instead of skipping)
else:
    pytest.importorskip("numba", reason='pip install "quantark[accel]"')

from quantark.asset.equity.engine.pde.core import prepare as prepare_mod
from quantark.asset.equity.engine.pde.core.backends import _GTSV, FactorizationCache
from quantark.asset.equity.engine.pde.core.groups import VALUE, Backend, ColumnGroup
from quantark.asset.equity.engine.pde.core.knock_in_interface import KnockInInterface
from quantark.asset.equity.engine.pde.core.march import _march_python
from quantark.asset.equity.engine.pde.core.segment import numba_kernel
from quantark.asset.equity.engine.pde.core.segment import plan as plan_mod
from quantark.asset.equity.engine.pde.core.segment.driver import _raise_kernel_code, march_segmented
from quantark.asset.equity.engine.pde.core.segment.numba_kernel import (gtsv_solve, lapack_matches,
                                                                         march_segment_numba)
from quantark.asset.equity.engine.pde.core.segment.plan import SPARSE_LU_SINGULAR, OpTable, SegmentInputs
from quantark.asset.equity.engine.pde.core.segment.reference import march_segment_reference
from quantark.asset.equity.engine.pde.snowball_pde_solver import SnowballPDESolver
from quantark.asset.equity.param import PDEParams
from quantark.util.enum.engine_enums import PDEMarchBackend
from quantark.util.exceptions import NumericalError
from quantark.util.numerical import compare_arrays, is_close

from pde_core.test_segment_march_autocall import ROUTES as AUTOCALL_ROUTES
from pde_core.test_segment_march_autocall import flat_env, snowball
from pde_core.test_segment_march_vanilla_barrier import ROUTES as VANILLA_ROUTES

#: the D5 gate (spec Goal, AC3): rel 1e-9, abs 1e-12 x notional scale
REL_TOL, ABS_TOL_PER_SCALE = 1e-9, 1e-12
SPOT_SCALE = 100.0


def _bits(a):
    return np.ascontiguousarray(a, dtype=np.float64).view(np.uint64)


def _same_bits(a, b):
    return np.array_equal(_bits(a), _bits(b))


# --- gtsv: the numba port of reference dgtsv against the platform LAPACK ---------------------------------------------

def _systems(seed=3, count=60):
    """Tridiagonal systems, half diagonally dominant (no interchange), half not (row interchanges)."""
    rng = np.random.default_rng(seed)
    for k in range(count):
        n = int(rng.integers(3, 120))
        m = int(rng.integers(1, 5))
        scale = 10.0 if k % 2 == 0 else 0.5
        yield (rng.normal(size=n - 1), rng.normal(size=n) * scale, rng.normal(size=n - 1),
               rng.normal(size=(n, m)))


def test_gtsv_solve_is_the_platform_gtsv():
    for dl, d, du, b in _systems():
        want = _GTSV(dl, d, du, b.copy(), False, False, False, True)
        x, info = gtsv_solve(dl, d, du, b)
        assert info == want[4] == 0
        if lapack_matches():
            assert _same_bits(x, want[3])
        else:
            assert compare_arrays(x, want[3], rel_tol=REL_TOL, abs_tol=ABS_TOL_PER_SCALE)


def test_gtsv_solve_reports_lapacks_singular_row():
    d = np.array([1.0, 0.0, 0.0, 2.0])
    dl, du = np.zeros(3), np.zeros(3)
    want = _GTSV(dl, d, du, np.ones((4, 1)), False, False, False, True)[4]
    assert want > 0 and gtsv_solve(dl, d, du, np.ones((4, 1)))[1] == want


def test_gtsv_operands_are_not_overwritten():
    dl, d, du, b = next(_systems(seed=11, count=1))
    copies = [a.copy() for a in (dl, d, du, b)]
    gtsv_solve(dl, d, du, b)
    assert all(_same_bits(a, c) for a, c in zip((dl, d, du, b), copies))


# --- synthetic inputs ------------------------------------------------------------------------------------------------

def _synthetic(*, seed=0, n_x=12, n_t=7, groups=((("a", "b"), Backend.BANDED, False), (("c",), Backend.SPARSE_LU, True)),
               n_sets=2, dt=None, theta=None, stencil=None, ops=(), cache=None, interfaces=None, zero_diffusion=()):
    """``(surfaces, inputs)`` of a march with the given groups on random columns, ready for either kernel.

    ``stencil(k) -> (l, c, u)`` overrides the random coefficient set ``k``; ``ops`` are ``(j, kwargs)`` with a
    ``row`` given as an array; ``cache`` is the reference kernel's factorization cache (default: the march's own
    kind, shared by every set). ``interfaces``: ``{group index: KnockInInterface kwargs}`` on a random log-spot mesh,
    the barrier given as ``at=(i, frac)`` (``x[i] + frac (x[i + 1] - x[i])``); ``zero_diffusion``: the sets flagged
    zero-diffusion (the interface row's upwind form)."""
    rng = np.random.default_rng(seed)
    names = sorted({n for members, _, _ in groups for n in members} or {"a", "b"})
    states = {n: np.ascontiguousarray(rng.normal(5.0, 3.0, size=(n_x, n_t))) for n in names}
    T = n_t - 1
    cache = FactorizationCache() if cache is None else cache
    sets = []
    for k in range(n_sets):
        if stencil is not None:
            l, c, u = (np.asarray(a, dtype=np.float64) for a in stencil(k))
        else:                                   # large off-diagonals on odd sets: row interchanges in dgtsv
            spread = 12.0 if k % 2 else 1.0
            l, c, u = rng.normal(0.0, spread, n_x), rng.normal(-2.0, 1.0, n_x), rng.normal(0.0, spread, n_x)
        sets.append(SimpleNamespace(index=10 + k, l=l, c=c, u=u, factorizations=cache,
                                    zero_diffusion=k in zero_diffusion))
    set_of = [j % n_sets for j in range(T)]
    dt = np.asarray(rng.uniform(0.01, 0.6, T) if dt is None else dt, dtype=np.float64)
    faces = {}
    if interfaces:
        steps = np.random.default_rng(seed + 7919).uniform(0.5, 1.5, n_x - 1)   # its own stream: the states keep theirs
        x = np.log(60.0) + 0.9 * np.concatenate(([0.0], np.cumsum(steps))) / steps.sum()
        for g, spec in interfaces.items():
            spec = dict(spec)
            i, frac = spec.pop("at")
            faces[g] = KnockInInterface(x=x, s=np.exp(x), barrier=float(np.exp(x[i] + frac * (x[i + 1] - x[i]))),
                                        **spec)
    column_groups = tuple(ColumnGroup(f"g{g}", tuple(members), backend, VALUE, one_dimensional_rhs=one_d,
                                      interface=faces.get(g))
                          for g, (members, backend, one_d) in enumerate(groups))
    theta = np.asarray(np.full((len(groups), T), 0.5) if theta is None else theta, dtype=np.float64)
    table = OpTable(T, n_x)
    index = {n: i for i, n in enumerate(names)}
    for j, op in ops:
        op = dict(op)
        if "row" in op:
            op["row"] = table.row(op["row"], key=len(table._rows))
        for key in ("dst", "src"):
            if isinstance(op.get(key), str):
                op[key] = index[op[key]]
        table.add(j, **op)
    members = [index[n] for g in column_groups for n in g.surfaces]
    offsets = np.cumsum([0] + [len(g.surfaces) for g in column_groups]).astype(np.int64)
    surfaces = tuple(states[n] for n in names)
    inp = SegmentInputs(
        n_x=n_x, n_t=n_t, surfaces=surfaces, surf_ptrs=np.array([a.ctypes.data for a in surfaces], dtype=np.uint64),
        group_offsets=offsets, group_members=np.array(members, dtype=np.int64),
        group_one_d=np.array([g.one_dimensional_rhs for g in column_groups], dtype=np.uint8),
        group_lu=np.array([g.backend is Backend.SPARSE_LU for g in column_groups], dtype=np.uint8),
        coef_l=np.stack([s.l for s in sets]), coef_c=np.stack([s.c for s in sets]), coef_u=np.stack([s.u for s in sets]),
        set_idx=np.array(set_of, dtype=np.int64), set_key=np.array([s.index for s in sets], dtype=np.int64),
        dt=dt, theta=theta, step_sets=tuple(sets[k] for k in set_of), groups=column_groups, **table.arrays(),
        **(plan_mod.interface_arrays(column_groups, sets, T) if faces else {}))
    return states, inp


def _both(j_hi=None, j_lo=1, **kw):
    """The same synthetic march advanced by each kernel: ``(reference states, numba states, numba code)``."""
    ref_states, ref = _synthetic(**kw)
    nb_states, nb = _synthetic(**kw)
    j_hi = ref.n_t - 2 if j_hi is None else j_hi
    assert march_segment_reference(ref, j_hi, j_lo) == 0
    code = march_segment_numba(nb, j_hi, j_lo)
    return ref_states, nb_states, code


def _assert_kernels_agree(ref_states, nb_states):
    for name in ref_states:
        if lapack_matches():
            assert _same_bits(ref_states[name], nb_states[name]), name
        else:
            assert compare_arrays(nb_states[name], ref_states[name], rel_tol=REL_TOL,
                                  abs_tol=ABS_TOL_PER_SCALE * SPOT_SCALE), name


def test_multi_group_march_matches_the_reference():
    """Two groups (a two-column BANDED one and a one-column SPARSE_LU ``one_dimensional_rhs`` one), two coefficient
    sets (one with row interchanges), per-group theta (one zero-diffusion theta = 1 step), five steps."""
    theta = np.full((2, 6), 0.5)
    theta[1, 3] = 1.0
    ref, nb, code = _both(theta=theta)
    assert code == 0
    _assert_kernels_agree(ref, nb)


@pytest.mark.parametrize("seed", range(4))
def test_random_marches_match_the_reference(seed):
    ref, nb, code = _both(seed=seed, n_x=40, n_t=12, n_sets=3, groups=(
        (("a",), Backend.BANDED, False), (("b", "c", "d"), Backend.BANDED, False), (("e",), Backend.BANDED, True)))
    assert code == 0
    _assert_kernels_agree(ref, nb)


def test_only_the_advanced_columns_change():
    _, inp = _synthetic()
    before = [a.copy() for a in inp.surfaces]
    assert march_segment_numba(inp, 4, 2) == 0
    for a, b in zip(inp.surfaces, before):
        assert _same_bits(a[:, [0, 1, 5, 6]], b[:, [0, 1, 5, 6]])       # columns outside 2..4 untouched
        assert _same_bits(a[[0, -1], :], b[[0, -1], :])                 # the Dirichlet rows are never written
        assert not _same_bits(a[1:-1, 2:5], b[1:-1, 2:5])


def test_exact_key_slots_factor_intervals_a_ulp_apart_separately():
    """Two steps whose intervals differ by one ULP share the march cache's ``round(dt, 12)`` key: the reference kernel
    reuses the first build for both; the native kernel factors each interval exactly (spec A5 (i)), i.e. it equals
    a reference whose every step builds afresh."""
    dt = np.full(4, 0.37)
    dt[1] = np.nextafter(0.37, 1.0)
    shared_ref, shared = _synthetic(n_x=30, n_t=5, n_sets=1, dt=dt, groups=((("a",), Backend.BANDED, False),))
    fresh_ref, fresh = _synthetic(n_x=30, n_t=5, n_sets=1, dt=dt, groups=((("a",), Backend.BANDED, False),),
                                  cache=FactorizationCache(enabled=False))
    nb_states, nb = _synthetic(n_x=30, n_t=5, n_sets=1, dt=dt, groups=((("a",), Backend.BANDED, False),))
    assert round(dt[1], 12) == round(dt[2], 12) and dt[1] != dt[2]
    march_segment_reference(shared, 3, 1)
    march_segment_reference(fresh, 3, 1)
    assert march_segment_numba(nb, 3, 1) == 0
    assert not _same_bits(shared_ref["a"], fresh_ref["a"])         # the key split is visible in the bits
    _assert_kernels_agree(fresh_ref, nb_states)


def test_factorization_slots_persist_across_calls_of_one_march():
    """A march hands the kernel one run of plain steps per call: the slots of the first call serve the next
    (the same bits as one call over both runs)."""
    one_states, one = _synthetic(n_t=9)
    two_states, two = _synthetic(n_t=9)
    assert march_segment_numba(one, 7, 1) == 0
    assert march_segment_numba(two, 7, 4) == 0 and march_segment_numba(two, 3, 1) == 0
    for name in one_states:
        assert _same_bits(one_states[name], two_states[name])


# --- the continuous knock-in interface (spec 2026-12-09 numba-knock-in-interface, AC3) ------------------------------

#: a four-column group whose pairs are not contiguous (alive a, d; knocked-in c, b), beside a plain one-column group
_KI_GROUPS = ((("a", "b", "c", "d"), Backend.BANDED, False), (("e",), Backend.BANDED, False))
_KI_PAIRS = (("a", "c"), ("d", "b"))
#: on the 12-node mesh: forward (s <= B breached) / reverse (s >= B breached)
_KI_GEOMETRIES = {
    "inner": (5, 0.7),          # interface node mid-mesh
    "on_node": (5, 0.0),        # the barrier on a node: it is knocked in
    "low_edge": (0, 0.5),       # forward: V1(b) brackets the lower boundary row; reverse: breached everywhere
    "near_low": (1, 0.3),       # reverse: the far neighbour is the lower boundary row
    "near_high": (9, 0.5),      # forward: the far neighbour is the upper boundary row
    "high_edge": (10, 0.4),     # reverse: V1(b) brackets the upper boundary row; forward: breached everywhere
}


@pytest.mark.parametrize("reverse", [False, True], ids=["down", "up"])
@pytest.mark.parametrize("geometry", list(_KI_GEOMETRIES))
def test_the_interface_step_matches_the_reference(geometry, reverse):
    """Every mode (interface, breached) and every mesh-edge case of ``KnockInInterface.solve``, two coefficient sets
    (one with row interchanges), against the reference kernel (the march's own ``banded_advance``)."""
    face = dict(at=_KI_GEOMETRIES[geometry], reverse=reverse, pairs=_KI_PAIRS)
    ref, nb, code = _both(n_x=12, n_t=7, groups=_KI_GROUPS, interfaces={0: face})
    assert code == 0
    _assert_kernels_agree(ref, nb)
    _, inp = _synthetic(n_x=12, n_t=7, groups=_KI_GROUPS, interfaces={0: face})
    mode = inp.groups[0].interface.mode
    assert mode == ("breached" if (geometry, reverse) in {("high_edge", False), ("low_edge", True)} else "interface")


def test_the_interface_changes_the_alive_columns():
    """The interface step is not the plain step: without it the alive columns differ (the kernel did the work)."""
    face = dict(at=(5, 0.7), reverse=False, pairs=_KI_PAIRS)
    with_face, inp = _synthetic(n_x=12, n_t=7, groups=_KI_GROUPS, interfaces={0: face})
    plain, plain_inp = _synthetic(n_x=12, n_t=7, groups=_KI_GROUPS)
    assert march_segment_numba(inp, 5, 1) == 0 and march_segment_numba(plain_inp, 5, 1) == 0
    for name in ("b", "c", "e"):
        assert _same_bits(with_face[name], plain[name]), name
    for name in ("a", "d"):
        assert not _same_bits(with_face[name][1:-1, 1:6], plain[name][1:-1, 1:6]), name


@pytest.mark.parametrize("last_active", [3, lambda: 2], ids=["int", "callable"])
def test_the_interface_runs_only_on_its_active_steps(last_active):
    """The KO-reset coupling: steps producing columns past ``last_active`` are plain steps."""
    face = dict(at=(5, 0.7), reverse=False, pairs=_KI_PAIRS, last_active=last_active)
    ref, nb, code = _both(n_x=12, n_t=7, groups=_KI_GROUPS, interfaces={0: face})
    assert code == 0
    _assert_kernels_agree(ref, nb)
    _, inp = _synthetic(n_x=12, n_t=7, groups=_KI_GROUPS, interfaces={0: face})
    last = last_active() if callable(last_active) else last_active
    assert inp.ki_active[0].tolist() == [int(j <= last) for j in range(6)]


@pytest.mark.parametrize("reverse", [False, True], ids=["down", "up"])
def test_the_interface_on_a_zero_diffusion_set_matches_the_reference(reverse):
    """A zero-diffusion set (theta = 1, the interface row's upwind form) next to a diffusive one."""
    theta = np.full((2, 6), 0.5)
    theta[:, 1::2] = 1.0                                 # set 1 (odd steps) is the zero-diffusion set
    face = dict(at=(5, 0.7), reverse=reverse, pairs=_KI_PAIRS)
    ref, nb, code = _both(n_x=12, n_t=7, groups=_KI_GROUPS, interfaces={0: face}, theta=theta, zero_diffusion=(1,))
    assert code == 0
    _assert_kernels_agree(ref, nb)


@pytest.mark.parametrize("seed", range(3))
def test_random_interface_marches_match_the_reference(seed):
    """Larger meshes, three sets, two groups each with its own interface (one per direction)."""
    groups = ((("a", "b"), Backend.BANDED, False), (("c", "d", "e", "f"), Backend.BANDED, False))
    faces = {0: dict(at=(17, 0.25), reverse=False, pairs=(("a", "b"),)),
             1: dict(at=(23, 0.6), reverse=True, pairs=(("f", "c"), ("e", "d")))}
    ref, nb, code = _both(seed=seed, n_x=40, n_t=12, n_sets=3, groups=groups, interfaces=faces)
    assert code == 0
    _assert_kernels_agree(ref, nb)


@pytest.mark.parametrize("reverse", [False, True], ids=["down", "up"])
def test_interface_slots_are_keyed_on_set_dt_and_theta(reverse):
    """One repeated dt: the interface slots hit, and keys that differ only in theta or only in the set (two
    interfaced groups: only in the interface) must not share an elimination. More keys than slots: evictions."""
    T = 11
    theta = np.full((2, T), 0.5)
    theta[:, 1::2] = 1.0           # sets cycle j % 3, theta j % 2: every set meets both thetas at the same dt
    groups = ((("a", "b"), Backend.BANDED, False), (("c", "d"), Backend.BANDED, False))
    faces = {0: dict(at=(5, 0.7), reverse=reverse, pairs=(("a", "b"),)),
             1: dict(at=(6, 0.2), reverse=reverse, pairs=(("c", "d"),))}
    ref, nb, code = _both(n_x=14, n_t=T + 1, n_sets=3, groups=groups, interfaces=faces, dt=np.full(T, 0.37),
                          theta=theta)
    assert code == 0
    _assert_kernels_agree(ref, nb)


def test_interface_slots_persist_across_calls_of_one_march():
    face = dict(at=(5, 0.7), reverse=True, pairs=_KI_PAIRS)
    kw = dict(n_t=9, n_sets=1, dt=np.full(8, 0.37), groups=_KI_GROUPS, interfaces={0: face})
    one_states, one = _synthetic(**kw)
    two_states, two = _synthetic(**kw)
    slots = lambda inp: numba_kernel._SCRATCH[inp][-2][1:].reshape(-1, 5 + 5 * (inp.n_x - 2))   # interface slots
    assert march_segment_numba(one, 7, 1) == 0
    assert march_segment_numba(two, 7, 4) == 0
    first = slots(two).copy()
    assert (first[:, 0] > 0).sum() == 1                 # one key (one set, one dt, one theta): built once
    assert march_segment_numba(two, 3, 1) == 0
    after = slots(two)
    assert (after[:, 0] > 0).sum() == 1 and _same_bits(after[:, 1:], first[:, 1:])   # reused, not rebuilt
    for name in one_states:
        assert _same_bits(one_states[name], two_states[name])


def test_an_inert_interface_is_no_interface():
    """A barrier below the mesh (down-and-in): nothing is knocked in, the group marches plain."""
    face = dict(at=(0, -3.0), reverse=False, pairs=_KI_PAIRS)
    states, inp = _synthetic(n_x=12, groups=_KI_GROUPS, interfaces={0: face})
    plain, plain_inp = _synthetic(n_x=12, groups=_KI_GROUPS)
    assert inp.groups[0].interface.mode == "inert" and inp.ki_group.tolist() == [-1, -1]
    assert march_segment_numba(inp, 5, 1) == 0 and march_segment_numba(plain_inp, 5, 1) == 0
    for name in states:
        assert _same_bits(states[name], plain[name])


def test_a_singular_interface_system_returns_the_group_code():
    """The interface row (node g = 6, row i = 5) has diagonal 1 - theta dt c2 = 0 and, with l[7] = 0, nothing below
    it to interchange with: a zero pivot. The plain system is diagonally dominant (regular). The kernel returns
    -(g + 1), which the driver maps to the banded backend's LinAlgError."""
    face = dict(at=(5, 0.7), reverse=False, pairs=_KI_PAIRS)

    def stencil(k):
        l = 1.0 + 0.1 * np.arange(12.0)
        l[7] = 0.0
        return l, np.full(12, -2.5), np.ones(12)
    kw = dict(n_x=12, n_t=4, n_sets=1, dt=np.full(3, 0.25), stencil=stencil, groups=_KI_GROUPS,
              interfaces={0: face})
    _, inp = _synthetic(**kw)
    assert inp.groups[0].interface.g == 6
    row = inp.ki_row.copy()
    row[0, 0, 1] = 1.0 / (0.5 * 0.25)                    # c2: theta dt c2 == 1 exactly
    plain_states, plain = _synthetic(**{**kw, "interfaces": None})
    assert march_segment_numba(plain, 2, 1) == 0         # the step's own system is regular
    inp = dataclasses.replace(inp, ki_row=row)
    assert march_segment_numba(inp, 2, 1) == -1
    with pytest.raises(LinAlgError, match="singular matrix"):
        _raise_kernel_code(inp, -1)


#: each case replaces arrays of a valid input, breaking one rule of the ki contract
_KI_BAD = {
    "alive_outside_group": lambda inp: dict(ki_alive=np.array([4, 3])),
    "node_on_edge": lambda inp: dict(ki_g=np.array([11])),
    "bracket_on_edge": lambda inp: dict(ki_bracket=np.array([11])),
    "aliased_pair": lambda inp: dict(ki_ki=np.array([0, 1])),             # alive a is also the first pair's ki
    "alive_reused": lambda inp: dict(ki_alive=np.array([0, 0])),
    "two_groups_one_interface": lambda inp: dict(ki_group=np.array([0, 0])),
    "pair_offsets": lambda inp: dict(ki_pair_offsets=np.array([0, 3])),
    "row_shape": lambda inp: dict(ki_row=np.zeros((1, inp.coef_l.shape[0] + 1, 3))),
    "active_shape": lambda inp: dict(ki_active=np.zeros((1, inp.n_t), dtype=np.uint8)),
    "active_dtype": lambda inp: dict(ki_active=inp.ki_active.astype(np.int64)),
    "mode": lambda inp: dict(ki_mode=np.array([3])),
    "sparse_lu_group": lambda inp: dict(group_lu=np.array([1, 0], dtype=np.uint8)),
    "one_d_group": lambda inp: dict(group_one_d=np.array([1, 0], dtype=np.uint8)),
}


@pytest.mark.parametrize("case", list(_KI_BAD))
def test_interface_inputs_outside_the_contract_are_refused(case):
    _, inp = _synthetic(n_x=12, groups=_KI_GROUPS, interfaces={0: dict(at=(5, 0.7), reverse=False, pairs=_KI_PAIRS)})
    assert numba_kernel._valid(inp)
    assert march_segment_numba(dataclasses.replace(inp, **_KI_BAD[case](inp)), 4, 1) == numba_kernel.STATUS_BAD_INPUTS


# --- ops (D6) ---------------------------------------------------------------------------------------------------------

_NO_GROUP = ()


def test_every_op_kind_matches_the_reference():
    profile = np.linspace(-1.0, 2.0, 12)
    obstacle = np.where(np.arange(12) % 2 == 0, 9.0, -1.0)
    ops = [(j, op) for j in (1, 2, 3) for op in (
        dict(kind=plan_mod.COPY_RANGE, dst="a", src="b", lo=2, hi=5),
        dict(kind=plan_mod.FP_CORRECT, dst="a", src="c", lo=4, row=profile, val=0.37),
        dict(kind=plan_mod.SET_RANGE, dst="b", lo=8, hi=11, val=7.25),
        dict(kind=plan_mod.MAX_COLUMN, dst="c", row=obstacle),
        dict(kind=plan_mod.ADD_ZERO, dst="b"),
    )]
    ref, nb, code = _both(j_hi=3, ops=ops)
    assert code == 0
    _assert_kernels_agree(ref, nb)


def test_exercise_lcp_satisfies_complementarity_on_two_exercise_regions():
    """Rebuild the implicit system independently from one step with two high obstacles."""
    nodes = 12
    obstacle = np.zeros(nodes)
    obstacle[[2, 9]] = 25.0
    states, inputs = _synthetic(
        n_x=nodes, n_t=3, groups=((("value",), Backend.SPARSE_LU, True),), dt=[0.25, 0.25],
        stencil=lambda index: (np.ones(nodes), np.full(nodes, -2.0), np.ones(nodes)),
        ops=[(1, dict(kind=plan_mod.EXERCISE_LCP, dst="value", row=obstacle, val=1e-12))],
    )
    surface = states["value"]
    surface[:, 2] = 4.0
    surface[[0, -1], 1] = 4.0
    assert march_segment_numba(inputs, 1, 1) == 0
    column = surface[:, 1]
    residual = column[1:-1] - 0.125 * np.diff(column, n=2) - 4.0
    slack = column[1:-1] - obstacle[1:-1]
    assert np.count_nonzero(slack == 0.0) == 2
    np.testing.assert_allclose(np.minimum(residual, slack), 0.0, atol=1e-12)


def _ops_only(ops, fill):
    """One surface 'a' (and 'b'), no group: the kernel applies the ops of step 1 alone."""
    states, inp = _synthetic(n_x=6, n_t=3, groups=_NO_GROUP, ops=[(1, op) for op in ops])
    for name, values in fill.items():
        states[name][:, 1] = values
    return states, inp


def test_add_zero_turns_negative_zeros_positive_as_the_reference():
    ops = [dict(kind=plan_mod.ADD_ZERO, dst="a")]
    ref, ref_inp = _ops_only(ops, {"a": [-0.0, 0.0, -0.0, 1.5, -2.0, -0.0]})
    nb, nb_inp = _ops_only(ops, {"a": [-0.0, 0.0, -0.0, 1.5, -2.0, -0.0]})
    march_segment_reference(ref_inp, 1, 1)
    assert march_segment_numba(nb_inp, 1, 1) == 0
    assert _same_bits(ref["a"], nb["a"])
    assert list(np.signbit(nb["a"][:, 1])) == [False, False, False, False, True, False]


def test_max_column_propagates_nan_like_np_maximum():
    obstacle = np.array([np.nan, 1.0, 2.0, np.nan, -3.0, 4.0])
    ops = [dict(kind=plan_mod.MAX_COLUMN, dst="a", row=obstacle)]
    column = [0.5, np.nan, 3.0, 1.0, -4.0, 5.0]
    ref, ref_inp = _ops_only(ops, {"a": column})
    nb, nb_inp = _ops_only(ops, {"a": column})
    march_segment_reference(ref_inp, 1, 1)
    assert march_segment_numba(nb_inp, 1, 1) == 0
    got, want = nb["a"][:, 1], ref["a"][:, 1]
    assert np.array_equal(np.isnan(got), np.isnan(want)) and np.isnan(got).sum() == 3
    assert _same_bits(got[~np.isnan(got)], want[~np.isnan(want)])


def test_max_column_signed_zero_tie_is_the_ieee_maximum():
    """A -0.0 / +0.0 tie gives +0.0 (IEEE 754-2019 maximum, numpy's own on arm64); numerically np.maximum's."""
    ops = [dict(kind=plan_mod.MAX_COLUMN, dst="a", row=np.array([0.0, -0.0, -0.0, 0.0, 1.0, -1.0]))]
    nb, inp = _ops_only(ops, {"a": [-0.0, 0.0, -0.0, 0.0, 1.0, -1.0]})
    assert march_segment_numba(inp, 1, 1) == 0
    assert list(np.signbit(nb["a"][:, 1])) == [False, False, True, False, False, True]


def test_an_unknown_op_kind_is_a_generic_code():
    _, inp = _ops_only([dict(kind=99, dst="a")], {})
    code = march_segment_numba(inp, 1, 1)
    assert code > 0
    with pytest.raises(NumericalError, match="kernel failed"):
        _raise_kernel_code(inp, code)


# --- AC6: singular pivots and non-finite columns -----------------------------------------------------------------------

def _singular_stencil(n_x):
    """theta = 0.5, dt = 1: the implicit diagonal 1 - 0.5 * 1 * 2 is exactly zero."""
    return lambda k: (np.zeros(n_x), np.full(n_x, 2.0), np.zeros(n_x))


@pytest.mark.parametrize("lu", [False, True])
def test_a_singular_pivot_returns_the_group_code(lu):
    theta = np.full((2, 2), 0.5)
    theta[0, :] = 0.25                                     # group 0 is regular, group 1 singular
    backend = Backend.SPARSE_LU if lu else Backend.BANDED
    _, inp = _synthetic(n_x=5, n_t=3, n_sets=1, dt=np.ones(2), theta=theta, stencil=_singular_stencil(5),
                        groups=((("a",), Backend.BANDED, False), (("b",), backend, False)))
    code = march_segment_numba(inp, 1, 1)
    assert code == -2
    if lu:
        with pytest.raises(NumericalError) as err:
            _raise_kernel_code(inp, code)
        assert str(err.value) == SPARSE_LU_SINGULAR
    else:
        with pytest.raises(LinAlgError, match="singular matrix"):
            _raise_kernel_code(inp, code)


def _breaking_kernel(change):
    """A kernel that runs the numba kernel on the march's own surfaces with ``change(inp)``'s coefficient arrays
    (fresh arrays: the march's layout is never written)."""
    def kernel(inp, j_hi, j_lo):
        return march_segment_numba(dataclasses.replace(inp, **change(inp)), j_hi, j_lo)
    return kernel


def _make_singular(inp):
    return dict(dt=np.ones_like(inp.dt), theta=np.full_like(inp.theta, 0.5), coef_l=np.zeros_like(inp.coef_l),
                coef_u=np.zeros_like(inp.coef_u), coef_c=np.full_like(inp.coef_c, 2.0))


@pytest.mark.parametrize("route,error,message", [
    ("lv_snowball_daily", LinAlgError, "singular matrix"),                # BANDED group
    ("lv_european_call", LinAlgError, "singular matrix"),                 # BANDED group
    ("european_call", NumericalError, SPARSE_LU_SINGULAR),                # SPARSE_LU group (spec A9)
    ("american_put_dated", NumericalError, SPARSE_LU_SINGULAR),
])
def test_a_singular_system_raises_the_default_backends_error_through_the_driver(route, error, message, monkeypatch):
    make, product, env = _ROUTES[route][:3]
    monkeypatch.setattr(prepare_mod, "march", lambda p: march_segmented(p, kernel=_breaking_kernel(_make_singular)))
    with pytest.raises(error) as err:
        make("fast").price(product(), env())
    assert str(err.value) == message


@pytest.mark.parametrize("route", ["lv_snowball_daily", "european_call"])
def test_a_non_finite_column_raises_numerical_error_through_the_driver(route, monkeypatch):
    make, product, env = _ROUTES[route][:3]

    def poison(inp):
        coef_c = inp.coef_c.copy()
        coef_c[:, inp.n_x // 2] = np.nan
        return dict(coef_c=coef_c)
    monkeypatch.setattr(prepare_mod, "march", lambda p: march_segmented(p, kernel=_breaking_kernel(poison)))
    with pytest.raises(NumericalError, match="not finite"):
        make("fast").price(product(), env())


# --- the NUMBA backend runs the numba kernel ----------------------------------------------------------------------------

def test_numba_backend_runs_the_numba_kernel(monkeypatch):
    calls = []
    real = numba_kernel.march_segment_numba

    def spy(inp, j_hi, j_lo):
        calls.append((j_hi, j_lo))
        return real(inp, j_hi, j_lo)
    monkeypatch.setattr(numba_kernel, "march_segment_numba", spy)
    base = SnowballPDESolver(params=PDEParams(accuracy="fast")).price(snowball(), flat_env())
    solver = SnowballPDESolver(params=PDEParams(accuracy="fast", march_backend="numba"))
    got = solver.price(snowball(), flat_env())
    info = solver.last_march_info
    assert info.backend is PDEMarchBackend.NUMBA and info.native_steps > 0
    assert calls and sum(hi - lo + 1 for hi, lo in calls) == info.native_steps
    assert is_close(got, base, rel_tol=REL_TOL, abs_tol=ABS_TOL_PER_SCALE * SPOT_SCALE)


def test_the_numba_kernel_is_imported_only_by_a_numba_march():
    code = ("import sys\n"
            "from quantark.asset.equity.engine.pde.core.segment import driver, plan, reference\n"
            "from quantark.asset.equity.engine.pde.snowball_pde_solver import SnowballPDESolver\n"
            "print('quantark.asset.equity.engine.pde.core.segment.numba_kernel' in sys.modules)\n")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip().splitlines()[-1] == "False"


# --- AC4: every planned route, numba against the reference on recorded inputs and through the solver ----------------

_ROUTES = {**{name: route[:3] for name, route in AUTOCALL_ROUTES.items()},
           **{name: route[:3] for name, route in VANILLA_ROUTES.items()}}


def _scale(product):
    return getattr(product, "notional", None) or SPOT_SCALE


def _key_split(inp) -> bool:
    """Whether the march cache's key ``(set, round(dt, 12), theta)`` holds two different exact intervals anywhere in
    the march (then the reference reuses one interval's factorization for the other, the native kernel does not)."""
    seen = {}
    for g in range(inp.theta.shape[0]):
        for j in range(len(inp.dt)):
            key = (int(inp.set_key[inp.set_idx[j]]), round(inp.dt[j], 12), float(inp.theta[g, j]))
            seen.setdefault(key, set()).add(float(inp.dt[j]))
    return any(len(v) > 1 for v in seen.values())


class _Twin:
    """A segment kernel for ``march_segmented``: the reference kernel advances the march; the numba kernel advances a
    copy of the very same recorded inputs; the columns each advanced are compared, call by call."""

    def __init__(self, scale):
        self.scale = scale
        self.calls = []                                  # (expected bitwise, bitwise, max |diff|)

    def __call__(self, inp, j_hi, j_lo):
        copies = tuple(np.array(a, order="C", copy=True) for a in inp.surfaces)
        clone = dataclasses.replace(inp, surfaces=copies,
                                    surf_ptrs=np.array([a.ctypes.data for a in copies], dtype=np.uint64))
        code = march_segment_numba(clone, j_hi, j_lo)
        assert code == 0
        march_segment_reference(inp, j_hi, j_lo)
        cols = slice(j_lo, j_hi + 1)
        want = np.stack([a[:, cols] for a in inp.surfaces])
        got = np.stack([a[:, cols] for a in copies])
        expected = lapack_matches() and not _key_split(inp)
        same = _same_bits(got, want)
        self.calls.append((expected, same, float(np.max(np.abs(got - want)))))
        if expected:
            assert same, (j_hi, j_lo)
        else:
            assert compare_arrays(got, want, rel_tol=REL_TOL, abs_tol=ABS_TOL_PER_SCALE * self.scale), (j_hi, j_lo)
        return 0


def _price_and_greeks(solver, product, env):
    out = {"price": solver.price(product, env)}
    info = solver.last_march_info if hasattr(solver, "last_march_info") else None
    for k, v in solver.calculate_greeks(product, env).items():
        if isinstance(v, (int, float, np.floating)) and not isinstance(v, bool):
            out[k] = float(v)
    return out, info


def _within_gate(got, base, scale):
    assert set(got) == set(base)
    bad = {k: (got[k], base[k], abs(got[k] - base[k])) for k in base
           if not is_close(got[k], base[k], rel_tol=REL_TOL, abs_tol=ABS_TOL_PER_SCALE * scale)}
    assert not bad, bad


ROUTE_CELLS = ([(name, "fast") for name in _ROUTES]
               + [(name, "standard") for name in ("snowball_cont", "phoenix_cont", "ko_reset_staged_cont",
                                                  "lv_snowball_cont", "snowball_daily", "phoenix_daily", "dcn",
                                                  "american_put_dated", "american_put", "american_call",
                                                  "barrier_down_in_cont_rebate", "lv_barrier_up_out_cont_rebate")])


@pytest.mark.parametrize("name,accuracy", ROUTE_CELLS)
def test_numba_kernel_matches_the_reference_on_every_route(name, accuracy, monkeypatch):
    make, product, env = _ROUTES[name]
    scale = _scale(product())
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(prepare_mod, "march", _march_python)
        python, _ = _price_and_greeks(make(accuracy), product(), env())
    twin = _Twin(scale)
    monkeypatch.setattr(prepare_mod, "march", lambda p: march_segmented(p, kernel=twin))
    reference, _ = _price_and_greeks(make(accuracy), product(), env())
    assert twin.calls
    monkeypatch.setattr(prepare_mod, "march", lambda p: march_segmented(p, kernel=march_segment_numba))
    solver = make(accuracy)
    native, info = _price_and_greeks(solver, product(), env())
    assert info is not None and info.native_steps > 0
    if all(same for _, same, _ in twin.calls):
        assert native == reference                       # every kernel call bitwise: the whole march is
    else:
        _within_gate(native, reference, scale)
    _within_gate(native, python, scale)
