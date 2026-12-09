"""Segment plans and the arrays a segment kernel consumes (adopt-numba spec D5, D6, D9, D13, A2, A5).

An adapter's ``segment_plan(prepared)`` answers, before the march allocates anything, whether its plain steps can
be handed to a segment kernel: a ``SegmentPlan`` or ``Unsupported(reason)``. Plans are an EXACT allowlist (A2): a
plan checks the adapter's exact type and the identity of every solver method it stands in for, so a subclass or an
override marches in Python. After the terminal conditions, ``SegmentPlan.bind(prepared, states)`` states which
steps are plain and the post-solve ops of each plain step, in the order the Python step applies them; a step it
cannot express is simply not plain (it runs the Python step, its reason recorded).

The array contract (``SegmentInputs``, what the native kernel of T4 reads)
-------------------------------------------------------------------------
Every native-facing field is a C-contiguous numpy array of float64, int64 or uint8 (or a Python int). ``j`` indexes
the step from column ``j + 1`` to column ``j``; ``T = n_t - 1`` steps; ``S`` surfaces, ``G`` groups, ``K`` distinct
coefficient sets, ``n_ops`` post-solve ops, ``R`` op rows.

``surfaces``
    ``S`` arrays ``(n_x, n_t)`` float64, C-contiguous, the march's own states, written in place (a homogeneous
    tuple). ``surf_ptrs (S,) uint64`` holds their data addresses.
``group_offsets (G + 1,) int64``, ``group_members (sum,) int64``
    Group ``g`` advances surfaces ``group_members[group_offsets[g]:group_offsets[g + 1]]`` as the right-hand-side
    columns of one tridiagonal solve, in that column order.
``group_one_d (G,) uint8``
    The group's ``one_dimensional_rhs`` flag (the arithmetic per column is the same either way).
``group_lu (G,) uint8``
    1 where the group's march backend is ``SPARSE_LU``. The segment kernel solves such a group on the banded
    system too (D8: the same Crank-Nicolson system ``banded_factor`` builds, solved by tridiagonal elimination
    with partial pivoting instead of ``splu``), so a SPARSE_LU route is D5-close to the Python march, not
    bitwise; a BANDED route is bitwise. The flag only maps a singular system to the error the group's own
    backend raises (A9): a zero pivot in a BANDED group raises ``scipy.linalg.LinAlgError("singular matrix")``
    (``_tridiagonal_solve``), in a SPARSE_LU group ``NumericalError(SPARSE_LU_SINGULAR)`` (``sparse_lu_factor``'s
    message for ``splu``'s "Factor is exactly singular").
``coef_l, coef_c, coef_u (K, n_x) float64``; ``set_idx (T,) int64``; ``set_key (K,) int64``
    Step ``j`` uses stencil row ``set_idx[j]``; ``set_key[row]`` is the coefficient set's own index (the
    factorization cache key's first element).
``dt (T,) float64``; ``theta (G, T) float64``
    The step's interval and each group's θ (the zero-diffusion θ = 1 override already applied).
The solve of group ``g`` at step ``j`` is ``banded_factor`` / ``banded_advance`` (``core.backends``) on stencil
``set_idx[j]``, ``dt[j]``, ``theta[g, j]``: rows 0 and ``n_x - 1`` of column ``j`` are the Dirichlet rows (already
written), column ``j + 1`` the known values; the interior rows ``1 .. n_x - 2`` of column ``j`` are the result.

Ops (D6), CSR per step: step ``j``'s ops are ``op_offsets[j] .. op_offsets[j + 1] - 1`` (``op_offsets (T + 1,)
int64``), applied in that order after every group's solve; ``op_kind, op_dst, op_src, op_lo, op_hi, op_row
(n_ops,) int64``, ``op_val (n_ops,) float64``, ``ops_rows (R, n_x) float64``. With ``a = surfaces[op_dst]``,
``b = surfaces[op_src]``, ``r = ops_rows[op_row]``:

- ``COPY_RANGE``: ``a[lo:hi, j] = b[lo:hi, j]`` (the continuous knock-in copy).
- ``FP_CORRECT``: ``lam = (b[k, j] - a[k, j]) / val`` with ``k = op_lo``, read once; then ``a[i, j] = a[i, j] +
  r[i] * lam`` for every row ``i`` (the FIRST_PASSAGE correction ``v0 += G * lam``).
- ``ADD_ZERO``: ``a[i, j] = a[i, j] + 0.0`` for every row (the correction's ``zeros_like`` where the geometry has
  none: it turns ``-0.0`` into ``+0.0``, spec A5 (iii)).
- ``MAX_COLUMN``: ``a[i, j] = max(a[i, j], r[i])`` for every row (the American obstacle), with ``np.maximum``'s
  NaN rule: a NaN in either operand gives NaN (a native ``max`` that drops a NaN would hide a failed solve from the
  driver's finiteness check).
- ``SET_RANGE``: ``a[lo:hi, j] = val`` (a continuous barrier's breach value).

Only steps the driver hands to the kernel (plain steps) carry ops; every other step has none.

Continuous knock-in interfaces (``interface_arrays``; spec 2026-12-09 numba-knock-in-interface), ``Q`` of them, one
per group at most (``None`` throughout: no group has one): ``ki_group (G,) int64`` (the group's interface, -1 none);
per interface ``ki_mode (Q,) int64`` (``KI_INTERFACE`` 1, ``KI_BREACHED`` 2), ``ki_g`` (the first live node, full-mesh
index), ``ki_bracket`` (``V1(b)``'s lower bracketing node), ``ki_w (Q,) float64`` (its weight), ``ki_reverse (Q,)
uint8``, ``ki_row (Q, K, 3) float64`` (the interface row's ``(l2, c2, u2)`` per stencil row: ``KnockInInterface.row``),
``ki_active (Q, T) uint8`` (``interface.active(j)``), and its (alive, knocked-in) column pairs ``ki_alive[p],
ki_ki[p]`` (group column indices) for ``p`` in ``ki_pair_offsets[q] .. ki_pair_offsets[q + 1] - 1``. On an active
step, after the group's solve, every alive column is re-solved as ``KnockInInterface.solve`` does (breached: it is
its partner's interior), before any op.

The fields after these (``step_sets``, ``groups``) are Python objects for the NumPy reference kernel only (it runs
the march's own ``banded_advance`` and factorization cache, so it is bitwise the Python march); a native kernel never
reads them.

Factorizations: the reference kernel shares the march's ``FactorizationCache`` (keyed on ``round(dt, 12)``, the first
build of a key wins, a session's seeded factors honoured). A native kernel keeps its own slots keyed EXACTLY on
``(set_key, dt, theta)`` (spec A5 (i)), so where two steps' ``dt`` differ below ``round(dt, 12)`` it factors each
exactly and the native march is D5-close to the Python march rather than bitwise, even on a BANDED route.

The kernel's return code (``kernel(inputs, j_hi, j_lo) -> int``), mapped by the driver (spec A9): ``0`` success;
``-(g + 1)`` a zero pivot in group ``g`` -- ``LinAlgError("singular matrix")`` for a BANDED group,
``NumericalError(SPARSE_LU_SINGULAR)`` where ``group_lu[g]``; any other nonzero code a generic ``NumericalError``.
The reference kernel raises those errors itself and returns ``0``.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..groups import Backend

__all__ = ["Unsupported", "SegmentPlan", "BoundPlan", "SegmentInputs", "OpTable", "build_inputs", "exact_plan",
           "plain_steps", "index_runs", "DISCRETE_STAGE", "SPARSE_LU_SINGULAR",
           "COPY_RANGE", "FP_CORRECT", "ADD_ZERO", "MAX_COLUMN", "SET_RANGE", "OP_NAMES"]

# op kinds (D6); values are the int64 codes in ``op_kind``
COPY_RANGE = 0
FP_CORRECT = 1
ADD_ZERO = 2
MAX_COLUMN = 3
SET_RANGE = 4
OP_NAMES = {COPY_RANGE: "COPY_RANGE", FP_CORRECT: "FP_CORRECT", ADD_ZERO: "ADD_ZERO", MAX_COLUMN: "MAX_COLUMN",
            SET_RANGE: "SET_RANGE"}


@dataclass(frozen=True)
class Unsupported:
    """Why a march (or a step) cannot run in the segment kernel; the march runs in Python and records it."""
    reason: str


@dataclass(frozen=True)
class BoundPlan:
    """A plan bound to one march's states (after the terminal conditions).

    Attributes:
        plain: ``(T,)`` bool, the steps the kernel may advance (never ``j == 0``).
        ops: the post-solve ops of the plain steps (an ``OpTable``).
        reasons: ``{j: reason}`` for the steps ``j > 0`` that are not plain.
    """
    plain: np.ndarray
    ops: "OpTable"
    reasons: Dict[int, str]


@dataclass(frozen=True)
class SegmentPlan:
    """What an adapter's ``segment_plan`` returns when its plain steps can be handed to a kernel.

    Attributes:
        name: the plan, for provenance.
        bind: ``bind(prepared, states) -> BoundPlan``, called after ``allocate`` and ``terminal``.
        branch_surfaces: the (alive, ki) states a life surface's ``branch`` capture copies on a plain step (the
            plan guarantees nothing runs between the solve and the capture there), or ``None``: no capture.
        value_surface: whether a value-surface request's pre-event columns equal the post columns on a plain step
            (the family captures in ``step_events`` and a plain step has no event).
    """
    name: str
    bind: Callable
    branch_surfaces: Optional[Tuple[str, str]] = None
    value_surface: bool = False


def exact_plan(adapter, adapter_cls, solver_cls, methods: Sequence[str] = ()) -> Optional[Unsupported]:
    """``None`` when ``adapter`` is exactly ``adapter_cls``, its solver is ``solver_cls`` or one of the library's own
    PDE solver subclasses of it, and every solver method in ``methods`` is ``solver_cls``'s own (spec A2), else the
    ``Unsupported`` naming what differs.

    A solver class defined outside ``quantark.asset.equity.engine.pde`` is never planned: it may override a hook the
    stage methods delegate to (``_boundary_rows_v0``, ``_termination_rows``, ``_certain_knock_out_row`` ...), which no
    identity check here sees. The library's own subclasses (the local-vol solvers) are covered by the parity matrix."""
    if type(adapter) is not adapter_cls:
        return Unsupported(f"{type(adapter).__name__}: no segment plan")
    solver_type = type(adapter.solver)
    if not issubclass(solver_type, solver_cls):
        return Unsupported(f"{solver_type.__name__}: not a {solver_cls.__name__}")
    for name in methods:
        if getattr(solver_type, name, None) is not getattr(solver_cls, name):
            return Unsupported(f"{solver_type.__name__}: stage overridden ({name})")
    if solver_type is not solver_cls and not solver_type.__module__.startswith(_LIBRARY_SOLVERS):
        return Unsupported(f"{solver_type.__name__}: a solver subclass outside the library")
    return None


DISCRETE_STAGE = "discrete event stage"
_LIBRARY_SOLVERS = "quantark.asset.equity.engine.pde."

#: What a singular SPARSE_LU group raises (``NumericalError``), as ``core.backends.sparse_lu_factor`` words ``splu``'s
#: exact-singularity error (spec A9)
SPARSE_LU_SINGULAR = "Failed to factorize matrix: Factor is exactly singular"


def plain_steps(prepared, discrete_at: Callable[[int], bool]):
    """``(plain, ops, reasons)`` of a march whose steps ``j > 0`` are plain unless ``discrete_at(j)``: the
    ``(T,)`` bool mask, an empty ``OpTable`` and ``{j: reason}`` of the others."""
    n_t = len(prepared.layout.time.t)
    T = n_t - 1
    plain = np.zeros(T, dtype=bool)
    reasons: Dict[int, str] = {}
    for j in range(1, T):
        if discrete_at(j):
            reasons[j] = DISCRETE_STAGE
        else:
            plain[j] = True
    return plain, OpTable(T, len(prepared.layout.spatial.x)), reasons


def index_runs(idx) -> Tuple[Tuple[int, int], ...]:
    """The ascending indices ``idx`` as maximal ``(lo, hi)`` runs (``hi`` exclusive): a mask copy as slices."""
    idx = np.asarray(idx, dtype=np.int64)
    if idx.size == 0:
        return ()
    breaks = np.flatnonzero(np.diff(idx) != 1)
    starts = np.concatenate(([0], breaks + 1))
    ends = np.concatenate((breaks + 1, [idx.size]))
    return tuple((int(idx[a]), int(idx[b - 1]) + 1) for a, b in zip(starts, ends))


class OpTable:
    """The post-solve ops of every plain step, gathered per step and emitted as the D6 CSR arrays."""

    def __init__(self, n_steps: int, n_x: int):
        self.n_steps, self.n_x = int(n_steps), int(n_x)
        self._ops: List[List[tuple]] = [[] for _ in range(self.n_steps)]
        self._rows: List[np.ndarray] = []
        self._row_of: Dict[object, int] = {}

    def row(self, values, key=None) -> int:
        """The index of ``values`` (an ``(n_x,)`` profile or obstacle column) in ``ops_rows``; rows sharing
        ``key`` (default: the array's identity) are stored once."""
        k = id(values) if key is None else key
        r = self._row_of.get(k)
        if r is None:
            arr = np.ascontiguousarray(values, dtype=np.float64)
            if arr.shape != (self.n_x,):
                raise ValueError(f"an op row has shape {arr.shape}, expected ({self.n_x},)")
            r = self._row_of[k] = len(self._rows)
            self._rows.append(arr)
        return r

    def add(self, j: int, kind: int, dst: int, src: int = -1, lo: int = 0, hi: int = 0, row: int = -1,
            val: float = 0.0) -> None:
        self._ops[j].append((int(kind), int(dst), int(src), int(lo), int(hi), int(row), float(val)))

    def clear(self, j: int) -> None:
        self._ops[j] = []

    def arrays(self) -> dict:
        counts = np.array([len(o) for o in self._ops], dtype=np.int64)
        offsets = np.zeros(self.n_steps + 1, dtype=np.int64)
        np.cumsum(counts, out=offsets[1:])
        flat = [op for ops in self._ops for op in ops]
        cols = list(zip(*flat)) if flat else [()] * 7
        ints = [np.ascontiguousarray(c, dtype=np.int64) for c in cols[:6]]
        rows = (np.ascontiguousarray(np.stack(self._rows), dtype=np.float64) if self._rows
                else np.zeros((0, self.n_x), dtype=np.float64))
        return dict(op_offsets=offsets, op_kind=ints[0], op_dst=ints[1], op_src=ints[2], op_lo=ints[3],
                    op_hi=ints[4], op_row=ints[5], op_val=np.ascontiguousarray(cols[6], dtype=np.float64),
                    ops_rows=rows)


@dataclass(eq=False)
class SegmentInputs:
    """Everything a segment kernel reads (the module docstring's array contract)."""
    n_x: int
    n_t: int
    surfaces: tuple
    surf_ptrs: np.ndarray
    group_offsets: np.ndarray
    group_members: np.ndarray
    group_one_d: np.ndarray
    group_lu: np.ndarray
    coef_l: np.ndarray
    coef_c: np.ndarray
    coef_u: np.ndarray
    set_idx: np.ndarray
    set_key: np.ndarray
    dt: np.ndarray
    theta: np.ndarray
    op_offsets: np.ndarray
    op_kind: np.ndarray
    op_dst: np.ndarray
    op_src: np.ndarray
    op_lo: np.ndarray
    op_hi: np.ndarray
    op_row: np.ndarray
    op_val: np.ndarray
    ops_rows: np.ndarray
    # the continuous knock-in interfaces (``interface_arrays``; ``None``: no group has one)
    ki_group: Optional[np.ndarray] = None
    ki_mode: Optional[np.ndarray] = None
    ki_g: Optional[np.ndarray] = None
    ki_bracket: Optional[np.ndarray] = None
    ki_w: Optional[np.ndarray] = None
    ki_reverse: Optional[np.ndarray] = None
    ki_row: Optional[np.ndarray] = None
    ki_active: Optional[np.ndarray] = None
    ki_pair_offsets: Optional[np.ndarray] = None
    ki_alive: Optional[np.ndarray] = None
    ki_ki: Optional[np.ndarray] = None
    # Python-only: the NumPy reference kernel's march objects (never read by a native kernel)
    step_sets: tuple = field(default=(), repr=False)
    groups: tuple = field(default=(), repr=False)


def build_inputs(prepared, states: dict, ops: OpTable) -> SegmentInputs:
    """The ``SegmentInputs`` of one march: its states, groups, stencils, θ schedule and ``ops``.

    Coefficient sets and θ are resolved exactly as ``core.march._march_python`` resolves them per step."""
    layout, coeffs, cache = prepared.layout, prepared.coefficients, prepared.factorizations
    n_x, n_t = len(layout.spatial.x), len(layout.time.t)
    T = n_t - 1
    names = tuple(states)
    index = {n: i for i, n in enumerate(names)}
    surfaces = tuple(states[n] for n in names)
    groups = tuple(prepared.groups)
    offsets = np.zeros(len(groups) + 1, dtype=np.int64)
    members: List[int] = []
    for g, group in enumerate(groups):
        members.extend(index[n] for n in group.surfaces)
        offsets[g + 1] = len(members)
    set_of = [coeffs.set_at(j) for j in range(T)]
    keys = sorted(set(set_of))
    row_of = {k: r for r, k in enumerate(keys)}
    sets = {k: coeffs.step_set(k, cache) for k in keys}
    thetas = [float(x) for x in prepared.theta_schedule]
    theta = np.empty((len(groups), T), dtype=np.float64)
    for g, group in enumerate(groups):
        zd = bool(group.policy.zero_diffusion_theta_one)
        for j in range(T):
            theta[g, j] = 1.0 if (zd and coeffs.is_zero_diffusion(set_of[j])) else thetas[j]
    stencil = lambda attr: np.ascontiguousarray([getattr(sets[k], attr) for k in keys], dtype=np.float64)
    ki = interface_arrays(groups, [sets[k] for k in keys], T)
    return SegmentInputs(
        n_x=n_x, n_t=n_t, surfaces=surfaces,
        surf_ptrs=np.array([a.ctypes.data for a in surfaces], dtype=np.uint64),
        group_offsets=offsets, group_members=np.array(members, dtype=np.int64),
        group_one_d=np.array([bool(g.one_dimensional_rhs) for g in groups], dtype=np.uint8),
        group_lu=np.array([g.backend is Backend.SPARSE_LU for g in groups], dtype=np.uint8),
        coef_l=stencil("l"), coef_c=stencil("c"), coef_u=stencil("u"),
        set_idx=np.array([row_of[k] for k in set_of], dtype=np.int64),
        set_key=np.array(keys, dtype=np.int64),
        dt=np.ascontiguousarray(layout.time.dt[:T], dtype=np.float64), theta=theta,
        **ops.arrays(), **ki,
        step_sets=tuple(sets[k] for k in set_of), groups=groups,
    )


#: ``ki_mode`` values (an inert interface is no interface)
KI_INTERFACE, KI_BREACHED = 1, 2


def interface_arrays(groups, row_sets, n_steps: int) -> dict:
    """The ``ki_*`` fields of ``SegmentInputs``: each group's continuous knock-in interface (``KnockInInterface``)
    as the kernel reads it. ``row_sets``: the step set of each stencil row (``coef_*`` order); ``n_steps``: ``T``.

    Read after the terminal conditions: ``ki_active`` evaluates ``interface.active(j)`` (the KO-reset seed)."""
    G, K = len(groups), len(row_sets)
    group_of = np.full(G, -1, dtype=np.int64)
    mode, gnode, bracket, w, reverse, rows, active = [], [], [], [], [], [], []
    pair_offsets, alive, ki = [0], [], []
    for gi, group in enumerate(groups):
        face = group.interface
        if face is None or face.mode == "inert":
            continue
        group_of[gi] = len(mode)
        names = tuple(group.surfaces)
        for a, k in face.pairs:
            alive.append(names.index(a))
            ki.append(names.index(k))
        pair_offsets.append(len(alive))
        breached = face.mode == "breached"
        mode.append(KI_BREACHED if breached else KI_INTERFACE)
        gnode.append(face.g)
        bracket.append(-1 if breached else face.bracket)
        w.append(0.0 if breached else face.w)
        reverse.append(face.reverse)
        rows.append(np.zeros((K, 3)) if breached else np.array([face.row(s) for s in row_sets], dtype=np.float64))
        active.append([face.active(j) for j in range(n_steps)])
    Q = len(mode)
    return dict(
        ki_group=group_of, ki_mode=np.array(mode, dtype=np.int64), ki_g=np.array(gnode, dtype=np.int64),
        ki_bracket=np.array(bracket, dtype=np.int64), ki_w=np.array(w, dtype=np.float64),
        ki_reverse=np.array(reverse, dtype=np.uint8),
        ki_row=np.ascontiguousarray(np.stack(rows) if Q else np.zeros((0, K, 3)), dtype=np.float64),
        ki_active=np.ascontiguousarray(np.array(active, dtype=np.uint8).reshape(Q, n_steps)),
        ki_pair_offsets=np.array(pair_offsets, dtype=np.int64), ki_alive=np.array(alive, dtype=np.int64),
        ki_ki=np.array(ki, dtype=np.int64))
