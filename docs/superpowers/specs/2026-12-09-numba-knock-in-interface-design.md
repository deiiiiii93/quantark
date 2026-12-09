# The continuous knock-in interface in the numba segment kernel

Date: 2026-12-09. Owner request: "add the barrier step to the compiled code".

## Goal

Since 0dd9b9c9 a continuously monitored knock-in on the 1D routes (Snowball, Phoenix, KO-reset and their local-vol
twins) is an implicit interface of the step (`core/knock_in_interface.py`, spec 2026-12-08). The opt-in NUMBA march
(`PDEParams.march_backend`) cannot express it, so `segment.driver.request_unsupported` sends every such march to
Python: these notes, most real autocalls, get no NUMBA speedup. Teach the segment kernels the interface step so they
march natively under the existing NUMBA contract.

## Contract (unchanged from the adopt-numba spec)

- PYTHON (the default) is untouched: every default number bitwise as before.
- The reference kernel is bitwise the Python march on BANDED routes (AC4).
- The numba kernel is within the D5 gate (rel 1e-9, abs 1e-12 x scale) of PYTHON, and bitwise where the dgtsv port
  matches the linked LAPACK and no two step sizes share a factorization key.

## Design

D1. The plan. `continuous_ki_ops` returns without the FIRST_PASSAGE ops: on every plain step the continuous stage
    is the nodal copy only (`COPY_RANGE` per breached run, per pair, in the Python stage's order). It also covers
    the mesh-edge rows, which the interface leaves to the boundary rows. The life-surface refusal with a continuous
    stage comes back (its branch capture precedes the stage).

D2. The inputs (`SegmentInputs`, array contract extended). Per interface `q` (one per group at most):
    `ki_group (G,) int64` (-1: none), `ki_mode (Q,)` (1 interface, 2 breached), `ki_g`, `ki_bracket (Q,) int64`,
    `ki_w (Q,) float64`, `ki_reverse (Q,) uint8`, `ki_row (Q, K, 3) float64` (the interface row's l2, c2, u2 per
    coefficient set, from `KnockInInterface.row`), `ki_active (Q, T) uint8` (`interface.active(j)`, read after the
    terminal conditions: the KO-reset seed), `ki_pair_offsets (Q + 1,)`, `ki_alive`, `ki_ki` (group column indices).
    An inert interface is none.

D3. The numba step. After a group's plain solve (every column; a knocked-in column's bits are `banded_advance`'s:
    the right-hand side and dgtsv are per column), on an active interface step:
    - breached mode: each alive column's interior = its partner's;
    - interface mode: each alive column's right-hand side is rebuilt (`_build_rhs`, the same per-column arithmetic),
      the interface row and the breached rows overwritten exactly as `KnockInInterface.solve` writes them, and the
      alive system (the step's banded entries, the interface row `1 - (θ dt) c2`, `(-θ dt) u2|l2`, identity rows,
      zero couplings across the barrier) factored and solved with the dgtsv port. Every scalar is formed as the
      Python product it stands for (`(1-θ) dt` = the kernel's `wd`, etc.).
    The alive system's elimination is cached in parallel slots keyed like the step's own factorization.

D4. The reference kernel passes the step index to `banded_advance` (`GroupState(group, v, j)`), so its interface
    step is the march's own; `_PythonStep` likewise.

D5. The driver's guard narrows to what Python itself refuses (an interface on a sparse-LU or one-column group).

## Acceptance

- AC1 reference kernel bitwise the Python march on the 9 continuous-KI routes (price and greeks), native steps > 0.
- AC2 numba kernel vs reference on those routes: bitwise per kernel call where the twin says so, else within D5;
  NUMBA vs PYTHON within the bump gate (the parity matrix), native steps > 0.
- AC3 a unit test of the interface step against `banded_advance` on synthetic groups: both directions, the bracket
  at the mesh edge, breached mode, inactive steps, zero-diffusion θ = 1, multi-pair non-contiguous columns.
- AC4 the byte book (PYTHON) bitwise; full suite green.
- AC5 NUMBA speedup on the continuous-KI timing families measured in one window.

## Out of scope

Event statistics (still Python, adjoint reconciliation), 2D ADI, a sparse-LU interface.
