"""The ONE time builder (spec §4.3).

Every ``event_times`` entry becomes a grid node exactly (indexed and damped),
and every ``extra_times`` entry a node only (indexed, never damped, no event
keyed on it); fill between nodes is
sized by the time basis in force — the ``steps_per_day`` density or the
``time_steps`` budget (no per-interval floor beyond 1 — the ≥10
floor caused the historical ~10x grid inflation); ``max_steps`` caps the
delivered count; a grid over it raises (spec 3A §5.6: a grid is never scaled).
The damping schedule is the stepper's (``CrankNicolson.schedule``).

Refinement (spec 3A §5.3): ``request.refinement`` names the intervals below the
terminal node and below every event node that are split in two at their
midpoint; the midpoint is an ordinary node and each half is half
the interval's constructed ``dt``. ``requested_steps`` is the basis fill (the
budget, or the density's fill); ``actual_steps`` is the delivered count, half
steps included. ``time_fill`` counts the delivered steps without building.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from types import MappingProxyType
from typing import Mapping

import numpy as np

from quantark.asset.equity.engine.pde.grid.config import GridConfig
from quantark.asset.equity.engine.pde.grid.request import GridRequest, TimeRefinement
from quantark.util.exceptions import ValidationError
from quantark.util.numerical import same_instant


@dataclass(frozen=True, eq=False)
class TimeLayout:
    """Per-product time geometry; compared by identity (eq=False)."""

    t: np.ndarray
    dt: np.ndarray
    step_of: Mapping[float, int]
    requested_steps: int
    actual_steps: int

    def step_at(self, obs_time: float) -> int:
        """Node index for an event-bearing time.

        Exact float hit first (the common case: the verbatim request float).
        Falls back to a ``same_instant`` scan (the contract clock's rule,
        ``Tolerance.ZERO`` absolute) for another spelling of the same instant
        (e.g. KO 1/12 vs KI 4/48 rounded, or the first member of a merged run)
        — well-defined because the request merges event nodes closer than the
        same tolerance, so at most one key matches.
        """
        hit = self.step_of.get(obs_time)
        if hit is not None:
            return hit
        for key, idx in self.step_of.items():
            if same_instant(key, obs_time):
                return idx
        raise KeyError(obs_time)

    def __reduce__(self):
        # mappingproxy does not pickle or deep-copy; rebuild from plain values.
        state = {f.name: getattr(self, f.name) for f in dataclasses.fields(self)}
        state["step_of"] = dict(self.step_of)
        return (_rebuild_time_layout, (state,))


def _rebuild_time_layout(state: dict) -> TimeLayout:
    """``TimeLayout.__reduce__``'s constructor: read-only arrays, a read-only step map."""
    state = dict(state)
    for name in ("t", "dt"):
        arr = np.array(state[name], dtype=float)
        arr.setflags(write=False)
        state[name] = arr
    state["step_of"] = MappingProxyType(dict(state["step_of"]))
    return TimeLayout(**state)


def _base_fill(request: GridRequest, config: GridConfig):
    """(sorted nodes, interval boundaries, fill per interval, requested steps): the basis in force,
    before refinement."""
    tau, events = request.tau, request.event_times
    nodes = tuple(sorted(set(events) | set(request.extra_times)))
    boundaries = np.array([0.0, *nodes, tau], dtype=float)
    lengths = np.diff(boundaries)
    if config.time_steps is not None:
        # Budget basis (spec §4.2, decision 16): the total spread over the
        # mandatory intervals by length, at least one step each. One
        # interval gives exactly linspace(0, tau, time_steps + 1).
        fill = np.maximum(
            1, np.round(float(config.time_steps) * lengths / float(tau)).astype(int)
        )
        requested = int(config.time_steps)
    else:
        days = np.maximum(1.0, lengths * float(request.day_count))
        fill = np.maximum(1, np.round(days * float(config.steps_per_day)).astype(int))
        if request.min_steps_per_day > config.steps_per_day:
            target = np.maximum(1, np.round(days * request.min_steps_per_day).astype(int))
            if target.sum() <= config.max_steps:
                fill = target
            else:
                fill = np.maximum(fill, np.floor(days * (config.max_steps / days.sum())).astype(int))
        requested = int(fill.sum())
    return nodes, boundaries, fill, requested


def _split_set(n_steps: int, event_steps, refinement: TimeRefinement) -> frozenset:
    """Interval indices to halve: ``k - 1 … k - count`` below each node ``k`` (those >= 0); an
    interval wanted twice is split once (spec 3A §5.3 step 2)."""
    split = {n_steps - j for j in range(1, refinement.terminal_intervals + 1) if n_steps - j >= 0}
    for k in event_steps:
        split.update(k - j for j in range(1, refinement.event_intervals + 1) if k - j >= 0)
    return frozenset(split)


def _refine(t: np.ndarray, dt: np.ndarray, step_of: dict, split) -> tuple:
    """Replace each split interval by two of half its constructed ``dt``, its midpoint a node;
    re-index ``step_of`` by exact lookup (spec 3A §5.3 step 3)."""
    if not split:
        return t, dt, step_of
    counts = np.ones(len(dt), dtype=np.intp)
    counts[list(split)] = 2
    selected = np.flatnonzero(counts == 2)
    left, right = t[selected], t[selected + 1]
    mid = 0.5 * (left + right)
    failed = np.flatnonzero(~((left < mid) & (mid < right)))
    if failed.size:
        index = failed[0]
        raise ValidationError(
            f"time interval [{left[index]!r}, {right[index]!r}] is too short to split in two; "
            "its midpoint is not a distinct node")
    positions = np.concatenate(([0], np.cumsum(counts)))
    refined = np.empty(len(t) + len(split))
    refined[positions] = t
    refined[positions[selected] + 1] = mid
    return refined, np.repeat(dt / counts, counts), {key: int(positions[index]) for key, index in step_of.items()}


def time_fill(request: GridRequest, config: GridConfig) -> int:
    """The step count ``build_time`` delivers for ``request``, half-step nodes included (spec 3A
    §5.6), computed without building arrays: what ``build_time`` checks against ``max_steps``. A
    search over fills asks this before it builds: a trial over its budget is a stop condition, not
    an exception.
    """
    nodes, _, fill, _ = _base_fill(request, config)
    cum = np.cumsum(fill)
    n = int(cum[-1])
    position = {e: i for i, e in enumerate(nodes)}
    event_steps = [int(cum[position[e]]) for e in request.event_times]
    return n + len(_split_set(n, event_steps, request.refinement))


def build_time(request: GridRequest, config: GridConfig) -> TimeLayout:
    """Build the event-aligned time grid for one product.

    Step-index convention: step ``k`` advances the backward solve from node
    ``k+1`` to node ``k``; a step is "after" an event node (backward time)
    when its index is ``node_index - j`` for ``j = 1..count``.
    """
    n = time_fill(request, config)
    if n > int(config.max_steps):
        raise ValidationError(
            f"time grid needs {n} steps (half-step nodes included) but GridConfig.max_steps is "
            f"{int(config.max_steps)}; raise GridConfig(max_steps=...) to at least {n}, or lower "
            "steps_per_day (spec 3A §5.6: a grid is never scaled)")
    nodes, boundaries, fill, requested = _base_fill(request, config)

    # Nodes via linspace (exact endpoints); dt as the CONSTRUCTED constant
    # per interval, not np.diff(t): interior linspace spacings wobble by an
    # ULP, and downstream operator caches key on the dt float — one exact
    # value per interval keeps cache-on and cache-off arithmetic identical.
    # (diff(t) and dt may disagree by an ULP at interval ends; t is the
    # authority for calendar times, dt for step sizes — same convention as
    # the certified ADI _advance_tau endpoint pin.)
    ends = np.cumsum(fill)
    dt = np.repeat(np.diff(boundaries) / fill, fill)
    offsets = np.arange(1, len(dt) + 1) - np.repeat(ends - fill, fill)
    t = np.empty(len(dt) + 1)
    t[0] = 0.0
    t[1:] = np.repeat(boundaries[:-1], fill) + offsets * dt
    t[ends] = boundaries[1:]
    step_of = dict(zip(nodes, map(int, ends)))

    base_steps = len(dt)
    split = _split_set(base_steps, [step_of[e] for e in request.event_times], request.refinement)
    t, dt, step_of = _refine(t, dt, step_of, split)
    t.setflags(write=False)
    dt.setflags(write=False)
    return TimeLayout(
        t=t,
        dt=dt,
        step_of=MappingProxyType(dict(step_of)),
        requested_steps=requested,
        actual_steps=len(dt),
    )
