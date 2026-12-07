"""Per-position and spec fingerprints of a scenario grid (spec 2026-12-07 §Fingerprints, A4, A8).

An incremental update compares today's book with the saved grid by position id. Two fingerprints per position
tell it what changed without solving anything:

* ``terms_fingerprint`` -- what the map was solved from: the product as booked, the desk engine's class, the map
  engine's class, parameters and resolved grid config, the cash-legs flag, the gate notional and the contract multiplier.
  Never the quantity (a resize is not a re-solve).
* ``state_fingerprint`` -- what the build knew of the position's history: its fixings at or before the build
  instant and its lifecycle checkpoint when that covers no later instant (a later one is the marker
  ``"after-build"``: the update reads it as a state change, O5).

``spec_fingerprint`` covers the spec fields provenance does not record (``pde_params``, ``shared_mesh_points``).
Every fingerprint is a sha256 hex string of value trees: stable across processes, object identity and pricing.
Engines are imported inside the functions only.
"""
from __future__ import annotations

import dataclasses
import hashlib
from copy import copy
from datetime import date, datetime
from typing import Optional

from quantark.util.exceptions import ValidationError

__all__ = ["AFTER_BUILD", "checkpoint_instant_of", "is_provisional", "spec_fingerprint", "state_fingerprint",
           "terms_fingerprint"]

#: State-fingerprint marker of a lifecycle checkpoint dated after the build instant (spec A4).
AFTER_BUILD = "after-build"


def _digest(tree) -> str:
    """sha256 of a ``value_tree`` result. Such a tree is already canonical -- nested tuples of strings whose leaves
    are ``canonical_tree`` atoms (type-tagged, floats as ``hex``) -- so its ``repr`` is hashed directly instead of
    being re-canonicalized (which cost three quarters of a 24M note's fingerprint, CP1 finding 2)."""
    return hashlib.sha256(repr(tree).encode()).hexdigest()


def _class_name(obj) -> Optional[str]:
    return None if obj is None else f"{type(obj).__module__}.{type(obj).__qualname__}"


def terms_fingerprint(position, env, spec) -> str:
    """Fingerprint of everything the position's map surface was solved from, except its quantity.

    Covers the product as booked, the desk engine's class, the map engine's class, its parameters and resolved
    grid config (``builder._engine_for``), whether the position carries cash legs, the per-contract gate notional
    (``builder._gate_notional`` read on a one-lot copy: ``(q x p x m) / q`` is not ``p x m`` bit for bit, so the
    booked quantity would leak in) and the product's contract multiplier.

    Raises:
        Whatever ``_engine_for`` or ``_gate_notional`` raise for a position the map cannot carry.
    """
    from quantark.execution.scenario_grid.builder import _engine_for, _gate_notional
    from quantark.intraday.context import value_tree

    product = position.product
    engine = _engine_for(position, spec)
    one_lot = copy(position)
    one_lot.quantity = 1.0
    return _digest(value_tree((
        ("product", product),
        ("desk_engine", _class_name(getattr(position, "engine", None))),
        ("map_engine", _class_name(engine)),
        ("map_params", engine.params),
        ("grid_config", engine.grid_binder.config),
        ("cash_legs", bool(getattr(position, "cash_legs", None))),
        ("unit_notional", float(_gate_notional(one_lot, env))),
        ("contract_multiplier", float(getattr(product, "contract_multiplier", 1.0))),
    )))


def checkpoint_instant_of(position, spec, at: datetime) -> Optional[datetime]:
    """The instant the position's lifecycle checkpoint covers up to, read at valuation instant ``at``.

    None without a lifecycle state or without a valuation point on it.

    Raises:
        ValidationError: the checkpoint is placed after ``at`` (it would report the future), or it cannot be
            placed on the session calendar (``intraday.provisional.checkpoint_instant``).
    """
    from quantark.intraday.provisional import checkpoint_instant

    state = getattr(position, "lifecycle_state", None)
    if state is None:
        return None
    instant, _ = checkpoint_instant(state, spec.session_calendar, at, spec.event_phase)
    return instant


def state_fingerprint(position, spec, built_at: datetime, at: Optional[datetime] = None) -> str:
    """Fingerprint of the position's history as the build at ``built_at`` knew it.

    The position's fixings in ``spec.fixings`` timestamped at or before ``built_at`` (sorted), and the lifecycle
    state's ``lifecycle_state_fingerprint`` when its checkpoint instant -- read at ``at`` (the update instant;
    ``built_at`` when omitted) -- is at or before ``built_at``; a later checkpoint gives the marker
    ``AFTER_BUILD`` (spec A4), so fixings and checkpoints added after the build never read as amendments.

    Raises:
        ValidationError: the checkpoint is placed after ``at`` or cannot be placed (``checkpoint_instant_of``).
    """
    from quantark.intraday.context import value_tree
    from quantark.intraday.provisional import lifecycle_state_fingerprint
    from quantark.intraday.timestamp import require_aware, to_utc

    cutoff = to_utc(require_aware(built_at, "built_at"))
    fixings = (spec.fixings or {}).get(str(position.position_id), ())
    known = tuple(sorted((to_utc(f.timestamp).isoformat(), float(f.value)) for f in fixings
                         if to_utc(f.timestamp) <= cutoff))
    state = getattr(position, "lifecycle_state", None)
    if state is None:
        lifecycle = None
    else:
        instant = checkpoint_instant_of(position, spec, built_at if at is None else at)
        if instant is not None and to_utc(instant) > cutoff:
            lifecycle = AFTER_BUILD
        else:
            lifecycle = lifecycle_state_fingerprint(state)
    return _digest(value_tree((("fixings", known), ("lifecycle", lifecycle))))


def spec_fingerprint(spec) -> str:
    """Fingerprint of the build spec without its fixings (which are per-position state).

    Covers the fields provenance does not record (``pde_params``, ``shared_mesh_points``) with the rest.
    """
    from quantark.intraday.context import value_tree

    return _digest(value_tree(dataclasses.replace(spec, fixings=None)))


def is_provisional(product, spec, built_at: datetime) -> bool:
    """True when the product's strike fixing -- the session close of its ``initial_date`` -- is after ``built_at``.

    A same-day note built before its strike close (a pre-open build on the strike day included) carries
    provisional terms (spec O6, A8). A product without ``initial_date`` is never provisional. An
    ``initial_date`` that is not a trading day strikes at the next trading day's close.
    """
    from quantark.intraday.timestamp import require_aware, to_utc

    initial = getattr(product, "initial_date", None)
    if initial is None:
        return False
    day = initial.date() if isinstance(initial, datetime) else initial
    if not isinstance(day, date):
        raise ValidationError(f"initial_date must be a date or datetime, got {type(initial).__name__}")
    cal = spec.session_calendar
    if not cal.is_trading_day(day):
        day = cal.next_trading_day(day)
    return to_utc(cal.close_at(day)) > to_utc(require_aware(built_at, "built_at"))
