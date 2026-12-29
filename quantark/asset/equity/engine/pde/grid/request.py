"""Declarative grid geometry — the ONLY product/market input the builders see.

``GridRequest`` is pure geometry (hashable, cacheable, freezable across bumps);
``MarketSnapshot`` is the minimal market state the spatial builder consumes.
Everything event-semantic (transforms, payoffs) lives in ``events.EventSchedule``,
built per solve — never here.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Tuple

from quantark.util.exceptions import ValidationError
from quantark.util.numerical import merge_time_nodes, same_instant


def _dedup_sorted_interior(times, tau: float) -> Tuple[float, ...]:
    """Sorted event times strictly inside (0, tau), one per instant (contract clock, D1/D2).

    Endpoint events are structurally excluded: t=0 semantics belong to the
    ``valuation_readout`` stage and t=tau to the ``terminal`` stage (spec §4.2).
    The 0 side is EXACT: only t == 0.0 is the valuation instant, so a lone event
    a millisecond ahead is a positive event (review 2026-09-21 R1). The tau side
    is the shared rule: a time ``same_instant`` as tau IS tau. Interior times
    closer than ``Tolerance.ZERO`` are one instant, the LAST of their run
    (``merge_time_nodes``).
    """
    values = [float(t) for t in times]
    for t in values:
        if t <= 0.0 or t >= tau or same_instant(t, tau):
            raise ValidationError(
                f"event_times must lie strictly inside (0, {tau}); got {t} "
                "(endpoint events belong to the terminal/valuation_readout stages)"
            )
    return tuple(float(t) for t in merge_time_nodes(values))


def _require_positive_int(name: str, value) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValidationError(f"{name} must be a positive int, got {value!r}")


@dataclass(frozen=True)
class MarketSnapshot:
    """Minimal market state consumed by the spatial builder (spec §4.2)."""

    spot: float
    sigma_ref: float
    r_ref: float
    q_ref: float
    #: The pricing environment's business days per year (spec 3A §5.5).
    bus_days_in_year: int

    def __post_init__(self):
        _require_positive_int("bus_days_in_year", self.bus_days_in_year)
        if self.spot <= 0.0:
            raise ValidationError(f"spot must be positive, got {self.spot}")
        if self.sigma_ref <= 0.0:
            raise ValidationError(
                f"sigma_ref must be positive, got {self.sigma_ref}"
            )


@dataclass(frozen=True)
class TimeRefinement:
    """Intervals of the time grid split in two at their midpoint (spec 3A §5.3, decision 5).

    ``terminal_intervals``: the first intervals below the terminal node; ``event_intervals``: the
    first intervals below every ``event_times`` node (backward time). Zero means no refinement.
    """

    terminal_intervals: int = 0
    event_intervals: int = 0

    def __post_init__(self):
        for name in ("terminal_intervals", "event_intervals"):
            v = getattr(self, name)
            if isinstance(v, bool) or not isinstance(v, int) or v < 0:
                raise ValidationError(f"TimeRefinement.{name} must be a non-negative int, got {v!r}")

    @property
    def is_zero(self) -> bool:
        return self.terminal_intervals == 0 and self.event_intervals == 0


@dataclass(frozen=True)
class GridRequest:
    """Frozen geometry declaration for one product (spec §4.2).

    Attributes:
        tau: Time to maturity in years (> 0).
        bound_anchors: Centers of the ±h auto-bounds envelope (spot, strike).
        critical_prices: Concentration targets (barriers, strike, spot).
        hard_lower: Absorbing lower domain edge (continuous KO/touch), or None.
        hard_upper: Absorbing upper domain edge, or None.
        event_times: ALL interior event-bearing dates (KO, coupon, discrete KI)
            — each becomes an exact grid node, indexed and damped.
        extra_times: Additional interior times that must be exact grid
            nodes but carry NO event and NO damping (a life-surface readout
            along a path).  One ``same_instant`` as an event time is
            dropped: the event's node serves it.
        refinement: the intervals the stepper's damping form splits in two
            (spec 3A §5.3). Part of the request so every cache and artefact
            key that hashes the request separates the damping forms
            (decision 6).
        day_count: the pricing environment's business days per year: the grid
            day of the ``steps_per_day`` density (spec 3A §5.5). Read from
            0.8.0 (flip a); carried and compared before that.
        enclosed_prices: prices the auto-bounds always reach past by the
            critical-price margin, inside the reachability envelope or not:
            the premise of an edge row (the DCN's lower Dirichlet row is a
            certain knock-in at the next date, so its lower edge must sit
            below the knock-in barrier). A price already within reach adds
            nothing, so a route whose barriers are reachable binds the mesh it
            bound before the field existed. Omitted from value identities while
            empty.
        reach_prices: prices the auto-bounds extend to when they fall short: how far the model's own diffusion can
            carry the spot (the local-vol routes; the vol quote alone sizes the envelope). It only widens a grid
            being built: a frozen layout is not checked against it, explicit ``GridConfig.bounds`` and hard bounds
            win. Omitted from value identities while empty.
        min_points: spatial resolution requested for a preset grid, capped by max_points.
        min_steps_per_day: time resolution requested on the density basis within max_steps.
    """

    tau: float
    bound_anchors: Tuple[float, ...]
    critical_prices: Tuple[float, ...]
    hard_lower: Optional[float]
    hard_upper: Optional[float]
    event_times: Tuple[float, ...]
    extra_times: Tuple[float, ...] = ()
    refinement: TimeRefinement = field(default=TimeRefinement(), kw_only=True)
    day_count: int = field(kw_only=True)
    enclosed_prices: Tuple[float, ...] = field(default=(), kw_only=True, metadata={"identity": "omit_if_default"})
    reach_prices: Tuple[float, ...] = field(default=(), kw_only=True, metadata={"identity": "omit_if_default"})
    min_points: int = field(default=0, kw_only=True, metadata={"identity": "omit_if_default"})
    min_steps_per_day: int = field(default=0, kw_only=True, metadata={"identity": "omit_if_default"})

    def __post_init__(self):
        _require_positive_int("day_count", self.day_count)
        for name in ("min_points", "min_steps_per_day"):
            if getattr(self, name) != 0:
                _require_positive_int(name, getattr(self, name))
        if self.tau <= 0.0:
            raise ValidationError(f"tau must be positive, got {self.tau}")
        for name in ("bound_anchors", "critical_prices", "enclosed_prices", "reach_prices"):
            vals = tuple(float(p) for p in getattr(self, name))
            if any(p <= 0.0 for p in vals):
                raise ValidationError(f"{name} must be positive, got {vals}")
            object.__setattr__(self, name, vals)
        if not self.bound_anchors:
            raise ValidationError(
                "bound_anchors must contain at least one price (spot)"
            )
        for side in ("hard_lower", "hard_upper"):
            v = getattr(self, side)
            if v is not None:
                v = float(v)
                if v <= 0.0:
                    raise ValidationError(f"{side} must be positive, got {v}")
                object.__setattr__(self, side, v)
        if (
            self.hard_lower is not None
            and self.hard_upper is not None
            and self.hard_lower >= self.hard_upper
        ):
            raise ValidationError(
                f"hard_lower ({self.hard_lower}) must be < "
                f"hard_upper ({self.hard_upper})"
            )
        events = _dedup_sorted_interior(self.event_times, self.tau)
        object.__setattr__(self, "event_times", events)
        extras = _dedup_sorted_interior(self.extra_times, self.tau)
        object.__setattr__(
            self, "extra_times",
            tuple(t for t in extras if not any(same_instant(t, e) for e in events)),
        )
