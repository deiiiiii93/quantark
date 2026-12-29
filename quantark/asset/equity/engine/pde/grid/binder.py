"""GridBinder — the engine-owned layout constructor and cache (spec §4.2).

One binder per engine instance. ``bind`` memoizes layouts in a bounded LRU
keyed by ``(request, market, config_key)`` — layouts are deterministic pure
data, so cache hits return the SAME object (observable via ``is``; layout
classes are eq=False by design). ``bind_shared`` builds one spatial layout
for a same-underlying book; ``rebind_time`` supports calendar (theta) bumps
by rebuilding only the time layout while the spatial layout is retained by
identity.
"""

from __future__ import annotations

import functools
from collections import OrderedDict
from dataclasses import dataclass
from typing import List, Optional, Sequence

from quantark.asset.equity.engine.pde.grid.config import (
    GridConfig,
    resolve_config,
)
from quantark.asset.equity.engine.pde.grid.request import GridRequest, MarketSnapshot
from quantark.asset.equity.engine.pde.grid.space import (
    SpatialLayout,
    _anchor_envelopes,
    build_space,
    build_space_transport_sized,
)
from quantark.asset.equity.engine.pde.grid.time import TimeLayout, build_time
from quantark.util.exceptions import NumericalError, PricingError, ValidationError
from quantark.util.numerical import is_close


@dataclass(frozen=True, eq=False)
class Layout:
    """A bound grid: spatial + time + provenance; compared by identity."""

    spatial: SpatialLayout
    time: TimeLayout
    request: GridRequest
    config_key: tuple

    @functools.cached_property
    def fingerprint(self) -> str:
        """The DELIVERED layout's identity (spec 2 decision 17): what the march consumes.

        Frozen, rebound or fresh, two layouts with this fingerprint march on the
        same x, dx, t, dt and node classes; the request that asked for a layout
        does not say what was delivered.
        """
        from quantark.asset.equity.engine.pde.core.identity import layout_fingerprint

        return layout_fingerprint(self)


def validate_external_layout(
    layout: Layout, fresh_request: GridRequest, market: MarketSnapshot
) -> None:
    """Validate an externally supplied layout against a fresh request (§4.6).

    Alignment-critical fields must match exactly (a layout from another
    product or schedule cannot silently misprice); spot and interior critical
    prices must sit strictly inside the frozen domain, with an ``is_close``
    exemption for prices that ARE a hard edge; concentration drift
    (critical_prices / bound_anchors moved under a bump) is allowed.
    """
    old = layout.request
    # extra_times too: a price layout lacks a life surface's readout nodes
    # (spec 2 §5.2 step 5), so it must not be reused for that request.
    for field in ("tau", "event_times", "extra_times", "refinement", "day_count", "hard_lower", "hard_upper"):
        if getattr(old, field) != getattr(fresh_request, field):
            raise ValidationError(
                f"external layout mismatch on {field}: layout has "
                f"{getattr(old, field)}, product requires "
                f"{getattr(fresh_request, field)}"
            )
    lo, hi = layout.spatial.bounds

    def _covered(price: float, label: str) -> None:
        if (fresh_request.hard_lower is not None and is_close(price, lo)) or (
            fresh_request.hard_upper is not None and is_close(price, hi)
        ):
            return  # the price IS the domain edge (continuous barrier)
        if not (lo < price < hi):
            raise NumericalError(
                f"frozen layout does not cover {label} {price} "
                f"(domain [{lo}, {hi}]); rebuild at base market"
            )

    _covered(market.spot, "spot")
    for p in fresh_request.enclosed_prices:
        _covered(p, "enclosed price")       # an edge row's premise: never exempt, reachable or not
    inactive_old = set(layout.spatial.ignored_critical_prices)
    for p in fresh_request.critical_prices:
        if p in inactive_old:
            # The base layout deliberately ignored this unchanged,
            # out-of-reach marker.  A new or moved critical still goes through
            # the strict coverage check below.
            continue
        _covered(p, "critical price")


def resolve_bound_layout(
    binder: "GridBinder",
    frozen: Optional[Layout],
    request: GridRequest,
    market: MarketSnapshot,
) -> Layout:
    """The layout for a solve: frozen (bump clone) > time-rebind > bind (§4.8).

    An alignment-identical request reuses the frozen layout by identity
    (coverage validated). A changed schedule/tau (calendar roll) rebinds the
    time layout on the SAME spatial object — but only when the hard bounds
    are unchanged: hard bounds ARE the absorbing domain edges, so a frozen
    spatial layout built for different barriers would silently apply the
    wrong boundary. That case fails closed instead.
    """
    if frozen is None:
        return binder.bind(request, market)
    fr = frozen.request
    if request.hard_lower != fr.hard_lower or request.hard_upper != fr.hard_upper:
        raise PricingError(
            "frozen bump layout was built for hard bounds "
            f"({fr.hard_lower}, {fr.hard_upper}) but this solve requires "
            f"({request.hard_lower}, {request.hard_upper}); a bump context "
            "cannot be reused across products with different absorbing "
            "barriers — create a new bump context for this product"
        )
    if request.refinement != fr.refinement:
        raise PricingError(
            f"frozen bump layout was built refined {fr.refinement} but this solve's stepper asks for "
            f"{request.refinement}; a bump context cannot change the damping form (spec 3A §5.3)")
    if request.day_count != fr.day_count:
        raise PricingError(
            f"frozen bump layout was built on a {fr.day_count}-day year but this solve's environment "
            f"has {request.day_count}; a bump context cannot change the grid day (spec 3A §5.5)")
    if (
        request.tau == fr.tau
        and request.event_times == fr.event_times
        and request.extra_times == fr.extra_times
    ):
        validate_external_layout(frozen, request, market)
        return frozen
    rebound = binder.rebind_time(frozen, request)
    validate_external_layout(rebound, request, market)
    return rebound


def union_request(requests: Sequence[GridRequest]) -> GridRequest:
    """The union geometry ``bind_shared`` meshes: the longest tau, every bound anchor, critical and
    enclosed price of ``requests``, no hard bound and no event (the members keep their own time
    layouts).

    The caller validates ``requests`` (``bind_shared`` refuses hard bounds and mixed day counts).
    """
    return GridRequest(
        tau=max(r.tau for r in requests),
        bound_anchors=tuple(
            sorted({a for r in requests for a in r.bound_anchors})
        ),
        critical_prices=tuple(
            sorted({p for r in requests for p in r.critical_prices})
        ),
        hard_lower=None,
        hard_upper=None,
        event_times=(),
        day_count=requests[0].day_count,
        enclosed_prices=tuple(sorted({p for r in requests for p in r.enclosed_prices})),
        reach_prices=tuple(sorted({p for r in requests for p in r.reach_prices})),
        min_points=max(request.min_points for request in requests),
    )


def widest_market(
    requests: Sequence[GridRequest],
    markets: Sequence[MarketSnapshot],
    config: GridConfig,
) -> MarketSnapshot:
    """The snapshot, among the members' ``markets``, whose reach envelope over the union geometry
    (``union_request(requests)``, at its tau) is widest; the first on a tie.

    The envelope half-width grows with tau, so under one ``config.num_std`` the union domain built
    on this snapshot reaches at least as far as every member's own auto-bounds (its own snapshot at
    its own, shorter or equal, tau; its anchors and reachable critical prices are in the union's).
    That containment holds under THIS ``config``'s ``num_std`` and bounds settings (the chosen
    member's): a member whose own config sets a wider ``num_std`` or explicit bounds is not covered.
    The members must share one spot and one business-day year: one spatial mesh is one underlying
    on one grid day.

    Raises:
        ValidationError: no market, a count that differs from ``requests``, mixed spots or mixed
            business days per year.
    """
    if not markets or len(markets) != len(requests):
        raise ValidationError(
            f"widest_market requires one market per request, got {len(markets)} for {len(requests)}")
    spot, days = markets[0].spot, markets[0].bus_days_in_year
    for k, m in enumerate(markets):
        if not is_close(m.spot, spot):
            raise ValidationError(f"widest_market: market {k} has spot {m.spot}, market 0 has {spot}")
        if m.bus_days_in_year != days:
            raise ValidationError(
                f"widest_market: market {k} has {m.bus_days_in_year} business days per year, market 0 has {days}")
    union = union_request(requests)
    best, best_width = markets[0], None
    for m in markets:
        x_lo, x_hi, _, _ = _anchor_envelopes(union, m, config, union.tau)
        width = x_hi - x_lo
        if best_width is None or width > best_width:
            best, best_width = m, width
    return best


@functools.lru_cache(maxsize=32)
def _geometry(request, market, config, transport_sizing):
    """Reuse only immutable geometry across solvers. No products, operators, event tables or prices."""
    builder = build_space_transport_sized if transport_sizing else build_space
    return builder(request, market, config), build_time(request, config)


class GridBinder:
    """Engine-owned constructor + LRU cache for grid layouts."""

    def __init__(
        self,
        accuracy: str,
        override: Optional[GridConfig],
        *,
        cache_enabled: bool = True,
        cache_max_entries: int = 128,
        transport_sizing: Optional[bool] = None,
    ):
        """``transport_sizing``: whether the point count is the preset's, which the transport rule may
        raise (``build_space_transport_sized``). ``None`` derives it: the preset owns ``points`` unless
        the override sets it. A binder built from an already-resolved config (a shared book) passes the
        members' ownership explicitly."""
        self.config = resolve_config(accuracy, override)
        self.transport_sizing = (
            (override is None or override.points is None) if transport_sizing is None else bool(transport_sizing)
        )
        self._cache_enabled = bool(cache_enabled)
        self._cache_max = int(cache_max_entries)
        self._cache: "OrderedDict[tuple, Layout]" = OrderedDict()

    # -- construction -----------------------------------------------------

    def bind(self, request: GridRequest, market: MarketSnapshot) -> Layout:
        key = (request, market, self.config.key)
        if self._cache_enabled:
            hit = self._cache.get(key)
            if hit is not None:
                self._cache.move_to_end(key)
                return hit
        self._validate_bounds_composition(request)
        if self._cache_enabled and type(self) is GridBinder and request.tau >= 2.0:
            spatial, time = _geometry(request, market, self.config, self.transport_sizing)
        else:
            spatial = self._build_space(request, market)
            time = build_time(request, self.config)
        layout = Layout(
            spatial=spatial, time=time, request=request, config_key=self.config.key
        )
        if self._cache_enabled:
            self._cache[key] = layout
            if len(self._cache) > self._cache_max:
                self._cache.popitem(last=False)
        return layout

    def bind_shared(
        self, requests: Sequence[GridRequest], market: MarketSnapshot
    ) -> List[Layout]:
        """One spatial layout for a same-underlying book (spec §4.2)."""
        if not requests:
            raise ValidationError("bind_shared requires at least one request")
        for r in requests:
            if r.hard_lower is not None or r.hard_upper is not None:
                raise ValidationError(
                    "bind_shared cannot include hard-bounded (continuous "
                    "barrier) products; bind them privately"
                )
        day_counts = sorted({r.day_count for r in requests})
        if len(day_counts) != 1:
            raise ValidationError(
                f"bind_shared requires one day_count across its requests, got {day_counts}")
        spatial = self._build_space(union_request(requests), market)
        time_by_request: dict = {}
        layouts = []
        for r in requests:
            tl = time_by_request.get(r)
            if tl is None:
                tl = build_time(r, self.config)
                time_by_request[r] = tl
            layouts.append(
                Layout(
                    spatial=spatial,
                    time=tl,
                    request=r,
                    config_key=self.config.key,
                )
            )
        return layouts

    @property
    def key(self) -> tuple:
        """What this binder delivers for a (request, market): the resolved config and whether the transport
        rule may resize it. Two binders with one ``config.key`` deliver different layouts when only one sizes by
        transport, so a key shared across engines (a session's grid artefact) must use this, not ``config.key``."""
        return self.config.key + (self.transport_sizing,)

    def _build_space(self, request: GridRequest, market: MarketSnapshot) -> SpatialLayout:
        if self.transport_sizing:
            return build_space_transport_sized(request, market, self.config)
        return build_space(request, market, self.config)

    def rebind_time(self, layout: Layout, new_request: GridRequest) -> Layout:
        """Calendar-roll rebuild: new time layout, spatial kept by identity."""
        return Layout(
            spatial=layout.spatial,
            time=build_time(new_request, self.config),
            request=new_request,
            config_key=layout.config_key,
        )

    # -- validation -------------------------------------------------------

    def _validate_bounds_composition(self, request: GridRequest) -> None:
        cfg_lo, cfg_hi = self.config.bounds
        if cfg_lo is not None and request.hard_lower is not None:
            raise ValidationError(
                "GridConfig.bounds lower side conflicts with the product's "
                f"hard_lower ({request.hard_lower}); hard bounds are the "
                "domain edge and cannot be overridden"
            )
        if cfg_hi is not None and request.hard_upper is not None:
            raise ValidationError(
                "GridConfig.bounds upper side conflicts with the product's "
                f"hard_upper ({request.hard_upper}); hard bounds are the "
                "domain edge and cannot be overridden"
            )
        lo = request.hard_lower if request.hard_lower is not None else cfg_lo
        hi = request.hard_upper if request.hard_upper is not None else cfg_hi
        anchors = request.bound_anchors
        if lo is not None and all(a <= lo for a in anchors):
            raise PricingError(
                f"domain lower bound {lo} excludes every bound anchor {anchors}"
            )
        if hi is not None and all(a >= hi for a in anchors):
            raise PricingError(
                f"domain upper bound {hi} excludes every bound anchor {anchors}"
            )
