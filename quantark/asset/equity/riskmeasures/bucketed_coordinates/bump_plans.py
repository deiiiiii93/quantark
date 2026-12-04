"""What VOL_TENOR_VEGA and CARRY_RHOQ bump: the bump plans of spec 0.19.0 C7 / D10 / A6 / A9 / D11.

A plan is the market the base leg prices on plus one slot per reported point, each slot holding the up and the down
market (built up front, so a refusal is raised before any repricing). Markets are only ever produced by params
operations (``with_knots``, ``pillar_bumped``, ``forward_bucket_bumped``, ``with_node_values``, ``with_inner``);
which family member a market is comes from the params predicates (spec A15), never a class test here.

``BucketedBumpShape.PILLAR`` (A6):

* native pillars, no explicit buckets -- term vol / dividend curve nodes (today's node path, bitwise), carry-curve
  nodes (``B_i - h T_i``, the input-space bump of ``carry_curve_buckets``), grid maturity rows; only CALIBRATED
  nodes are bumped; the base leg is the market itself;
* a flat market, a ``None`` dividend, or explicit ``tenor_buckets`` -- the bucket END tenors become the pillars
  (``with_knots``: curve-preserving knot insertion) and the base and the bumped legs price on that pillar form
  (D10). On a market with its own pillars a bucket ``(start, end]`` bumps its end knot and every pre-existing
  pillar inside it (explicit buckets partition the pillars); pillars beyond the last bucket end stay unbumped. A single pillar is the flat market itself (a one-node curve: its pillar bump is its node value + h).
  A grid inserts no rows (insertion is not curve-preserving across strikes): explicit bucket ends must be grid
  maturities.

``BucketedBumpShape.FORWARD_BUCKET`` (A9 / D11): knots at every bucket edge (a flat market also at the product
maturity, with a flat-forward long end) priced on both legs; each bucket's forward raised by the bump; refused for a
scheme not linear in the cumulative (the params operation's own ``ValidationError``) and for a grid.

A trading-clock wrapper is bumped through its inner on the inner's axis (pillars / edges mapped by the wrapper's
time map, as ``_edge_to_calendar`` always did for the dividend) and re-wrapped with ``with_inner``; native-pillar
points under a wrapper are labelled on the inner axis (see ``_native_slots``). A smile model
surface (SABR, SVI, Vanna-Volga, the sticky view) or any other surface without a pillar form refuses VOL_TENOR_VEGA
naming MARKET_IV_VEGA (no implied-vol window invention).
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any, Callable, List, Optional, Sequence, Tuple

import numpy as np

from quantark.asset.equity.riskmeasures.bucketed_greeks import BucketedBumpShape, TenorBucket
from quantark.param.carry.carry_curve import is_carry_curve, is_flat_carry_yield
from quantark.param.carry.composites import is_dividend_curve
from quantark.param.carry.dividend import is_flat_dividend_yield
from quantark.param.curve.interpolation import CurveInterpolation
from quantark.param.extrapolation import CarryExtrapolation, VolExtrapolation
from quantark.param.vol.vol_surface import is_flat_vol_surface, is_grid_vol_surface, is_term_vol_surface
from quantark.util.exceptions import ValidationError

_PILLAR_MATCH_ATOL = 1e-12


@dataclass(frozen=True)
class BumpSlot:
    """One reported point: its name suffix, its up / down markets and its point fields."""

    label: str
    up: Any
    down: Any
    maturity: Optional[float] = None
    bucket: Optional[TenorBucket] = None
    extrapolated_tail: Optional[bool] = None


@dataclass(frozen=True)
class BumpPlan:
    """The market the base leg prices on and the slots to bump.

    ``native``: the market's own pillars (node-path point semantics, the base is the market itself);
    otherwise the plan is a D10 / A9 conversion (or a grid's own rows at explicit bucket ends) and the points follow
    the requested difference mode. ``assign`` puts a plan market into an environment field.
    """

    base: Any
    slots: Tuple[BumpSlot, ...]
    source: str
    native: bool
    roles_inferred: Optional[bool] = None
    rebuild_rule: Optional[str] = None
    assign: Callable[[Any, Any], None] = field(default=None, compare=False)  # type: ignore[assignment]

    def wrapped(self, wrap: Callable[[Any], Any]) -> "BumpPlan":
        """Every market of the plan passed through ``wrap`` (a clock wrapper's ``with_inner``)."""
        return replace(self, base=wrap(self.base),
                       slots=tuple(replace(s, up=wrap(s.up), down=wrap(s.down)) for s in self.slots))


# ----------------------------------------------------------------------------------------------- shared


def bucket_label(bucket) -> str:
    return f"{bucket.label} ({bucket.start:.3g}-{bucket.end:.3g}y)"


def _bucket_ends(buckets: Sequence[TenorBucket]) -> List[float]:
    ends = [float(b.end) for b in buckets]
    if len(set(ends)) != len(ends):
        raise ValidationError(
            f"two tenor buckets have the same end: under PILLAR each bucket end is one pillar (ends {ends})"
        )
    return ends


def _bucket_edges(buckets: Sequence[TenorBucket], extra: Sequence[float] = ()) -> List[float]:
    edges = {float(b.end) for b in buckets} | {float(b.start) for b in buckets if b.start > 0.0}
    edges.update(float(x) for x in extra)
    return sorted(edges)


def _identity(t: float) -> float:
    return float(t)


def _edge_to_calendar(time_map, edge: float) -> float:
    """A window edge on the trading axis, in calendar time. The wrapper refuses every read past the map's last
    knot, so an edge beyond it is never compared with a read: it is placed past the last calendar knot by the same
    distance (order kept) and every reading of the bumped curve is exact."""
    u_max = float(time_map.u_knots[-1])
    edge = float(edge)
    if edge <= u_max:
        return float(time_map.to_calendar(edge))
    return float(time_map.to_calendar(u_max)) + (edge - u_max)


def _set_field(name: str) -> Callable[[Any, Any], None]:
    def assign(env, market) -> None:
        setattr(env, name, market)

    return assign


def _native_slots(market, pillars: Sequence[float], h: float, bump: Callable[[float, float], Any]):
    """CALIBRATED native pillars (node roles as the node path reads them) and their roles info.

    The point label (``node_<t>y``) and ``maturity`` are the market's own pillar times. Under a trading-clock wrapper
    that is the INNER axis (trading time for ``TradingClockVolSurface``, calendar time for the calendar-quoted
    wrappers), not the environment's: the wrappers expose no exact inverse map in general (``BusinessTimeMap``'s
    ``to_calendar`` is deliberately not the pointwise inverse of ``to_trading``), so the pillars are reported as
    stored rather than through an approximate mapping. Converted (bucket-end) points are on the environment axis.
    """
    from quantark.param.node_roles import NodeRole, resolve_node_roles

    info = resolve_node_roles(
        list(pillars), getattr(market, "node_roles", None), getattr(market, "last_observable_tenor", None)
    )
    slots = []
    for tenor, role in zip(pillars, info.roles):
        if role is not NodeRole.CALIBRATED:
            continue
        slots.append(BumpSlot(label=f"node_{tenor:g}y", up=bump(tenor, +h), down=bump(tenor, -h),
                              maturity=float(tenor), extrapolated_tail=bool(tenor > info.last_observable_tenor)))
    return tuple(slots), info.roles_inferred


def _same_pillar(a: float, b: float) -> bool:
    """The pillar-match rule of the params pillar operations (``pillar_bumped`` / ``with_knots``: atol 1e-12)."""
    return bool(np.isclose(a, b, rtol=0.0, atol=_PILLAR_MATCH_ATOL))


def _in_bucket(t: float, lo: float, hi: float) -> bool:
    """Whether pillar ``t`` belongs to the bucket ``(lo, hi]`` (inner axis). A pillar matching an edge within the
    pillar tolerance belongs to the bucket whose END that edge is (``pillar_bumped(end)`` finds it), so it is in
    ``(lo, hi]`` when it matches ``hi`` and never when it matches ``lo > 0``: every pillar lands in one bucket."""
    if _same_pillar(t, hi):
        return True
    if lo > 0.0 and _same_pillar(t, lo):
        return False
    return lo < t <= hi


def _pillar_slots(buckets, to_inner, h: float, bump: Callable[[float, float], Any], base=None,
                  existing: Sequence[float] = ()):
    """One slot per bucket ``(start, end]``, named by its end (env axis).

    Without ``existing`` pillars (a flat market's pillar form) the slot bumps the end pillar (``bump``). With them
    (a term / dividend / carry curve, a grid's maturity rows -- on the market's own axis) the slot bumps the end
    knot AND every pre-existing pillar ``t`` with ``start < t <= end``, each by the same additive ``h`` in the
    class's pillar space (``pillar_bumped``, as the native node path): explicit buckets partition the pillars, so
    the bucket greeks sum to the parallel greek to first order (AC8). Pillars beyond the last bucket end (and before
    the first bucket's start) are never bumped.
    """
    pillars = [float(t) for t in existing]

    def legs(b) -> Tuple[Any, Any]:
        lo = 0.0 if float(b.start) == 0.0 else to_inner(b.start)
        hi = to_inner(b.end)
        if not pillars:
            return bump(hi, +h), bump(hi, -h)
        # the end knot (matched within tolerance by pillar_bumped) + the interior pillars, by one membership rule
        tenors = [hi] + [t for t in pillars if _in_bucket(t, lo, hi) and not _same_pillar(t, hi)]
        up, down = base, base
        for t in tenors:
            up, down = up.pillar_bumped(t, +h), down.pillar_bumped(t, -h)
        return up, down

    slots = []
    for b in buckets:
        up, down = legs(b)
        slots.append(BumpSlot(label=f"node_{float(b.end):g}y", up=up, down=down, maturity=float(b.end), bucket=b))
    return tuple(slots)


def _forward_slots(buckets, to_inner, h: float, bump: Callable[[float, float, float], Any]):
    def inner(x: float) -> float:
        return 0.0 if float(x) == 0.0 else to_inner(x)

    return tuple(
        BumpSlot(label=b.label, up=bump(inner(b.start), inner(b.end), +h),
                 down=bump(inner(b.start), inner(b.end), -h), bucket=b)
        for b in buckets
    )


# ----------------------------------------------------------------------------------------------- vol


def _no_vol_pillar_form(surface) -> ValidationError:
    return ValidationError(
        f"VOL_TENOR_VEGA bumps pillars (flat, term, grid, or a trading-clock wrapper of one); "
        f"{type(surface).__name__} has no pillar form -- a smile model surface's vega is MARKET_IV_VEGA "
        "(no implied-vol window step is invented)"
    )


def _vol_edge_to_inner(surface, edge: float) -> float:
    if getattr(surface, "requires_business_days", False):   # the inner is calendar-quoted on the trading axis
        return _edge_to_calendar(surface.time_map, edge)
    return float(surface.to_inner_time(float(edge)))


def vol_plan(surface, shape: BucketedBumpShape, buckets: Sequence[TenorBucket], explicit: bool, maturity: float,
             h: float) -> BumpPlan:
    """The VOL_TENOR_VEGA plan for ``surface`` (see the module docstring)."""
    from quantark.priceenv.clock_validation import is_clock_wrapped

    if is_clock_wrapped(surface):
        plan = _vol_core(surface.inner, shape, buckets, explicit, maturity, h,
                         lambda t: _vol_edge_to_inner(surface, t), wrapped=True)
        return plan.wrapped(surface.with_inner)
    return _vol_core(surface, shape, buckets, explicit, maturity, h, _identity, wrapped=False)


def _vol_core(s, shape, buckets, explicit, maturity, h, to_inner, wrapped: bool) -> BumpPlan:
    flat, term, grid = is_flat_vol_surface(s), is_term_vol_surface(s), is_grid_vol_surface(s)
    if not (flat or term or grid):
        raise _no_vol_pillar_form(s)
    if getattr(s, "iv_scale", 1.0) != 1.0:
        raise ValidationError(
            f"VOL_TENOR_VEGA on a scaled surface (iv_scale={s.iv_scale}): a pillar bump would be scaled with it; "
            "bump the unscaled market"
        )
    assign = _set_field("vol_surface")
    if shape is BucketedBumpShape.FORWARD_BUCKET:
        return _vol_forward(s, flat, term, buckets, maturity, h, to_inner, assign)

    if not explicit and (term or grid):
        pillars = list(s.times) if term else list(s.maturities)
        slots, inferred = _native_slots(s, pillars, h, s.pillar_bumped)
        if term:
            source, rule = "node_aligned_term_vol_bump", "node vol bump, total variance rebuilt by term interpolation"
        else:
            source, rule = "node_aligned_grid_row_bump", "maturity row bump (every strike), total variance " \
                                                         "interpolated across maturities"
        return BumpPlan(base=s, slots=slots, source=source, native=True, roles_inferred=inferred,
                        rebuild_rule=rule, assign=assign)

    ends = [to_inner(t) for t in _bucket_ends(buckets)]
    if grid:
        mats = np.asarray(s.maturities, dtype=float)
        missing = [t for t in ends if not np.any(np.isclose(mats, t, rtol=0.0, atol=_PILLAR_MATCH_ATOL))]
        if missing:
            raise ValidationError(
                f"explicit tenor buckets on a GridVolSurface must end at grid maturities {list(s.maturities)}; "
                f"{missing} is not one (inserting a maturity row is not curve-preserving across strikes)"
            )
        base, bump = s, s.pillar_bumped
    elif flat and len(ends) == 1:
        base = s

        def bump(_tenor: float, x: float):
            return s.with_node_values([s.node_values[0] + x])
    else:
        base = s.with_knots(ends)
        bump = base.pillar_bumped
    existing = () if flat else (list(s.times) if term else list(s.maturities))
    return BumpPlan(base=base, slots=_pillar_slots(buckets, to_inner, h, bump, base, existing), source="pillar_bump",
                    native=False, rebuild_rule="bucket-end pillar vol bump on the pillar form (D10); every "
                    "pre-existing pillar inside the bucket bumped with it", assign=assign)


def _vol_forward(s, flat, term, buckets, maturity, h, to_inner, assign) -> BumpPlan:
    if not term and not flat:
        raise ValidationError("FORWARD_BUCKET vega needs a cumulative-linear term form; a GridVolSurface has no "
                              "forward-bucket bump (spec D11): request PILLAR")
    if getattr(s, "iv_shift", 0.0) != 0.0:
        raise ValidationError("FORWARD_BUCKET vega needs the pillar form; an adjusted (iv_shift) surface has none")
    knots = [to_inner(t) for t in _bucket_edges(buckets, extra=(maturity,) if flat else ())]
    if flat and len(knots) == 1:
        base = s

        def bump(_start: float, _end: float, x: float):
            return s.with_node_values([s.node_values[0] + x])
    else:
        base = (s.with_knots(knots, extrapolation=VolExtrapolation.FLAT_FORWARD_VOL) if flat
                else s.with_knots(knots))
        bump = base.forward_bucket_bumped
    return BumpPlan(base=base, slots=_forward_slots(buckets, to_inner, h, bump), source="forward_bucket_bump",
                    native=False, rebuild_rule="forward vol over the bucket raised (A9)", assign=assign)


# ----------------------------------------------------------------------------------------------- carry


def _no_carry_pillar_form(div) -> ValidationError:
    return ValidationError(
        f"CARRY_RHOQ bumps pillars (flat dividend / carry, dividend curve, carry curve, or a trading-clock wrapper "
        f"of one); {type(div).__name__} has no pillar form"
    )


def carry_plan(pricing_env, shape: BucketedBumpShape, buckets: Sequence[TenorBucket], explicit: bool,
               maturity: float, h: float, div=None) -> BumpPlan:
    """The CARRY_RHOQ plan for ``div`` (default: the environment's ``div_yield``; see the module docstring).

    ``None`` is the zero dividend ``FlatDividendYield(0.0)``: a created curve, placed per the environment's
    declaration (``place_created_cash_curve``: on a ``BUSINESS_DAYS`` environment declaring it ``CALENDAR_YEAR``
    it is wrapped on the environment's map, whose edges are mapped as for a wrapped dividend)."""
    from quantark.param.carry import FlatDividendYield
    from quantark.priceenv.clock_validation import declared_time_map, is_clock_wrapped, place_created_cash_curve

    if div is None:
        div = pricing_env.div_yield
    if div is None:
        time_map = declared_time_map(pricing_env, "div_yield")
        to_inner = _identity if time_map is None else (lambda t: _edge_to_calendar(time_map, t))
        plan = _carry_core(FlatDividendYield(0.0), shape, buckets, explicit, maturity, h, to_inner)

        def place(env, market) -> None:
            place_created_cash_curve(env, "div_yield", market)

        return replace(plan, assign=place)
    if is_clock_wrapped(div):
        plan = _carry_core(div.inner, shape, buckets, explicit, maturity, h,
                           lambda t: _edge_to_calendar(div.time_map, t))
        return plan.wrapped(div.with_inner)
    return _carry_core(div, shape, buckets, explicit, maturity, h, _identity)


def _carry_core(div, shape, buckets, explicit, maturity, h, to_inner) -> BumpPlan:
    flat = is_flat_dividend_yield(div) or is_flat_carry_yield(div)
    term = is_dividend_curve(div)             # a dividend curve, or the futures-built curve over one
    curve = is_carry_curve(div)
    if not (flat or term or curve):
        raise _no_carry_pillar_form(div)
    assign = _set_field("div_yield")

    def one_node(x: float):
        # a one-node flat: its pillar bump is its node value + x (a flat carry yield: the dividend by x)
        return div.parallel_shifted(x) if is_flat_carry_yield(div) else div.with_node_values([div.node_values[0] + x])

    if shape is BucketedBumpShape.FORWARD_BUCKET:
        knots = [to_inner(t) for t in _bucket_edges(buckets, extra=(maturity,) if flat else ())]
        if flat and len(knots) == 1:
            base, bump = div, (lambda _s, _e, x: one_node(x))
        else:
            base = (div.with_knots(knots, CurveInterpolation.LOG_LINEAR_DF, CarryExtrapolation.FLAT_FORWARD_CARRY)
                    if flat else div.with_knots(knots))
            bump = base.forward_bucket_bumped
        return BumpPlan(base=base, slots=_forward_slots(buckets, to_inner, h, bump), source="forward_bucket_bump",
                        native=False, rebuild_rule="forward dividend over the bucket raised (A9)", assign=assign)

    if not explicit and (term or curve):
        pillars = list(div.times) if term else list(div.tenors)
        slots, inferred = _native_slots(div, pillars, h, div.pillar_bumped)
        source = "node_aligned_term_yield_bump" if term else "node_aligned_carry_curve_bump"
        return BumpPlan(base=div, slots=slots, source=source, native=True, roles_inferred=inferred, assign=assign)

    ends = [to_inner(t) for t in _bucket_ends(buckets)]
    if flat and len(ends) == 1:
        base, bump = div, (lambda _t, x: one_node(x))
    else:
        base = div.with_knots(ends)
        bump = base.pillar_bumped
    existing = () if flat else (list(div.times) if term else list(div.tenors))
    return BumpPlan(base=base, slots=_pillar_slots(buckets, to_inner, h, bump, base, existing), source="pillar_bump",
                    native=False, rebuild_rule="bucket-end pillar dividend bump on the pillar form (D10); every "
                    "pre-existing pillar inside the bucket bumped with it", assign=assign)
