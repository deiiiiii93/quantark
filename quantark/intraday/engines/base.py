"""Route contract: a route prices the resolved context's twin through one engine."""
from __future__ import annotations

from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Mapping, Optional, Protocol, Tuple

import numpy as np

from quantark.util.exceptions import PricingError
from quantark.util.numerical import Tolerance, is_close


@dataclass(frozen=True)
class EnginePriceOutcome:
    contingent_pv: float
    method: str                                   # e.g. "analytical_bs_effective_variance", "quad_v2_direct"
    numerical: Mapping[str, object] = field(default_factory=dict)
    components: Mapping[str, float] = field(default_factory=dict)   # engine-native components when available
    records: Tuple[str, ...] = ()
    #: The engine instance that produced the value when the route priced on a
    #: refined clone; the kernel parity dispatch must use the same instance.
    engine_used: object = field(default=None, compare=False)
    #: True when the value carries no discretisation or sampling error: a closed form the route has proven
    #: exact here, or a claim already decided (a fixed ledger, an outcome decided on the known spot). A finite
    #: difference of exact values is exact as a MOVE; any other value carries its own discretisation or sampling error.
    exact: bool = False

    def __post_init__(self):
        object.__setattr__(self, "numerical", MappingProxyType(dict(self.numerical)))
        object.__setattr__(self, "components", MappingProxyType(dict(self.components)))
        object.__setattr__(self, "records", tuple(self.records))


@dataclass(frozen=True)
class PointGreeks:
    """Spot derivatives of the conditional price function at the valuation spot.

    ``status`` and ``reason`` apply to both outputs unless ``statuses`` / ``reasons`` override one:
    a finite delta survives a gamma that could not be computed.
    """

    delta: Optional[float]
    gamma: Optional[float]
    status: str                   # "ok" | "undefined" | "failed"
    reason: str
    evidence: str                 # "kernel_derivative" | "closed_form" | "closed_form_fd" | "grid_stencil" | "paired_rqmc" | "terminated"
    uncertainty: Mapping[str, float] = field(default_factory=dict)
    statuses: Mapping[str, str] = field(default_factory=dict)
    reasons: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self):
        object.__setattr__(self, "uncertainty", MappingProxyType(dict(self.uncertainty)))
        object.__setattr__(self, "statuses", MappingProxyType(dict(self.statuses)))
        object.__setattr__(self, "reasons", MappingProxyType(dict(self.reasons)))
        for name in ("delta", "gamma"):
            if self.status_of(name) != "ok":
                object.__setattr__(self, name, None)

    def status_of(self, name: str) -> str:
        return self.statuses.get(name, self.status)

    def reason_of(self, name: str) -> str:
        return self.reasons.get(name, self.reason)


def point_greeks_from_estimates(delta: float, gamma: float, evidence: str, *, note: str = "",
                                uncertainty: Optional[Mapping[str, float]] = None) -> PointGreeks:
    """Validate each estimate on its own: a finite one is ``ok``, a non-finite one is ``failed``.

    ``undefined`` is never inferred from a non-finite number here. A payoff discontinuity at the query
    spot is established separately, before the route is asked (``greeks.discontinuity_at_spot``).
    """
    from math import isfinite
    statuses, reasons = {}, {}
    for name, value in (("delta", delta), ("gamma", gamma)):
        if not isfinite(value):
            statuses[name] = "failed"
            reasons[name] = f"non-finite {name} estimate ({value!r}); no discontinuity is established at the query spot"
    return PointGreeks(delta, gamma, "ok", note, evidence, uncertainty or {}, statuses, reasons)


TERMINATED_POINT_GREEKS = PointGreeks(0.0, 0.0, "ok", "", "terminated")


#: Relative spot step of the point-Greek stencil on a claim decided at the valuation instant.
DECIDED_STENCIL = 1e-6
_DECIDED_REASON = "every remaining event is at the valuation instant: decided on the spot"


def decides_at_valuation(product) -> bool:
    """The autocallables whose maturity close the routes resolve themselves: the snowball, the Phoenix, the
    knock-out-reset snowball and the knock-in-termination snowball, matched exactly (a subclass does not inherit the
    resolution). The Monte Carlo and PDE routes also serve barrier, one-touch and digital claims, which are not
    resolved here."""
    from quantark.asset.equity.product.option.ki_termination_snowball_option import KnockInTerminationSnowballOption
    from quantark.asset.equity.product.option.ko_reset_snowball_option import KnockOutResetSnowballOption
    from quantark.asset.equity.product.option.phoenix_option import PhoenixOption
    from quantark.asset.equity.product.option.snowball_option import SnowballOption

    return type(product) in (SnowballOption, PhoenixOption, KnockOutResetSnowballOption,
                             KnockInTerminationSnowballOption)


def _ko_reset(product) -> bool:
    from quantark.asset.equity.product.option.ko_reset_snowball_option import KnockOutResetSnowballOption

    return type(product) is KnockOutResetSnowballOption


def decided_at_valuation(ctx) -> bool:
    """Every remaining event sits at the valuation instant (the maturity close) and has not happened yet.

    No route may hand this state to its day-level engine: those engines' zero-maturity shortcuts mean "the lifecycle
    has already processed today", which is the AFTER phase, and under BEFORE the last observation is still pending.
    Monte Carlo priced a knocked-in claim at its rebate that way, and the PDE solver a knocked-out one (2026-09-19).
    """
    from quantark.intraday.events import EventPhase

    return ctx.numerical.maturity_tau == 0.0 and ctx.phase is EventPhase.BEFORE and not ctx.numerical.terminated


def decided_value(ctx) -> float:
    """The contingent value of a claim whose every remaining event is decided on the known spot now.

    It is what the lifecycle books when those events are fixed at the spot: the pending ledger they leave plus the
    cash paid at the instant, less the ledger already pending -- the identity that relates BEFORE and AFTER at every
    other fixing instant. The route resolves the decided claim through the runtime's own event resolution instead of
    re-stating the payoff, so every route agrees by construction. The ledger is discounted on this context's
    market, so a bumped cell prices its own. The knock-out-reset snowball is the exception: the runtime cannot
    replay it, so its decided claim is read off the twin (``_decided_value_ko_reset``).
    """
    import dataclasses

    if _ko_reset(ctx.numerical.product):
        return _decided_value_ko_reset(ctx)

    from quantark.asset.equity.engine.settlement_support import pending_receivable_pv
    from quantark.intraday.context import resolve_context
    from quantark.intraday.events import EventPhase
    from quantark.intraday.fixings import Fixing
    from quantark.intraday.timestamp import to_utc

    now = to_utc(ctx.valuation_timestamp)
    instants = sorted({e.timestamp for e in ctx.numerical.remaining_events}, key=to_utc)
    history = tuple(f for f in ctx.request.fixings if to_utc(f.timestamp) != now)
    decided = resolve_context(dataclasses.replace(
        ctx.request, event_phase=EventPhase.AFTER,
        fixings=history + tuple(Fixing(t, float(ctx.spot)) for t in instants)))

    def pending(state):
        return float(pending_receivable_pv(state, ctx.pricing_env)) if state is not None else 0.0

    received = float(decided.numerical.paid_cash) - float(ctx.numerical.paid_cash)
    return pending(decided.numerical.lifecycle_state) + received - pending(ctx.numerical.lifecycle_state)


def _ko_reset_decision(ctx):
    state, twin = ctx.numerical.lifecycle_state, ctx.numerical.product
    kwargs = {}
    if getattr(twin, "has_reset_trigger", False):
        kwargs["triggered"] = bool(getattr(state, "triggered", False))     # the reconstructed trigger state
    return twin.decide_observations_at_valuation(
        float(ctx.spot), ctx.pricing_env, knocked_in=bool(getattr(state, "knocked_in", False)), **kwargs)


def _decided_value_ko_reset(ctx) -> float:
    """The knock-out-reset snowball has no lifecycle replay in the runtime (the daily tracker observes only its
    pre-KI schedule), so the BEFORE / AFTER identity above cannot be evaluated for it. The decided claim is read
    off the float-time twin instead: its own decision on the schedule the knock-in state puts in force, paid on the
    twin's payment times, which are the timeline's."""
    from quantark.asset.equity.engine.settlement_support import resolve_terminal_timing

    twin, env = ctx.numerical.product, ctx.pricing_env
    decision = _ko_reset_decision(ctx)

    def discounted(cash, payment_time):
        if payment_time is not None and payment_time > 0.0:
            return float(cash) * float(env.get_discount_factor(payment_time))
        return float(cash)

    if decision.knocked_out:
        return discounted(decision.ko_record.payoff, decision.ko_record.settlement_time)
    if getattr(twin, "has_reset_trigger", False) and decision.triggered and not decision.knocked_in:
        # triggered, never knocked in: the post-trigger rebate (spec 2026-12-10 D11)
        redemption = twin.get_maturity_payoff_v0_triggered(float(ctx.spot), env)
    else:
        redemption = twin.get_payoff(float(ctx.spot), env, knocked_in=decision.knocked_in)
    return discounted(redemption, resolve_terminal_timing(twin, env).payment_time)


def decided_price_outcome(ctx) -> EnginePriceOutcome:
    return EnginePriceOutcome(decided_value(ctx), "decided_at_valuation", {"reason": _DECIDED_REASON}, {}, exact=True)


def _redemption_piece(product, spot: float, knocked_in: bool, pricing_env) -> tuple:
    """Which affine piece of the maturity redemption in force ``spot`` lies on.

    The redemption of the snowball, the Phoenix and the knock-out-reset snowball (``product.get_payoff`` in the
    ``knocked_in`` state) is affine in the spot between finitely many levels, and nothing else in a claim decided at
    the valuation instant depends on the spot. The label returned must be equal for two spots on one piece and
    differ across every level where the redemption kinks or jumps, so that a stencil whose three spots do not share
    a label has reached a point where no classical derivative exists (review 2026-09-21 R2).

    Not knocked in, the rebate is fixed, or a call on the spot that kinks at its strike. Knocked in, the redemption is
    the principal (no loss), the principal less a partial protection's floor (the floor binds), or principal +
    participation x (spot - strike) on the branch in force -- an airbag barrier switches the participation and strike
    below it. The label is that affine function itself, so an airbag barrier with no loss or the floor on both sides
    changes nothing. Full protection floors the loss at zero: flat. Whether the floor binds is read off the product's
    own redemption, which returns exactly ``principal - floor`` there: an annualized loss moves that level and the
    comparison follows it without restating the tenor.
    """
    from quantark.util.enum.option_enums import ProtectionType

    payoff = product.payoff_config
    if not knocked_in:
        if payoff.call_rebate_enabled and payoff.call_strike is not None and payoff.call_participation_rate != 0.0:
            return ("rebate", spot > float(payoff.call_strike))
        return ("rebate",)
    if payoff.protection_type == ProtectionType.FULL:
        return ("no_loss",)
    reverse = bool(product.is_reverse)
    strike, participation = float(product.strike), float(payoff.participation_rate)
    airbag = product.airbag_config
    if airbag.airbag_barrier is not None and ((spot > airbag.airbag_barrier) if reverse else (spot < airbag.airbag_barrier)):
        participation = float(airbag.airbag_participation_rate)
        strike = strike if airbag.airbag_strike is None else float(airbag.airbag_strike)
    if participation == 0.0 or not ((spot > strike) if reverse else (spot < strike)):
        return ("no_loss",)
    if payoff.protection_type == ProtectionType.PARTIAL:
        principal = float(product.initial_price * product.contract_multiplier) if payoff.include_principal else 0.0
        floor = payoff.protection_rate * product.initial_price * product.contract_multiplier
        if product.get_maturity_payoff_v1(spot, pricing_env=pricing_env) == principal - floor:
            return ("floored",)
    return ("loss", strike, participation)


def _decided_state(ctx, spot: float) -> tuple:
    """What this instant's observations decide at ``spot``, and the piece of the redemption left in force.

    Two spots with equal states are valued by one affine function of the spot: the same events happen at both
    (knock-out, knock-in -- a continuously monitored level too -- and the Phoenix coupon), and the redemption is
    on one piece.
    """
    product, env = ctx.numerical.product, ctx.pricing_env
    if _ko_reset(product) and getattr(product, "has_reset_trigger", False):
        decision = _ko_reset_decision(_SpotView(ctx, spot))
        if decision.knocked_out:
            return ("knocked_out", decision.ko_index)
        # the trigger decided here switches the rebate (the post-trigger one): its level is a breakpoint too
        return ("alive", decision.knocked_in, decision.triggered,
                _redemption_piece(product, spot, decision.knocked_in, env))
    decision = product.decide_observations_at_valuation(spot, env, knocked_in=bool(ctx.numerical.knocked_in))
    if decision.knocked_out:
        return ("knocked_out", decision.ko_index)
    if getattr(decision, "terminated_at_knock_in", False):
        # a knock-in-termination snowball's knock-in here: the settlement is the knocked-in redemption on the spot
        return ("terminated_at_knock_in", _redemption_piece(product, spot, True, env))
    return ("alive", decision.knocked_in, getattr(decision, "coupon_index", None),
            _redemption_piece(product, spot, decision.knocked_in, env))


class _SpotView:
    """``ctx`` read at another spot: what ``_ko_reset_decision`` reads (the numerical twin, the market, the spot)."""

    def __init__(self, ctx, spot):
        self.numerical, self.pricing_env, self.spot = ctx.numerical, ctx.pricing_env, spot


def decided_point_greeks(ctx) -> PointGreeks:
    """Central differences of the exact decided value at h = 1e-6 S.

    Undefined when the stencil reaches the level of an event decided at this instant (one side of it knocks, the
    other does not), or any other point where the decided claim is not one affine function across the stencil: a
    kink of the redemption (the strike of a knocked-in claim, a protection floor, a call-rebate strike) or its airbag
    jump. There the central difference is the average of two one-sided slopes, and the second difference is
    O(1/h), not a gamma (review 2026-09-21 R2).
    """
    from copy import deepcopy

    from quantark.intraday.greeks import with_pricing_env

    spot = float(ctx.spot)
    h = DECIDED_STENCIL * spot
    for event in ctx.numerical.remaining_events:
        if event.barrier is not None and abs(spot - float(event.barrier)) <= h:
            return PointGreeks(None, None, "undefined",
                               f"the difference stencil reaches the level {float(event.barrier):g} of "
                               f"{event.event_id}, decided at this instant", "decided_at_valuation")
    if len({_decided_state(ctx, s) for s in (spot - h, spot, spot + h)}) > 1:
        return PointGreeks(None, None, "undefined",
                           "the difference stencil crosses a kink or jump of the claim decided at this instant "
                           "(a breakpoint of its maturity redemption)", "decided_at_valuation")

    def at(s):
        env = deepcopy(ctx.pricing_env)
        env.spot_quote.spot = s
        return decided_value(with_pricing_env(ctx, env, f"decided_spot:{s!r}"))

    base, up, down = decided_value(ctx), at(spot + h), at(spot - h)
    return point_greeks_from_estimates((up - down) / (2.0 * h), (up - 2.0 * base + down) / (h * h),
                                       "decided_at_valuation")


@dataclass(frozen=True)
class IntradayEventStatistics:
    """The engine's ``EventStatistics`` of the twin and the next open KO event's probability.

    ``statistics`` is ``None`` when the route calls no engine (a terminated or decided claim); ``reason`` says why,
    or why ``next_ko_probability`` is ``None`` beside a table (no KO event left).
    """

    statistics: Optional[object]
    next_ko_probability: Optional[float]
    next_ko_event_id: Optional[str]
    reason: str = ""
    #: whether the table's ``pv`` holds the pending receivables (an engine priced with the lifecycle state)
    receivables_included: bool = True


def ko_regime_in_force(ctx, *, at_instant: bool = False) -> str:
    """The KO schedule in force: ``"post"`` on a knock-out-reset snowball once knocked in OR triggered (a separate
    reset trigger puts schedule 2 in force without a knock-in), else ``"pre"``; ``""`` on every other product.

    ``at_instant``: the regime the product's own decision leaves in force at the valuation instant (a knock-in or a
    trigger decided there switches the schedule), for a KO event at the instant under ``before``.
    """
    if not _ko_reset(ctx.numerical.product):
        return ""
    if at_instant:
        decision = _ko_reset_decision(ctx)
        switched = bool(decision.knocked_in) or bool(getattr(decision, "triggered", False))
    else:
        state = ctx.numerical.lifecycle_state
        switched = bool(getattr(state, "knocked_in", False)) or bool(getattr(state, "triggered", False))
    return "post" if switched else "pre"


def next_ko_events(ctx, regime: str) -> Tuple[object, ...]:
    """The remaining KO events of ``regime`` at the earliest remaining KO instant (several when a dated schedule
    repeats an instant), in schedule order; empty when no KO event of that regime is left."""
    from quantark.intraday.events import EventKind

    num = ctx.numerical
    kos = [e for e in num.remaining_events if e.kind is EventKind.KO and e.regime == regime]
    if not kos:
        return ()
    first = min(num.event_taus[e.event_id] for e in kos)
    return tuple(sorted((e for e in kos if num.event_taus[e.event_id] == first), key=lambda e: e.index))


def decided_knock_out(ctx) -> bool:
    """Whether the observations at the valuation instant knock out on the known spot (the product's own decision)."""
    if _ko_reset(ctx.numerical.product):
        return bool(_ko_reset_decision(ctx).knocked_out)
    decision = ctx.numerical.product.decide_observations_at_valuation(
        float(ctx.spot), ctx.pricing_env, knocked_in=bool(ctx.numerical.knocked_in))
    return bool(decision.knocked_out)


#: Table row times and timeline taus are the same float-time axis (the twin's); rows match their event to this.
_ROW_TIME_TOL = Tolerance.ZERO
_TERMINATED = "terminated: the lifecycle state is not alive; no event is left to decide"
_DECIDED = ("decided at the valuation instant: every remaining event is at this instant and is decided on the spot; "
            "the route calls no engine")
_NO_KO_LEFT = "no KO event of the schedule in force is left"


def engine_event_statistics(ctx, engine, solve, *, receivables_included: bool = True,
                            decided_tol: float = 0.0) -> IntradayEventStatistics:
    """``solve()``'s ``EventStatistics`` of the twin and P(KO at the next open KO event | the state now).

    The probability is the observation table's row (rows summed where a dated schedule repeats the instant). A KO
    event at the valuation instant under ``before`` is decided on the spot, exactly 0 or 1: the table must agree with
    the product's own decision to ``decided_tol`` (a grid's table keeps traces near 1e-100 there). ``solve`` is not called for a terminated claim or one decided at the instant.
    """
    num = ctx.numerical
    if num.terminated:
        return IntradayEventStatistics(None, None, None, _TERMINATED)
    if decided_at_valuation(ctx):
        events = next_ko_events(ctx, ko_regime_in_force(ctx, at_instant=True))
        if not events or num.event_taus[events[0].event_id] != 0.0:
            return IntradayEventStatistics(None, None, None, f"{_DECIDED}; {_NO_KO_LEFT}")
        return IntradayEventStatistics(None, 1.0 if decided_knock_out(ctx) else 0.0, events[0].event_id, _DECIDED)
    stats = solve()
    if stats is None:
        raise PricingError(f"{type(engine).__name__} returned no event statistics for an alive claim")
    at_instant = any(t == 0.0 for t in num.event_taus.values())
    events = next_ko_events(ctx, ko_regime_in_force(ctx, at_instant=at_instant))
    if not events:
        return IntradayEventStatistics(stats, None, None, _NO_KO_LEFT, receivables_included)
    tau = float(num.event_taus[events[0].event_id])
    probability = _row_probability(stats.observations, tau, events[0].regime)
    if tau == 0.0:
        decided = 1.0 if decided_knock_out(ctx) else 0.0
        if abs(probability - decided) > decided_tol:
            raise PricingError(f"{events[0].event_id} at the valuation instant: the table gives {probability!r}, "
                               f"the product's decision on the spot {decided!r}")
        probability = decided
    return IntradayEventStatistics(stats, probability, events[0].event_id, "", receivables_included)


def _row_probability(table, tau: float, regime: str) -> float:
    """P(KO at ``tau``): the KO rows of the table at that time (and schedule tag), summed."""
    times = np.asarray(table.times, dtype=float)
    rows = np.asarray(table.is_ko_obs, dtype=bool) & np.array(
        [is_close(t, tau, rel_tol=0.0, abs_tol=_ROW_TIME_TOL) for t in times], dtype=bool)
    if table.schedule is not None:
        rows &= np.array([tag == regime for tag in table.schedule], dtype=bool)
    if not rows.any():
        raise PricingError(f"no KO row at twin time {tau!r} (schedule {regime or 'single'!r}) in the event statistics")
    return float(np.sum(np.asarray(table.probability, dtype=float)[rows]))


class IntradayEngineRoute(Protocol):
    def price(self, ctx, engine) -> EnginePriceOutcome: ...


class IntradayEventStatisticsRoute(IntradayEngineRoute, Protocol):
    """A route whose capability rows list ``"event_statistics"``; the capability check refuses the output elsewhere."""

    def event_statistics(self, ctx, engine, priced: "EnginePriceOutcome | None" = None) -> IntradayEventStatistics: ...
