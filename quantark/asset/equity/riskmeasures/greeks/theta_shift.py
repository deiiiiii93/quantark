"""One theta step for every theta caller (spec ``docs/superpowers/specs/2026-10-07-theta-observation-boundary-design.md``).

Theta moves the contract from the as-of date ``t0`` to the bumped date ``t1``. ``t0`` is gone: its observation is
decided here on the spot, as the engines decide it at ``t0``, and only its OUTCOME is carried (R4): a knock-in as
lifecycle state, an accumulator's fixing into ``past_observations``, a Phoenix's memory arrears into the product,
cash decided at ``t0`` and paid after ``t1`` as a fixed receivable, a contract ended at ``t0`` as the receivable of
its terminal cash. Then the product moves with ``time_shift(..., keep_landing=True)``: an observation on ``t1`` is
kept at time 0 and observed at the new as-of instant (R1); a schedule with nothing left is ``monitoring_ended`` (R3).
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, replace
from typing import Optional, Tuple
from quantark.execution.errors import CapabilityError
from quantark.util.numerical import is_close, is_zero, same_instant

__all__ = ["ThetaShift", "shift_for_theta", "bumped_value", "bumped_trade_value", "carried_ended_value",
           "shift_cash_legs", "bumped_trade_value_folded"]


@dataclass(frozen=True)
class ThetaShift:
    """The bumped contract and what it carries from ``t0``.

    Attributes:
        product: the bumped product (a copy).
        env: the bumped environment (a copy; ``valuation_date`` is the bumped date).
        lifecycle_state: state the bumped price carries (a knock-in decided at ``t0``), or the caller's.
        fixed_pv: cash decided at ``t0`` and paid after ``t1``, in bumped money.
        ended_at_t0: ``(product, env, payment_time, time_bump)`` when ``t0`` ended the contract: the bumped value
            is then the engine's own ``t0`` value of it, re-discounted to ``t1`` (0 once paid within the bump).
        time_bump: the step ``t1 - t0`` in years.
        settled_value: when ``t0`` ended a contract whose remaining value no engine prices (an accumulator knocked
            out at ``t0``): its booked value at ``t1``; the bumped value is this plus ``fixed_pv``.
    """

    product: object
    env: object
    lifecycle_state: object = None
    fixed_pv: float = 0.0
    ended_at_t0: Optional[Tuple[object, object, float, float]] = None
    time_bump: float = 0.0
    settled_value: Optional[float] = None

    @property
    def terminated(self) -> bool:
        return self.ended_at_t0 is not None or self.settled_value is not None


def _carried_to_t1(cash_pv_at_t0: float, payment_time: float, env_t0, env_t1, time_bump: float) -> float:
    """A fixed cash's value at ``t1`` from its value at ``t0``: re-discounted, or 0 once paid before ``t1``.

    Cash paid ON ``t1`` is still in the value (discount 1 at the new as-of instant, as an engine prices a payment
    at time 0), whatever float residue the two times carry."""
    if payment_time is None:
        return 0.0
    if same_instant(payment_time, time_bump):
        payment_time = time_bump
    elif payment_time < time_bump:
        return 0.0
    df0 = float(env_t0.get_discount_factor(payment_time))
    return cash_pv_at_t0 * float(env_t1.get_discount_factor(max(payment_time - time_bump, 0.0))) / df0


def _price(engine, product, env, lifecycle_state) -> float:
    if lifecycle_state is None:
        return float(engine.price(product, env))
    return float(engine.price(product, env, lifecycle_state=lifecycle_state))


# --- autocallables --------------------------------------------------------------------------------------------

def _autocallable_outcome(product, env, env_t1, time_bump, state):
    """(knocked_in, fixed_pv, ended_payment_time, arrears) from the product's own
    ``decide_observations_at_valuation`` (``ended_payment_time`` None while alive).

    The autocallable engines carry a knock-in on the product (``_otc_lifecycle_knocked_in``, as the lifecycle
    tracker and the OTC adapters do), not as ``lifecycle_state``."""
    carried = bool(getattr(state, "knocked_in", False) or getattr(product, "_otc_lifecycle_knocked_in", False))
    decision = product.decide_observations_at_valuation(env.spot, env, knocked_in=carried)
    if decision.knocked_out:
        return carried, 0.0, _knock_out_payment_time(product, env, decision), None
    fixed_pv = 0.0
    coupon = float(getattr(decision, "coupon", 0.0) or 0.0)
    if coupon:
        from quantark.util.enum import CouponPayType
        if product.coupon_config.coupon_pay_type == CouponPayType.EXPIRY:
            # TODO(theta boundary): an EXPIRY coupon rolls up to the note's end, a knock-out or maturity, so its value
            # at t1 is coupon x E[DF(note end)]; no product or lifecycle state carries a rolled-up coupon yet.
            raise CapabilityError(
                "theta: a coupon decided at the as-of date under CouponPayType.EXPIRY rolls up to the note's end; "
                "no state carries it into the bumped contract")
        pay = _coupon_payment_time(product, env, decision.coupon_index)
        fixed_pv = _carried_to_t1(coupon * float(env.get_discount_factor(pay)), pay, env, env_t1, time_bump)
    knocked_in = bool(decision.knocked_in)
    ended = _ko_reset_schedule_1_end(product, env, time_bump) if not knocked_in else None
    return knocked_in, fixed_pv, ended, getattr(decision, "arrears", None)


def _ki_termination_outcome(product, env, env_t1, time_bump, state):
    """``_autocallable_outcome`` of a ``KnockInTerminationSnowballOption`` (spec 2026-12-10 N1): a knock-in at ``t0``
    that no knock-out wins terminates the note there. It ends at ``t0`` with its settlement paid at the knock-in
    record's settlement time, so the bumped value is the engine's own ``t0`` value re-discounted (0 once paid within
    the bump). Otherwise the snowball's outcome (a knock-out at ``t0`` ends it; nothing else is decided)."""
    knocked_in = bool(getattr(state, "knocked_in", False))
    decision = product.decide_observations_at_valuation(env.spot, env, knocked_in=knocked_in)
    if decision.terminated_at_knock_in:
        return False, 0.0, float(decision.ki_record.settlement_time), None
    return _autocallable_outcome(product, env, env_t1, time_bump, state)


def _reset_trigger_at_t0(product, env, state) -> bool:
    """Whether a KO-reset with a separate reset trigger (spec 2026-12-10 D11) stands triggered after ``t0``'s
    observations and alive. A trigger decided at ``t0`` is carried into the bumped contract on the product
    (``triggered_at_valuation``, the lifecycle tracker's twin, spec A17), as a knock-in is. False for every other
    product, which is not decided again."""
    if not getattr(product, "has_reset_trigger", False):
        return False
    carried = bool(getattr(state, "knocked_in", False) or getattr(product, "_otc_lifecycle_knocked_in", False))
    decision = product.decide_observations_at_valuation(env.spot, env, knocked_in=carried)
    return bool(decision.triggered) and not decision.knocked_out


def _memory_count_at_t0(product, env, state):
    """``(product to decide t0 on, lifecycle state for the bumped price)``: ONE carrier of the memory debt.

    A memory Phoenix's arrears owed at ``t0`` have two carriers: the contract's ``initial_coupon_arrears`` and a
    lifecycle state's ``coupon_memory_count`` (QUAD V2 reads the count when present; an amount beside it must state
    the same debt). ``decide_observations_at_valuation`` starts from the amount only, so with the debt on the count a
    coupon decided at ``t0`` would neither release it (paid) nor join it (missed). When an observation is decided at
    ``t0`` and the state carries a count, the decision starts from the count's debt (the amount QUAD V2 rebuilds from
    it, on the ``t0`` schedule the count is indexed against) and the bumped valuation gets the outcome on the
    contract's amount alone: the state passed on has its count, and the missed periods it lists, released. The amount
    is the carrier every engine reads and needs no re-indexing against the shifted schedule; a count could not say
    "k + 1 periods" exactly once the shift drops the ``t0`` record. Without a count or an observation at ``t0``
    nothing changes."""
    from quantark.asset.equity.product.option.observation_schedule import at_valuation_instant
    from quantark.util.exceptions import ValidationError

    count = getattr(state, "coupon_memory_count", 0) if state is not None else 0
    if not count or not getattr(product, "has_memory_coupon", False):
        return product, state
    if not any(at_valuation_instant(rec.observation_time) for rec in product.resolve_ko_observations(env)):
        return product, state
    from quantark.asset.equity.engine.quad.v2.adapters import count_memory_arrears

    owed = count_memory_arrears(product, env, count)
    amount = float(product.coupon_config.initial_coupon_arrears)
    if amount and not is_close(amount, owed):
        raise ValidationError(
            f"Phoenix initial_coupon_arrears {amount!r} disagrees with the lifecycle state's {count} missed coupons "
            f"({owed!r}): the two carriers of the memory arrears must state the same debt")
    decided_on = deepcopy(product)
    decided_on.coupon_config = replace(decided_on.coupon_config, initial_coupon_arrears=owed)
    released = deepcopy(state)
    released.coupon_memory_count = 0
    if hasattr(released, "missed_coupon_indices"):
        released.missed_coupon_indices = set()
    return decided_on, released


def _knock_out_payment_time(product, env, decision) -> float:
    """When a knock-out decided at ``t0`` is paid: its record's settlement, except a KO-reset first-schedule knock-out
    under EXPIRY coupon pay, paid with the note that ends with schedule 1 -- the first-schedule payment (spec D30, D33),
    as every engine pays it (``first_schedule_payment_time``)."""
    from quantark.asset.equity.product.option import KnockOutResetSnowballOption
    from quantark.util.enum import CouponPayType

    if (isinstance(product, KnockOutResetSnowballOption) and getattr(decision, "ko_regime", None) == "pre"
            and product.accrual_config.coupon_pay_type == CouponPayType.EXPIRY):
        from quantark.asset.equity.engine.settlement_support import first_schedule_payment_time
        return float(first_schedule_payment_time(product, env))
    return float(decision.ko_record.settlement_time)


def _ko_reset_schedule_1_end(product, env, time_bump):
    """The payment time when a KO-reset's schedule 1 ends within the bump un-knocked: it matured then (rule 2),
    paid on the explicit settlement date when booked (spec D33), else with the terminal settlement lag after its last
    observation; else None."""
    from quantark.asset.equity.engine.settlement_support import first_schedule_settlement, resolve_terminal_timing
    from quantark.asset.equity.product.option import KnockOutResetSnowballOption

    if not isinstance(product, KnockOutResetSnowballOption):
        return None
    times = [float(t) for t in product.get_pre_ko_observation_profile(env)["observation_times"]]
    if not times or any(t >= time_bump or same_instant(t, time_bump) for t in times):
        return None
    terminal = resolve_terminal_timing(product, env)
    settlement = first_schedule_settlement(product, env, terminal)
    if settlement.settlement_date_governs:
        return float(settlement.payment_time)
    return max(times) + float(terminal.payment_time - terminal.determination_time)


def _coupon_payment_time(product, env, index: int) -> float:
    from quantark.asset.equity.engine.settlement_support import resolve_terminal_timing
    from quantark.util.enum import CouponPayType

    if product.coupon_config.coupon_pay_type == CouponPayType.EXPIRY:
        return float(resolve_terminal_timing(product, env).payment_time)
    return float(product.resolve_ko_observations(env)[index].settlement_time)


# --- the barrier family ---------------------------------------------------------------------------------------

def _single_up(product) -> bool:
    up = getattr(product, "is_up_barrier", None)
    if up is not None:
        return bool(up)
    return bool(product.is_call())                       # single sharkfin: a call's barrier is above


def _breached(product, spot: float, rec) -> bool:
    if rec.upper_barrier is not None or rec.lower_barrier is not None:
        return spot >= rec.upper_barrier or spot <= rec.lower_barrier
    return spot >= rec.barrier if _single_up(product) else spot <= rec.barrier


def _valuation_records(product, env):
    from quantark.asset.equity.engine.analytical.first_observation import (observed_at_valuation,
                                                                           resolve_current_records)

    kwargs = {}
    for attr, key in (("barrier", "default_barrier"), ("upper_barrier", "default_upper"),
                      ("lower_barrier", "default_lower")):
        if getattr(product, attr, None) is not None:
            kwargs[key] = getattr(product, attr)
    payoff = getattr(product, "rebate", None)
    if payoff is None:
        payoff = getattr(product, "knock_out_rebate", 0.0)
    return observed_at_valuation(resolve_current_records(product.observation_schedule, env, default_payoff=payoff,
                                                         product=product, **kwargs))


def _hit_payment_time(product, env, record) -> float:
    from quantark.asset.equity.engine.settlement_support import resolve_terminal_timing
    from quantark.asset.equity.settlement import CashflowKind, SettlementRequest, SettlementResolver

    pays_at_hit = bool(getattr(product, "pay_at_hit", False) or getattr(product, "payment_at_hit", False))
    if not pays_at_hit:
        return float(resolve_terminal_timing(product, env).payment_time)
    if record is not None and record.settlement_time is not None:
        return float(record.settlement_time)
    timing = SettlementResolver.resolve_contingent(
        product,
        SettlementRequest(kind=CashflowKind.HIT, determination_date=env.valuation_date, determination_time=0.0,
                          cashflow_id="theta:hit-at-t0"),
        env,
    )
    return float(timing.payment_time)


def _barrier_outcome(product, env, state):
    """(knocked_in, ended_payment_time) from the records observed at ``t0``, at their own levels."""
    from quantark.util.enum import ObservationType

    if getattr(state, "knocked_in", False) or getattr(product, "_otc_lifecycle_knocked_in", False):
        return False, None                             # already carried; nothing new decided
    record = None
    if product.observation_type == ObservationType.CONTINUOUS:
        hit = product.is_barrier_hit(env.spot)
    elif product.observation_type == ObservationType.DISCRETE:
        hits = [rec for rec in _valuation_records(product, env) if _breached(product, env.spot, rec)]
        hit, record = bool(hits), (hits[0] if hits else None)
    else:                                               # EXPIRY: nothing is observed before maturity
        return False, None
    if not hit:
        return False, None
    if getattr(product, "is_knock_in", False):
        return True, None
    return False, _hit_payment_time(product, env, record)     # ended: the engine's own hit value, re-discounted


# --- the accumulator ------------------------------------------------------------------------------------------

def _accumulator_t0(product, env, env_t1, time_bump):
    """(fixed_pv, terminated) of a fixing at ``t0``, settled on the spot as the engines settle it (R4): its
    settlement is engine-determined cash, a receivable only when paid after ``t1``; a TERMINATION breach ends the
    contract with the knock-out rebate, a SINGLE_DAY breach accrues nothing that day."""
    from quantark.asset.equity.engine.settlement_support import resolve_terminal_timing
    from quantark.util.enum import AccumulatorKnockOutType

    schedule = product.observation_schedule
    if schedule is None or not schedule.records:
        return 0.0, False
    resolved = schedule.resolve(env, product=product)
    now = [(raw, rec) for raw, rec in zip(schedule.records, resolved) if is_zero(float(rec.observation_time))]
    if not now:
        return 0.0, False
    raw, rec = now[0]
    use_terminal = (product.settlement_at_expiry and raw.settlement_date is None and raw.settlement_time is None)
    pay = float(resolve_terminal_timing(product, env).payment_time if use_terminal else rec.settlement_time)
    spot = float(env.spot)
    if spot >= product.knock_out_barrier:
        if product.knock_out_type != AccumulatorKnockOutType.TERMINATION:
            return 0.0, False
        cash = product.get_knock_out_rebate_cash() * product.contract_multiplier
        return _carried_to_t1(cash * float(env.get_discount_factor(pay)), pay, env, env_t1, time_bump), True
    cash = product.get_observation_payoff(spot)
    return _carried_to_t1(cash * float(env.get_discount_factor(pay)), pay, env, env_t1, time_bump), False


# --- the DCN --------------------------------------------------------------------------------------------------

def _dcn_theta_shift(product, env, env_t1, time_bump, state) -> ThetaShift:
    """``shift_for_theta`` of a DCN. Its times run from its schedule's valuation date, so the contract ages by
    rebuilding the schedule on the bumped date (contract dates fixed), not by ``time_shift``.

    What ``t0`` decides is the engines' valuation-date row (``observe_valuation_row``): a knock-out ends the note at
    its payment; a coupon is a receivable; a knock-in, on the row or on a daily knock-in date, is carried on the
    product. A row the environment places at the valuation instant but dated on or after the bumped date is still
    ahead there and is not decided here."""
    from quantark.asset.equity.engine.dcn_valuation import observe_valuation_row
    from quantark.asset.equity.product.option.dcn_grid import build_dcn_grid_context

    if product.event_times is not None:
        raise CapabilityError(
            "theta: a DCN placed on explicit event times (the intraday route's contract) does not age by dates; "
            "use the intraday route's theta")
    schedule = product.schedule
    if env.valuation_date < schedule.valuation_date:    # booked ahead: it does not age before its valuation date
        rolled_date = max(schedule.valuation_date, env_t1.valuation_date)
    else:
        rolled_date = schedule.valuation_date + (env_t1.valuation_date - env.valuation_date)
    ctx = build_dcn_grid_context(product, env)
    knocked_in = bool(product.knocked_in_at_valuation or getattr(state, "knocked_in", False)
                      or (any(d < rolled_date for d in ctx.column_dates[0])
                          and float(env.spot) <= product.ki_barrier))
    fixed_pv = 0.0
    if schedule.monthly[0].observation_date < rolled_date:
        row = observe_valuation_row(product, env, ctx)
        if row is not None and row.ends_contract:
            pay = float(ctx.ko_pay_times[0] if row.knocked_out else ctx.loss_pay_time)
            return ThetaShift(deepcopy(product), env_t1, state, 0.0, (product, env, pay, time_bump), time_bump)
        if row is not None and row.coupon_paid:
            fixed_pv = _carried_to_t1(row.pv, float(ctx.coupon_pay_times[0]), env, env_t1, time_bump)
    shifted = deepcopy(product)
    shifted.schedule = replace(schedule.spec, valuation_date=rolled_date).build(schedule.calendar)
    shifted.knocked_in_at_valuation = knocked_in
    if state is not None:                               # a dated state is as of its valuation date: moved with the note
        state = deepcopy(state)
        state.knocked_in = knocked_in
        state.advance_to(rolled_date)
    return ThetaShift(shifted, env_t1, state, fixed_pv, None, time_bump)


# --- entry points ---------------------------------------------------------------------------------------------

def shift_for_theta(product, pricing_env, time_bump: float, bumped_date, *, lifecycle_state=None) -> ThetaShift:
    """Decide ``t0``'s observation on the spot, carry its outcome, and move the product to ``bumped_date``."""
    from quantark.asset.equity.product.option import (AccumulatorOption, BarrierOption, DCNOption,
                                                      DoubleBarrierOption, DoubleOneTouchOption, DoubleSharkfinOption,
                                                      KnockInTerminationSnowballOption, KnockOutResetSnowballOption,
                                                      OneTouchOption, PhoenixOption, SingleSharkfinOption,
                                                      SnowballOption)

    env_t1 = deepcopy(pricing_env)
    env_t1.valuation_date = bumped_date
    if isinstance(product, DCNOption):
        return _dcn_theta_shift(product, pricing_env, env_t1, time_bump, lifecycle_state)
    shifted = deepcopy(product)
    knocked_in, fixed_pv, ended_pay, arrears = False, 0.0, None, None
    accumulator_ended = False
    triggered = False

    state_t1 = lifecycle_state
    if isinstance(product, KnockInTerminationSnowballOption):
        # before the snowball branch: a knock-in at t0 terminates the note, it is never carried as a state
        knocked_in, fixed_pv, ended_pay, arrears = _ki_termination_outcome(
            product, pricing_env, env_t1, time_bump, lifecycle_state)
    elif isinstance(product, (SnowballOption, PhoenixOption, KnockOutResetSnowballOption)):
        decided_on, state_t1 = _memory_count_at_t0(product, pricing_env, lifecycle_state)
        knocked_in, fixed_pv, ended_pay, arrears = _autocallable_outcome(
            decided_on, pricing_env, env_t1, time_bump, lifecycle_state)
        triggered = _reset_trigger_at_t0(product, pricing_env, lifecycle_state)
    elif isinstance(product, (BarrierOption, DoubleBarrierOption, OneTouchOption, DoubleOneTouchOption,
                              SingleSharkfinOption, DoubleSharkfinOption)):
        knocked_in, ended_pay = _barrier_outcome(product, pricing_env, lifecycle_state)
    elif isinstance(product, AccumulatorOption):
        fixed_pv, accumulator_ended = _accumulator_t0(product, pricing_env, env_t1, time_bump)

    if ended_pay is not None:
        return ThetaShift(shifted, env_t1, lifecycle_state, fixed_pv, (product, pricing_env, ended_pay, time_bump),
                          time_bump)
    shifted.time_shift(time_bump, bumped_date, env_t1, keep_landing=True)
    if accumulator_ended:                               # no engine prices a terminated accumulator: its booked value
        from quantark.asset.equity.engine.accumulator_valuation import realized_value
        return ThetaShift(shifted, env_t1, lifecycle_state, fixed_pv, None, time_bump,
                          settled_value=realized_value(shifted, env_t1))
    if knocked_in:                                      # carried on the product, as every autocallable engine reads it
        shifted._otc_lifecycle_knocked_in = True
    elif triggered:                                     # a KO-reset's trigger, carried as the lifecycle tracker does
        shifted.triggered_at_valuation = True
    if arrears is not None and getattr(shifted, "has_memory_coupon", False):
        shifted.coupon_config = replace(shifted.coupon_config, initial_coupon_arrears=float(arrears))
    return ThetaShift(shifted, env_t1, state_t1, fixed_pv, None, time_bump)


def carried_ended_value(shift: ThetaShift, value_t0: float) -> float:
    """A ``t0`` value of a contract ``t0`` ended, at ``t1``: re-discounted from its payment, 0 once paid within the
    bump. Cash legs riding on the ended contract settle with it and carry the same way."""
    _product_t0, env_t0, payment_time, time_bump = shift.ended_at_t0
    return _carried_to_t1(value_t0, payment_time, env_t0, shift.env, time_bump)


def shift_cash_legs(legs, shift: ThetaShift) -> list:
    """The trade's cash legs moved with the product (a leg observation on ``t1`` kept at 0, as the product keeps
    it); a leg whose observations are all past drops out. A leg placed on the environment's clock is rolled by whole
    days from its booked times and placed again on the ``t1`` environment, as a valuation on ``t1`` does."""
    from quantark.cashleg.booking import legs_on_environment_clock, legs_seen_from

    time_bump = shift.time_bump
    moved = []
    for leg in legs:
        placed_from = getattr(leg, "placed_from", None)
        if placed_from is not None:
            booked, day = placed_from
            seen = legs_seen_from([booked], day, shift.env.valuation_date)
            moved.extend(legs_on_environment_clock(seen, shift.product, shift.env))
            continue
        shift = getattr(leg, "time_shift", None)
        shifted = shift(time_bump, keep_landing=True) if callable(shift) else leg
        if shifted is not None:
            moved.append(shifted)
    return moved


def bumped_value(engine, shift: ThetaShift) -> float:
    """The bumped contract's value: when ``t0`` ended it, the engine's own ``t0`` value re-discounted to ``t1``
    (0 once paid within the bump); else the engine's price with the carried state. Plus the carried receivable."""
    if shift.settled_value is not None:
        return shift.settled_value + shift.fixed_pv
    if shift.ended_at_t0 is not None:
        product_t0, env_t0, _payment_time, _time_bump = shift.ended_at_t0
        value_t0 = _price(engine, product_t0, env_t0, shift.lifecycle_state)
        return carried_ended_value(shift, value_t0) + shift.fixed_pv
    if shift.lifecycle_state is not None and not getattr(engine, "supports_lifecycle_state", False):
        raise CapabilityError(
            f"{type(engine).__name__} cannot carry the caller's lifecycle state into theta "
            "(it does not support lifecycle_state)")
    return _price(engine, shift.product, shift.env, shift.lifecycle_state) + shift.fixed_pv


def bumped_trade_value(bump_engine, shift: ThetaShift, legs, *, streams, unit_of):
    """``(npv, leg_sum)`` of a trade with cash legs at ``t1``, one ``price_with_events`` solve.

    When ``t0`` ended the contract, the trade's ``t0`` values (product and legs, on the ``t0`` distribution) are
    carried to ``t1``; else the bumped product is solved and the legs, moved with it, are valued on its distribution.
    ``unit_of(env)`` is the caller's unit notional."""
    from quantark.cashleg.leg_valuator import value_leg

    if shift.settled_value is not None:
        if legs:
            raise CapabilityError("theta: cash legs on a contract settled at the as-of date have no distribution")
        return shift.settled_value + shift.fixed_pv, 0.0
    if shift.ended_at_t0 is not None:
        product_t0, env_t0, _payment_time, _time_bump = shift.ended_at_t0
        result = bump_engine.price_with_events(product_t0, env_t0, streams=streams)
        unit = unit_of(env_t0)
        legs_t0 = sum(value_leg(leg, result.event_distribution, env_t0, unit) for leg in legs)
        return (carried_ended_value(shift, float(result.npv)) + shift.fixed_pv,
                carried_ended_value(shift, legs_t0))
    result = bump_engine.price_with_events(shift.product, shift.env, streams=streams)
    unit = unit_of(shift.env)
    moved = shift_cash_legs(legs, shift)
    return (float(result.npv) + shift.fixed_pv,
            sum(value_leg(leg, result.event_distribution, shift.env, unit) for leg in moved))


def bumped_trade_value_folded(bump_engine, shift: ThetaShift, legs, *, quantity, unit_of, mode):
    """``bumped_trade_value`` with the cash legs folded into the bumped solve (ship spec D13).

    Returns a ``FoldedTradeValue`` at ``t1`` whose ``total`` is ``quantity·npv + Σ leg PV`` with
    ``npv`` carrying ``fixed_pv`` exactly as ``bumped_trade_value``'s does. A contract ``t0`` settled
    refuses legs; one ``t0`` ended keeps the event route (its ``t0`` values carried to ``t1`` — an ended
    contract's solve is its short-circuit); a live one folds the moved legs onto the bumped product,
    the overlay rebuilt from the bumped market."""
    from quantark.cashleg.folding import FoldMode, FoldedTradeValue, ensure_foldable, folded_trade_value
    from quantark.util.exceptions import ValidationError
    from quantark.util.numerical import almost_equal

    ensure_foldable(legs)                               # every branch refuses what the fold refuses (CP1)
    q = float(quantity)
    if almost_equal(q, 0.0, tol=0.0):
        raise ValidationError("a position with quantity 0 has no product unit to fold its cash legs onto")
    if shift.settled_value is not None:
        if legs:
            raise CapabilityError("theta: cash legs on a contract settled at the as-of date have no distribution")
        npv = shift.settled_value + shift.fixed_pv
        return FoldedTradeValue(total=q * npv, npv=npv if mode is FoldMode.DRILLDOWN else None)
    if shift.ended_at_t0 is not None:
        from quantark.cashleg.leg_valuator import value_leg

        product_t0, env_t0, _payment_time, _time_bump = shift.ended_at_t0
        streams = frozenset().union(*(leg.required_event_types() for leg in legs)) if legs else frozenset()
        result = bump_engine.price_with_events(product_t0, env_t0, streams=streams)
        unit = unit_of(env_t0)
        per_leg = {leg.leg_id: carried_ended_value(shift, value_leg(leg, result.event_distribution, env_t0, unit))
                   for leg in legs}
        npv = carried_ended_value(shift, float(result.npv)) + shift.fixed_pv
        legs_t0 = sum(value_leg(leg, result.event_distribution, env_t0, unit) for leg in legs)
        total = q * npv + carried_ended_value(shift, legs_t0)
        if mode is FoldMode.DRILLDOWN:
            return FoldedTradeValue(total=total, npv=npv, per_leg=per_leg)
        return FoldedTradeValue(total=total)
    moved = shift_cash_legs(legs, shift)
    value = folded_trade_value(bump_engine, shift.product, shift.env, moved, quantity=q,
                               unit_notional=unit_of(shift.env), mode=mode)
    npv = None if value.npv is None else value.npv + shift.fixed_pv
    return FoldedTradeValue(total=value.total + q * shift.fixed_pv, npv=npv, per_leg=value.per_leg)
