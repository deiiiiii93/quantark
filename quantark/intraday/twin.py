"""Float-time numerical twin of a contract for a given valuation instant.

Engines never see dates in intraday mode. The twin carries seconds-exact
ACT/365 calendar fractions from the valuation timestamp, the contract's own
cash amounts (through positional accrual factors), and a TIME-based lifecycle
ledger. It is a deep copy: the caller's product is untouched. Every twin
re-resolves its own cash and must reproduce the contractual table, else it
fails closed — a twin that pays different amounts is a different contract.
"""
from __future__ import annotations

import re
from copy import deepcopy
from dataclasses import dataclass, replace
from datetime import date, datetime
from types import MappingProxyType
from typing import Mapping, Optional, Tuple

from quantark.asset.equity.lifecycle import (COUPON_ARREARS_INDICES, AutocallableLifecycleState,
                                             LifecycleCashflowLedger, RealizedCashflow, ValuationPoint)
from quantark.asset.equity.product.option.ko_reset_snowball_option import LIFECYCLE_TRIGGERED
from quantark.asset.equity.product.option.observation_schedule import ObservationRecord, ObservationSchedule
from quantark.asset.equity.settlement import SettlementConvention, SettlementLagUnit
from quantark.execution.errors import CapabilityError
from quantark.intraday.events import ContractEvent, ContractTimeline, EventKind, EventPhase, phoenix_coupon_fractions
from quantark.intraday.provisional import ASSUMED, DETERMINATION_TIMESTAMP, PAYMENT_TIMESTAMP, LifecycleReconstruction
from quantark.intraday.timestamp import calendar_year_fraction, to_utc
from quantark.param import FlatRateCurve, FlatVolSurface, FlatDividendYield, SpotQuote
from quantark.priceenv import PricingEnvironment
from quantark.util.exceptions import ValidationError
from quantark.util.numerical import is_close

_CASH_REL_TOL = 1e-12
_CASH_ABS_TOL = 1e-12
#: a knock-in-termination snowball's settlement is ``knock-in:{record}`` (spec 2026-12-10 N1)
_TRACKER_IDS = {"knock-out": EventKind.KO, "coupon": EventKind.COUPON, "knock-in": EventKind.KI}


@dataclass(frozen=True)
class NumericalContract:
    product: object                       # float-time deep copy; engines see ONLY this (None once terminated)
    lifecycle_state: Optional[object]     # time-based AutocallableLifecycleState (ValuationPoint(time=0.0)); None without lifecycle
    remaining_events: Tuple[ContractEvent, ...]
    event_taus: Mapping[str, float]       # event_id -> tau (years from valuation); tau == 0.0 only under BEFORE
    maturity_tau: float
    knocked_in: bool
    terminated: bool                      # state is not alive (KO'd / matured): no contingent claim remains
    pending_cashflows: Tuple[Tuple[str, float, float], ...]   # (cashflow_id, amount, payment_tau) with payment_tau > 0
    paid_cash: float                      # sum of ledger amounts with payment_tau <= 0


def _settlement(lag: float) -> Optional[SettlementConvention]:
    if lag < 0.0:
        raise ValidationError("terminal payment before determination")
    return SettlementConvention(lag=lag, lag_unit=SettlementLagUnit.YEAR_FRACTION) if lag > 0.0 else None


def _clear_dates(twin) -> None:
    for name in ("initial_date", "exercise_date", "settlement_date", "maturity_date"):
        if hasattr(twin, name):
            setattr(twin, name, None)


def _period(record):
    """A source record's accrual period, carried onto the twin as an explicit period: the twin clears its dates and
    re-times its records, and its cash stays the source contract's (accrual time spec §6)."""
    return None if record.accrual is None else replace(record.accrual, terms=None)


def _rekey(twin) -> None:
    """The twin carries its source contract's record and terminal periods on purpose: they are explicit (a
    re-validation keeps them), and the stale-terms guard is keyed to the twin's own changed terms."""
    from quantark.asset.equity.product.option.accrual_build import snapshot_terms
    twin._terminal_accrual_explicit = True
    snapshot_terms(twin)


def _pick(value, indices):
    """A per-observation list restricted to ``indices``; scalars pass through."""
    return [value[i] for i in indices] if isinstance(value, (list, tuple)) else value


def _cash_env(ts: datetime, product) -> PricingEnvironment:
    """Market-free environment used only to re-resolve the twin's own cash table."""
    return PricingEnvironment(rate_curve=FlatRateCurve(0.0), valuation_date=ts,
                              spot_quote=SpotQuote(float(getattr(product, "initial_price", 1.0)) or 1.0),
                              vol_surface=FlatVolSurface(0.2), div_yield=FlatDividendYield(0.0))


def _autocallable_twin(product, timeline: ContractTimeline, remaining, ts: datetime, state):
    from quantark.asset.equity.product.option.ki_termination_snowball_option import KnockInTerminationSnowballOption
    from quantark.asset.equity.product.option.phoenix_option import PhoenixOption
    phoenix = type(product) is PhoenixOption
    # a knock-in-termination snowball's knock-in records carry the settlement the note pays at (the timeline's)
    ki_settles = type(product) is KnockInTerminationSnowballOption
    twin = deepcopy(product)
    kos = [e for e in remaining if e.kind is EventKind.KO]
    kis = [e for e in remaining if e.kind is EventKind.KI]
    coupons = [e for e in remaining if e.kind is EventKind.COUPON]
    if not kos:
        raise ValidationError("a live autocallable needs at least one remaining KO observation")
    principal = twin.initial_price * twin.contract_multiplier if twin.payoff_config.include_principal else 0.0
    unit = twin.initial_price * twin.contract_multiplier
    src = list(product.barrier_config.ko_observation_schedule.records)
    records = []
    for e in kos:
        rate = src[e.index].return_rate
        rate = float(product.get_ko_rate_at(e.index)) if rate is None else float(rate)
        records.append(ObservationRecord(observation_time=calendar_year_fraction(ts, e.timestamp), barrier=e.barrier,
                                         return_rate=rate, settlement_time=calendar_year_fraction(ts, e.payment_timestamp),
                                         accrual=_period(src[e.index])))
    if phoenix:
        if [c.index for c in coupons] != [k.index for k in kos]:
            raise ValidationError("Phoenix coupon events must align with the remaining KO events")
        memory = int(getattr(state, "coupon_memory_count", 0) or 0) if state is not None else 0
        # Memory arrives as a COUNT of missed periods, so it only reconstructs an amount when
        # every period is worth the same: a declared fixed fraction, or a per-period rate
        # (whose fraction is 1 by construction).
        fixed = twin.coupon_config.fixed_coupon_year_fraction
        if memory and fixed is None and product.is_coupon_rate_annualized:
            raise CapabilityError("aged Phoenix coupon memory needs fixed_coupon_year_fraction on the float-time twin")
        # Outstanding arrears reach the stateless engines (PDE, MC) on the twin itself;
        # QUAD V2 takes the lifecycle state too and rebuilds the same total from the count,
        # which then carries it: the amount here must state the same debt, so neither
        # carrier double counts.
        arrears = memory * float(product.get_coupon_payoff(0, year_fraction=1.0 if fixed is None else fixed))
    indices = [e.index for e in kos]
    bc = twin.barrier_config
    ko_schedule = ObservationSchedule(records=records, aggregation_mode=bc.ko_observation_schedule.aggregation_mode,
                                      frequency=bc.ko_observation_schedule.frequency)
    kwargs = dict(ko_barrier=_pick(bc.ko_barrier, indices), ko_rate=_pick(bc.ko_rate, indices),
                  ko_observation_dates=None, ko_observation_schedule=ko_schedule)
    if product.has_ki_barrier and timeline.continuous_ki_barrier is None:
        ki_src = list(product.barrier_config.ki_observation_schedule.records)
        ki_records = [ObservationRecord(observation_time=calendar_year_fraction(ts, e.timestamp), barrier=e.barrier,
                                        accrual=_period(ki_src[e.index]),
                                        **({"settlement_time": calendar_year_fraction(ts, e.payment_timestamp)}
                                           if ki_settles else {})) for e in kis]
        ki_indices = [e.index for e in kis]
        if ki_records:
            kwargs.update(ki_barrier=_pick(bc.ki_barrier, ki_indices), ki_observation_dates=None,
                          ki_observation_schedule=ObservationSchedule(records=ki_records))
        else:
            kwargs.update(ki_observation_dates=None, ki_observation_schedule=ObservationSchedule(records=[]))
    twin.barrier_config = replace(bc, **kwargs)
    twin.accrual_config = replace(twin.accrual_config,
                                  accrual_factors=_pick(product.accrual_config.accrual_factors, indices))
    if phoenix:
        twin.coupon_config = replace(twin.coupon_config, coupon_barrier=_pick(twin.coupon_config.coupon_barrier, indices),
                                     initial_coupon_arrears=arrears)
    terminal = timeline.terminal()
    twin.maturity = calendar_year_fraction(ts, terminal.timestamp)
    twin.tenor = timeline.contractual_tenor
    _clear_dates(twin)
    twin.settlement_convention = _settlement(calendar_year_fraction(ts, terminal.payment_timestamp) - twin.maturity)
    _rekey(twin)
    setattr(twin, "_otc_lifecycle_knocked_in", bool(state.knocked_in) if state is not None else False)
    _verify_autocallable_cash(twin, kos, coupons, ts, phoenix)
    return twin


def _ko_reset_twin(product, timeline: ContractTimeline, remaining, ts: datetime, state, schedule_env):
    """Float-time KO-reset snowball carrying both KO schedules.

    Each twin record carries its source record's accrual period and the twin keeps
    the source's terminal periods, so its cash and both contract tenors are the
    contract's (accrual time spec §6); that is verified, else fail closed.
    """
    from quantark.intraday.events import ko_reset_records
    twin = deepcopy(product)
    bc, pbc = twin.barrier_config, twin.post_barrier_config
    pre_all = [e for e in timeline.events if e.kind is EventKind.KO and e.regime == "pre"]
    if not pre_all:
        raise ValidationError("a KO-reset snowball needs a pre-KI KO schedule")

    def schedule(config, regime):
        events = [e for e in remaining if e.kind is EventKind.KO and e.regime == regime]
        src = list(config.ko_observation_schedule.records)
        records = []
        for e in events:
            rate = src[e.index].return_rate
            rate = float(product._get_barrier_at(config.ko_rate, e.index, "KO rate")) if rate is None else float(rate)
            records.append(ObservationRecord(observation_time=calendar_year_fraction(ts, e.timestamp), barrier=e.barrier,
                                             return_rate=rate, settlement_time=calendar_year_fraction(ts, e.payment_timestamp),
                                             accrual=_period(src[e.index])))
        indices = [e.index for e in events]
        barrier = _pick(config.ko_barrier, indices) if indices else (
            config.ko_barrier[-1] if isinstance(config.ko_barrier, (list, tuple)) else config.ko_barrier)
        rate = _pick(config.ko_rate, indices) if indices else (
            config.ko_rate[-1] if isinstance(config.ko_rate, (list, tuple)) else config.ko_rate)
        new = replace(config, ko_barrier=barrier, ko_rate=rate, ko_observation_dates=None,
                      ko_observation_schedule=ObservationSchedule(records=records,
                                                                  aggregation_mode=config.ko_observation_schedule.aggregation_mode,
                                                                  frequency=config.ko_observation_schedule.frequency))
        return new, events

    pre_config, pre_events = schedule(bc, "pre")
    post_config, post_events = schedule(pbc, "post")
    if product.has_ki_barrier and timeline.continuous_ki_barrier is None:
        kis = [e for e in remaining if e.kind is EventKind.KI]
        ki_src = list(bc.ki_observation_schedule.records)
        ki_records = [ObservationRecord(observation_time=calendar_year_fraction(ts, e.timestamp), barrier=e.barrier,
                                        accrual=_period(ki_src[e.index])) for e in kis]
        pre_config = replace(pre_config, ki_barrier=_pick(bc.ki_barrier, [e.index for e in kis]) if kis else bc.ki_barrier,
                             ki_observation_dates=None, ki_observation_schedule=ObservationSchedule(records=ki_records))
        trigger = getattr(product, "reset_trigger_barrier", None)
        if isinstance(trigger, (list, tuple)):
            # a per-record reset trigger keeps the levels of the knock-in records still ahead, as ``ki_barrier``
            twin.reset_trigger_barrier = (_pick(trigger, [e.index for e in kis]) if kis else trigger[-1])
    twin.barrier_config, twin.post_barrier_config = pre_config, post_config
    ac = product.accrual_config
    twin.accrual_config = replace(ac, accrual_factors=_pick(ac.accrual_factors, [e.index for e in pre_events]),
                                  post_accrual_factors=_pick(ac.post_accrual_factors, [e.index for e in post_events]))
    terminal = timeline.terminal()
    twin.maturity = calendar_year_fraction(ts, terminal.timestamp)
    _clear_dates(twin)
    twin.settlement_convention = _settlement(calendar_year_fraction(ts, terminal.payment_timestamp) - twin.maturity)
    if timeline.first_schedule_payment is not None:
        # The contract pays the note that ends with schedule 1 on its explicit settlement date (spec D33), which the
        # cleared date cannot say on the float clock: the twin carries that payment as a time (spec D34), so every
        # engine reads it through ``first_schedule_settlement`` as it reads the dated contract's.
        twin.first_schedule_settlement_time = calendar_year_fraction(ts, timeline.first_schedule_payment)
    elif "first_schedule_settlement_time" in vars(twin):
        del twin.first_schedule_settlement_time          # a numeric source's own time is on its own clock
    _rekey(twin)
    setattr(twin, "_otc_lifecycle_knocked_in", bool(state.knocked_in))
    setattr(twin, "_otc_lifecycle_knock_in_anchor", getattr(state, "knock_in_anchor", None))
    if getattr(product, "has_reset_trigger", False):
        # the reconstructed trigger state (spec 2026-12-10 A17): the twin's ``triggered_at_valuation``
        setattr(twin, LIFECYCLE_TRIGGERED, bool(getattr(state, "triggered", False)))
    env = _cash_env(ts, twin)
    # Past its first schedule only a knocked-in contract is alive (it runs on the second schedule to the end);
    # one that is not knocked in matured when that schedule ended, and a checkpoint calling it alive is wrong.
    twin.require_alive(env, bool(state.knocked_in))
    for config, events in ((pre_config, pre_events), (post_config, post_events)):
        records = ko_reset_records(twin, config, env)
        if len(records) != len(events):
            raise ValidationError("KO-reset twin resolves a different number of KO observations")
        for (_rec, _src, _rate, cash), e in zip(records, events):
            if not is_close(cash, e.cash, rel_tol=_CASH_REL_TOL, abs_tol=_CASH_ABS_TOL):
                raise CapabilityError(f"KO-reset twin {e.event_id} pays {cash!r}, the contract pays {e.cash!r}")
    # The pre-KI tenor scales the not-knocked-in rebate alone. Once the first schedule has ended nothing reads it,
    # and an emptied schedule cannot reproduce it, so it is verified only while that schedule is live.
    tenors = ("_resolve_post_contract_tenor",) if not pre_events else (
        "_resolve_pre_contract_tenor", "_resolve_post_contract_tenor")
    for name in tenors:
        got, want = float(getattr(twin, name)(env)), float(getattr(product, name)(schedule_env))
        if not is_close(got, want, rel_tol=_CASH_REL_TOL, abs_tol=_CASH_ABS_TOL):
            raise CapabilityError(f"KO-reset twin {name} = {got!r}, contract {want!r}")
    return twin


def _verify_autocallable_cash(twin, kos, coupons, ts, phoenix) -> None:
    resolved = twin.resolve_ko_observations(_cash_env(ts, twin))
    if len(resolved) != len(kos):
        raise ValidationError(f"twin resolves {len(resolved)} KO observations for {len(kos)} remaining events")
    for r, e in zip(resolved, kos):
        if not is_close(float(r.payoff), e.cash, rel_tol=_CASH_REL_TOL, abs_tol=_CASH_ABS_TOL):
            raise ValidationError(f"twin KO[{e.index}] pays {r.payoff!r}, contract pays {e.cash!r}")
    if phoenix:
        fractions = phoenix_coupon_fractions(twin, [r.observation_time for r in resolved])
        for i, (f, c) in enumerate(zip(fractions, coupons)):
            amount = float(twin.get_coupon_payoff(i, year_fraction=f))
            if not is_close(amount, c.cash, rel_tol=_CASH_REL_TOL, abs_tol=_CASH_ABS_TOL):
                raise ValidationError(f"twin coupon[{c.index}] pays {amount!r}, contract pays {c.cash!r}")


def _vanilla_twin(product, timeline: ContractTimeline, remaining, ts: datetime):
    """Float-time twin of a European or American vanilla: one terminal event, exercise from the valuation instant.

    The twin's expiry is the seconds-exact time to the terminal instant. A European pays at the terminal payment
    instant, whatever the settlement (a date, a day-based lag): the twin's year-fraction lag is that interval.
    An American's exercise nodes are floats on the intraday clock and have no calendar date, so the settlement of an
    EARLY exercise is the product's convention applied to the node: a zero lag or a year-fraction lag carry over
    exactly; a day-based lag needs a date at every node and is refused. An explicit settlement date (or a lag unit
    mismatch) that makes the terminal payment differ from the early-exercise payment is refused too: the single
    year-fraction lag of the twin would move one of the two.
    """
    from quantark.asset.equity.product.option.american_option import AmericanOption
    terminal = timeline.terminal()
    name = type(product).__name__
    if terminal not in remaining:
        raise ValidationError(f"the {name}'s terminal fixing is already history; a product without a lifecycle "
                              "ledger has nothing left to value in intraday mode")
    maturity = calendar_year_fraction(ts, terminal.timestamp)
    terminal_lag = calendar_year_fraction(ts, terminal.payment_timestamp) - maturity
    lag = terminal_lag
    if isinstance(product, AmericanOption):
        convention = getattr(product, "settlement_convention", None)
        if convention is None or float(convention.lag) == 0.0:
            early_lag = 0.0
        elif convention.lag_unit is SettlementLagUnit.YEAR_FRACTION:
            early_lag = float(convention.lag)
        else:
            raise CapabilityError(f"an American option's early exercise settles {convention.lag:g} "
                                  f"{convention.lag_unit.name.lower()} after the exercise node, which needs a calendar date "
                                  "at every node; the intraday clock's exercise nodes are floats")
        if not is_close(early_lag, terminal_lag, rel_tol=1e-9, abs_tol=1e-9):
            raise CapabilityError(f"an American option's terminal payment lags its expiry by {terminal_lag:.9g} years "
                                  f"but its early exercise by {early_lag:.9g}: one year-fraction lag cannot carry both "
                                  "(an explicit settlement date governs the terminal payment only)")
        lag = early_lag
    twin = deepcopy(product)
    twin.maturity = maturity
    _clear_dates(twin)
    twin.settlement_convention = _settlement(lag)
    return twin


def _dcn_twin(product, timeline: ContractTimeline, remaining, ts: datetime, state, cal):
    """The DCN's remaining contract placed on the intraday clock (scenario-grid spec D16).

    A dated DCN cannot be placed at an instant: its environment axis (``env_times``) normalises both ends to calendar
    dates, so 10:00 and the close of one day price alike and every later close sits on whole days. The twin keeps the
    dated contract -- the remaining daily-KI dates and monthly rows of the whole contract (``dcn_contract``), the
    reconstructed knock-in as ``knocked_in_at_valuation``, every cash amount and accrual as booked -- and carries the
    seconds-exact calendar fraction of every remaining fixing and payment instant through the opt-in
    ``DCNOption.with_event_times``. Its own cash table must reproduce the timeline's, else it fails closed.
    """
    from quantark.asset.equity.product.option.dcn_option import DCNEventTimes
    from quantark.intraday.events import _payment, dcn_contract, dcn_row_cash

    contract = dcn_contract(product)
    s = contract.schedule
    last = len(s.monthly) - 1
    kis = [e for e in remaining if e.kind is EventKind.KI]
    row_events = {}
    for e in remaining:
        if e.kind in (EventKind.KO, EventKind.COUPON):
            row_events.setdefault(e.index, {})[e.kind] = e
        elif e.kind is EventKind.TERMINAL:
            row_events.setdefault(last, {})[e.kind] = e
    if last not in row_events:
        raise ValidationError("a live DCN needs its final observation ahead of the valuation instant")
    rows = sorted(row_events)
    ki_dates = [s.daily_ki_dates[e.index] for e in kis]
    for j in rows:
        if s.monthly[j].observation_date not in ki_dates:
            raise ValidationError(f"DCN row {j} is ahead but its daily-KI date {s.monthly[j].observation_date:%Y-%m-%d} "
                                  "is not")
    pay = contract.payment_dates()
    coupon_pay, ko_pay = [], []
    for j in rows:
        events = row_events[j]
        row_ts = next(iter(events.values())).timestamp
        # a row that is not coupon (KO) eligible has no such event; its payment time is never read by the engines,
        # and is still the contract's: the row's payment date at the session calendar's payment time
        coupon_pay.append(events[EventKind.COUPON].payment_timestamp if EventKind.COUPON in events else _payment(
            cal, timestamp=None, dt=pay.coupon_payment_dates[j], tau=None, origin=None, fallback=row_ts))
        ko_pay.append(events[EventKind.KO].payment_timestamp if EventKind.KO in events else _payment(
            cal, timestamp=None, dt=pay.ko_payment_dates[j], tau=None, origin=None, fallback=row_ts))
    times = DCNEventTimes(ki_times=tuple(calendar_year_fraction(ts, e.timestamp) for e in kis),
                          coupon_payment_times=tuple(calendar_year_fraction(ts, p) for p in coupon_pay),
                          ko_payment_times=tuple(calendar_year_fraction(ts, p) for p in ko_pay),
                          loss_payment_time=calendar_year_fraction(ts, timeline.terminal().payment_timestamp))
    local = ts.astimezone(cal.tz)
    contract.schedule = replace(s, monthly=tuple(s.monthly[j] for j in rows), daily_ki_dates=tuple(ki_dates),
                                valuation_date=datetime(local.year, local.month, local.day))
    contract.knocked_in_at_valuation = bool(state.knocked_in)
    contract.validate()
    twin = contract.with_event_times(times)
    coupon_cash, ko_cash = dcn_row_cash(twin)
    for k, j in enumerate(rows):
        for kind, cash in ((EventKind.COUPON, coupon_cash[k]), (EventKind.KO, ko_cash[k])):
            event = row_events[j].get(kind)
            if event is not None and not is_close(cash, event.cash, rel_tol=_CASH_REL_TOL, abs_tol=_CASH_ABS_TOL):
                raise ValidationError(f"twin {event.event_id} pays {cash!r}, contract pays {event.cash!r}")
    return twin


def _digital_twin(product, timeline: ContractTimeline, remaining, ts: datetime):
    terminal = timeline.terminal()
    if terminal not in remaining:
        raise ValidationError("the digital's terminal fixing is already history; a product without a lifecycle "
                              "ledger has nothing left to value in intraday mode")
    twin = deepcopy(product)
    twin.maturity = calendar_year_fraction(ts, terminal.timestamp)
    _clear_dates(twin)
    twin.settlement_convention = _settlement(calendar_year_fraction(ts, terminal.payment_timestamp) - twin.maturity)
    return twin


def event_for_cashflow(cf: RealizedCashflow, timeline: ContractTimeline, tz=None) -> Optional[ContractEvent]:
    """The contract event a tracker cashflow id names.

    Autocallable tracker ids carry the schedule index ("knock-out:4", "coupon:2",
    "maturity"); barrier tracker ids carry the determination date ("ko:<date>",
    "expiry:<date>"). A flow the intraday layer assumed itself names no event.
    """
    dcn = re.fullmatch(r"dcn:(knock-out|coupon|loss):(\d{4}-\d{2}-\d{2})", cf.cashflow_id)
    if dcn is not None:          # the DCN run tracker keys its flows by kind and observation date
        kind = {"knock-out": EventKind.KO, "coupon": EventKind.COUPON, "loss": EventKind.TERMINAL}[dcn.group(1)]
        day = date.fromisoformat(dcn.group(2))
        same_day = [e for e in timeline.events if e.kind is kind
                    and (e.timestamp.astimezone(tz) if tz is not None else e.timestamp).date() == day]
        return same_day[0] if len(same_day) == 1 else None
    if cf.cashflow_id == "maturity" or cf.cashflow_id.startswith("expiry:"):
        return timeline.terminal()
    match = re.fullmatch(r"(knock-out|coupon|knock-in):(\d+)", cf.cashflow_id)
    if match is not None:
        kind, index = _TRACKER_IDS[match.group(1)], int(match.group(2))
        return next((e for e in timeline.events if e.kind is kind and e.index == index), None)
    if cf.cashflow_id.startswith("ko:") and not cf.metadata.get(ASSUMED) and cf.determination_date is not None:
        day = cf.determination_date.date()
        same_day = [e for e in timeline.events if e.kind is EventKind.KO
                    and (e.timestamp.astimezone(tz) if tz is not None else e.timestamp).date() == day]
        return same_day[0] if len(same_day) == 1 else None
    return None


def _arrears_cash(cf: RealizedCashflow, event: ContractEvent, timeline: ContractTimeline) -> float:
    """Contract cash of the memorized coupon periods this flow settled alongside its own.

    A Phoenix memory coupon is one ledger entry paying several contractual
    periods, so reconciling it against a single period's amount would reject a
    correct settlement. The tracker names the periods it released; each one is
    looked up in the contract's own cash table and summed.
    """
    released = cf.metadata.get(COUPON_ARREARS_INDICES) or ()
    if not released:
        return 0.0
    if event.kind is not EventKind.COUPON:
        raise ValidationError(f"cashflow {cf.cashflow_id!r} claims coupon arrears {tuple(released)} but settles a "
                              f"{event.kind.value} event")
    total = 0.0
    for index in released:
        arrear = next((e for e in timeline.events if e.kind is EventKind.COUPON and e.index == int(index)), None)
        if arrear is None:
            raise ValidationError(f"cashflow {cf.cashflow_id!r} settles memorized coupon period {index}, which this "
                                  "contract timeline does not contain")
        total += arrear.cash
    return total


def place_cashflow(cf: RealizedCashflow, timeline: ContractTimeline, cal):
    """(determination instant, payment instant, contract event or None) of a dated ledger flow; cash-checked."""
    if cf.determination_date is None:
        raise ValidationError(f"cashflow {cf.cashflow_id!r} is time-based; intraday mode places dated ledgers only")
    if DETERMINATION_TIMESTAMP in cf.metadata:
        return (datetime.fromisoformat(cf.metadata[DETERMINATION_TIMESTAMP]),
                datetime.fromisoformat(cf.metadata[PAYMENT_TIMESTAMP]), None)
    event = event_for_cashflow(cf, timeline, cal.tz)
    # a terminal event carries no contractual cash (cash=None): nothing to reconcile against
    expected = None if event is None or event.cash is None else event.cash + _arrears_cash(cf, event, timeline)
    if event is None and cf.cashflow_id.startswith("ko:") and timeline.continuous_barrier is not None:
        expected = timeline.continuous_barrier.hit_cash            # a continuous barrier touched at a close
    if expected is not None and not is_close(float(cf.amount), float(expected), rel_tol=_CASH_REL_TOL, abs_tol=_CASH_ABS_TOL):
        raise CapabilityError(f"ledger cash {cf.amount!r} for {cf.cashflow_id!r} differs from the contract's "
                              f"{expected!r} (the daily lifecycle tracker and the engines disagree on this amount); "
                              "not in the intraday inventory")
    if event is not None and event.kind is not EventKind.TERMINAL:
        if event.payment_timestamp.astimezone(cal.tz).date() != cf.payment_date.date():
            raise ValidationError(f"cashflow {cf.cashflow_id!r} pays on {cf.payment_date.date()} but its contract event "
                                  f"pays on {event.payment_timestamp.astimezone(cal.tz).date()}")
        return event.timestamp, event.payment_timestamp, event
    d = cf.determination_date.date()
    if event is not None:
        det_ts = event.timestamp
    else:
        det_ts = cal.close_at(d) if cal.is_trading_day(d) else cal.payment_at(d)
    pay_ts = max(cal.payment_at(cf.payment_date.date()), det_ts, key=to_utc)
    if event is not None and event.payment_timestamp.astimezone(cal.tz).date() == cf.payment_date.date():
        pay_ts = event.payment_timestamp
    return det_ts, pay_ts, event


def _time_based_state(state, timeline: ContractTimeline, ts: datetime, cal):
    flows = []
    for cf in state.ledger.cashflows:
        det_ts, pay_ts, _ = place_cashflow(cf, timeline, cal)
        flows.append(RealizedCashflow(cashflow_id=cf.cashflow_id, event_type=cf.event_type, amount=cf.amount,
                                      determination_time=calendar_year_fraction(ts, det_ts),
                                      payment_time=calendar_year_fraction(ts, pay_ts), metadata=dict(cf.metadata)))
    new = deepcopy(state)
    new.ledger = LifecycleCashflowLedger(flows)
    new.valuation_point = ValuationPoint(time=0.0)
    return new


def _barrier_twin(product, timeline: ContractTimeline, remaining, ts: datetime, state):
    """Float-time barrier / touch product; a knocked-in barrier option is its European vanilla."""
    from quantark.asset.equity.product.option import EuropeanVanillaOption
    from quantark.asset.equity.product.option.barrier_option import BarrierOption
    terminal = timeline.terminal()
    if terminal not in remaining:
        raise ValidationError("the terminal fixing is history but the lifecycle is still alive")
    maturity = calendar_year_fraction(ts, terminal.timestamp)
    convention = _settlement(calendar_year_fraction(ts, terminal.payment_timestamp) - maturity)
    if isinstance(product, BarrierOption) and state.knocked_in:
        return EuropeanVanillaOption(strike=float(product.strike), option_type=product.option_type, maturity=maturity,
                                     contract_multiplier=float(product.contract_multiplier), settlement_convention=convention)
    twin = deepcopy(product)
    marks = [e for e in remaining if e.kind in (EventKind.KO, EventKind.KI)]
    if product.observation_schedule is not None:
        records = [ObservationRecord(observation_time=calendar_year_fraction(ts, e.timestamp), barrier=e.barrier,
                                     payoff=e.cash, settlement_time=calendar_year_fraction(ts, e.payment_timestamp))
                   for e in marks]
        twin.observation_schedule = ObservationSchedule(records=records,
                                                        aggregation_mode=product.observation_schedule.aggregation_mode,
                                                        frequency=product.observation_schedule.frequency)
    if hasattr(twin, "observation_dates"):
        twin.observation_dates = None
    twin.maturity = maturity
    _clear_dates(twin)
    twin.settlement_convention = convention
    if marks and not twin.observation_schedule.records:
        raise ValidationError("discrete barrier twin lost its remaining observations")
    return twin


def build_numerical_contract(product, timeline: ContractTimeline, reconstruction: LifecycleReconstruction, *,
                             valuation_timestamp: datetime, phase: EventPhase, session_calendar,
                             schedule_env=None) -> NumericalContract:
    from quantark.asset.equity.product.option.ko_reset_snowball_option import KnockOutResetSnowballOption
    ts = valuation_timestamp
    state = reconstruction.state
    remaining = timeline.remaining(ts, phase)
    taus = {e.event_id: calendar_year_fraction(ts, e.timestamp) for e in remaining}
    if any(t < 0.0 for t in taus.values()) or (phase is EventPhase.AFTER and any(t == 0.0 for t in taus.values())):
        raise ValidationError("remaining events must be strictly future (or at valuation under BEFORE)")
    from quantark.asset.equity.product.option.american_option import AmericanOption
    from quantark.asset.equity.product.option.barrier_option import BarrierOption
    from quantark.asset.equity.product.option.dcn_option import DCNOption
    from quantark.asset.equity.product.option.european_vanilla_option import EuropeanVanillaOption
    from quantark.asset.equity.product.option.one_touch_option import OneTouchOption
    if state is None:
        raise ValidationError("a reconstructed lifecycle state is required for every intraday product family")
    tstate = _time_based_state(state, timeline, ts, session_calendar)
    terminated = not tstate.alive
    if terminated:
        twin = None
    elif type(product) is DCNOption:
        twin = _dcn_twin(product, timeline, remaining, ts, state, session_calendar)
    elif type(product) is KnockOutResetSnowballOption:
        if schedule_env is None:
            raise ValidationError("a KO-reset twin needs the contract's schedule environment")
        twin = _ko_reset_twin(product, timeline, remaining, ts, state, schedule_env)
    elif hasattr(product, "barrier_config"):
        twin = _autocallable_twin(product, timeline, remaining, ts, state)
    elif type(product) in (BarrierOption, OneTouchOption):
        twin = _barrier_twin(product, timeline, remaining, ts, state)
    elif type(product) in (EuropeanVanillaOption, AmericanOption):
        twin = _vanilla_twin(product, timeline, remaining, ts)
    else:
        twin = _digital_twin(product, timeline, remaining, ts)
    pending, paid = [], 0.0
    for cf in tstate.ledger.cashflows:
        if cf.payment_time > 0.0:
            pending.append((cf.cashflow_id, float(cf.amount), float(cf.payment_time)))
        else:
            paid += float(cf.amount)
    return NumericalContract(product=twin, lifecycle_state=tstate, remaining_events=tuple(remaining),
                             event_taus=MappingProxyType(taus),
                             maturity_tau=calendar_year_fraction(ts, timeline.terminal().timestamp),
                             knocked_in=bool(getattr(state, "knocked_in", False)),
                             terminated=terminated, pending_cashflows=tuple(pending), paid_cash=paid)
