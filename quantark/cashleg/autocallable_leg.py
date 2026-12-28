"""Autocallable-driven cash legs (margin/backend/rebate/minimum-return).

These legs are contingent on the same KO (or Phoenix coupon) observation schedule
as the parent autocallable. They consume the parent's ``EventDistribution`` and
apply a per-observation accrual schedule with explicit, workbook-sourced
settlement times. Greeks flow through the existing position bump loop.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from enum import Enum
from typing import Optional, Sequence

import numpy as np

from quantark.cashleg.base import CashLeg, roll_payment_time
from quantark.cashleg.event_distribution import EventDistribution, EventType
from quantark.util.exceptions import ValidationError
from quantark.util.numerical import (
    Tolerance,
    almost_equal,
    is_zero,
    is_valid_number,
    same_instant,
    validate_positive,
)


class AutocallableLegType(Enum):
    """Label for an autocallable adjustment cash leg (no hidden behaviour)."""

    MARGIN = "margin"
    BACKEND_PREMIUM = "backend_premium"
    BACKEND_INTEREST = "backend_interest"
    REBATE = "rebate"
    MINIMUM_RETURN = "minimum_return"


class PvFormula(Enum):
    """How the discounted contingent return R maps to leg PV."""

    NORMAL = "normal"                                # PV = sign * R
    NOTIONAL_MINUS_PAYOFF = "notional_minus_payoff"  # PV = sign * (notional - R)


class AccrualBasis(Enum):
    """Which probability stream drives the contingent accruals."""

    KO_MATURITY = "ko_maturity"   # KO observation dates + terminal branch
    COUPON = "coupon"             # Phoenix coupon observations + terminal branch


_TERMINAL_BUCKETS = frozenset(
    {EventType.MATURITY_NO_KO, EventType.MATURITY_WITH_KI}
)
_BASIS_EVENT = {
    AccrualBasis.KO_MATURITY: EventType.KO,
    AccrualBasis.COUPON: EventType.COUPON,
}


@dataclass(frozen=True)
class AutocallableCashLeg(CashLeg):
    """KO/coupon-contingent return leg priced off a parent EventDistribution."""

    leg_type: Optional[AutocallableLegType] = None
    notional: float = 0.0
    rate: float = 0.0
    observation_schedule: Sequence[float] = ()
    accrual_factors: Sequence[float] = ()
    settlement_schedule: Sequence[float] = ()
    terminal_accrual_factor: float = 0.0
    terminal_settlement_time: float = 0.0
    pv_formula: PvFormula = PvFormula.NORMAL
    accrual_basis: AccrualBasis = AccrualBasis.KO_MATURITY
    terminal_events: frozenset = field(default_factory=lambda: _TERMINAL_BUCKETS)
    notional_settlement_time: Optional[float] = None

    def __post_init__(self) -> None:
        if self.leg_type is None or not isinstance(self.leg_type, AutocallableLegType):
            raise ValidationError("AutocallableCashLeg requires a valid leg_type")
        if not isinstance(self.pv_formula, PvFormula):
            raise ValidationError(f"Invalid PvFormula: {self.pv_formula}")
        if not isinstance(self.accrual_basis, AccrualBasis):
            raise ValidationError(f"Invalid AccrualBasis: {self.accrual_basis}")

        # notional is absolute per-unit => finite and non-negative.
        validate_positive(self.notional, "notional", allow_zero=True)
        if not is_valid_number(self.rate):
            raise ValidationError(f"rate must be finite, got {self.rate}")
        if not is_valid_number(self.terminal_accrual_factor):
            raise ValidationError("terminal_accrual_factor must be finite")
        if not is_valid_number(self.terminal_settlement_time) or self.terminal_settlement_time < 0.0:
            raise ValidationError("terminal_settlement_time must be finite and >= 0")

        n = len(self.observation_schedule)
        if not (len(self.accrual_factors) == n and len(self.settlement_schedule) == n):
            raise ValidationError(
                "observation_schedule, accrual_factors, settlement_schedule "
                f"must share one length; got {n}, {len(self.accrual_factors)}, "
                f"{len(self.settlement_schedule)}"
            )

        for label, seq in (
            ("observation_schedule", self.observation_schedule),
            ("accrual_factors", self.accrual_factors),
            ("settlement_schedule", self.settlement_schedule),
        ):
            arr = np.asarray(seq, dtype=float)
            if arr.size and not np.all(np.isfinite(arr)):
                raise ValidationError(f"{label} must be all-finite, got {seq!r}")
        obs_arr = np.asarray(self.observation_schedule, dtype=float)
        ss_arr = np.asarray(self.settlement_schedule, dtype=float)
        if np.any(obs_arr < 0.0) or np.any(ss_arr < 0.0):
            raise ValidationError(
                "observation_schedule and settlement_schedule times must be >= 0"
            )

        try:
            terminal = frozenset(self.terminal_events)
        except TypeError:
            raise ValidationError("terminal_events must be an iterable of EventType")
        object.__setattr__(self, "terminal_events", terminal)
        if not terminal or not terminal.issubset(_TERMINAL_BUCKETS):
            raise ValidationError(
                "terminal_events must be a non-empty subset of "
                "{MATURITY_NO_KO, MATURITY_WITH_KI}"
            )

        if self.pv_formula is PvFormula.NOTIONAL_MINUS_PAYOFF:
            if self.notional_settlement_time is not None:
                t0 = float(self.notional_settlement_time)
                if not is_valid_number(t0) or t0 > Tolerance.PROBABILITY:
                    raise ValidationError(
                        "NOTIONAL_MINUS_PAYOFF requires the notional to be an "
                        "outstanding claim as of valuation (notional_settlement_time "
                        f"<= 0); got {self.notional_settlement_time}. Use a "
                        "DeterministicLeg for a future-dated notional exchange."
                    )

    def requires_event_distribution(self) -> bool:
        return True

    def required_event_types(self) -> frozenset:
        """KO (terminal buckets always need KO mass) ∪ the basis stream ∪ the
        terminal buckets this leg reads [§11.1].

        A COUPON-basis leg adds COUPON; a leg whose ``terminal_events`` includes
        MATURITY_WITH_KI forces the engine's KI split.
        """

        req = {EventType.KO}
        req.add(_BASIS_EVENT[self.accrual_basis])
        req |= set(self.terminal_events)
        return frozenset(req)

    def value(
        self, event_dist: EventDistribution, env, position_notional: float
    ) -> float:
        """Return signed PV from the buyer's perspective (uses self.notional).

        The basis stream must sit on the leg's ``observation_schedule`` (its own axis, one entry per
        observation). On a REBASED distribution (spec D13) the events sit on the absolute candidate axis
        instead, and each event is valued at its own time: a knock-out with the leg's schedule entry for
        that time, a knocked-in settlement (MATURITY_WITH_KI row) with the terminal accrual factor at the
        note's actual settlement.
        """

        event_dist.ensure_live(f"AutocallableCashLeg ({self.leg_type.value})")
        af = np.asarray(self.accrual_factors, dtype=float)
        contingent = 0.0
        if af.size:
            event_type = _BASIS_EVENT[self.accrual_basis]
            prob = event_dist.probabilities.get(event_type)
            if not isinstance(prob, np.ndarray):
                raise ValidationError(
                    f"AutocallableCashLeg ({self.accrual_basis.value}) requires an "
                    f"array {event_type.value} stream in the parent EventDistribution; "
                    "the parent engine emitted none (trivial/unsupported distribution)."
                )
            if event_dist.rebased:
                contingent = self._per_event_contingent(event_dist, event_type, env)
            else:
                contingent = self._scheduled_contingent(event_dist, event_type, prob, env)

        for e in self.terminal_events:
            prob_e = event_dist.probabilities.get(e)
            per_event = (isinstance(prob_e, np.ndarray) and e is EventType.MATURITY_WITH_KI
                         and (event_dist.rebased or event_dist.per_record_ki_settlement))
            if prob_e is None or (isinstance(prob_e, np.ndarray) and not per_event) or (
                not per_event and not is_valid_number(float(prob_e))
            ):
                raise ValidationError(
                    f"terminal event {e.value} missing or non-scalar in the parent "
                    "EventDistribution; cannot value the terminal branch."
                )
        df_term = float(env.get_discount_factor(float(self.terminal_settlement_time)))
        for e in self.terminal_events:
            prob_e = event_dist.probabilities[e]
            if isinstance(prob_e, np.ndarray):
                # a knocked-in settlement at a path-dependent date (REBASED, or a knock-in termination's own
                # record): the branch settles with the note
                pay = np.asarray(event_dist.payment_times_for(e), dtype=float)
                dfs = np.array([env.get_discount_factor(float(t)) for t in pay])
                contingent += float(self.terminal_accrual_factor) * float(np.sum(prob_e * dfs))
            else:
                contingent += float(self.terminal_accrual_factor) * float(prob_e) * df_term

        R = float(self.notional) * float(self.rate) * contingent
        if self.pv_formula is PvFormula.NORMAL:
            return self.sign() * R
        return self.sign() * (float(self.notional) - R)

    def _scheduled_contingent(self, event_dist, event_type, prob, env) -> float:
        """Σ af_i · P_i · DF(settlement_i) with the stream on the leg's own observation schedule."""
        af = np.asarray(self.accrual_factors, dtype=float)
        obs = np.asarray(self.observation_schedule, dtype=float)
        ss = np.asarray(self.settlement_schedule, dtype=float)
        ev_times = np.asarray(event_dist.stream_times[event_type], dtype=float)
        if prob.shape != obs.shape:
            raise ValidationError(
                f"{event_type.value} length {prob.shape} != observation_schedule "
                f"length {obs.shape}; align the leg to the parent's future grid."
            )
        if obs.shape != ev_times.shape or not all(
            same_instant(float(a), float(b))
            for a, b in zip(obs, ev_times)
        ):
            raise ValidationError(
                f"observation_schedule does not match the parent's {event_type.value} "
                "axis (shifted/dropped observation); refusing to realign."
            )
        df_obs = np.array([env.get_discount_factor(float(t)) for t in ss])
        return float(np.sum(af * prob * df_obs))

    def _per_event_contingent(self, event_dist, event_type, env) -> float:
        """REBASED (spec D13): each event row valued with the leg's own schedule entry at the row's time.

        An event row with zero probability contributes nothing; a row with mass at a time the leg's schedule
        does not list is refused (fail closed: the leg has no accrual defined there).
        """
        obs = np.asarray(self.observation_schedule, dtype=float)
        af = np.asarray(self.accrual_factors, dtype=float)
        ss = np.asarray(self.settlement_schedule, dtype=float)
        prob = np.asarray(event_dist.probabilities[event_type], dtype=float)
        times = np.asarray(event_dist.stream_times[event_type], dtype=float)
        total = 0.0
        for t, p in zip(times, prob):
            if almost_equal(float(p), 0.0, tol=0.0):
                continue
            match = np.flatnonzero([same_instant(o, t) for o in obs])
            if match.size != 1:
                raise ValidationError(
                    f"AutocallableCashLeg has {'no' if match.size == 0 else 'an ambiguous'} schedule entry for "
                    f"the REBASED {event_type.value} event at t={float(t)}; list every candidate event time once"
                )
            i = int(match[0])
            total += float(af[i]) * float(p) * float(env.get_discount_factor(float(ss[i])))
        return total

    def time_shift(
        self, dt: float, *, keep_landing: bool = False
    ) -> "Optional[AutocallableCashLeg]":
        """Advance the leg by ``dt`` years for a theta bump [§11.9].

        Mirrors the parent product's observation-drop rule (a time observation
        survives iff ``obs - dt > 0``): survivors shift by ``-dt`` (floored at
        0), their accrual factors and settlement times move with them, and the
        terminal settlement shifts likewise. With ``keep_landing`` (theta,
        spec 2026-10-07 R1) an observation landing on the bumped instant
        (``obs - dt`` zero within tolerance) is kept at time 0, as the parent
        keeps it. Returns ``None`` once every observation has dropped and the
        terminal settlement is no longer ahead (``roll_payment_time``); while it
        is ahead the leg keeps its terminal branch, with or without observations.
        """
        dt = float(dt)
        if dt < 0.0:
            return self
        if almost_equal(dt, 0.0, tol=0.0) and not keep_landing and not any(
            is_zero(float(t)) for t in self.observation_schedule
        ) and not is_zero(float(self.terminal_settlement_time)):
            return self

        obs = np.asarray(self.observation_schedule, dtype=float)
        had_obs = obs.size > 0
        keep = (obs - dt) > Tolerance.ZERO if had_obs else np.array([], dtype=bool)
        if keep_landing and had_obs:
            keep = keep | (np.abs(obs - dt) <= Tolerance.ZERO)

        new_obs = tuple(
            0.0 if abs(float(t - dt)) <= Tolerance.ZERO else max(0.0, float(t - dt))
            for t, k in zip(obs, keep)
            if k
        )
        new_af = tuple(
            float(a) for a, k in zip(self.accrual_factors, keep) if k
        )
        new_ss = tuple(
            max(0.0, float(s - dt))
            for s, k in zip(self.settlement_schedule, keep)
            if k
        )

        # the terminal branch lives while its settlement is ahead (spec 2026-10-23 D10), observations or not
        terminal = roll_payment_time(self.terminal_settlement_time, dt, keep_landing=keep_landing)
        if not new_obs and terminal is None:
            return None  # every observation dropped and the terminal settlement passed => leg expired

        new_terminal_settlement = (
            terminal if terminal is not None else max(0.0, float(self.terminal_settlement_time - dt))
        )
        return replace(
            self,
            observation_schedule=new_obs,
            accrual_factors=new_af,
            settlement_schedule=new_ss,
            terminal_settlement_time=new_terminal_settlement,
        )

    def without_observations_at_zero(self) -> "AutocallableCashLeg":
        """The leg without its entries at time 0: observations its note has already decided."""
        ahead = [not is_zero(float(t)) for t in self.observation_schedule]
        if all(ahead):
            return self
        kept = {name: tuple(x for x, keep in zip(getattr(self, name), ahead) if keep)
                for name in ("observation_schedule", "accrual_factors", "settlement_schedule")}
        return replace(self, **kept)

    def with_times(self, place, reference=None) -> "AutocallableCashLeg":
        """See :meth:`CashLeg.with_times`."""

        return replace(
            self,
            observation_schedule=tuple(place(np.asarray(self.observation_schedule, dtype=float)).tolist()),
            settlement_schedule=tuple(place(np.asarray(self.settlement_schedule, dtype=float)).tolist()),
            terminal_settlement_time=float(place(np.array([float(self.terminal_settlement_time)]))[0]),
        )

    def value_standalone(self, parent_product, engine, env) -> float:
        """Price this leg directly against a parent product + engine."""

        result = engine.price_with_events(parent_product, env, emit_distribution=True)
        return self.value(result.event_distribution, env, float(self.notional))
