"""Event-conditional fixed payoff legs."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import math

import numpy as np

from quantark.cashleg.base import CashLeg
from quantark.cashleg.event_distribution import EventDistribution, EventType
from quantark.util.exceptions import ValidationError


class PaymentTrigger(Enum):
    """Event that triggers a fixed payoff."""

    AT_KO = "at_ko"
    AT_KI = "at_ki"
    AT_MATURITY_NO_KO = "at_maturity_no_ko"
    AT_MATURITY_WITH_KI = "at_maturity_with_ki"
    AT_MATURITY_ANY = "at_maturity_any"


_TRIGGER_TO_EVENT = {
    PaymentTrigger.AT_KO: EventType.KO,
    PaymentTrigger.AT_KI: EventType.KI,
    PaymentTrigger.AT_MATURITY_NO_KO: EventType.MATURITY_NO_KO,
    PaymentTrigger.AT_MATURITY_WITH_KI: EventType.MATURITY_WITH_KI,
}


@dataclass(frozen=True)
class FixedPayoffLeg(CashLeg):
    """Fixed amount paid when a specified event occurs."""

    amount: float = 0.0
    trigger: PaymentTrigger = PaymentTrigger.AT_MATURITY_NO_KO
    payment_offset_days: int = 0

    def __post_init__(self) -> None:
        if not math.isfinite(float(self.amount)) or self.amount < 0.0:
            raise ValidationError(
                f"FixedPayoffLeg.amount must be non-negative and finite, got {self.amount}"
            )
        if self.payment_offset_days < 0:
            raise ValidationError(
                "FixedPayoffLeg.payment_offset_days must be >= 0, "
                f"got {self.payment_offset_days}"
            )
        if not isinstance(self.trigger, PaymentTrigger):
            raise ValidationError(f"Invalid PaymentTrigger: {self.trigger}")

    def time_shift(self, dt: float, *, keep_landing: bool = False) -> "FixedPayoffLeg":
        """No own times: the payment is the triggering event's (plus the offset), which moves with the
        distribution (spec 2026-10-23 D10)."""
        return self

    def required_event_types(self) -> frozenset:
        """The single trigger stream (or both maturity buckets for ANY) [§11.1]."""

        if self.trigger is PaymentTrigger.AT_MATURITY_ANY:
            return frozenset(
                {EventType.MATURITY_NO_KO, EventType.MATURITY_WITH_KI}
            )
        return frozenset({_TRIGGER_TO_EVENT[self.trigger]})

    def value(
        self, event_dist: EventDistribution, env, position_notional: float
    ) -> float:
        """Return signed PV of this event-triggered amount."""

        event_dist.ensure_live(f"FixedPayoffLeg ({self.trigger.value})")
        # TODO: calendar days / 365 on every clock. On a BUSINESS_DAYS or ACT_360 environment the offset's own time
        # needs the event's date, which the distribution does not always carry (discounting only: at most rate / 365 per day)
        offset_yf = float(self.payment_offset_days) / 365.0
        if self.trigger is PaymentTrigger.AT_MATURITY_ANY:
            expected_df = sum(
                _expected_df(event_dist, event_type, env, offset_yf)
                for event_type in (
                    EventType.MATURITY_NO_KO,
                    EventType.MATURITY_WITH_KI,
                )
                if event_type in event_dist.probabilities
            )
            return self.sign() * float(self.amount) * expected_df

        event_type = _TRIGGER_TO_EVENT[self.trigger]
        if event_type not in event_dist.probabilities:
            raise ValidationError(
                f"FixedPayoffLeg trigger {self.trigger.value} requires "
                f"{event_type.value} in EventDistribution.probabilities"
            )
        # each stream on its own axis: a KI-triggered amount settles at the KI observation plus the offset (D8)
        return self.sign() * float(self.amount) * _expected_df(event_dist, event_type, env, offset_yf)


def _expected_df(event_dist: EventDistribution, event_type: EventType, env, offset_yf: float) -> float:
    """Σ P(event row) · DF(row payment + offset) over the stream's own axis (one term for a scalar outcome)."""
    probability = event_dist.probabilities[event_type]
    if isinstance(probability, np.ndarray):
        pay_times = np.asarray(event_dist.payment_times_for(event_type), dtype=float) + offset_yf
        dfs = np.array([env.get_discount_factor(float(t)) for t in pay_times])
        return float(np.sum(probability * dfs))
    pay_time = float(event_dist.payment_times_for(event_type)) + offset_yf
    return float(probability) * env.get_discount_factor(pay_time)
