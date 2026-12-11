"""
Knock-in-termination snowball: a snowball whose knock-in ENDS the note.

On the first knock-in observation strictly before any knock-out, the note terminates and settles the snowball's
knock-in amount (principal + participation x min(S - strike, 0), airbag and protection floor applied, scaled by the
contract tenor only under ``is_annualized_ki``) on THAT observation's close, paid at that record's settlement. The
knock-out and never-knocked-in legs are the plain snowball's. A knock-out observed at the same instant as a knock-in
wins, as on every autocallable.

A fixed knock-in loss is the same contract with the strike above every reachable knock-in spot and a PARTIAL floor
(``create_ki_fixed_loss_snowball``).

Scope (spec 2026-12-10 D8): discrete knock-in monitoring only, standard (not reverse) direction, no
``disable_ko_after_ki``, and never knocked in at valuation -- a knocked-in note has already been settled.
"""

from dataclasses import dataclass
from datetime import datetime
from typing import Dict, List, Optional, Tuple

from quantark.util.enum import ObservationType
from quantark.util.exceptions import ValidationError

from .observation_schedule import (
    LIFECYCLE_KNOCKED_IN,
    ObservationsAtValuation,
    PricingEnv,
    ResolvedObservationRecord,
    at_valuation_instant,
)
from ..base_equity_product import ordered_step_events
from .snowball_option import SnowballOption

#: ``cache_key`` entry that keeps this contract apart from a plain snowball with the same terms
PRODUCT_TYPE_KEY = "product_type"


@dataclass(frozen=True)
class KITerminationObservationsAtValuation(ObservationsAtValuation):
    """``ObservationsAtValuation`` plus a knock-in that terminates the note at the valuation instant.

    Attributes:
        terminated_at_knock_in: a knock-in record at time zero is breached and no knock-out wins it; ``knocked_in``
            is then False (the note is settled, there is no knocked-in state to price).
        ki_record: the breached knock-in record (its settlement time), when ``terminated_at_knock_in``.
        settlement_amount: ``get_knock_in_settlement`` on the known spot, when ``terminated_at_knock_in``.
    """

    terminated_at_knock_in: bool = False
    ki_record: Optional[ResolvedObservationRecord] = None
    settlement_amount: Optional[float] = None


def _refuse_knocked_in(value) -> None:
    if value:
        raise ValidationError(
            "KnockInTerminationSnowballOption cannot be knocked in at valuation: its knock-in settles the note"
        )


def _get_knocked_in(self) -> bool:
    return bool(getattr(self, LIFECYCLE_KNOCKED_IN, False))


def _set_knocked_in(self, value) -> None:
    _refuse_knocked_in(value)
    object.__setattr__(self, LIFECYCLE_KNOCKED_IN, False)


class KnockInTerminationSnowballOption(SnowballOption):
    """Snowball whose knock-in terminates the note and settles the knock-in amount on the knock-in close.

    The constructor is ``SnowballOption``'s. Refused at construction (``ValidationError``): continuous knock-in
    monitoring, ``is_reverse=True``, ``disable_ko_after_ki=True`` and ``knocked_in_at_valuation=True``; the
    knocked-in flag stays refused afterwards, under either spelling.
    """

    # not annotated: a property, not a dataclass field (as on SnowballOption)
    knocked_in_at_valuation = property(_get_knocked_in, _set_knocked_in,
                                       doc="Always False: a knock-in settles this note (setting True is refused).")

    def __init__(self, *args, knocked_in_at_valuation: bool = False, **kwargs):
        _refuse_knocked_in(knocked_in_at_valuation)
        super().__init__(*args, **kwargs)

    def __setattr__(self, name, value):
        if name == LIFECYCLE_KNOCKED_IN:
            _refuse_knocked_in(value)
        super().__setattr__(name, value)

    # ----------------------------------------------------------------------------------------------------------------
    def validate(self, *, allow_zero_maturity: bool = False) -> None:
        super().validate(allow_zero_maturity=allow_zero_maturity)
        if self.is_reverse:
            raise ValidationError("KnockInTerminationSnowballOption supports the standard direction only (is_reverse)")
        config = self.barrier_config
        if config.disable_ko_after_ki:
            raise ValidationError(
                "KnockInTerminationSnowballOption: disable_ko_after_ki has no meaning, a knock-in ends the note"
            )
        if config.ki_barrier is not None and (
            config.ki_continuous or config.ki_observation_type != ObservationType.DISCRETE
        ):
            # TODO(owner): continuous knock-in termination (the note settles at the touch; spec 2026-12-10 D8).
            raise ValidationError("KnockInTerminationSnowballOption supports DISCRETE knock-in monitoring only")

    # ----------------------------------------------------------------------------------------------------------------
    def get_knock_in_settlement(self, spot: float, pricing_env: PricingEnv = None) -> float:
        """The cash paid when a knock-in on ``spot`` terminates the note: the snowball's knock-in amount
        (``get_maturity_payoff_v1``) on the knock-in close."""
        return self.get_maturity_payoff_v1(spot, pricing_env=pricing_env)

    def get_knock_in_settlement_delta(self, spot: float, pricing_env: PricingEnv = None) -> float:
        """``d get_knock_in_settlement / dS`` at ``spot``: the knocked-in maturity payoff's slope
        (``SnowballOption.get_maturity_payoff_delta(knocked_in=True)``; the flat side's 0 on a kink)."""
        return self.get_maturity_payoff_delta(spot, pricing_env, knocked_in=True)

    def resolve_ki_settlements(self, pricing_env) -> List[ResolvedObservationRecord]:
        """The knock-in records still ahead, each with the time its termination cash is paid: the record's own
        settlement time when the schedule resolves one, else its observation time."""
        records = self.resolve_ki_observations(pricing_env)
        return [
            rec if rec.settlement_time is not None else ResolvedObservationRecord(
                observation_time=rec.observation_time, barrier=rec.barrier, payoff=0.0,
                settlement_time=rec.observation_time, observation_date=rec.observation_date,
                settlement_date=rec.observation_date)
            for rec in records
        ]

    def decide_observations_at_valuation(
        self, spot: float, pricing_env, knocked_in: bool = False
    ) -> KITerminationObservationsAtValuation:
        """The observations AT the valuation instant on the known spot: a knock-out first (it wins a tie), then a
        knock-in, which terminates the note and pays ``get_knock_in_settlement(spot)`` at its record's settlement."""
        _refuse_knocked_in(knocked_in)
        decision = super().decide_observations_at_valuation(spot, pricing_env, knocked_in=False)
        if decision.knocked_out or not decision.knocked_in:
            return KITerminationObservationsAtValuation(decision.knocked_out, False, decision.ko_record,
                                                        decision.ko_index)
        record = next(
            rec for rec in self.resolve_ki_settlements(pricing_env)
            if at_valuation_instant(rec.observation_time) and rec.barrier is not None and spot <= rec.barrier
        )
        return KITerminationObservationsAtValuation(
            False, False, terminated_at_knock_in=True, ki_record=record,
            settlement_amount=self.get_knock_in_settlement(spot, pricing_env))

    def theta_step_events(self, pricing_env, time_bump: float, bumped_date: datetime) -> Tuple[str, ...]:
        """The snowball's knock-out events, plus a knock-in record in (t0, t1] as a ``"barrier_observation"`` (it
        may settle the note) and its settlement there as a ``"payment"``."""
        labels = list(super().theta_step_events(pricing_env, time_bump, bumped_date))
        schedule = self.barrier_config.ki_observation_schedule
        if self.barrier_config.ki_barrier is not None and schedule is not None:
            labels += schedule.step_events(pricing_env, time_bump, bumped_date, ("barrier_observation",))
        return ordered_step_events(labels)

    def cache_key(self) -> Dict[str, object]:
        key = super().cache_key()
        key[PRODUCT_TYPE_KEY] = type(self).__name__
        return key

    def __repr__(self) -> str:
        return "KnockInTermination" + super().__repr__()
