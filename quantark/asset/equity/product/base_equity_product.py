"""
Base class for equity derivative products.
"""

from abc import ABC, abstractmethod
from datetime import datetime
from typing import TYPE_CHECKING, Iterable, Tuple

if TYPE_CHECKING:
    from quantark.priceenv import PricingEnvironment


#: The theta-step event labels (spec 2026-12-10 D7), in the order ``theta_step_events`` reports them.
THETA_STEP_EVENT_LABELS: Tuple[str, ...] = (
    "ko_observation",
    "barrier_observation",
    "coupon_observation",
    "accrual_fixing",
    "averaging_fixing",
    "payment",
)


def ordered_step_events(labels: Iterable[str]) -> Tuple[str, ...]:
    """``labels`` deduplicated, in the fixed order of ``THETA_STEP_EVENT_LABELS``."""
    present = set(labels)
    return tuple(label for label in THETA_STEP_EVENT_LABELS if label in present)


class BaseEquityProduct(ABC):
    """
    Abstract base class for all equity derivative products.

    This class defines the common interface that all equity derivatives must implement.
    """

    @abstractmethod
    def get_payoff(self, spot: float) -> float:
        """
        Calculate the payoff of the product given a spot price.

        Args:
            spot: Spot price at evaluation

        Returns:
            Payoff value
        """
        pass

    @abstractmethod
    def get_maturity(self) -> float:
        """
        Get time to maturity in years.

        Returns:
            Time to maturity
        """
        pass

    @abstractmethod
    def validate(self) -> None:
        """
        Validate product parameters.

        Raises:
            ValidationError: If parameters are invalid
        """
        pass

    @property
    def is_linear(self) -> bool:
        """Return True for linear (delta-one) products."""
        return False

    def time_shift(
        self,
        time_bump: float,
        bumped_date: datetime,
        pricing_env: "PricingEnvironment",
        *,
        keep_landing: bool = False,
    ) -> None:
        """
        Shift product state for a theta bump (spec 2026-10-07 theta boundary).

        A product with no observation schedule has no state to move here;
        ``keep_landing`` (keep an observation landing on the bumped date) is
        accepted for the common signature.
        """
        return None

    def theta_step_events(
        self,
        pricing_env: "PricingEnvironment",
        time_bump: float,
        bumped_date: datetime,
    ) -> Tuple[str, ...]:
        """
        Labels of the discrete contract records in a theta step's window (t0, t1] (spec 2026-12-10 D7).

        t0 is ``pricing_env.valuation_date`` (time 0) and t1 is ``bumped_date`` (``time_bump`` on the product's
        contract clock). A record counts when it can END the contract or FIX/PAY cash: knock-out / autocall
        observations (``"ko_observation"``), discrete knock-out barrier observations (``"barrier_observation"``),
        coupon observations (``"coupon_observation"``), accrual and averaging fixings (``"accrual_fixing"``,
        ``"averaging_fixing"``) and payment dates (``"payment"``). Knock-in observations (a state change with no
        cash), continuous monitoring and the maturity itself are not events, and a record ON t0 is excluded (the
        price at t0 already observes it). Labels are deduplicated, in the order of ``THETA_STEP_EVENT_LABELS``.
        A read-only query: no pricing, no state change.

        A product with no discrete records has none: the default is ``()``.

        Args:
            pricing_env: The environment at t0.
            time_bump: The step's year fraction on the contract clock.
            bumped_date: The date of t1.

        Returns:
            The event labels of the step, ``()`` for a quiet one.
        """
        return ()

    def __repr__(self):
        return f"{self.__class__.__name__}()"
