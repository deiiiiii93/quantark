"""
Asian option product definition.

Asian options are path-dependent options where the payoff depends on the average
price of the underlying asset over a specified observation period.
"""

import copy
from dataclasses import dataclass, field, replace
from datetime import datetime
from typing import Dict, List, Mapping, Optional, Tuple, Union, TYPE_CHECKING
import numpy as np

from quantark.asset.equity.settlement import SettlementConvention
from quantark.util.calendar import DayCountConvention, calculate_year_fraction
from quantark.util.enum import (
    OptionType,
    ExerciseType,
    AveragingType,
    AsianStrikeType,
    TenorEnd,
)
from quantark.util.exceptions import ValidationError
from quantark.util.fixings import fixing_label, is_history, snap_time, warn_filled_fixings
from quantark.util.numerical import is_zero, is_close, safe_log, safe_exp
from quantark.asset.clock import enforce_clock

from .base_equity_option import BaseEquityOption, maturity_reached
from .observation_schedule import in_theta_step

if TYPE_CHECKING:
    from quantark.priceenv import PricingEnvironment

@dataclass
class AsianObservationRecord:
    """
    Single observation entry for Asian option averaging.

    For past observations (before valuation_date), observed_price should be set; one left None takes the
    current spot at pricing time, with a MissingFixingWarning.
    For future observations, observed_price should be None.

    Attributes:
        observation_time: Observation time as year fraction from initial date
        observation_date: Observation date (alternative to observation_time)
        observed_price: Actual observed price (for past observations only)
        weight: Relative averaging weight for this fixing. ``None`` means
            unweighted; weights are normalized across all observations so they
            sum to 1 (see ``AsianOption.resolve_observations``). Weights must be
            supplied for every record or for none.
    """

    observation_time: Optional[float] = None
    observation_date: Optional[datetime] = None
    observed_price: Optional[float] = None
    weight: Optional[float] = None

    def resolve_time(self, pricing_env: "PricingEnvironment") -> float:
        """
        Resolve observation time relative to valuation date.

        Args:
            pricing_env: Pricing environment with valuation date

        Returns:
            Year fraction from valuation date to observation date
            (negative if observation is in the past)

        Raises:
            ValidationError: If observation time/date cannot be resolved
        """
        if self.observation_time is not None:
            return self.observation_time
        if self.observation_date is not None:
            if pricing_env is None or calculate_year_fraction is None:
                raise ValidationError(
                    "PricingEnvironment is required to resolve observation_date."
                )

            # Handle past, current and future dates correctly
            if self.observation_date == pricing_env.valuation_date:
                return 0.0
            elif self.observation_date > pricing_env.valuation_date:
                # Future date: positive year fraction
                return calculate_year_fraction(
                    pricing_env.valuation_date,
                    self.observation_date,
                    pricing_env.day_count_convention,
                    pricing_env.bus_days_in_year,
                    calendar=getattr(pricing_env, "calendar", None),
                )
            else:
                # Past date: negative year fraction
                # We reverse dates for calculate_year_fraction and negate result
                return -calculate_year_fraction(
                    self.observation_date,
                    pricing_env.valuation_date,
                    pricing_env.day_count_convention,
                    pricing_env.bus_days_in_year,
                    calendar=getattr(pricing_env, "calendar", None),
                )
        raise ValidationError(
            "AsianObservationRecord requires observation_time or observation_date."
        )

    def is_observed(self) -> bool:
        """Check if this observation has an observed price."""
        return self.observed_price is not None

    def validate(self) -> None:
        """Validate the observation record."""
        if self.observation_time is None and self.observation_date is None:
            raise ValidationError(
                "AsianObservationRecord must provide observation_time or observation_date."
            )
        if self.observed_price is not None and self.observed_price <= 0:
            raise ValidationError(
                f"observed_price must be positive, got {self.observed_price}"
            )
        if self.weight is not None and (not np.isfinite(self.weight) or self.weight <= 0):
            raise ValidationError(
                f"weight must be positive and finite, got {self.weight}"
            )


@dataclass
class AsianOption(BaseEquityOption):
    """
    Asian option with arithmetic or geometric averaging.

    Asian options are path-dependent options where the payoff depends on the
    average price of the underlying asset over a specified observation period.

    Two main variants:
    - Fixed strike (average price option): payoff based on average vs strike
    - Floating strike (average strike option): payoff based on final spot vs average

    Attributes:
        strike: Strike price (required for fixed strike, optional for floating)
        option_type: CALL or PUT
        asian_strike_type: FIXED or FLOATING
        averaging_type: ARITHMETIC or GEOMETRIC
        observation_times: List of observation times as year fractions (legacy)
        observation_dates: List of observation dates (legacy; the date-clock observation_times, wins over them)
        observation_records: List of AsianObservationRecord (preferred, supports historical prices)
        num_observations: Number of observations for uniform schedule (default: 12).
                          Set to None for continuous averaging.
        maturity: Time to maturity in years
    """

    # Asian-specific parameters
    asian_strike_type: AsianStrikeType = AsianStrikeType.FIXED
    averaging_type: AveragingType = AveragingType.ARITHMETIC
    observation_times: Optional[List[float]] = None
    observation_dates: Optional[List[datetime]] = None
    observation_records: Optional[List[AsianObservationRecord]] = None
    num_observations: Optional[int] = 12
    initial_price: float = 0.0

    def __init__(
        self,
        strike: float = 0.0,
        option_type: OptionType = OptionType.CALL,
        asian_strike_type: AsianStrikeType = AsianStrikeType.FIXED,
        averaging_type: AveragingType = AveragingType.ARITHMETIC,
        maturity: Optional[float] = None,
        exercise_date: Optional[datetime] = None,
        observation_times: Optional[List[float]] = None,
        observation_dates: Optional[List[datetime]] = None,
        observation_records: Optional[List[AsianObservationRecord]] = None,
        num_observations: Optional[int] = 12,
        initial_price: float = 0.0,
        contract_multiplier: float = 1.0,
        tenor: Optional[float] = None,
        initial_date: Optional[datetime] = None,
        settlement_date: Optional[datetime] = None,
        maturity_date: Optional[datetime] = None,
        tenor_end: TenorEnd = TenorEnd.EXERCISE,
        annualization_day_count: DayCountConvention = DayCountConvention.ACT_365,
        settlement_convention: Optional[SettlementConvention] = None,
    ):
        """
        Initialize Asian option.

        Args:
            strike: Strike price (required for fixed strike options)
            option_type: CALL or PUT
            asian_strike_type: FIXED (average price) or FLOATING (average strike)
            averaging_type: ARITHMETIC or GEOMETRIC
            maturity: Time to maturity in years (optional if exercise_date provided)
            exercise_date: Date when option expires (optional if maturity provided)
            observation_times: List of observation times as year fractions (legacy)
            observation_dates: List of observation dates (legacy; the date-clock observation_times, wins over them)
            observation_records: List of AsianObservationRecord with optional observed prices
            num_observations: Number of observations for uniform schedule (default: 12)
            initial_price: Reference/initial underlying price
            contract_multiplier: Underlying units represented by one contract
            tenor: Full contract tenor in years (optional)
            initial_date: Product start/issue date (optional)
            settlement_date: Settlement date (optional)
            maturity_date: Explicit contract maturity date (optional)
            tenor_end: End-point used when deriving contract tenor
            annualization_day_count: Day count convention for contract tenor
        """
        self.asian_strike_type = asian_strike_type
        self.averaging_type = averaging_type
        self.observation_times = observation_times
        self.observation_dates = observation_dates
        self.observation_records = observation_records
        self.num_observations = num_observations
        self.initial_price = initial_price

        # For floating strike, strike can be zero (strike is the average)
        if asian_strike_type == AsianStrikeType.FLOATING and strike == 0.0:
            strike = 1.0  # Placeholder, won't be used in payoff

        super().__init__(
            strike=strike,
            option_type=option_type,
            exercise_type=ExerciseType.EUROPEAN,  # Asian options are European-style
            maturity=maturity,
            tenor=tenor,
            initial_date=initial_date,
            exercise_date=exercise_date,
            settlement_date=settlement_date,
            maturity_date=maturity_date,
            tenor_end=tenor_end,
            annualization_day_count=annualization_day_count,
            contract_multiplier=contract_multiplier,
            settlement_convention=settlement_convention,
        )

    def validate(self) -> None:
        """
        Validate Asian option parameters.

        Raises:
            ValidationError: If any parameter is invalid
        """
        enforce_clock(self)   # the date / numeric clock rule first (dates win; mixed input refused)
        # Skip strike validation for floating strike options
        if self.asian_strike_type == AsianStrikeType.FIXED:
            self._validate_strike()

        self._validate_maturity_dates()
        self._validate_date_ordering()
        self._validate_types()
        self._validate_tenor_end()
        self._validate_contract_multiplier()
        if self.initial_price < 0:
            raise ValidationError(
                f"initial_price must be non-negative when provided, got {self.initial_price}"
            )
        self._validate_asian_parameters()

    def _validate_asian_parameters(self) -> None:
        """Validate Asian-specific parameters."""
        # Validate asian_strike_type
        if not isinstance(self.asian_strike_type, AsianStrikeType):
            raise ValidationError(f"Invalid asian_strike_type: {self.asian_strike_type}")

        # Validate averaging_type
        if not isinstance(self.averaging_type, AveragingType):
            raise ValidationError(f"Invalid averaging_type: {self.averaging_type}")

        # Validate observation times if provided
        if self.observation_times is not None:
            if len(self.observation_times) == 0:
                raise ValidationError("observation_times cannot be empty")
            if any(t < 0 for t in self.observation_times):
                raise ValidationError("observation_times must be non-negative")
            if self.observation_times != sorted(self.observation_times):
                raise ValidationError("observation_times must be sorted in ascending order")

        # Validate observation dates if provided
        if self.observation_dates is not None:
            if len(self.observation_dates) == 0:
                raise ValidationError("observation_dates cannot be empty")
            if self.observation_dates != sorted(self.observation_dates):
                raise ValidationError("observation_dates must be sorted in ascending order")

        # Validate observation records if provided
        if self.observation_records is not None:
            if len(self.observation_records) == 0:
                raise ValidationError("observation_records cannot be empty")
            for rec in self.observation_records:
                rec.validate()

        # Validate num_observations
        if self.num_observations is not None and self.num_observations < 1:
            raise ValidationError(f"num_observations must be >= 1, got {self.num_observations}")

    def get_observation_times(self, maturity: Optional[float] = None) -> List[float]:
        """
        Get observation times as year fractions (legacy method).

        If observation_times is specified, returns it directly.
        Otherwise, generates uniform observations from 0 to maturity.

        Note: For options with historical observations, use resolve_observations() instead.

        Args:
            maturity: Time to maturity (used if generating uniform schedule)

        Returns:
            List of observation times as year fractions
        """
        if self.observation_times is not None:
            return self.observation_times

        # Generate uniform schedule
        T = maturity if maturity is not None else self.maturity
        if T is None or T <= 0:
            raise ValidationError("Cannot generate observation schedule: maturity not set")

        # If num_observations is None, signify continuous schedule
        if self.num_observations is None:
            return []

        # Generate n equally-spaced observations from 0 to T (inclusive of T)
        return list(np.linspace(0, T, self.num_observations + 1)[1:])

    def resolve_observations(
        self,
        pricing_env: "PricingEnvironment",
        *,
        warn_missing_fixings: bool = True,
    ) -> Tuple[List[float], List[float], List[float], List[float], int]:
        """
        Resolve observation records into past and future observations.

        This method separates already-observed prices from future observation times,
        accounting for the valuation date in pricing_env.

        For observations with observation_time (year fractions from initial date):
        - Times <= 0 are considered past (already observed)
        - Times > 0 are considered future (to be simulated)

        Averaging weights are normalized across ALL observations (past + future)
        so that they sum to 1. Unweighted schedules yield uniform 1/n weights.

        A past observation record without ``observed_price`` takes the environment's current spot, and one
        ``MissingFixingWarning`` names every record so filled. The product is not changed. A future record must
        not carry a price.

        Args:
            pricing_env: Pricing environment with valuation date
            warn_missing_fixings: False skips the warning, for a caller that has already warned in this pricing
                call

        Returns:
            Tuple of:
            - past_prices: List of already-observed prices
            - past_weights: Normalized weights aligned with past_prices
            - future_times: List of future observation times (relative to valuation date)
            - future_weights: Normalized weights aligned with future_times
            - total_observations: Total number of observations for averaging
        """
        if self.observation_records is not None:
            return self._resolve_from_records(pricing_env, warn_missing_fixings)
        else:
            return self._resolve_from_legacy(pricing_env)

    @staticmethod
    def _normalize_weights(raw_weights: List[Optional[float]]) -> List[float]:
        """Normalize a list of raw weights to sum to 1.

        Weights must be supplied for every observation or for none. ``None`` for
        all entries yields uniform 1/n weights; any mix raises ValidationError.
        """
        n = len(raw_weights)
        if n == 0:
            return []
        specified = [w is not None for w in raw_weights]
        if any(specified) and not all(specified):
            raise ValidationError(
                "Asian averaging weights must be supplied for every observation "
                "or for none."
            )
        if not any(specified):
            return [1.0 / n] * n
        for w in raw_weights:
            if not np.isfinite(w) or w <= 0:  # type: ignore[arg-type]
                raise ValidationError(
                    f"Asian averaging weights must be positive and finite, got {w}"
                )
        total = float(sum(w for w in raw_weights))  # type: ignore[arg-type]
        if not np.isfinite(total) or total <= 0:
            # A finite-but-huge set of weights (e.g. [1e308, 1e308]) overflows to
            # inf; dividing by inf yields all-zero weights that silently break the
            # sum-to-one invariant and misprice the option.
            raise ValidationError(
                "Sum of Asian averaging weights must be positive and finite."
            )
        return [float(w) / total for w in raw_weights]  # type: ignore[arg-type]

    def _resolve_from_records(
        self,
        pricing_env: "PricingEnvironment",
        warn_missing_fixings: bool = True,
    ) -> Tuple[List[float], List[float], List[float], List[float], int]:
        """Resolve observations from observation_records."""
        past_prices: List[float] = []
        future_times: List[float] = []
        # Track each observation's slot so normalized weights stay aligned.
        is_past: List[bool] = []
        raw_weights: List[Optional[float]] = []
        filled: List[str] = []

        for idx, rec in enumerate(self.observation_records):
            t = rec.resolve_time(pricing_env)

            if t <= 0:
                price = rec.observed_price
                if price is None:
                    # A past fixing without its price takes the current spot (user ruling 2026-10-09); at t = 0 it is
                    # today's live fixing (D1), so only history is named in the warning.
                    price = float(pricing_env.spot)
                    if is_history(t):
                        filled.append(fixing_label(idx, rec))
                past_prices.append(price)
                is_past.append(True)
            else:
                # Future observation
                if rec.observed_price is not None:
                    raise ValidationError(
                        f"Future observation (t={t}) should not have observed_price set"
                    )
                future_times.append(t)
                is_past.append(False)
            raw_weights.append(rec.weight)

        norm = self._normalize_weights(raw_weights)
        past_weights = [w for w, past in zip(norm, is_past) if past]
        future_weights = [w for w, past in zip(norm, is_past) if not past]

        total_observations = len(past_prices) + len(future_times)
        if warn_missing_fixings:
            warn_filled_fixings(type(self).__name__, "observed_price", filled, stacklevel=4)
        return past_prices, past_weights, future_times, future_weights, total_observations

    def missing_fixing_fills(self, pricing_env: "PricingEnvironment") -> Dict[int, float]:
        """``{index: spot}`` for every STRICTLY past record (``is_history``; one at t = 0 is live) without
        ``observed_price`` (the fill ``resolve_observations`` makes, without the warning). Empty for a legacy
        schedule, which has no past records."""
        if self.observation_records is None:
            return {}
        spot = float(pricing_env.spot)
        return {
            idx: spot
            for idx, rec in enumerate(self.observation_records)
            if rec.observed_price is None and is_history(rec.resolve_time(pricing_env))
        }

    def with_fixings_recorded(self, fills: Mapping[int, float]) -> "AsianOption":
        """A COPY with ``observed_price`` recorded from ``fills`` on every listed record still without one.

        A record that already carries a price keeps it. Returns ``self`` when nothing changes; the product is never
        changed.
        """
        if self.observation_records is None:
            return self
        todo = {
            idx: float(price)
            for idx, price in fills.items()
            if 0 <= idx < len(self.observation_records) and self.observation_records[idx].observed_price is None
        }
        if not todo:
            return self
        frozen = copy.deepcopy(self)
        for idx, price in todo.items():
            frozen.observation_records[idx] = replace(frozen.observation_records[idx], observed_price=price)
        return frozen

    def with_missing_fixings_filled(self, pricing_env: "PricingEnvironment", *, warn: bool = True) -> "AsianOption":
        """
        This contract with every past record lacking ``observed_price`` set to ``pricing_env``'s spot.

        The fill ``resolve_observations`` makes, recorded once on a COPY so that bumped and shocked repricings keep
        it at the base spot (user decision 2026-10-09: a filled past fixing is history and does not move). One
        ``MissingFixingWarning`` names the fixings filled (``warn=False`` skips it). Returns ``self`` when nothing
        is missing; the product is never changed.
        """
        fills = self.missing_fixing_fills(pricing_env)
        if not fills:
            return self
        if warn:
            warn_filled_fixings(
                type(self).__name__,
                "observed_price",
                [fixing_label(idx, self.observation_records[idx]) for idx in fills],
            )
        return self.with_fixings_recorded(fills)

    @property
    def has_run_fixings(self) -> bool:
        """A record schedule takes part in run fixings; a legacy schedule has no past fixing to record (spec §5.2)."""
        return self.observation_records is not None

    def open_fixings(self, pricing_env: "PricingEnvironment") -> Dict[int, Tuple[float, str]]:
        """``{index: (time, label)}`` for every record without ``observed_price`` (empty for a legacy schedule)."""
        if self.observation_records is None:
            return {}
        return {
            idx: (rec.resolve_time(pricing_env), fixing_label(idx, rec))
            for idx, rec in enumerate(self.observation_records)
            if rec.observed_price is None
        }

    def with_time_elapsed(self, dt: float) -> "AsianOption":
        """The run clock's step: a COPY of a numeric record contract with every numeric record time and the maturity
        moved by ``dt`` (snapped to 0.0 when ``is_zero``). Records nothing. A dated contract, or ``dt`` of zero,
        returns ``self``. A legacy schedule has no records to move: refused."""
        if self.observation_records is None:
            raise ValidationError(
                "a legacy Asian schedule (no observation_records) cannot age by the run clock; book records "
                "(spec 2026-10-09 run fixings §5.2)"
            )
        if self.exercise_date is not None or self.maturity is None or is_zero(dt):
            return self
        aged = copy.deepcopy(self)
        aged.observation_records = [
            replace(rec, observation_time=snap_time(rec.observation_time - dt))
            if rec.observation_time is not None else rec
            for rec in aged.observation_records
        ]
        aged.maturity = snap_time(self.maturity - dt)
        return aged

    def time_shift(
        self, time_bump: float, bumped_date: datetime, pricing_env, *, keep_landing: bool = False
    ) -> None:
        """Age for theta (``BaseEquityOption.time_shift``), then record at the held spot every record the bump left
        strictly past without a price: the theta bump holds the spot, so this is the fill pricing would make at the
        bumped instant (value-neutral), recorded so it is not reported as missing (spec 2026-10-09 run fixings §3.4,
        the range accrual's theta rule). A record landing on the bumped instant (t = 0) stays live.

        A numeric record contract (the form ``with_time_elapsed`` ages) moves every numeric record time by
        ``-time_bump`` with its maturity, snapped to exactly 0.0 when zero, so its theta equals its dated twin's."""
        numeric = self.exercise_date is None and self.maturity is not None
        super().time_shift(time_bump, bumped_date, pricing_env, keep_landing=keep_landing)
        if self.observation_records is None:
            return
        if numeric:
            self.observation_records = [
                replace(rec, observation_time=snap_time(rec.observation_time - time_bump))
                if rec.observation_time is not None else rec
                for rec in self.observation_records
            ]
        spot = float(pricing_env.spot)
        self.observation_records = [
            replace(rec, observed_price=spot)
            if rec.observed_price is None and is_history(rec.resolve_time(pricing_env)) else rec
            for rec in self.observation_records
        ]

    def theta_step_events(self, pricing_env, time_bump: float, bumped_date: datetime) -> Tuple[str, ...]:
        """``BaseEquityProduct.theta_step_events``: an averaging fixing in (t0, t1] fixes cash
        (``"averaging_fixing"``). The fixings are the observation records, else the legacy schedule read as
        ``resolve_observations`` reads it: ``observation_dates`` (the date clock), else ``observation_times`` or the
        uniform ``num_observations`` schedule over the maturity. Continuous averaging (``num_observations=None``
        without records) has no fixings: ``()``."""
        if self.observation_records is not None:
            fixings = [(rec.observation_time, rec.observation_date) for rec in self.observation_records]
        elif self.num_observations is None:
            return ()
        elif self.observation_dates:
            fixings = [(None, d) for d in self.observation_dates]
        else:
            fixings = [(t, None) for t in self.get_observation_times(self.get_maturity(pricing_env))]
        if any(in_theta_step(pricing_env, time_bump, bumped_date, time=t, date=d) for t, d in fixings):
            return ("averaging_fixing",)
        return ()

    def _legacy_observation_times(self, pricing_env: "PricingEnvironment", maturity: float) -> List[float]:
        """The legacy schedule in years from the valuation date: ``observation_dates`` (the date clock) resolve as a
        record's dates do, and win over ``observation_times`` (clock rule 2026-10-26); otherwise
        ``get_observation_times``."""
        if self.observation_dates:
            records = (AsianObservationRecord(observation_date=d) for d in self.observation_dates)
            return [record.resolve_time(pricing_env) for record in records]
        return self.get_observation_times(maturity)

    def _resolve_from_legacy(
        self,
        pricing_env: "PricingEnvironment",
    ) -> Tuple[List[float], List[float], List[float], List[float], int]:
        """Resolve observations from legacy observation_times/observation_dates."""
        T = self.get_maturity(pricing_env)
        obs_times = self._legacy_observation_times(pricing_env, T)

        # All observations are future (no historical prices in legacy mode)
        past_prices: List[float] = []
        past_weights: List[float] = []

        if self.num_observations is None:
            # Continuous mode
            future_times: List[float] = []
            future_weights: List[float] = []
            total_observations = 0  # Signifies continuous
        else:
            # Legacy mode has no historical prices, so times at valuation (t=0)
            # are treated as known-at-start observations (deterministic under spot).
            # Strictly-past fixings (t < 0) cannot be valued here because legacy
            # mode carries no observed prices; silently dropping them and
            # renormalizing the survivors to 100% would misprice an in-progress
            # schedule, so require observation_records (with observed_price) instead.
            if any(t < 0 for t in obs_times):
                raise ValidationError(
                    "Legacy Asian schedules cannot represent strictly-past "
                    "observations (t < 0); supply observation_records with "
                    "observed_price set for past fixings instead."
                )
            future_times = list(obs_times)
            total_observations = len(obs_times)
            future_weights = self._normalize_weights([None] * len(future_times))

        return past_prices, past_weights, future_times, future_weights, total_observations

    def has_past_observations(self, pricing_env: "PricingEnvironment") -> bool:
        """
        Check if there are any past observations with recorded prices.

        Args:
            pricing_env: Pricing environment with valuation date

        Returns:
            True if there are past observations, False otherwise
        """
        past_prices, _, _, _, _ = self.resolve_observations(pricing_env)
        return len(past_prices) > 0

    def get_past_average(self, pricing_env: "PricingEnvironment") -> Optional[float]:
        """
        Get the average of past observations if any exist.

        Args:
            pricing_env: Pricing environment with valuation date

        Returns:
            Average of past observations, or None if no past observations
        """
        past_prices, past_weights, _, _, _ = self.resolve_observations(pricing_env)
        if len(past_prices) == 0:
            return None
        return self.get_average(past_prices, weights=past_weights)

    def get_average(
        self,
        prices: Union[List[float], np.ndarray],
        weights: Optional[Union[List[float], np.ndarray]] = None,
    ) -> float:
        """
        Compute the (optionally weighted) average of observed prices.

        Args:
            prices: List or array of observed prices
            weights: Optional per-price weights. ``None`` gives an equal-weight
                average. Weights are renormalized to sum to 1, so any positive
                scaling (e.g. a sub-list of globally-normalized weights) works.

        Returns:
            Average price (arithmetic or geometric based on averaging_type)

        Raises:
            ValidationError: If prices is empty or contains invalid values
        """
        if len(prices) == 0:
            raise ValidationError("prices cannot be empty")

        prices_arr = np.asarray(prices, dtype=float)

        if weights is None:
            weights_arr = np.full(len(prices_arr), 1.0 / len(prices_arr))
        else:
            if len(weights) != len(prices_arr):
                raise ValidationError(
                    "weights length must match prices length for averaging"
                )
            weights_arr = np.asarray(weights, dtype=float)
            if not np.all(np.isfinite(weights_arr)) or np.any(weights_arr <= 0):
                raise ValidationError(
                    "averaging weights must be positive and finite"
                )
            total = float(weights_arr.sum())
            if not np.isfinite(total) or total <= 0:
                # Mirror _normalize_weights: a finite-but-huge weight set can
                # overflow to inf, and inf division yields all-zero weights that
                # silently misprice the average instead of rejecting the input.
                raise ValidationError(
                    "Sum of averaging weights must be positive and finite"
                )
            weights_arr = weights_arr / total

        if self.averaging_type == AveragingType.ARITHMETIC:
            return float(np.dot(weights_arr, prices_arr))
        else:  # GEOMETRIC
            if np.any(prices_arr <= 0):
                raise ValidationError("All prices must be positive for geometric averaging")
            # Weighted log-mean for numerical stability
            log_prices = np.log(prices_arr)
            return float(safe_exp(np.dot(weights_arr, log_prices)))

    def get_payoff(
        self,
        spot: float,
        observed_prices: Optional[Union[List[float], np.ndarray]] = None,
        average: Optional[float] = None,
    ) -> float:
        """
        Calculate the option payoff at maturity.

        For fixed strike (average price option):
            Call: max(average - K, 0)
            Put:  max(K - average, 0)

        For floating strike (average strike option):
            Call: max(spot - average, 0)
            Put:  max(average - spot, 0)

        Args:
            spot: Spot price at maturity
            observed_prices: List of observed prices (used to compute average)
            average: Pre-computed average (alternative to observed_prices)

        Returns:
            Option payoff

        Raises:
            ValidationError: If neither observed_prices nor average is provided
        """
        if spot < 0:
            raise ValidationError(f"Spot price must be non-negative, got {spot}")

        # Get average price
        if average is not None:
            avg = average
        elif observed_prices is not None:
            avg = self.get_average(observed_prices)
        else:
            raise ValidationError("Either observed_prices or average must be provided")

        # Calculate payoff based on strike type
        if self.asian_strike_type == AsianStrikeType.FIXED:
            # Fixed strike (average price option)
            if self.is_call():
                payoff = max(avg - self.strike, 0.0)
            else:
                payoff = max(self.strike - avg, 0.0)
        else:
            # Floating strike (average strike option)
            if self.is_call():
                payoff = max(spot - avg, 0.0)
            else:
                payoff = max(avg - spot, 0.0)

        return payoff * self.contract_multiplier

    def settled_maturity_payoff(self, spot: float, pricing_env: "PricingEnvironment") -> float:
        """
        The terminal payoff per contract, settled on or after the maturity instant from this contract's recorded
        fixings.

        A run settles a run-fixings contract on the copy its run has recorded (spec 2026-10-13 I7 / A3): every
        strictly past record carries its ``observed_price``; a record at t = 0 (valued ON the maturity instant: the
        maturity day's own fixing) is live and fixes at ``spot``. A run whose clock skips the maturity date values
        the contract on the first instant after it, every fixing already recorded (W6 gap rule). The average is the
        contract's own (``resolve_observations`` weights, ``get_average``) and the payoff ``get_payoff`` - the
        settled value the engines price at T = 0 (W8), without the settlement-lag discount.

        Args:
            spot: The spot AT the maturity instant (the live fixing and a floating strike's final spot); for a run
                that skipped the maturity date, the spot of the run instant before it (W6 gap rule)
            pricing_env: Environment valued on or after the maturity instant

        Returns:
            Payoff per contract (``contract_multiplier`` applied)

        Raises:
            ValidationError: Valued before the maturity instant, a schedule booked without ``observation_records``
                (it carries no recorded fixing), or a strictly past record without its fixing (a run records every
                one before it settles)
        """
        if self.observation_records is None:
            # TODO(replay-settle): a schedule booked without records carries none of its fixings; book records
            raise ValidationError(
                "AsianOption.settled_maturity_payoff: the schedule was booked without observation_records, so it "
                f"carries no recorded fixing for {self._legacy_observation_labels()}; book observation_records to "
                "settle it"
            )
        if not maturity_reached(self, pricing_env):
            raise ValidationError(
                "AsianOption.settled_maturity_payoff values on or after the maturity instant: time to maturity is "
                f"{self.get_maturity(pricing_env)}"
            )
        missing = self.missing_fixing_fills(pricing_env)
        if missing:
            labels = [fixing_label(idx, self.observation_records[idx]) for idx in missing]
            raise ValidationError(
                f"AsianOption.settled_maturity_payoff: past fixing(s) {labels} carry no observed_price; record them "
                "before settling"
            )
        live = {
            idx: float(spot)
            for idx, rec in enumerate(self.observation_records)
            if rec.observed_price is None and is_zero(rec.resolve_time(pricing_env))
        }
        settled = self.with_fixings_recorded(live)
        past_prices, past_weights, future_times, _, _ = settled.resolve_observations(
            pricing_env, warn_missing_fixings=False
        )
        if future_times or not past_prices:
            raise ValidationError(
                "AsianOption.settled_maturity_payoff: an observation falls after the maturity instant"
            )
        average = settled.get_average(past_prices, weights=past_weights)
        return float(settled.get_payoff(spot, average=average))

    def _legacy_observation_labels(self) -> List[str]:
        """The observations of a schedule booked without records, for a message naming them."""
        if self.observation_dates:
            return [d.date().isoformat() if isinstance(d, datetime) else str(d) for d in self.observation_dates]
        if self.observation_times is not None:
            return [f"t={float(t):g}" for t in self.observation_times]
        if self.num_observations is None:
            return ["continuous averaging"]
        return [f"{self.num_observations} uniform observations"]

    def intrinsic_value(
        self,
        spot: float,
        observed_prices: Optional[Union[List[float], np.ndarray]] = None,
        average: Optional[float] = None,
    ) -> float:
        """
        Calculate the intrinsic value of the option.

        For Asian options, intrinsic value equals payoff since they're European-style.

        Args:
            spot: Current spot price
            observed_prices: List of observed prices
            average: Pre-computed average

        Returns:
            Intrinsic value
        """
        return self.get_payoff(spot, observed_prices, average)

    def is_fixed_strike(self) -> bool:
        """Check if this is a fixed strike (average price) option."""
        return self.asian_strike_type == AsianStrikeType.FIXED

    def is_floating_strike(self) -> bool:
        """Check if this is a floating strike (average strike) option."""
        return self.asian_strike_type == AsianStrikeType.FLOATING

    def is_arithmetic(self) -> bool:
        """Check if this uses arithmetic averaging."""
        return self.averaging_type == AveragingType.ARITHMETIC

    def is_geometric(self) -> bool:
        """Check if this uses geometric averaging."""
        return self.averaging_type == AveragingType.GEOMETRIC

    def has_custom_weights(self) -> bool:
        """True if any observation carries an explicit weight."""
        if self.observation_records is None:
            return False
        return any(rec.weight is not None for rec in self.observation_records)

    def has_nonuniform_weights(self) -> bool:
        """True if explicit weights are present AND not all equal.

        Explicit-but-equal weights (e.g. all 2.0) are mathematically identical to
        the unweighted schedule, so they should not trigger weighted-only handling.
        """
        if self.observation_records is None:
            return False
        weights = [rec.weight for rec in self.observation_records]
        if all(w is None for w in weights):
            return False
        if any(w is None for w in weights):
            # Mixed specified/unspecified is itself non-uniform (and rejected at
            # normalization time); treat as non-uniform here.
            return True
        first = weights[0]
        return any(not is_close(w, first) for w in weights)

    def is_continuous(self) -> bool:
        """Check if this uses continuous averaging."""
        return self.num_observations is None and self.observation_times is None and self.observation_dates is None and self.observation_records is None

    def __repr__(self) -> str:
        """Return string representation of the Asian option."""
        strike_str = f"K={self.strike:.2f}" if self.is_fixed_strike() else "floating"
        maturity_str = (
            f"T={self.maturity:.4f}"
            if self.maturity is not None
            else f"exp={self.exercise_date}"
        )
        return (
            f"AsianOption({self.option_type}, {strike_str}, {maturity_str}, "
            f"{self.asian_strike_type}, {self.averaging_type})"
        )
