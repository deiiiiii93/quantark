"""
Autocallable notes assembled from the existing autocallable products.

Each helper books one note, either as a single product or as a package of legs (``ProductLeg``: a product and a
signed quantity). A package is valued, risked and booked leg by leg as ordinary positions; its cash on every path is
the quantity-weighted sum of its legs' cash.

Conventions (as ``snowball_helpers``): absolute spot levels (barriers, strikes), per-annum knock-out coupons and
rebates scaled by the contract tenor (``get_contract_tenor``), and a numeric clock -- observation times are year
fractions from today. Knock-out observations default to ``num_observations`` evenly spaced times up to ``maturity``;
knock-in observations default to every trading day (252 a year). Every knock-in is observed discretely on the close.

Available helpers:
- create_ki_termination_snowball(): a knock-in ends the note and settles a floored put on the knock-in close
- create_ki_fixed_loss_snowball(): a knock-in ends the note and pays the principal less a fixed loss
- create_ki_rebate_snowball_legs(): a principal-protected note whose knock-in pays a rebate (optionally only below
  a strike at maturity)
- create_conditional_snowball(): a close at or below a trigger level switches the knock-out level, coupon and rebate
- create_booster_legs(): a knock-out pays a participation in the knock-out level; no knock-in barrier
"""

from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple, Union

from quantark.util.enum import ObservationType, ProtectionType
from quantark.util.exceptions import ValidationError
from quantark.util.numerical import is_valid_number, is_zero, validate_in_range, validate_positive

from .base_equity_option import BaseEquityOption
from .contract_clock import schedule_times
from .ki_termination_snowball_option import KnockInTerminationSnowballOption
from .ko_reset_snowball_option import KnockOutResetSnowballOption
from .snowball_config import AccrualConfig, AirbagConfig, BarrierConfig, PayoffConfig
from .snowball_helpers import generate_ko_observation_dates
from .snowball_option import SnowballOption

Levels = Union[float, Sequence[float]]


# =============================================================================
# Package leg
# =============================================================================


@dataclass(frozen=True)
class ProductLeg:
    """One leg of a package: ``quantity`` units of ``product``.

    Attributes:
        product: the leg's contract (one unit).
        quantity: signed number of units held (finite, non-zero; negative is a short leg).
    """

    product: BaseEquityOption
    quantity: float

    def __post_init__(self):
        if not isinstance(self.product, BaseEquityOption):
            raise ValidationError(f"ProductLeg.product must be a BaseEquityOption, got {type(self.product).__name__}")
        quantity = self.quantity
        if isinstance(quantity, bool) or not isinstance(quantity, (int, float)):
            raise ValidationError(f"ProductLeg.quantity must be a number, got {quantity!r}")
        if not is_valid_number(quantity) or is_zero(quantity):
            raise ValidationError(f"ProductLeg.quantity must be finite and non-zero, got {quantity}")
        object.__setattr__(self, "quantity", float(quantity))


# =============================================================================
# Shared terms
# =============================================================================


def _number(value, name: str, func: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not is_valid_number(value):
        raise ValidationError(f"{func}: {name} must be a finite number, got {value!r}")
    return float(value)


def _positive(value, name: str, func: str) -> float:
    value = _number(value, name, func)
    validate_positive(value, f"{func}: {name}")
    return value


def _levels(value: Levels, name: str, func: str) -> Union[float, List[float]]:
    """A positive level, or one positive level per observation."""
    if isinstance(value, (list, tuple)):
        if not value:
            raise ValidationError(f"{func}: {name} must not be empty")
        return [_positive(v, f"{name}[{i}]", func) for i, v in enumerate(value)]
    return _positive(value, name, func)


def _rates(value: Levels, name: str, func: str) -> Union[float, List[float]]:
    """A finite rate, or one finite rate per observation."""
    if isinstance(value, (list, tuple)):
        if not value:
            raise ValidationError(f"{func}: {name} must not be empty")
        return [_number(v, f"{name}[{i}]", func) for i, v in enumerate(value)]
    return _number(value, name, func)


def _as_list(levels: Union[float, List[float]], count: int) -> List[float]:
    return list(levels) if isinstance(levels, list) else [levels] * count


def _ko_times(ko_observation_dates: Optional[Sequence[float]], maturity: float, num_observations: int,
              func: str) -> List[float]:
    if ko_observation_dates is None:
        return schedule_times(maturity, num_observations)
    times = [_number(t, "ko_observation_dates", func) for t in ko_observation_dates]
    if not times:
        raise ValidationError(f"{func}: ko_observation_dates must not be empty")
    return times


def _ki_times(ki_observation_dates: Optional[Sequence[float]], maturity: float, func: str) -> List[float]:
    if ki_observation_dates is None:
        return generate_ko_observation_dates(maturity, "daily")
    times = [_number(t, "ki_observation_dates", func) for t in ki_observation_dates]
    if not times:
        raise ValidationError(f"{func}: ki_observation_dates must not be empty")
    return times


def _barrier_config(ko_barrier, ko_rate, ko_times: List[float], ki_barrier=None,
                    ki_times: Optional[List[float]] = None) -> BarrierConfig:
    """Discrete knock-out on ``ko_times``; discrete knock-in on ``ki_times`` when ``ki_barrier`` is given."""
    kwargs = dict(ko_barrier=ko_barrier, ko_rate=ko_rate, ko_observation_type=ObservationType.DISCRETE,
                  ko_observation_dates=list(ko_times))
    if ki_barrier is not None:
        kwargs.update(ki_barrier=ki_barrier, ki_observation_type=ObservationType.DISCRETE,
                      ki_observation_dates=list(ki_times), ki_continuous=False)
    return BarrierConfig(**kwargs)


def _core(initial_price, maturity, contract_multiplier, func: str) -> Tuple[float, float, float]:
    return (_positive(initial_price, "initial_price", func), _positive(maturity, "maturity", func),
            _positive(contract_multiplier, "contract_multiplier", func))


#: knock-out coupons and rebates per annum (scaled by the contract tenor); the knock-in amount flat
_PER_ANNUM = AccrualConfig(is_annualized=True)
#: every amount flat (rates are the amounts as a fraction of the initial price)
_FLAT = AccrualConfig(is_annualized=False)


# =============================================================================
# Knock-in terminating notes
# =============================================================================


def create_ki_termination_snowball(
    *,
    initial_price: float,
    maturity: float,
    put_strike: float,
    ko_barrier: Levels,
    ko_rate: Levels,
    rebate_rate: float,
    ki_barrier: Levels,
    floor_strike: Optional[float] = None,
    ko_observation_dates: Optional[Sequence[float]] = None,
    num_observations: int = 12,
    ki_observation_dates: Optional[Sequence[float]] = None,
    contract_multiplier: float = 1.0,
) -> KnockInTerminationSnowballOption:
    """A snowball whose knock-in ends the note.

    A knock-out on observation k pays principal + ko_rate x t_k x initial_price. The first knock-in close S_ki strictly
    before any knock-out (a knock-out on the same close wins) ends the note and pays, at that close,
    principal + max(floor_strike - put_strike, min(S_ki - put_strike, 0)) (no floor when ``floor_strike`` is None).
    A note never knocked out or in pays principal + rebate_rate x T x initial_price at maturity. Amounts are per
    contract (times ``contract_multiplier``).

    Args:
        initial_price: Reference price S0; principal = S0 x contract_multiplier
        maturity: Time to maturity in years
        put_strike: Strike of the put settled at the knock-in
        ko_barrier: Knock-out level, or one per knock-out observation
        ko_rate: Knock-out coupon per annum, or one per knock-out observation
        rebate_rate: Rebate per annum of a note never knocked out or in
        ki_barrier: Knock-in level, or one per knock-in observation
        floor_strike: Spot level below which the knock-in loss stops growing; requires
            put_strike - initial_price <= floor_strike <= put_strike
        ko_observation_dates: Knock-out observation times (default: ``num_observations`` evenly spaced)
        num_observations: Knock-out observation count when no dates are given
        ki_observation_dates: Knock-in observation times (default: every trading day)
        contract_multiplier: Underlying units represented by one contract

    Raises:
        ValidationError: On an invalid term
    """
    func = "create_ki_termination_snowball"
    s0, maturity, multiplier = _core(initial_price, maturity, contract_multiplier, func)
    put_strike = _positive(put_strike, "put_strike", func)
    if floor_strike is None:
        payoff = PayoffConfig(rebate_rate=_number(rebate_rate, "rebate_rate", func), include_principal=True)
    else:
        floor_strike = _number(floor_strike, "floor_strike", func)
        validate_in_range(floor_strike, put_strike - s0, put_strike, f"{func}: floor_strike")
        payoff = PayoffConfig(rebate_rate=_number(rebate_rate, "rebate_rate", func), include_principal=True,
                              protection_type=ProtectionType.PARTIAL, protection_rate=(put_strike - floor_strike) / s0)
    return _ki_termination(func, s0, maturity, multiplier, put_strike, payoff, ko_barrier, ko_rate, ki_barrier,
                           ko_observation_dates, num_observations, ki_observation_dates)


def create_ki_fixed_loss_snowball(
    *,
    initial_price: float,
    maturity: float,
    ki_loss: float,
    ko_barrier: Levels,
    ko_rate: Levels,
    rebate_rate: float,
    ki_barrier: Levels,
    ko_observation_dates: Optional[Sequence[float]] = None,
    num_observations: int = 12,
    ki_observation_dates: Optional[Sequence[float]] = None,
    contract_multiplier: float = 1.0,
) -> KnockInTerminationSnowballOption:
    """A snowball whose knock-in ends the note with a fixed loss.

    A knock-out on observation k pays principal + ko_rate x t_k x initial_price. The first knock-in strictly before any
    knock-out (a knock-out on the same close wins) ends the note and pays principal x (1 - ki_loss) at that close.
    A note never knocked out or in pays principal + rebate_rate x T x initial_price at maturity.

    Built as ``create_ki_termination_snowball``'s contract with the put strike at the highest knock-in level plus
    ki_loss x initial_price and the floor ki_loss x initial_price below the principal: every close that knocks in
    is at or below its level, so the floored put always pays the full loss.

    Args:
        ki_loss: The knock-in loss as a fraction of the principal, in [0, 1]
        (other arguments as ``create_ki_termination_snowball``)

    Raises:
        ValidationError: On an invalid term
    """
    func = "create_ki_fixed_loss_snowball"
    s0, maturity, multiplier = _core(initial_price, maturity, contract_multiplier, func)
    loss = _number(ki_loss, "ki_loss", func)
    validate_in_range(loss, 0.0, 1.0, f"{func}: ki_loss")
    levels = _levels(ki_barrier, "ki_barrier", func)
    highest = max(levels) if isinstance(levels, list) else levels
    payoff = PayoffConfig(rebate_rate=_number(rebate_rate, "rebate_rate", func), include_principal=True,
                          participation_rate=1.0, protection_type=ProtectionType.PARTIAL, protection_rate=loss)
    return _ki_termination(func, s0, maturity, multiplier, highest + loss * s0, payoff, ko_barrier, ko_rate, levels,
                           ko_observation_dates, num_observations, ki_observation_dates)


def _ki_termination(func, s0, maturity, multiplier, strike, payoff, ko_barrier, ko_rate, ki_barrier,
                    ko_observation_dates, num_observations, ki_observation_dates) -> KnockInTerminationSnowballOption:
    barrier = _barrier_config(_levels(ko_barrier, "ko_barrier", func), _rates(ko_rate, "ko_rate", func),
                              _ko_times(ko_observation_dates, maturity, num_observations, func),
                              _levels(ki_barrier, "ki_barrier", func), _ki_times(ki_observation_dates, maturity, func))
    return KnockInTerminationSnowballOption(
        initial_price=s0, strike=strike, maturity=maturity, contract_multiplier=multiplier, barrier_config=barrier,
        payoff_config=payoff, accrual_config=_PER_ANNUM)


# =============================================================================
# Knock-in rebate package
# =============================================================================


def create_ki_rebate_snowball_legs(
    *,
    initial_price: float,
    maturity: float,
    ko_barrier: Levels,
    ko_rate: Levels,
    rebate_rate: float,
    ki_barrier: Levels,
    ki_rebate_rate: float,
    ki_rebate_strike: Optional[float] = None,
    ko_observation_dates: Optional[Sequence[float]] = None,
    num_observations: int = 12,
    ki_observation_dates: Optional[Sequence[float]] = None,
    contract_multiplier: float = 1.0,
) -> Tuple[ProductLeg, ...]:
    """A principal-protected snowball whose knock-in pays a rebate, as two legs.

    A knock-out on observation k pays principal + ko_rate x t_k x initial_price. A note never knocked out or in pays
    principal + rebate_rate x T x initial_price at maturity. A knocked-in note never knocked out pays principal +
    ki_rebate_rate x T x initial_price at maturity -- always when ``ki_rebate_strike`` is None, else only when the
    maturity close is below ``ki_rebate_strike`` (principal alone otherwise). T is the contract tenor.

    Legs, without a strike: (+1) a snowball with the knock-out coupons, rebate rebate_rate - ki_rebate_rate per annum
    and a fully protected knock-in (principal), and (+1) a snowball with no knock-in, zero knock-out coupons, no
    principal and rebate ki_rebate_rate per annum. With a strike: (+1) the snowball with the knock-out coupons, rebate
    rebate_rate and a fully protected knock-in, and (-1) a snowball with the same knock-out and knock-in observations,
    no coupon, rebate or principal, whose knock-in pays -ki_rebate_rate x T x initial_price below the strike (strike
    and airbag at ``ki_rebate_strike``, airbag strike ki_rebate_strike + ki_rebate_rate x T x initial_price, floor
    ki_rebate_rate x T).

    Args:
        ki_rebate_rate: Knock-in rebate per annum; requires 0 <= ki_rebate_rate x T <= 1
        ki_rebate_strike: Maturity level below which the knock-in rebate pays (None: always)
        (other arguments as ``create_ki_termination_snowball``)

    Returns:
        The legs, the main note first

    Raises:
        ValidationError: On an invalid term
    """
    func = "create_ki_rebate_snowball_legs"
    s0, maturity, multiplier = _core(initial_price, maturity, contract_multiplier, func)
    k = _number(ki_rebate_rate, "ki_rebate_rate", func)
    rebate = _number(rebate_rate, "rebate_rate", func)
    ko_levels = _levels(ko_barrier, "ko_barrier", func)
    ko_times = _ko_times(ko_observation_dates, maturity, num_observations, func)
    ki_levels = _levels(ki_barrier, "ki_barrier", func)
    ki_times = _ki_times(ki_observation_dates, maturity, func)
    common = dict(initial_price=s0, maturity=maturity, contract_multiplier=multiplier, accrual_config=_PER_ANNUM)

    def note(main_rebate: float) -> SnowballOption:
        return SnowballOption(
            strike=s0, barrier_config=_barrier_config(ko_levels, _rates(ko_rate, "ko_rate", func), ko_times,
                                                      ki_levels, ki_times),
            payoff_config=PayoffConfig(rebate_rate=main_rebate, include_principal=True,
                                       protection_type=ProtectionType.FULL), **common)

    if ki_rebate_strike is None:
        main = note(rebate - k)
        _check_ki_rebate(k * main.get_contract_tenor(), func)
        rebate_leg = SnowballOption(
            strike=s0, barrier_config=_barrier_config(ko_levels, 0.0, ko_times),
            payoff_config=PayoffConfig(rebate_rate=k, include_principal=False), **common)
        return ProductLeg(main, 1.0), ProductLeg(rebate_leg, 1.0)

    strike = _positive(ki_rebate_strike, "ki_rebate_strike", func)

    def short_put(protection: float, airbag: Optional[AirbagConfig]) -> SnowballOption:
        return SnowballOption(
            strike=strike, barrier_config=_barrier_config(ko_levels, 0.0, ko_times, ki_levels, ki_times),
            payoff_config=PayoffConfig(rebate_rate=0.0, include_principal=False, participation_rate=1.0,
                                       protection_type=ProtectionType.PARTIAL, protection_rate=protection),
            airbag_config=airbag, **common)

    amount = k * short_put(0.0, None).get_contract_tenor()   # the knock-in rebate as a fraction of S0
    _check_ki_rebate(amount, func)
    digital = short_put(amount, AirbagConfig(airbag_barrier=strike, airbag_participation_rate=1.0,
                                             airbag_strike=strike + amount * s0))
    return ProductLeg(note(rebate), 1.0), ProductLeg(digital, -1.0)


def _check_ki_rebate(amount: float, func: str) -> None:
    validate_in_range(amount, 0.0, 1.0, f"{func}: ki_rebate_rate x contract tenor")


# =============================================================================
# Conditional (reset-trigger) snowball
# =============================================================================


def create_conditional_snowball(
    *,
    initial_price: float,
    strike: float,
    maturity: float,
    ko_barrier: Levels,
    ko_rate: Levels,
    rebate_rate: float,
    ki_barrier: Levels,
    trigger_barrier: Levels,
    conditional_ko_barrier: Levels,
    conditional_coupon: Levels,
    conditional_rebate_rate: Optional[float] = None,
    participation_rate: float = 1.0,
    protection_rate: Optional[float] = None,
    ko_observation_dates: Optional[Sequence[float]] = None,
    num_observations: int = 12,
    conditional_ko_observation_dates: Optional[Sequence[float]] = None,
    ki_observation_dates: Optional[Sequence[float]] = None,
    triggered_at_valuation: bool = False,
    knocked_in_at_valuation: bool = False,
    contract_multiplier: float = 1.0,
) -> KnockOutResetSnowballOption:
    """A snowball whose knock-out terms switch once a close reaches a trigger level.

    The trigger is observed on the knock-in closes; each trigger level is at or above its knock-in level, so a
    knock-in is also a trigger. Before the trigger a knock-out on observation k (level ``ko_barrier``) pays principal +
    ko_rate x t_k x initial_price. From the trigger close on (that close included) the conditional schedule is in force:
    a knock-out (level ``conditional_ko_barrier``) pays principal + conditional_coupon x t_k x initial_price. A
    knock-out on the trigger close itself under the first schedule wins. A note never knocked out or in pays principal +
    rebate x T x initial_price at maturity, the rebate being ``conditional_rebate_rate`` once triggered
    (``rebate_rate`` otherwise, or when ``conditional_rebate_rate`` is None). A knocked-in note never knocked out pays
    principal + participation_rate x min(S_T - strike, 0) at maturity, floored at -protection_rate x initial_price when
    ``protection_rate`` is given.

    Args:
        strike: Strike of the put held after a knock-in
        trigger_barrier: Trigger level, or one per knock-in observation
        conditional_ko_barrier: Knock-out level after the trigger, or one per conditional observation
        conditional_coupon: Knock-out coupon per annum after the trigger, or one per conditional observation
        conditional_rebate_rate: Rebate per annum of a triggered note never knocked out or in
        participation_rate: Put participation after a knock-in
        protection_rate: Knock-in loss floor as a fraction of the initial price (None: no floor)
        conditional_ko_observation_dates: Knock-out times after the trigger (default: the first schedule's); the last
            must be the first schedule's last
        triggered_at_valuation: The note is already triggered at the valuation date
        knocked_in_at_valuation: The note is already knocked in at the valuation date
        (other arguments as ``create_ki_termination_snowball``)

    Raises:
        ValidationError: On an invalid term
    """
    func = "create_conditional_snowball"
    s0, maturity, multiplier = _core(initial_price, maturity, contract_multiplier, func)
    strike = _positive(strike, "strike", func)
    ko_times = _ko_times(ko_observation_dates, maturity, num_observations, func)
    post_times = (list(ko_times) if conditional_ko_observation_dates is None else
                  _ko_times(conditional_ko_observation_dates, maturity, num_observations, func))
    payoff_kwargs = dict(rebate_rate=_number(rebate_rate, "rebate_rate", func), include_principal=True,
                         participation_rate=_positive(participation_rate, "participation_rate", func))
    if protection_rate is not None:
        floor = _number(protection_rate, "protection_rate", func)
        validate_in_range(floor, 0.0, 1.0, f"{func}: protection_rate")
        payoff_kwargs.update(protection_type=ProtectionType.PARTIAL, protection_rate=floor)
    trigger = _levels(trigger_barrier, "trigger_barrier", func)
    return KnockOutResetSnowballOption(
        initial_price=s0, strike=strike, maturity=maturity, contract_multiplier=multiplier,
        barrier_config=_barrier_config(_levels(ko_barrier, "ko_barrier", func), _rates(ko_rate, "ko_rate", func),
                                       ko_times, _levels(ki_barrier, "ki_barrier", func),
                                       _ki_times(ki_observation_dates, maturity, func)),
        post_barrier_config=_barrier_config(_levels(conditional_ko_barrier, "conditional_ko_barrier", func),
                                            _rates(conditional_coupon, "conditional_coupon", func), post_times),
        payoff_config=PayoffConfig(**payoff_kwargs), accrual_config=_PER_ANNUM,
        knocked_in_at_valuation=bool(knocked_in_at_valuation),
        reset_trigger_barrier=trigger,
        post_trigger_rebate_rate=(None if conditional_rebate_rate is None
                                  else _number(conditional_rebate_rate, "conditional_rebate_rate", func)),
        triggered_at_valuation=bool(triggered_at_valuation))


# =============================================================================
# Booster package
# =============================================================================


def create_booster_legs(
    *,
    initial_price: float,
    maturity: float,
    ko_barriers: Levels,
    participation: float,
    ko_observation_dates: Optional[Sequence[float]] = None,
    num_observations: int = 12,
    contract_multiplier: float = 1.0,
) -> Tuple[ProductLeg, ...]:
    """A booster note, as two legs. There is no knock-in barrier.

    With B_k the knock-out level of observation k (B_1 the first, B_N the last), S0 the initial price and p the
    participation: a knock-out on observation k pays principal + p x (B_k - S0). A note never knocked out pays, at
    maturity, principal + p x (B_N - S0) - p x (B_1 - S_T)^+ - (1 - p) x (S0 - S_T)^+. Amounts are per contract
    (times ``contract_multiplier``).

    Legs: (+1) a snowball already knocked in at valuation, with knock-out coupons p x (B_k - S0) / S0 (flat amounts),
    strike B_1, participation p and an airbag at S0 (participation 1, strike p x B_1 + (1 - p) x S0), no floor; its
    knock-in level is S0 on the knock-out dates, which never matters as it is already knocked in. (+1) A snowball with
    no knock-in, zero knock-out coupons, no principal and a flat rebate p x (B_N - S0) / S0.

    Args:
        initial_price: Reference price S0; principal = S0 x contract_multiplier
        maturity: Time to maturity in years
        ko_barriers: Knock-out level, or one per knock-out observation; requires B_1 >= S0
        participation: Participation p in (0, 1]
        ko_observation_dates: Knock-out observation times (default: ``num_observations`` evenly spaced)
        num_observations: Knock-out observation count when no dates are given
        contract_multiplier: Underlying units represented by one contract

    Returns:
        The legs, the knocked-in note first

    Raises:
        ValidationError: On an invalid term
    """
    func = "create_booster_legs"
    s0, maturity, multiplier = _core(initial_price, maturity, contract_multiplier, func)
    p = _number(participation, "participation", func)
    validate_in_range(p, 0.0, 1.0, f"{func}: participation", inclusive=(False, True))
    ko_times = _ko_times(ko_observation_dates, maturity, num_observations, func)
    levels = _as_list(_levels(ko_barriers, "ko_barriers", func), len(ko_times))
    if len(levels) != len(ko_times):
        raise ValidationError(f"{func}: {len(levels)} knock-out levels for {len(ko_times)} observations")
    first, last = levels[0], levels[-1]
    validate_in_range(first, s0, None, f"{func}: first knock-out level")
    common = dict(initial_price=s0, maturity=maturity, contract_multiplier=multiplier, accrual_config=_FLAT)
    knocked_in = SnowballOption(
        strike=first,
        barrier_config=_barrier_config(levels, [p * (b - s0) / s0 for b in levels], ko_times, s0, ko_times),
        payoff_config=PayoffConfig(rebate_rate=0.0, include_principal=True, participation_rate=p),
        airbag_config=AirbagConfig(airbag_barrier=s0, airbag_participation_rate=1.0,
                                   airbag_strike=p * first + (1.0 - p) * s0),
        knocked_in_at_valuation=True, **common)
    rebate_leg = SnowballOption(
        strike=s0, barrier_config=_barrier_config(levels, 0.0, ko_times),
        payoff_config=PayoffConfig(rebate_rate=p * (last - s0) / s0, include_principal=False), **common)
    return ProductLeg(knocked_in, 1.0), ProductLeg(rebate_leg, 1.0)


__all__ = [
    "ProductLeg",
    "create_ki_termination_snowball",
    "create_ki_fixed_loss_snowball",
    "create_ki_rebate_snowball_legs",
    "create_conditional_snowball",
    "create_booster_legs",
]
