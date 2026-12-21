"""
Adapter layer for building quadrature core inputs from product types.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from typing import Callable, Optional
import dataclasses
from dataclasses import dataclass
from typing import Sequence, TYPE_CHECKING

import numpy as np

from quantark.asset.equity.engine.barrier_schedule_rules import (
    valuation_barrier_terms,
    valuation_double_barrier_terms,
    valuation_instant_barrier_terms,
    valuation_instant_double_barrier_terms,
)
from quantark.asset.equity.engine.settlement_support import (
    resolve_terminal_timing,
)
from quantark.asset.equity.settlement import ResolvedPaymentTiming
from quantark.asset.equity.engine.quad.v1.core import QuadCoreInputs
from quantark.asset.equity.product.base_equity_product import BaseEquityProduct
from quantark.asset.equity.product.option import (
    BarrierOption,
    DoubleBarrierOption,
    DoubleOneTouchOption,
    EuropeanVanillaOption,
    OneTouchOption,
)
from quantark.asset.equity.product.option.observation_schedule import (
    ObservationSchedule,
    ResolvedObservationRecord,
)
from quantark.asset.equity.settlement import (
    CashflowKind,
    SettlementRequest,
    SettlementResolver,
)
from quantark.priceenv import PricingEnvironment
from quantark.priceenv.term_sampling import make_df_fn
from quantark.util.enum import ObservationAggregation, ObservationType, TouchType
from quantark.util.exceptions import PricingError, ValidationError
from quantark.util.numerical import (
    Tolerance,
    is_zero,
    validate_non_negative,
    validate_positive,
)

if TYPE_CHECKING:
    from quantark.asset.equity.engine.quad.v1.discrete import DiscreteQuadEngine


@dataclass(frozen=True)
class QuadPricingContext:
    """Shared pricing context for discrete quadrature adapters.

    ``rate``/``div``/``vol`` stay the cumulative-to-maturity scalars used by
    validation and early/immediate paths. Term-structure awareness enters
    through ``df_fn`` (curve-exact discount factors) and ``ref_strike``
    (the engine samples per-interval forward params on the RESOLVED
    observation grid — see DiscreteQuadEngine.price).
    """

    spot: float
    maturity: float
    rate: float
    div: float
    vol: float
    contract_multiplier: float
    terminal_payment_time: float
    terminal_payment_df: float
    terminal_delay_df: float
    df_fn: Optional[Callable] = None
    ref_strike: Optional[float] = None

    def df(self, t):
        """Curve discount factor DF(0, t); flat-rate fallback when no curve."""
        if self.df_fn is not None:
            return self.df_fn(t)
        arr = np.exp(-self.rate * np.asarray(t, dtype=float))
        return float(arr) if arr.ndim == 0 else arr


@dataclass(frozen=True)
class StructuredPaymentTimings:
    """Payment timing arrays aligned with structured observation records."""

    observation_times: np.ndarray
    event_payment_times: np.ndarray
    event_delay_dfs: np.ndarray
    terminal: ResolvedPaymentTiming

    def __post_init__(self) -> None:
        size = self.observation_times.size
        if (
            self.event_payment_times.size != size
            or self.event_delay_dfs.size != size
        ):
            raise ValidationError(
                "structured payment timing arrays must be aligned"
            )
        for value in (
            self.observation_times,
            self.event_payment_times,
            self.event_delay_dfs,
        ):
            value.setflags(write=False)


def resolve_structured_payment_timings(
    product,
    pricing_env,
    records: Sequence[ResolvedObservationRecord],
) -> StructuredPaymentTimings:
    """Resolve event arrays and terminal timing without adding transition nodes."""
    observation_times = np.asarray(
        [record.observation_time for record in records],
        dtype=float,
    )
    payment_times = np.asarray(
        [record.settlement_time for record in records],
        dtype=float,
    )
    event_delay_dfs = np.asarray(
        [
            pricing_env.get_discount_factor(float(payment_time))
            / pricing_env.get_discount_factor(float(observation_time))
            for observation_time, payment_time in zip(
                observation_times, payment_times
            )
        ],
        dtype=float,
    )
    return StructuredPaymentTimings(
        observation_times=observation_times,
        event_payment_times=payment_times,
        event_delay_dfs=event_delay_dfs,
        terminal=resolve_terminal_timing(product, pricing_env),
    )


class QuadInputAdapter(ABC):
    """Interface for building quad core inputs from a product."""

    @abstractmethod
    def can_handle(self, product: BaseEquityProduct) -> bool:
        """Return True if adapter can handle the product."""

    @abstractmethod
    def build_pricing_context(
        self,
        product: BaseEquityProduct,
        pricing_env: PricingEnvironment,
        engine: "DiscreteQuadEngine",
    ) -> QuadPricingContext:
        """Build shared pricing context for the product."""

    @abstractmethod
    def early_price(
        self,
        product: BaseEquityProduct,
        pricing_env: PricingEnvironment,
        context: QuadPricingContext,
        engine: "DiscreteQuadEngine",
    ) -> float | None:
        """Return a price if no core evaluation is needed; otherwise None."""

    @abstractmethod
    def resolve_schedule(
        self,
        product: BaseEquityProduct,
        pricing_env: PricingEnvironment,
        context: QuadPricingContext,
    ) -> Sequence[ResolvedObservationRecord]:
        """Resolve observation schedule into concrete records."""

    @abstractmethod
    def build_inputs(
        self,
        product: BaseEquityProduct,
        resolved: Sequence[ResolvedObservationRecord],
        context: QuadPricingContext,
    ) -> QuadCoreInputs | Sequence[QuadCoreInputs]:
        """Construct quad core inputs for the product: one ``QuadCoreInputs``, or a sequence of legs on one
        observation grid when the payoff needs more than the core's three regions per step -- the engine prices each
        leg and sums them (the double knock-out's last-record rebate, T17 R30)."""

    @abstractmethod
    def finalize_price(
        self,
        product: BaseEquityProduct,
        pricing_env: PricingEnvironment,
        context: QuadPricingContext,
        core_price: float,
        engine: "DiscreteQuadEngine",
    ) -> float:
        """Post-process the core output into a final product price."""


class BaseDiscreteQuadAdapter(QuadInputAdapter):
    """Base adapter with shared schedule handling helpers."""

    def resolve_schedule(
        self,
        product: BaseEquityProduct,
        pricing_env: PricingEnvironment,
        context: QuadPricingContext,
    ) -> Sequence[ResolvedObservationRecord]:
        maturity = context.maturity
        default_payoff = self._default_payoff(product)

        if product.observation_type == ObservationType.EXPIRY:
            schedule = ObservationSchedule.from_legacy(
                observation_dates=[maturity],
                default_barrier=product.barrier,
                default_payoff=default_payoff,
                aggregation_mode=ObservationAggregation.STOP_FIRST_HIT,
            )
        else:
            schedule = product.observation_schedule
            if schedule is None and product.observation_dates:
                schedule = ObservationSchedule.from_legacy(
                    observation_dates=product.observation_dates,
                    default_barrier=product.barrier,
                    default_payoff=default_payoff,
                    aggregation_mode=ObservationAggregation.STOP_FIRST_HIT,
                )

        if schedule is None or not schedule.records:
            raise PricingError("Discrete monitoring requires ObservationSchedule.")
        if schedule.aggregation_mode != ObservationAggregation.STOP_FIRST_HIT:
            raise PricingError("DiscreteQuadEngine requires STOP_FIRST_HIT aggregation.")

        resolved = schedule.resolve(
            pricing_env,
            default_barrier=product.barrier,
            default_payoff=default_payoff,
            require_single=True,
            product=product,
        )
        return resolved

    def _default_payoff(self, product: BaseEquityProduct) -> float:
        return float(getattr(product, "rebate", 0.0))

    def _extract_observations(
        self,
        resolved: Sequence[ResolvedObservationRecord],
        maturity: float,
        is_up_barrier: bool,
        terminal_payment_time: float,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        obs_times = np.array([rec.observation_time for rec in resolved], dtype=float)
        barriers = np.array([rec.barrier for rec in resolved], dtype=float)
        payoffs = np.array([rec.payoff for rec in resolved], dtype=float)
        settlement_times = np.array(
            [
                rec.settlement_time if rec.settlement_time is not None else rec.observation_time
                for rec in resolved
            ],
            dtype=float,
        )

        if obs_times.size == 0:
            raise ValidationError("Resolved observation schedule is empty.")

        if maturity - obs_times[-1] > Tolerance.ZERO:
            obs_times = np.append(obs_times, maturity)
            barriers = np.append(barriers, math.inf if is_up_barrier else 0.0)
            payoffs = np.append(payoffs, 0.0)
            settlement_times = np.append(
                settlement_times, terminal_payment_time
            )

        return obs_times, barriers, payoffs, settlement_times

    def _discount_rebates(
        self,
        payoffs: np.ndarray,
        observation_times: np.ndarray,
        settlement_times: np.ndarray,
        maturity: float,
        rate: float,
        pay_at_hit: bool,
        context: Optional[QuadPricingContext] = None,
    ) -> np.ndarray:
        if payoffs.size == 0:
            return payoffs
        if context is not None:
            df_obs = context.df(observation_times)
            if pay_at_hit:
                settle = np.maximum(settlement_times, observation_times)
                discount = context.df(settle) / df_obs
            else:
                discount = context.terminal_payment_df / df_obs
        elif pay_at_hit:
            delays = np.maximum(settlement_times - observation_times, 0.0)
            discount = np.exp(-rate * delays)
        else:
            discount = np.exp(-rate * (maturity - observation_times))
        return payoffs * discount

    def _event_payment_df(
        self,
        product: BaseEquityProduct,
        pricing_env: PricingEnvironment,
        determination_time: float,
    ) -> float:
        timing = SettlementResolver.resolve_contingent(
            product,
            SettlementRequest(
                kind=CashflowKind.HIT,
                determination_time=float(determination_time),
                cashflow_id="quad_barrier_event",
            ),
            pricing_env,
        )
        return float(timing.payment_df)


def _single_terms_now(product, pricing_env: PricingEnvironment, spot: float) -> tuple[bool, float]:
    """(hit, knock-out cash) at the EXERCISE instant on a single barrier (W18c, spec 2026-10-13 I4).

    A DISCRETE schedule decides on its record at the exercise instant -- its level and payoff
    (``valuation_barrier_terms``); CONTINUOUS / EXPIRY monitoring on ``product.barrier`` and ``product.rebate``.
    Before maturity ``early_price`` reads ``_single_decided_now`` instead (A15).
    """
    if product.observation_type == ObservationType.DISCRETE:
        level, cash = valuation_barrier_terms(product, pricing_env)
        return (spot >= level if product.is_up_barrier else spot <= level), cash
    return product.is_barrier_hit(spot), product.rebate


def _double_terms_now(product, pricing_env: PricingEnvironment, spot: float) -> tuple[bool, float]:
    """``_single_terms_now`` for a double barrier (``valuation_double_barrier_terms``)."""
    if product.observation_type == ObservationType.DISCRETE:
        upper, lower, cash = valuation_double_barrier_terms(product, pricing_env)
        return (spot >= upper or spot <= lower), cash
    return product.is_barrier_hit(spot), product.rebate


def _single_decided_now(product, pricing_env: PricingEnvironment, spot: float) -> tuple[bool, float]:
    """(hit, knock-out cash) decided at the valuation instant BEFORE maturity on a single barrier (A15, user decision
    2026-10-14). A DISCRETE schedule decides only on a record ON the valuation instant, at its level and payoff
    (``valuation_instant_barrier_terms``); with no record now nothing is decided -- the lattice prices it forward,
    whatever the spot. CONTINUOUS / EXPIRY monitoring on ``product.barrier`` and ``product.rebate``."""
    if product.observation_type == ObservationType.DISCRETE:
        terms = valuation_instant_barrier_terms(product, pricing_env)
        if terms is None:
            return False, product.rebate
        level, cash = terms
        return (spot >= level if product.is_up_barrier else spot <= level), cash
    return product.is_barrier_hit(spot), product.rebate


def _double_decided_now(product, pricing_env: PricingEnvironment, spot: float) -> tuple[bool, float]:
    """``_single_decided_now`` for a double barrier (``valuation_instant_double_barrier_terms``)."""
    if product.observation_type == ObservationType.DISCRETE:
        terms = valuation_instant_double_barrier_terms(product, pricing_env)
        if terms is None:
            return False, product.rebate
        upper, lower, cash = terms
        return (spot >= upper or spot <= lower), cash
    return product.is_barrier_hit(spot), product.rebate


def _records_pay_cash(product) -> bool:
    """Whether a DISCRETE schedule's records pay knock-out cash (W18c: a hit pays its record's payoff, which the
    forward lattice reads; the product's own rebate is only their default)."""
    schedule = getattr(product, "observation_schedule", None)
    return (
        product.observation_type == ObservationType.DISCRETE
        and schedule is not None
        and any(rec.payoff is not None and rec.payoff > 0.0 for rec in schedule.records)
    )


class BarrierQuadInputAdapter(BaseDiscreteQuadAdapter):
    """Adapter for barrier options in discrete quadrature."""

    def can_handle(self, product: BaseEquityProduct) -> bool:
        return isinstance(product, BarrierOption)

    def build_pricing_context(
        self,
        product: BarrierOption,
        pricing_env: PricingEnvironment,
        engine: "DiscreteQuadEngine",
    ) -> QuadPricingContext:
        spot = pricing_env.spot
        maturity = product.get_maturity(pricing_env)
        rate = pricing_env.get_rate(maturity)
        div = pricing_env.get_div_yield(maturity)
        vol = pricing_env.get_vol(product.strike, maturity)
        _vol_ref = product.strike
        contract_multiplier = product.contract_multiplier
        terminal_timing = resolve_terminal_timing(product, pricing_env)

        self._validate_inputs(
            spot, product.strike, maturity, rate, div, vol, product.barrier, engine
        )

        return QuadPricingContext(
            spot=spot,
            maturity=maturity,
            rate=rate,
            div=div,
            vol=vol,
            contract_multiplier=contract_multiplier,
            terminal_payment_time=terminal_timing.payment_time,
            terminal_payment_df=terminal_timing.payment_df,
            terminal_delay_df=terminal_timing.delay_df,
            df_fn=make_df_fn(pricing_env),
            ref_strike=_vol_ref,
        )

    def early_price(
        self,
        product: BarrierOption,
        pricing_env: PricingEnvironment,
        context: QuadPricingContext,
        engine: "DiscreteQuadEngine",
    ) -> float | None:
        if context.maturity < engine.MIN_MATURITY:
            value = self._barrier_expired_price(
                product, context.spot, context.rate, context.maturity,
                df=context.terminal_payment_df, pricing_env=pricing_env,
            )
            return value * context.contract_multiplier

        hit, cash = _single_decided_now(product, pricing_env, context.spot)
        if product.observation_type != ObservationType.EXPIRY and hit:
            if product.is_knock_out:
                value = self._barrier_immediate_ko_price(
                    product, context.rate, context.maturity,
                    df=(
                        self._event_payment_df(product, pricing_env, 0.0)
                        if product.pay_at_hit
                        else context.terminal_payment_df
                    ),
                    cash=cash,
                )
                return value * context.contract_multiplier
            value = self._vanilla_price(product, pricing_env, engine)
            return value * context.contract_multiplier

        if product.observation_type == ObservationType.CONTINUOUS:
            raise PricingError(
                "DiscreteQuadEngine supports discrete monitoring only. "
                "Use BarrierAnalyticalEngine for continuous barriers."
            )

        return None

    def resolve_schedule(
        self,
        product: BarrierOption,
        pricing_env: PricingEnvironment,
        context: QuadPricingContext,
    ) -> Sequence[ResolvedObservationRecord]:
        return super().resolve_schedule(product, pricing_env, context)

    def build_inputs(
        self,
        product: BarrierOption,
        resolved: Sequence[ResolvedObservationRecord],
        context: QuadPricingContext,
    ) -> QuadCoreInputs:
        obs_times, barriers, payoffs, settlement_times = self._extract_observations(
            resolved,
            context.maturity,
            product.is_up_barrier,
            context.terminal_payment_time,
        )

        if product.is_up_barrier:
            k_plus = np.array(barriers, dtype=float)
            k_minus = np.zeros_like(k_plus)
        else:
            k_minus = np.array(barriers, dtype=float)
            k_plus = np.full_like(k_minus, math.inf, dtype=float)

        a_minus = np.zeros_like(k_minus, dtype=float)
        b_minus = np.zeros_like(k_minus, dtype=float)
        a_plus = np.zeros_like(k_plus, dtype=float)
        b_plus = np.zeros_like(k_plus, dtype=float)

        if product.rebate > 0.0 or (product.is_knock_out and _records_pay_cash(product)):
            # For knock-in products the core prices the complementary knock-out
            # structure and the actual rebate is paid at expiry (if never
            # knocked in), so pay_at_hit must not leak into the parity
            # decomposition. Mirrors BarrierAnalyticalEngine's convention.
            pay_at_hit = product.pay_at_hit if product.is_knock_out else False
            rebate_values = self._discount_rebates(
                payoffs,
                obs_times,
                settlement_times,
                context.maturity,
                context.rate,
                pay_at_hit,
                context=context,
            )
            if product.is_up_barrier:
                b_plus = rebate_values
            else:
                b_minus = rebate_values

        maturity_barrier = self._resolve_maturity_barrier(
            obs_times, barriers, context.maturity
        )
        a_terminal, b_terminal = self._apply_terminal_payoff_structure(
            product,
            maturity_barrier,
            k_minus,
            k_plus,
            a_minus,
            b_minus,
            a_plus,
            b_plus,
            context.terminal_delay_df,
        )

        return QuadCoreInputs(
            observation_times=obs_times,
            k_minus=k_minus,
            k_plus=k_plus,
            a_minus=a_minus,
            b_minus=b_minus,
            a_plus=a_plus,
            b_plus=b_plus,
            a_terminal=a_terminal,
            b_terminal=b_terminal,
        )

    def finalize_price(
        self,
        product: BarrierOption,
        pricing_env: PricingEnvironment,
        context: QuadPricingContext,
        core_price: float,
        engine: "DiscreteQuadEngine",
    ) -> float:
        if product.is_knock_in:
            vanilla_price = self._vanilla_price(product, pricing_env, engine)
            rebate_discount = product.rebate * context.terminal_payment_df
            value = vanilla_price + rebate_discount - core_price
            return value * context.contract_multiplier
        return core_price * context.contract_multiplier

    def _validate_inputs(
        self,
        spot: float,
        strike: float,
        maturity: float,
        rate: float,
        div: float,
        vol: float,
        barrier: float,
        engine: "DiscreteQuadEngine",
    ) -> None:
        if spot <= 0:
            raise ValidationError(f"Spot price must be positive, got {spot}")
        if strike <= 0:
            raise ValidationError(f"Strike price must be positive, got {strike}")
        if maturity < 0:
            raise ValidationError(f"Time to maturity must be non-negative, got {maturity}")
        if vol <= 0:
            raise ValidationError(f"Volatility must be positive, got {vol}")
        if barrier <= 0:
            raise ValidationError(f"Barrier must be positive, got {barrier}")
        if abs(rate) > 1.0:
            raise ValidationError(f"Risk-free rate outside reasonable bounds: {rate}")
        if vol > engine.MAX_VOL:
            raise ValidationError(f"Volatility too high for quadrature stability: {vol}")

    def _resolve_maturity_barrier(
        self, observation_times: np.ndarray, barriers: np.ndarray, maturity: float
    ) -> float | None:
        maturity_mask = np.isclose(
            observation_times, maturity, atol=Tolerance.ZERO, rtol=0.0
        )
        if not np.any(maturity_mask):
            return None
        value = float(barriers[np.where(maturity_mask)[0][-1]])
        if not math.isfinite(value) or value <= 0.0:
            return None
        return value

    def _apply_terminal_payoff_structure(
        self,
        product: BarrierOption,
        maturity_barrier: float | None,
        k_minus: np.ndarray,
        k_plus: np.ndarray,
        a_minus: np.ndarray,
        b_minus: np.ndarray,
        a_plus: np.ndarray,
        b_plus: np.ndarray,
        terminal_delay_df: float,
    ) -> tuple[float, float]:
        participation = product.participation_rate * terminal_delay_df
        strike = product.strike
        is_call = product.is_call()
        a_terminal = 0.0
        b_terminal = 0.0

        if maturity_barrier is None:
            if is_call:
                k_minus[-1] = strike
                a_terminal = participation
                b_terminal = -participation * strike
            else:
                k_plus[-1] = strike
                a_terminal = -participation
                b_terminal = participation * strike
            return a_terminal, b_terminal

        barrier = maturity_barrier

        if product.is_up_barrier:
            k_plus[-1] = barrier
            if is_call:
                if barrier > strike:
                    k_minus[-1] = strike
                    a_terminal = participation
                    b_terminal = -participation * strike
            else:
                if barrier > strike:
                    k_minus[-1] = strike
                    a_minus[-1] = -participation
                    b_minus[-1] = participation * strike
                else:
                    a_terminal = -participation
                    b_terminal = participation * strike
            return a_terminal, b_terminal

        k_minus[-1] = barrier
        if is_call:
            if barrier < strike:
                k_plus[-1] = strike
                a_plus[-1] = participation
                b_plus[-1] = -participation * strike
            else:
                a_terminal = participation
                b_terminal = -participation * strike
        else:
            if barrier < strike:
                k_plus[-1] = strike
                a_terminal = -participation
                b_terminal = participation * strike

        return a_terminal, b_terminal

    def _barrier_expired_price(
        self, product: BarrierOption, spot: float, rate: float, maturity: float, df: Optional[float] = None,
        pricing_env: Optional[PricingEnvironment] = None,
    ) -> float:
        """The value at maturity; a DISCRETE schedule decides on its record at the exercise instant, its level and
        a knock-out its payoff (W18c; ``pricing_env`` resolves it)."""
        if pricing_env is not None:
            hit, cash = _single_terms_now(product, pricing_env, spot)
        else:
            hit, cash = product.is_barrier_hit(spot), product.rebate
        if product.is_call():
            intrinsic = max(spot - product.strike, 0.0)
        else:
            intrinsic = max(product.strike - spot, 0.0)
        vanilla = intrinsic * product.participation_rate
        if product.is_knock_out:
            value = cash if hit else vanilla
        else:
            # a knock-in carried as triggered first (ruling 2026-10-10), as ``price`` reads it before maturity
            from quantark.asset.equity.engine.monitoring_ended import knock_in_carried
            value = vanilla if (knock_in_carried(product) or hit) else product.rebate
        if df is not None:
            return value * df
        if maturity <= 0.0:
            return value
        return value * math.exp(-rate * maturity)

    def _barrier_immediate_ko_price(
        self, product: BarrierOption, rate: float, maturity: float, df: Optional[float] = None,
        cash: Optional[float] = None,
    ) -> float:
        """A knock-out decided now pays ``cash`` (the deciding record's payoff, W18c; default ``product.rebate``)."""
        if cash is None:
            cash = product.rebate
        if df is not None:
            return cash * df
        if product.pay_at_hit:
            return cash
        return cash * math.exp(-rate * maturity)

    def _vanilla_price(
        self,
        product: BarrierOption,
        pricing_env: PricingEnvironment,
        engine: "DiscreteQuadEngine",
    ) -> float:
        vanilla = EuropeanVanillaOption(
            strike=product.strike,
            option_type=product.option_type,
            maturity=product.maturity,
            exercise_date=product.exercise_date,
            settlement_date=product.settlement_date,
            settlement_convention=product.settlement_convention,
            contract_multiplier=1.0,
        )
        price = engine.vanilla_engine.price(vanilla, pricing_env)
        return price * product.participation_rate


class OneTouchQuadInputAdapter(BaseDiscreteQuadAdapter):
    """Adapter for one-touch/no-touch options in discrete quadrature."""

    def can_handle(self, product: BaseEquityProduct) -> bool:
        return isinstance(product, OneTouchOption)

    def build_pricing_context(
        self,
        product: OneTouchOption,
        pricing_env: PricingEnvironment,
        engine: "DiscreteQuadEngine",
    ) -> QuadPricingContext:
        spot = pricing_env.spot
        maturity = product.get_maturity(pricing_env)
        rate = pricing_env.get_rate(maturity)
        div = pricing_env.get_div_yield(maturity)
        vol = pricing_env.get_vol(product.barrier, maturity)
        _vol_ref = product.barrier
        contract_multiplier = getattr(product, "contract_multiplier", 1.0)
        terminal_timing = resolve_terminal_timing(product, pricing_env)

        self._validate_inputs(
            spot, product.barrier, maturity, rate, div, vol, product.rebate, engine
        )

        return QuadPricingContext(
            spot=spot,
            maturity=maturity,
            rate=rate,
            div=div,
            vol=vol,
            contract_multiplier=contract_multiplier,
            terminal_payment_time=terminal_timing.payment_time,
            terminal_payment_df=terminal_timing.payment_df,
            terminal_delay_df=terminal_timing.delay_df,
            df_fn=make_df_fn(pricing_env),
            ref_strike=_vol_ref,
        )

    def early_price(
        self,
        product: OneTouchOption,
        pricing_env: PricingEnvironment,
        context: QuadPricingContext,
        engine: "DiscreteQuadEngine",
    ) -> float | None:
        if is_zero(context.maturity, tol=engine.MIN_MATURITY):
            pay_at_hit = product.payment_at_hit if product.is_one_touch else False
            value = self._one_touch_instant_payoff(
                product, context.spot, context.maturity, context.rate, pay_at_hit,
                df=(
                    self._event_payment_df(product, pricing_env, 0.0)
                    if pay_at_hit
                    else context.terminal_payment_df
                ),
                pricing_env=pricing_env,
            )
            return value * context.contract_multiplier

        touched, cash = _single_decided_now(product, pricing_env, context.spot)
        if product.observation_type != ObservationType.EXPIRY and touched:
            if product.is_one_touch:
                pay_at_hit = product.payment_at_hit
                payment_df = (
                    self._event_payment_df(product, pricing_env, 0.0)
                    if pay_at_hit
                    else context.terminal_payment_df
                )
                value = cash * payment_df
                return value * context.contract_multiplier
            return 0.0

        if product.observation_type == ObservationType.CONTINUOUS:
            raise PricingError(
                "DiscreteQuadEngine supports discrete or expiry monitoring only. "
                "Use OneTouchAnalyticalEngine for continuous monitoring."
            )

        if product.rebate <= 0.0 and not (product.is_one_touch and _records_pay_cash(product)):
            return 0.0

        return None

    def resolve_schedule(
        self,
        product: OneTouchOption,
        pricing_env: PricingEnvironment,
        context: QuadPricingContext,
    ) -> Sequence[ResolvedObservationRecord]:
        return super().resolve_schedule(product, pricing_env, context)

    def build_inputs(
        self,
        product: OneTouchOption,
        resolved: Sequence[ResolvedObservationRecord],
        context: QuadPricingContext,
    ) -> QuadCoreInputs:
        obs_times, barriers, payoffs, settlement_times = self._extract_observations(
            resolved,
            context.maturity,
            product.is_up_barrier,
            context.terminal_payment_time,
        )

        if product.is_up_barrier:
            k_plus = np.array(barriers, dtype=float)
            k_minus = np.zeros_like(k_plus)
        else:
            k_minus = np.array(barriers, dtype=float)
            k_plus = np.full_like(k_minus, math.inf, dtype=float)

        a_minus = np.zeros_like(k_minus, dtype=float)
        b_minus = np.zeros_like(k_minus, dtype=float)
        a_plus = np.zeros_like(k_plus, dtype=float)
        b_plus = np.zeros_like(k_plus, dtype=float)

        if product.rebate > 0.0 or (product.is_one_touch and _records_pay_cash(product)):
            # No-touch rebates are paid at expiry by definition; only a genuine
            # one-touch can pay at hit. Mirrors OneTouchAnalyticalEngine.
            pay_at_hit = product.payment_at_hit if product.is_one_touch else False
            rebate_values = self._discount_rebates(
                payoffs,
                obs_times,
                settlement_times,
                context.maturity,
                context.rate,
                pay_at_hit,
                context=context,
            )
            if product.is_up_barrier:
                b_plus = rebate_values
            else:
                b_minus = rebate_values

        return QuadCoreInputs(
            observation_times=obs_times,
            k_minus=k_minus,
            k_plus=k_plus,
            a_minus=a_minus,
            b_minus=b_minus,
            a_plus=a_plus,
            b_plus=b_plus,
            a_terminal=0.0,
            b_terminal=0.0,
        )

    def finalize_price(
        self,
        product: OneTouchOption,
        pricing_env: PricingEnvironment,
        context: QuadPricingContext,
        core_price: float,
        engine: "DiscreteQuadEngine",
    ) -> float:
        if product.is_no_touch:
            rebate_discount = product.rebate * context.terminal_payment_df
            value = rebate_discount - core_price
            return max(0.0, value) * context.contract_multiplier
        return core_price * context.contract_multiplier

    def _validate_inputs(
        self,
        spot: float,
        barrier: float,
        maturity: float,
        rate: float,
        div: float,
        vol: float,
        rebate: float,
        engine: "DiscreteQuadEngine",
    ) -> None:
        validate_positive(spot, "spot")
        validate_positive(barrier, "barrier")
        validate_positive(vol, "volatility")
        validate_positive(maturity, "maturity", allow_zero=True)
        validate_non_negative(rebate, "rebate")

        if abs(rate) > 1.0:
            raise ValidationError(f"Risk-free rate outside reasonable bounds: {rate}")
        if vol > engine.MAX_VOL:
            raise ValidationError(f"Volatility too high for quadrature stability: {vol}")

    def _one_touch_instant_payoff(
        self,
        product: OneTouchOption,
        spot: float,
        maturity: float,
        rate: float,
        pay_at_hit: bool, df: Optional[float] = None,
        pricing_env: Optional[PricingEnvironment] = None,
    ) -> float:
        """The value at maturity; a DISCRETE schedule decides on its record at the exercise instant, its level and
        a one-touch its payoff (W18c; ``pricing_env`` resolves it)."""
        if pricing_env is not None:
            touched, cash = _single_terms_now(product, pricing_env, spot)
        else:
            touched, cash = product.is_barrier_hit(spot), product.rebate
        discount = (df if df is not None else math.exp(-rate * maturity))
        if product.is_one_touch:
            if touched:
                return cash * discount
            return 0.0
        return product.rebate * discount if not touched else 0.0


class DoubleBarrierQuadInputAdapter(BaseDiscreteQuadAdapter):
    """Adapter for double barrier options in discrete quadrature."""

    def can_handle(self, product: BaseEquityProduct) -> bool:
        return isinstance(product, DoubleBarrierOption)

    def build_pricing_context(
        self,
        product: DoubleBarrierOption,
        pricing_env: PricingEnvironment,
        engine: "DiscreteQuadEngine",
    ) -> QuadPricingContext:
        if product.pay_at_hit and product.is_knock_out:
            # the records' rebates are discounted from the terminal payment time (``build_inputs``)
            raise PricingError(
                "DiscreteQuadEngine pays a double knock-out's rebate at expiry; pay_at_hit=True is priced by "
                "DoubleBarrierPDESolver or LocalVolDoubleBarrierPDESolver")
        spot = pricing_env.spot
        maturity = product.get_maturity(pricing_env)
        rate = pricing_env.get_rate(maturity)
        div = pricing_env.get_div_yield(maturity)
        vol = pricing_env.get_vol(product.strike, maturity)
        _vol_ref = product.strike
        contract_multiplier = product.contract_multiplier
        terminal_timing = resolve_terminal_timing(product, pricing_env)

        self._validate_inputs(
            spot,
            product.strike,
            maturity,
            rate,
            div,
            vol,
            product.lower_barrier,
            product.upper_barrier,
            engine,
        )

        return QuadPricingContext(
            spot=spot,
            maturity=maturity,
            rate=rate,
            div=div,
            vol=vol,
            contract_multiplier=contract_multiplier,
            terminal_payment_time=terminal_timing.payment_time,
            terminal_payment_df=terminal_timing.payment_df,
            terminal_delay_df=terminal_timing.delay_df,
            df_fn=make_df_fn(pricing_env),
            ref_strike=_vol_ref,
        )

    def early_price(
        self,
        product: DoubleBarrierOption,
        pricing_env: PricingEnvironment,
        context: QuadPricingContext,
        engine: "DiscreteQuadEngine",
    ) -> float | None:
        if is_zero(context.maturity, tol=engine.MIN_MATURITY):
            value = self._double_barrier_expired_price(
                product, context.spot, context.rate, context.maturity,
                df=context.terminal_payment_df, pricing_env=pricing_env,
            )
            return value * context.contract_multiplier

        hit, cash = _double_decided_now(product, pricing_env, context.spot)
        if product.observation_type != ObservationType.EXPIRY and hit:
            if product.is_knock_out:
                rebate_discount = context.terminal_payment_df
                return cash * rebate_discount * context.contract_multiplier
            vanilla_price = self._vanilla_price(product, pricing_env, engine)
            return vanilla_price * context.contract_multiplier

        if product.observation_type == ObservationType.CONTINUOUS:
            raise PricingError(
                "DiscreteQuadEngine supports discrete monitoring only. "
                "Use a continuous barrier engine for continuous barriers."
            )

        return None

    def resolve_schedule(
        self,
        product: DoubleBarrierOption,
        pricing_env: PricingEnvironment,
        context: QuadPricingContext,
    ) -> Sequence[ResolvedObservationRecord]:
        if product.observation_type == ObservationType.EXPIRY:
            schedule = ObservationSchedule.from_legacy(
                observation_dates=[context.maturity],
                default_barrier=None,
                default_payoff=product.rebate,
                aggregation_mode=ObservationAggregation.STOP_FIRST_HIT,
                upper_barrier=product.upper_barrier,
                lower_barrier=product.lower_barrier,
            )
        else:
            schedule = product.observation_schedule
            if schedule is None and product.observation_dates:
                schedule = ObservationSchedule.from_legacy(
                    observation_dates=product.observation_dates,
                    default_barrier=None,
                    default_payoff=product.rebate,
                    aggregation_mode=ObservationAggregation.STOP_FIRST_HIT,
                    upper_barrier=product.upper_barrier,
                    lower_barrier=product.lower_barrier,
                )

        if schedule is None or not schedule.records:
            raise PricingError("Discrete monitoring requires ObservationSchedule.")
        if schedule.aggregation_mode != ObservationAggregation.STOP_FIRST_HIT:
            raise PricingError("DiscreteQuadEngine requires STOP_FIRST_HIT aggregation.")

        return schedule.resolve(
            pricing_env,
            default_upper=product.upper_barrier,
            default_lower=product.lower_barrier,
            default_payoff=product.rebate,
            require_double=True,
            product=product,
        )

    def build_inputs(
        self,
        product: DoubleBarrierOption,
        resolved: Sequence[ResolvedObservationRecord],
        context: QuadPricingContext,
    ) -> QuadCoreInputs | Sequence[QuadCoreInputs]:
        (
            obs_times,
            upper_barriers,
            lower_barriers,
            payoffs,
            settlement_times,
        ) = self._extract_double_observations(
            resolved,
            context.maturity,
            context.terminal_payment_time,
        )

        k_plus = np.array(upper_barriers, dtype=float)
        k_minus = np.array(lower_barriers, dtype=float)
        a_minus = np.zeros_like(k_minus, dtype=float)
        b_minus = np.zeros_like(k_minus, dtype=float)
        a_plus = np.zeros_like(k_plus, dtype=float)
        b_plus = np.zeros_like(k_plus, dtype=float)

        if np.any(payoffs > 0.0):
            rebate_values = self._discount_rebates(
                payoffs,
                obs_times,
                settlement_times,
                context.maturity,
                context.rate,
                False,
                context=context,
            )
            b_minus = rebate_values
            b_plus = rebate_values

        barrier_lower, barrier_upper = k_minus.copy(), k_plus.copy()
        a_terminal, b_terminal = self._terminal_payoff_coefficients(
            product,
            k_minus,
            k_plus,
            context.terminal_delay_df,
        )

        inputs = QuadCoreInputs(
            observation_times=obs_times,
            k_minus=k_minus,
            k_plus=k_plus,
            a_minus=a_minus,
            b_minus=b_minus,
            a_plus=a_plus,
            b_plus=b_plus,
            a_terminal=a_terminal,
            b_terminal=b_terminal,
        )
        # The vanilla is carved by moving the last record's lower bound to the strike (a call; a put: the upper),
        # so that side's region no longer is the knock-out region: a rebate there would be paid on (0, K] (put:
        # [K, inf)) to paths that never knocked out (T17 R30). That record's rebate on the carved side is its own
        # leg instead, on the records' own corridor: paid only to paths that survive every earlier record and
        # breach it at maturity.
        carved_lower = k_minus[-1] != barrier_lower[-1]
        carved_upper = k_plus[-1] != barrier_upper[-1]
        last_rebate = float(b_minus[-1]) if carved_lower else float(b_plus[-1]) if carved_upper else 0.0
        if last_rebate == 0.0:
            return inputs
        zeros = np.zeros_like(k_minus, dtype=float)
        b_minus, b_plus = np.array(b_minus, dtype=float), np.array(b_plus, dtype=float)
        rebate_lower, rebate_upper = zeros.copy(), zeros.copy()
        if carved_lower:
            b_minus[-1] = 0.0
            rebate_lower[-1] = last_rebate
        else:
            b_plus[-1] = 0.0
            rebate_upper[-1] = last_rebate
        option_leg = dataclasses.replace(inputs, b_minus=b_minus, b_plus=b_plus)
        rebate_leg = QuadCoreInputs(
            observation_times=obs_times,
            k_minus=barrier_lower,
            k_plus=barrier_upper,
            a_minus=zeros,
            b_minus=rebate_lower,
            a_plus=zeros,
            b_plus=rebate_upper,
            a_terminal=0.0,
            b_terminal=0.0,
        )
        return [option_leg, rebate_leg]

    def finalize_price(
        self,
        product: DoubleBarrierOption,
        pricing_env: PricingEnvironment,
        context: QuadPricingContext,
        core_price: float,
        engine: "DiscreteQuadEngine",
    ) -> float:
        if product.is_knock_in:
            vanilla_price = self._vanilla_price(product, pricing_env, engine)
            rebate_discount = product.rebate * context.terminal_payment_df
            value = vanilla_price + rebate_discount - core_price
            return value * context.contract_multiplier
        return core_price * context.contract_multiplier

    def _extract_double_observations(
        self,
        resolved: Sequence[ResolvedObservationRecord],
        maturity: float,
        terminal_payment_time: float,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        obs_times = np.array([rec.observation_time for rec in resolved], dtype=float)
        upper = np.array([rec.upper_barrier for rec in resolved], dtype=float)
        lower = np.array([rec.lower_barrier for rec in resolved], dtype=float)
        payoffs = np.array([rec.payoff for rec in resolved], dtype=float)
        settlement_times = np.array(
            [
                rec.settlement_time if rec.settlement_time is not None else rec.observation_time
                for rec in resolved
            ],
            dtype=float,
        )

        if obs_times.size == 0:
            raise ValidationError("Resolved observation schedule is empty.")

        if maturity - obs_times[-1] > Tolerance.ZERO:
            obs_times = np.append(obs_times, maturity)
            upper = np.append(upper, math.inf)
            lower = np.append(lower, 0.0)
            payoffs = np.append(payoffs, 0.0)
            settlement_times = np.append(
                settlement_times, terminal_payment_time
            )

        return obs_times, upper, lower, payoffs, settlement_times

    def _terminal_payoff_coefficients(
        self,
        product: DoubleBarrierOption,
        k_minus: np.ndarray,
        k_plus: np.ndarray,
        terminal_delay_df: float,
    ) -> tuple[float, float]:
        strike = product.strike
        lower = float(k_minus[-1])
        upper = float(k_plus[-1])

        if product.is_call():
            if strike <= lower:
                return terminal_delay_df, -strike * terminal_delay_df
            if strike >= upper:
                return 0.0, 0.0
            k_minus[-1] = strike
            return terminal_delay_df, -strike * terminal_delay_df

        if strike >= upper:
            return -terminal_delay_df, strike * terminal_delay_df
        if strike <= lower:
            return 0.0, 0.0
        k_plus[-1] = strike
        return -terminal_delay_df, strike * terminal_delay_df

    def _double_barrier_expired_price(
        self,
        product: DoubleBarrierOption,
        spot: float,
        rate: float,
        maturity: float, df: Optional[float] = None,
        pricing_env: Optional[PricingEnvironment] = None,
    ) -> float:
        """The value at maturity; a DISCRETE schedule decides on its record at the exercise instant, its levels and
        a knock-out its payoff (W18c; ``pricing_env`` resolves it)."""
        if pricing_env is not None:
            hit, cash = _double_terms_now(product, pricing_env, spot)
        else:
            hit, cash = product.is_barrier_hit(spot), product.rebate
        if product.is_call():
            intrinsic = max(spot - product.strike, 0.0)
        else:
            intrinsic = max(product.strike - spot, 0.0)
        if product.is_knock_out:
            value = cash if hit else intrinsic
        else:
            # a knock-in carried as triggered first (ruling 2026-10-10), as ``price`` reads it before maturity
            from quantark.asset.equity.engine.monitoring_ended import knock_in_carried
            value = intrinsic if (knock_in_carried(product) or hit) else product.rebate
        if df is not None:
            return value * df
        if maturity <= 0.0:
            return value
        return value * math.exp(-rate * maturity)

    def _vanilla_price(
        self,
        product: DoubleBarrierOption,
        pricing_env: PricingEnvironment,
        engine: "DiscreteQuadEngine",
    ) -> float:
        vanilla = EuropeanVanillaOption(
            strike=product.strike,
            option_type=product.option_type,
            maturity=product.maturity,
            exercise_date=product.exercise_date,
            settlement_date=product.settlement_date,
            settlement_convention=product.settlement_convention,
            contract_multiplier=1.0,
        )
        return engine.vanilla_engine.price(vanilla, pricing_env)

    def _validate_inputs(
        self,
        spot: float,
        strike: float,
        maturity: float,
        rate: float,
        div: float,
        vol: float,
        lower: float,
        upper: float,
        engine: "DiscreteQuadEngine",
    ) -> None:
        validate_positive(spot, "spot")
        validate_positive(strike, "strike")
        validate_positive(vol, "volatility")
        validate_positive(maturity, "maturity", allow_zero=True)
        validate_positive(lower, "lower_barrier")
        validate_positive(upper, "upper_barrier")

        if lower >= upper:
            raise ValidationError(
                f"lower_barrier ({lower}) must be less than upper_barrier ({upper})"
            )
        if abs(rate) > 1.0:
            raise ValidationError(f"Risk-free rate outside reasonable bounds: {rate}")
        if vol > engine.MAX_VOL:
            raise ValidationError(f"Volatility too high for quadrature stability: {vol}")


class DoubleOneTouchQuadInputAdapter(BaseDiscreteQuadAdapter):
    """Adapter for double one-touch/no-touch options in discrete quadrature."""

    def can_handle(self, product: BaseEquityProduct) -> bool:
        return isinstance(product, DoubleOneTouchOption)

    def build_pricing_context(
        self,
        product: DoubleOneTouchOption,
        pricing_env: PricingEnvironment,
        engine: "DiscreteQuadEngine",
    ) -> QuadPricingContext:
        spot = pricing_env.spot
        maturity = product.get_maturity(pricing_env)
        rate = pricing_env.get_rate(maturity)
        div = pricing_env.get_div_yield(maturity)
        barrier_ref = math.sqrt(product.upper_barrier * product.lower_barrier)
        vol = pricing_env.get_vol(barrier_ref, maturity)
        _vol_ref = barrier_ref
        contract_multiplier = getattr(product, "contract_multiplier", 1.0)
        terminal_timing = resolve_terminal_timing(product, pricing_env)

        self._validate_inputs(
            spot,
            product.lower_barrier,
            product.upper_barrier,
            maturity,
            rate,
            div,
            vol,
            product.rebate,
            engine,
        )

        return QuadPricingContext(
            spot=spot,
            maturity=maturity,
            rate=rate,
            div=div,
            vol=vol,
            contract_multiplier=contract_multiplier,
            terminal_payment_time=terminal_timing.payment_time,
            terminal_payment_df=terminal_timing.payment_df,
            terminal_delay_df=terminal_timing.delay_df,
            df_fn=make_df_fn(pricing_env),
            ref_strike=_vol_ref,
        )

    def early_price(
        self,
        product: DoubleOneTouchOption,
        pricing_env: PricingEnvironment,
        context: QuadPricingContext,
        engine: "DiscreteQuadEngine",
    ) -> float | None:
        if is_zero(context.maturity, tol=engine.MIN_MATURITY):
            value = self._double_touch_instant_payoff(
                product, context.spot, context.maturity, context.rate,
                df=(
                    self._event_payment_df(product, pricing_env, 0.0)
                    if (
                        product.touch_type == TouchType.DOUBLE_ONE_TOUCH
                        and product.payment_at_hit
                    )
                    else context.terminal_payment_df
                ),
                pricing_env=pricing_env,
            )
            return value * context.contract_multiplier

        # A15 / W18c: a DISCRETE schedule is touched now only by a record on the valuation instant, at its levels,
        # paying its payoff
        touched, cash = _double_decided_now(product, pricing_env, context.spot)
        if product.observation_type != ObservationType.EXPIRY and touched:
            if product.touch_type == TouchType.DOUBLE_ONE_TOUCH:
                pay_at_hit = product.payment_at_hit
                payment_df = (
                    self._event_payment_df(product, pricing_env, 0.0)
                    if pay_at_hit
                    else context.terminal_payment_df
                )
                value = cash * payment_df
                return value * context.contract_multiplier
            return 0.0

        if product.observation_type == ObservationType.CONTINUOUS:
            raise PricingError(
                "DiscreteQuadEngine supports discrete monitoring only. "
                "Use a continuous engine for continuous barriers."
            )

        if product.rebate <= 0.0 and not (product.is_double_one_touch and _records_pay_cash(product)):
            return 0.0

        return None

    def resolve_schedule(
        self,
        product: DoubleOneTouchOption,
        pricing_env: PricingEnvironment,
        context: QuadPricingContext,
    ) -> Sequence[ResolvedObservationRecord]:
        if product.observation_type == ObservationType.EXPIRY:
            schedule = ObservationSchedule.from_legacy(
                observation_dates=[context.maturity],
                default_barrier=None,
                default_payoff=product.rebate,
                aggregation_mode=ObservationAggregation.STOP_FIRST_HIT,
                upper_barrier=product.upper_barrier,
                lower_barrier=product.lower_barrier,
            )
        else:
            schedule = product.observation_schedule
            if schedule is None and product.observation_dates:
                schedule = ObservationSchedule.from_legacy(
                    observation_dates=product.observation_dates,
                    default_barrier=None,
                    default_payoff=product.rebate,
                    aggregation_mode=ObservationAggregation.STOP_FIRST_HIT,
                    upper_barrier=product.upper_barrier,
                    lower_barrier=product.lower_barrier,
                )

        if schedule is None or not schedule.records:
            raise PricingError("Discrete monitoring requires ObservationSchedule.")
        if schedule.aggregation_mode != ObservationAggregation.STOP_FIRST_HIT:
            raise PricingError("DiscreteQuadEngine requires STOP_FIRST_HIT aggregation.")

        return schedule.resolve(
            pricing_env,
            default_upper=product.upper_barrier,
            default_lower=product.lower_barrier,
            default_payoff=product.rebate,
            require_double=True,
            product=product,
        )

    def build_inputs(
        self,
        product: DoubleOneTouchOption,
        resolved: Sequence[ResolvedObservationRecord],
        context: QuadPricingContext,
    ) -> QuadCoreInputs:
        (
            obs_times,
            upper_barriers,
            lower_barriers,
            payoffs,
            settlement_times,
        ) = self._extract_double_observations(
            resolved,
            context.maturity,
            context.terminal_payment_time,
        )

        k_plus = np.array(upper_barriers, dtype=float)
        k_minus = np.array(lower_barriers, dtype=float)
        a_minus = np.zeros_like(k_minus, dtype=float)
        b_minus = np.zeros_like(k_minus, dtype=float)
        a_plus = np.zeros_like(k_plus, dtype=float)
        b_plus = np.zeros_like(k_plus, dtype=float)

        if np.any(payoffs > 0.0):
            # Double-no-touch rebates are paid at expiry by definition; only a
            # double-one-touch can pay at hit.
            pay_at_hit = (
                product.payment_at_hit
                if product.touch_type == TouchType.DOUBLE_ONE_TOUCH
                else False
            )
            rebate_values = self._discount_rebates(
                payoffs,
                obs_times,
                settlement_times,
                context.maturity,
                context.rate,
                pay_at_hit,
                context=context,
            )
            b_minus = rebate_values
            b_plus = rebate_values

        return QuadCoreInputs(
            observation_times=obs_times,
            k_minus=k_minus,
            k_plus=k_plus,
            a_minus=a_minus,
            b_minus=b_minus,
            a_plus=a_plus,
            b_plus=b_plus,
            a_terminal=0.0,
            b_terminal=0.0,
        )

    def finalize_price(
        self,
        product: DoubleOneTouchOption,
        pricing_env: PricingEnvironment,
        context: QuadPricingContext,
        core_price: float,
        engine: "DiscreteQuadEngine",
    ) -> float:
        if product.touch_type == TouchType.DOUBLE_NO_TOUCH:
            rebate_discount = product.rebate * context.terminal_payment_df
            value = rebate_discount - core_price
            return max(0.0, value) * context.contract_multiplier
        return core_price * context.contract_multiplier

    def _extract_double_observations(
        self,
        resolved: Sequence[ResolvedObservationRecord],
        maturity: float,
        terminal_payment_time: float,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        obs_times = np.array([rec.observation_time for rec in resolved], dtype=float)
        upper = np.array([rec.upper_barrier for rec in resolved], dtype=float)
        lower = np.array([rec.lower_barrier for rec in resolved], dtype=float)
        payoffs = np.array([rec.payoff for rec in resolved], dtype=float)
        settlement_times = np.array(
            [
                rec.settlement_time if rec.settlement_time is not None else rec.observation_time
                for rec in resolved
            ],
            dtype=float,
        )

        if obs_times.size == 0:
            raise ValidationError("Resolved observation schedule is empty.")

        if maturity - obs_times[-1] > Tolerance.ZERO:
            obs_times = np.append(obs_times, maturity)
            upper = np.append(upper, math.inf)
            lower = np.append(lower, 0.0)
            payoffs = np.append(payoffs, 0.0)
            settlement_times = np.append(
                settlement_times, terminal_payment_time
            )

        return obs_times, upper, lower, payoffs, settlement_times

    def _double_touch_instant_payoff(
        self,
        product: DoubleOneTouchOption,
        spot: float,
        maturity: float,
        rate: float, df: Optional[float] = None,
        pricing_env: Optional[PricingEnvironment] = None,
    ) -> float:
        """The value at maturity; a DISCRETE schedule decides on its record at the exercise instant, its levels and
        a double one-touch its payoff (W18c; ``pricing_env`` resolves it)."""
        if pricing_env is not None:
            touched, cash = _double_terms_now(product, pricing_env, spot)
        else:
            touched, cash = spot >= product.upper_barrier or spot <= product.lower_barrier, product.rebate
        discount = (df if df is not None else math.exp(-rate * maturity))
        if product.touch_type == TouchType.DOUBLE_ONE_TOUCH:
            if touched:
                return cash * discount
            return 0.0
        return product.rebate * discount if not touched else 0.0

    def _validate_inputs(
        self,
        spot: float,
        lower: float,
        upper: float,
        maturity: float,
        rate: float,
        div: float,
        vol: float,
        rebate: float,
        engine: "DiscreteQuadEngine",
    ) -> None:
        validate_positive(spot, "spot")
        validate_positive(lower, "lower_barrier")
        validate_positive(upper, "upper_barrier")
        validate_positive(vol, "volatility")
        validate_positive(maturity, "maturity", allow_zero=True)
        validate_non_negative(rebate, "rebate")

        if lower >= upper:
            raise ValidationError(
                f"lower_barrier ({lower}) must be less than upper_barrier ({upper})"
            )
        if abs(rate) > 1.0:
            raise ValidationError(f"Risk-free rate outside reasonable bounds: {rate}")
        if vol > engine.MAX_VOL:
            raise ValidationError(f"Volatility too high for quadrature stability: {vol}")


class QuadInputAdapterRegistry:
    """Registry for quad input adapters."""

    def __init__(self) -> None:
        self._adapters: list[QuadInputAdapter] = []

    def register(self, adapter: QuadInputAdapter) -> None:
        self._adapters.append(adapter)

    def resolve(self, product: BaseEquityProduct) -> QuadInputAdapter:
        for adapter in self._adapters:
            if adapter.can_handle(product):
                return adapter
        raise PricingError(
            f"DiscreteQuadEngine has no adapter for product type {type(product).__name__}"
        )


_ADAPTER_REGISTRY = QuadInputAdapterRegistry()
_ADAPTER_REGISTRY.register(BarrierQuadInputAdapter())
_ADAPTER_REGISTRY.register(OneTouchQuadInputAdapter())
_ADAPTER_REGISTRY.register(DoubleBarrierQuadInputAdapter())
_ADAPTER_REGISTRY.register(DoubleOneTouchQuadInputAdapter())


def register_quad_adapter(adapter: QuadInputAdapter) -> None:
    """Register a custom quad input adapter."""
    _ADAPTER_REGISTRY.register(adapter)


def resolve_quad_adapter(product: BaseEquityProduct) -> QuadInputAdapter:
    """Resolve the quad input adapter for a product."""
    return _ADAPTER_REGISTRY.resolve(product)
