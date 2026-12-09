"""
Unified quadrature pricing engine for discretely monitored barrier and one-touch options.

Merges BarrierQuadEngine and OneTouchQuadEngine, eliminating ~285 lines of duplication.
"""

import math
from typing import Optional

import numpy as np

from quantark.asset.equity.engine.barrier_schedule_rules import (
    refuse_knock_in_record_payoff,
    refuse_no_touch_record_payoff,
)
from quantark.asset.equity.engine.base_engine import BaseEngine
from quantark.asset.equity.engine.capabilities import SettlementSupport
from quantark.asset.equity.engine.quad.v1.european import EuropeanQuadEngine
from quantark.asset.equity.engine.quad.v1.adapters import QuadInputAdapter, resolve_quad_adapter
from quantark.asset.equity.engine.quad.v1.term_inputs import build_quad_term_params
from quantark.asset.equity.engine.quad.v1.core import QuadratureCore
from quantark.asset.equity.param import QuadParams
from quantark.asset.equity.product.base_equity_product import BaseEquityProduct
from quantark.asset.equity.product.option import (
    BarrierOption,
    DoubleBarrierOption,
    DoubleOneTouchOption,
    OneTouchOption,
)
from quantark.priceenv import PricingEnvironment
from quantark.util.enum import ObservationType
from quantark.util.enum.engine_enums import EngineType
from quantark.util.exceptions import NumericalError, ValidationError
from quantark.util.numerical import is_zero


from quantark.asset.equity.engine.monitoring_ended import (ended_without_knock_in, knock_in_carried,
                                                           remaining_replication)


class DiscreteQuadEngine(BaseEngine):
    """
    Unified quadrature engine for discretely monitored products.

    Uses FFT-based convolution and Simpson integration for discrete monitoring.
    """

    engine_type = EngineType.QUADRATURE
    settlement_support = SettlementSupport.EVENT_AND_TERMINAL
    MIN_MATURITY = 1e-10
    MAX_VOL = 5.0

    def __init__(self, params: Optional[QuadParams] = None) -> None:
        if params is None:
            params = QuadParams()
        if not isinstance(params, QuadParams):
            raise ValidationError(
                f"params must be QuadParams instance, got {type(params).__name__}"
            )
        super().__init__(params)
        self._vanilla_engine = EuropeanQuadEngine(params=params)

    @property
    def vanilla_engine(self) -> EuropeanQuadEngine:
        return self._vanilla_engine

    def price(
        self, product: BaseEquityProduct, pricing_env: PricingEnvironment
    ) -> float:
        adapter = resolve_quad_adapter(product)
        if isinstance(product, (BarrierOption, DoubleBarrierOption)):
            refuse_knock_in_record_payoff(product)      # one rebate per knock-in, as on every route (W18b)
        if isinstance(product, (OneTouchOption, DoubleOneTouchOption)):
            refuse_no_touch_record_payoff(product)      # one rebate per no-touch, as on every route (2026-10-15)
        if knock_in_carried(product) and product.get_maturity(pricing_env) > 0.0:
            # a knock-in carried as triggered (spec 2026-10-07 R4): the adapter's own triggered value, its vanilla
            # (vanilla + rebate x DF - the knock-out core, which pays the rebate once knocked in)
            return adapter._vanilla_price(product, pricing_env, self) * product.contract_multiplier
        if ended_without_knock_in(product) and product.get_maturity(pricing_env) > 0.0:
            # no observation left (spec 2026-10-07 theta boundary 3.3): the remaining contract, by replication
            return remaining_replication(product).price(pricing_env)
        return self._price_discrete_instrument(adapter, product, pricing_env)

    def static_replication(self, product, pricing_env):
        """An ended schedule's remaining contract (spec 2026-10-07 theta boundary 3.3), else none."""
        if ended_without_knock_in(product):
            return remaining_replication(product)
        return super().static_replication(product, pricing_env)

    def _price_discrete_instrument(
        self,
        adapter: QuadInputAdapter,
        product: BaseEquityProduct,
        pricing_env: PricingEnvironment,
    ) -> float:
        context = adapter.build_pricing_context(product, pricing_env, self)
        early_price = adapter.early_price(product, pricing_env, context, self)
        if early_price is not None:
            return early_price

        resolved = adapter.resolve_schedule(product, pricing_env, context)
        if product.observation_type == ObservationType.DISCRETE:
            # A record at the valuation instant is decided before the lattice (``early_price``: a crossed record
            # short-circuits, W18b / W18c), so one that reaches here was not crossed: decided "not hit", it leaves the
            # observation set (I5 / A14, as the Black-Scholes barrier MC; a zero first interval is no lattice step).
            # Two records on that instant are refused, as any repeated time, never filtered.
            if sum(1 for rec in resolved if is_zero(rec.observation_time)) > 1:
                raise ValidationError("Observation times must be strictly increasing.")
            ahead = [rec for rec in resolved if not is_zero(rec.observation_time)]
            if not ahead and resolved:
                # the sole record was it: nothing is left to observe -- the never-hit value, the remaining contract
                # (as once monitoring has ended)
                return remaining_replication(product).price(pricing_env)
            resolved = ahead
        inputs = adapter.build_inputs(product, resolved, context)
        # an adapter may split a payoff the core's three regions per step cannot carry into legs on one observation
        # grid (the double knock-out's last-record rebate, T17 R30): the core prices each, linearly summed
        legs = tuple(inputs) if isinstance(inputs, (list, tuple)) else (inputs,)
        inputs = legs[0]
        observation_times = np.asarray(inputs.observation_times, dtype=float)

        # Per-interval forward params on the RESOLVED observation grid.
        # Flat curves collapse back to the context scalars (exact — the
        # forward of a constant curve IS the constant), preserving the
        # pre-term code path bit-for-bit.
        rate_in, div_in, vol_in = context.rate, context.div, context.vol
        if context.ref_strike is not None:
            tp = build_quad_term_params(
                pricing_env, context.ref_strike, observation_times
            )
            if not (
                np.all(np.abs(tp.rate - context.rate) <= 1e-12)
                and np.all(np.abs(tp.div - context.div) <= 1e-12)
                and np.all(np.abs(tp.vol - context.vol) <= 1e-12)
            ):
                rate_in, div_in, vol_in = tp.rate, tp.div, tp.vol

        effective_grid_x = self._select_grid_points(
            observation_times, context.maturity, vol_in
        )

        def leg_price(leg) -> float:
            core = QuadratureCore(
                grid_x=effective_grid_x,
                spot=context.spot,
                observation_times=inputs.observation_times,
                rate=rate_in,
                div=div_in,
                vol=vol_in,
            )
            return core.price(leg)

        core_price = leg_price(inputs)
        for leg in legs[1:]:
            core_price += leg_price(leg)
        return adapter.finalize_price(product, pricing_env, context, core_price, self)

    def _select_grid_points(
        self, observation_times: np.ndarray, maturity: float, vol
    ) -> int:
        """Size the lattice from the product: ``discrete_min_stddev_cells`` cells per one-step std.

        Each step integrates the value function against a Gaussian kernel of standard deviation
        ``s_i = vol_i * sqrt(dt_i)``, truncated at the barrier (composite Simpson plus its 3-point
        tail). That truncation's error is O((h / s)^4): measured on a 1Y daily one-touch, 2 cells
        per ``s`` (the former floor) +1.39 bp, 3.6 cells +0.11 bp, 7.1 cells +0.007 bp; the domain
        width has no effect at fixed ``h``. So the cell ``h`` is set from the SMALLEST ``s_i`` over
        the steps that carry variance (zero-variance plateaus take an exact shift), on the domain
        ``QuadratureCore`` builds (``QuadratureMath``: 10 std devs at the largest vol plus the drift
        allowance, over the last observation). The smallest odd count meeting the floor is used,
        never fewer than ``grid_points``; past ``discrete_max_grid_points`` it raises rather than
        price an unresolved lattice (an explicitly requested ``grid_points`` is always honoured).
        """
        requested = int(self.params.grid_points)
        min_cells = float(self.params.discrete_min_stddev_cells)
        times = np.asarray(observation_times, dtype=float)
        if min_cells <= 0.0 or times.size == 0:
            return requested
        intervals = np.diff(np.concatenate(([0.0], times)))
        vols = np.asarray(vol, dtype=float).ravel()
        if vols.size == 1:
            vols = np.full(intervals.size, float(vols[0]))
        elif vols.size == intervals.size + 1:   # QuadratureCore's padded layout (slot 0 unused)
            vols = vols[1:]
        elif vols.size != intervals.size:
            raise ValidationError(
                f"vol must be scalar or one per observation interval ({intervals.size}), got {vols.size}"
            )
        step_std = vols * np.sqrt(np.maximum(intervals, 0.0))
        carrying = step_std > 0.0
        if not np.any(carrying):
            return requested                     # no diffusion step: QuadratureCore refuses it
        s_min = float(np.min(step_std[carrying]))
        vol_max = float(np.max(vols[carrying]))
        horizon = float(times[-1])
        log_half_width = 10.0 * vol_max * math.sqrt(horizon) + (1.0 + 0.5 * vol_max * vol_max) * horizon
        required = int(math.ceil(1.0 + 2.0 * log_half_width * min_cells / s_min))
        if required % 2 == 0:
            required += 1
        if requested >= required:
            return requested
        cap = int(self.params.discrete_max_grid_points)
        if required > cap:
            raise NumericalError(
                f"DiscreteQuadEngine: resolving the shortest diffusion step (vol*sqrt(dt) = {s_min:.3g}) at "
                f"discrete_min_stddev_cells={min_cells:g} needs {required} grid points, above "
                f"discrete_max_grid_points={cap}. Raise discrete_max_grid_points, request grid_points >= "
                f"{required} explicitly, or lower discrete_min_stddev_cells (the truncation error is "
                f"O((h / (vol*sqrt(dt)))^4))."
            )
        return required

    def __repr__(self) -> str:
        return "DiscreteQuadEngine()"


# Backward compatibility aliases
BarrierQuadEngine = DiscreteQuadEngine
OneTouchQuadEngine = DiscreteQuadEngine
