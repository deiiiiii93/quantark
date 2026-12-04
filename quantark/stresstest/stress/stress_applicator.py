"""
Stress application logic for modifying pricing environments.
"""

import dataclasses
import re
from copy import deepcopy
from typing import Any, Callable, Dict, Optional, TYPE_CHECKING

from quantark.priceenv import PricingEnvironment
from quantark.priceenv.clock_validation import calendar_quoted_view, relationship_tenor
from quantark.param import (
    SpotQuote,
    VolatilitySurface,
    RateCurve,
)
from quantark.param.carry import CarryInput, FlatDividendYield
from quantark.param.carry.composites import is_dividend_curve
from quantark.param.rrf.rate_curve import is_flat_rate_curve, is_pillar_curve
from quantark.param.vol.vol_surface import is_flat_vol_surface, is_term_vol_surface
from quantark.portfolio import Portfolio, Position
from quantark.stresstest.stress.stress_types import (
    StressType,
    StressLevel,
    basis_carry_shock,
)
from quantark.util.exceptions import ValidationError
from quantark.util.numerical import is_close

if TYPE_CHECKING:
    from quantark.stresstest.scenario.scenario import Scenario, Stress


class StressApplicator:
    _parameter_adapters: Dict[str, Callable[[PricingEnvironment, "Stress"], None]] = {}
    #: Built-in cash-curve stresses: run on the calendar-quoted inners of TradingClock-wrapped curves (spec D16).
    #: Every other adapter (spot, vol, user-registered) sees the environment's curves as they are.
    _CASH_PARAMETERS = frozenset({"rate", "key_rate", "spread", "dividend_yield", "div_yield", "dividend", "basis"})
    #: Carry stresses read the carry object at a tenor (``metadata["time_to_maturity"]``, default 1y).
    _TENOR_PARAMETERS = frozenset({"dividend_yield", "div_yield", "dividend", "basis"})

    @classmethod
    def register_adapter(
        cls,
        parameter: str,
        handler: Callable[[PricingEnvironment, "Stress"], None],
    ) -> None:
        """
        Register a handler for a specific stress parameter.
        """
        cls._parameter_adapters[parameter.lower()] = handler

    @classmethod
    def unregister_adapter(cls, parameter: str) -> None:
        cls._parameter_adapters.pop(parameter.lower(), None)

    """
    Applies stresses to pricing environments.
    
    This class handles the logic of taking a scenario and applying its stresses
    to portfolio pricing environments at different levels (portfolio, underlying, position).
    
    Key responsibilities:
    - Clone pricing environments for stress scenarios
    - Apply parameter stresses based on stress type
    - Handle portfolio/underlying/position level targeting
    """

    @staticmethod
    def apply_scenario_to_portfolio(
        portfolio: Portfolio, scenario: "Scenario"
    ) -> Dict[str, PricingEnvironment]:
        """
        Apply a scenario to portfolio and return stressed pricing environments.

        Creates a new set of pricing environments with stresses applied according
        to the scenario definition. Handles portfolio, underlying, and position-level
        stresses appropriately.

        Args:
            portfolio: Portfolio to stress
            scenario: Scenario defining the stresses

        Returns:
            Dictionary of stressed pricing environments by underlying

        Raises:
            ValidationError: If stress targets are invalid
        """
        # Clone all pricing environments
        stressed_envs = {}
        for underlying, env in portfolio.pricing_environments.items():
            stressed_envs[underlying] = StressApplicator._clone_pricing_env(env)

        # Apply stresses by level
        for stress in scenario.stresses:
            if stress.level == StressLevel.PORTFOLIO:
                # Apply to all underlyings
                for underlying in stressed_envs:
                    StressApplicator._apply_stress_to_env(
                        stressed_envs[underlying], stress
                    )

            elif stress.level == StressLevel.UNDERLYING:
                # Apply to specific underlying
                if stress.target not in stressed_envs:
                    raise ValidationError(
                        f"Stress target underlying '{stress.target}' not found in portfolio"
                    )
                StressApplicator._apply_stress_to_env(
                    stressed_envs[stress.target], stress
                )

            elif stress.level == StressLevel.POSITION:
                # Find position and apply to its underlying
                position = portfolio.get_position(stress.target)
                if position is None:
                    raise ValidationError(
                        f"Stress target position '{stress.target}' not found in portfolio"
                    )
                # For position-level, we only stress that position's environment
                # This is handled by creating position-specific environments if needed
                StressApplicator._apply_stress_to_env(
                    stressed_envs[position.underlying], stress
                )

        return stressed_envs

    @staticmethod
    def _clone_pricing_env(env: PricingEnvironment) -> PricingEnvironment:
        """
        Create a deep copy of a pricing environment.

        Args:
            env: Original pricing environment

        Returns:
            Cloned pricing environment
        """
        # Clone each component in one memo: a TradingClock wrapper's calendar stays the clone's own calendar
        rate_curve, spot_quote, vol_surface, div_yield, calendar = deepcopy(
            (env.rate_curve, env.spot_quote, env.vol_surface, env.div_yield, env.calendar))
        return PricingEnvironment(
            rate_curve=rate_curve,
            valuation_date=env.valuation_date,
            spot_quote=spot_quote if env.spot_quote else None,
            vol_surface=vol_surface if env.vol_surface else None,
            div_yield=div_yield if env.div_yield else None,
            day_count_convention=env.day_count_convention,
            bus_days_in_year=env.bus_days_in_year,
            holiday_time_adjustment=env.holiday_time_adjustment,
            calendar=calendar,
            rate_curve_quoting=env.rate_curve_quoting,
            div_yield_quoting=env.div_yield_quoting,
            trading_clock_horizon=env.trading_clock_horizon,
        )

    @staticmethod
    def _apply_stress_to_env(env: PricingEnvironment, stress: "Stress") -> None:
        """
        Apply a single stress to a pricing environment (in-place).

        Args:
            env: Pricing environment to modify
            stress: Stress to apply

        Raises:
            ValidationError: If parameter is not found or stress cannot be applied
        """
        param = stress.parameter.lower()
        adapter = StressApplicator._parameter_adapters.get(param)
        if adapter:
            if param not in StressApplicator._CASH_PARAMETERS:
                adapter(env, stress)
                return
            # cash stresses are per calendar year: a TradingClock-wrapped curve is stressed through its
            # calendar-quoted inner and re-exposed on its own trading clock (0.15.0 spec D16)
            if param in StressApplicator._TENOR_PARAMETERS:
                # the tenor on the curves' own axis, decided while the wrappers are visible (0.16.0 run D2)
                metadata = dict(stress.metadata or {})
                tenor = float(metadata.get("time_to_maturity", 1.0))
                if tenor > 0.0:
                    mapped = relationship_tenor(env, tenor)
                    if mapped != tenor:
                        metadata["time_to_maturity"] = mapped
                        stress = dataclasses.replace(stress, metadata=metadata)
            with calendar_quoted_view(env):
                adapter(env, stress)
            return
        raise ValidationError(
            f"Unknown parameter to stress: {stress.parameter}. "
            "Register a custom adapter via StressApplicator.register_adapter()."
        )

    @staticmethod
    def _stress_spot(env: PricingEnvironment, stress: "Stress") -> None:
        """Stress spot price."""
        if env.spot_quote is None:
            raise ValidationError("Cannot stress spot: no spot quote in environment")

        current_spot = env.spot_quote.spot
        new_spot = stress.stress_type.apply(current_spot, stress.stress_value)

        if new_spot <= 0:
            raise ValidationError(
                f"Stressed spot price must be positive, got {new_spot} "
                f"(original: {current_spot}, stress: {stress.stress_value})"
            )

        # Update spot quote
        env.spot_quote = SpotQuote(
            spot=new_spot,
            timestamp=env.spot_quote.timestamp,
            asset_name=env.spot_quote.asset_name,
        )

    @staticmethod
    def _stress_volatility(env: PricingEnvironment, stress: "Stress") -> None:
        """Stress volatility surface."""
        if env.vol_surface is None:
            raise ValidationError(
                "Cannot stress volatility: no vol surface in environment"
            )

        # For flat vol surface, stress the constant volatility: the effective level (an adjustment field is
        # folded in by ``flattened``), handed back through the params node op (spec 0.19.0 A11)
        if is_flat_vol_surface(env.vol_surface):
            flat = env.vol_surface.flattened()
            current_vol = flat.node_values[0]
            new_vol = stress.stress_type.apply(current_vol, stress.stress_value)

            if new_vol <= 0:
                raise ValidationError(
                    f"Stressed volatility must be positive, got {new_vol} "
                    f"(original: {current_vol}, stress: {stress.stress_value})"
                )

            env.vol_surface = flat.with_node_values([new_vol])
            return

        if (is_term_vol_surface(env.vol_surface)
                and env.vol_surface.iv_scale == 1.0 and env.vol_surface.iv_shift == 0.0):
            new_vols = [
                stress.stress_type.apply(float(v), stress.stress_value)
                for v in env.vol_surface.node_values
            ]
            if any(v <= 0 for v in new_vols):
                raise ValidationError(
                    "Stressed term-structure vol must be positive for all tenors."
                )
            env.vol_surface = env.vol_surface.with_node_values(new_vols)
            return

        # For complex vol surfaces, would need more sophisticated handling
        raise ValidationError(
            f"Stressing non-flat volatility surfaces not yet supported. "
            f"Surface type: {type(env.vol_surface).__name__}"
        )

    @staticmethod
    def _stress_rate(env: PricingEnvironment, stress: "Stress") -> None:
        """Stress interest rate curve."""
        if env.rate_curve is None:
            raise ValidationError("Cannot stress rate: no rate curve in environment")

        # Apply parallel shift to rate curve
        # Get the current rate (use 1-year as reference)
        current_rate = env.rate_curve.get_rate(1.0)
        new_rate = stress.stress_type.apply(current_rate, stress.stress_value)

        # Apply parallel shift to the curve
        shift = new_rate - current_rate

        curve = env.rate_curve

        if is_flat_rate_curve(curve):
            # the flat curve at its 1y zero rate (a zero_shift folded in), set to the stressed rate (spec A11)
            env.rate_curve = curve.flattened(1.0).with_node_values([new_rate])
        elif is_pillar_curve(curve):
            delta = new_rate - current_rate
            updated = [(time, rate + delta) for time, rate in curve.pillars]
            env.rate_curve = curve.with_pillars(updated)
        else:
            raise ValidationError(
                f"Cannot stress curve type {type(curve).__name__}; "
                "only FlatRateCurve or pillar curves (ZeroCurve) are supported."
            )

    @staticmethod
    def _stress_key_rate(env: PricingEnvironment, stress: "Stress") -> None:
        curve = env.rate_curve
        bucket = StressApplicator._tenor_to_years(stress.metadata.get("tenor_bucket"))
        if bucket is None:
            raise ValidationError(
                "Key rate stress requires tenor_bucket metadata (e.g., '5Y')."
            )

        if is_pillar_curve(curve):
            new_pillars = []
            found = False
            for time, rate in curve.pillars:
                if is_close(time, bucket, rel_tol=1e-6):
                    found = True
                    new_rate = stress.stress_type.apply(rate, stress.stress_value)
                    new_pillars.append((time, new_rate))
                else:
                    new_pillars.append((time, rate))
            if not found:
                base = curve.get_rate(bucket)
                new_rate = stress.stress_type.apply(base, stress.stress_value)
                new_pillars.append((bucket, new_rate))
                new_pillars.sort(key=lambda x: x[0])
            env.rate_curve = curve.with_pillars(new_pillars)
        else:
            # Fallback to parallel shift for flat curves
            StressApplicator._stress_rate(env, stress)

    @staticmethod
    def _stress_spread(env: PricingEnvironment, stress: "Stress") -> None:
        StressApplicator._stress_rate(env, stress)

    @staticmethod
    def _stress_tenor(stress: "Stress") -> float:
        """The tenor a carry stress reads the carry object at (``metadata["time_to_maturity"]``, default 1y)."""
        time_to_maturity = 1.0
        if stress.metadata and "time_to_maturity" in stress.metadata:
            time_to_maturity = float(stress.metadata.get("time_to_maturity", 1.0))
        if time_to_maturity <= 0:
            raise ValidationError(
                f"time_to_maturity must be positive, got {time_to_maturity}"
            )
        return time_to_maturity

    @staticmethod
    def _flat_dividend(env: PricingEnvironment, time_to_maturity: float):
        """The flat yield a flat-rebuilt carry stress starts from (spec 0.19.0 A11): the carry object's
        ``flattened`` at the tenor under the environment's rate -- a plain flat yield is itself, anything else
        its dividend view there (a ``q_shift`` folded in); no carry object is the zero yield (A6)."""
        div = env.div_yield if env.div_yield is not None else FlatDividendYield(0.0)
        return div.flattened(time_to_maturity, env.rate_curve)

    @staticmethod
    def _stress_dividend(env: PricingEnvironment, stress: "Stress") -> None:
        """Stress the dividend yield (the carry object's dividend view; floored at zero as before)."""
        time_to_maturity = StressApplicator._stress_tenor(stress)

        if _q_node_curve(env.div_yield):
            new_yields = [
                stress.stress_type.apply(float(y), stress.stress_value)
                for y in env.div_yield.yields
            ]
            new_yields = [max(0.0, y) for y in new_yields]
            env.div_yield = env.div_yield.with_node_values(new_yields)
        else:
            flat = StressApplicator._flat_dividend(env, time_to_maturity)
            current_yield = flat.node_values[0]

            new_yield = stress.stress_type.apply(current_yield, stress.stress_value)

            if new_yield < 0:
                new_yield = 0.0

            # Update dividend yield (the flat rebuild, through the params node op)
            env.div_yield = flat.with_node_values([new_yield])

    @staticmethod
    def _stress_basis(env: PricingEnvironment, stress: "Stress") -> None:
        """
        Stress the futures basis (carry) yield.

        Params redesign 0.19.0 (D15 / A8): the basis is the carry view ``b = r - q`` of the ONE carry object, so a
        basis shock ``h`` at the stress tenor ``T*`` is a carry shock -- the dividend view moves by ``-h`` with the
        rate held. ``h`` is read from the derived ``b(T*)`` (``basis_carry_shock``). A term dividend curve shifts
        every node by ``-h`` (floored, the dividend move's ``max(0, .)``); any other CARRY-input object is
        ``parallel_shifted(-h)`` -- its carry rises by ``h`` at every tenor, shape kept, no floor (0.19.0 T9,
        sanctioned move 3); any other dividend-input object (or none) becomes the flat yield ``max(0, q(T*) - h)``.
        """
        time_to_maturity = StressApplicator._stress_tenor(stress)
        current_basis = float(env.get_basis_yield(time_to_maturity))
        shock = basis_carry_shock(stress.stress_type, stress.stress_value, current_basis)

        if _q_node_curve(env.div_yield):
            new_yields = [max(0.0, float(y) - shock) for y in env.div_yield.yields]
            env.div_yield = env.div_yield.with_node_values(new_yields)
        elif env.div_yield is not None and env.div_yield.input_kind is CarryInput.CARRY:
            env.div_yield = env.div_yield.parallel_shifted(-shock)
        else:
            flat = StressApplicator._flat_dividend(env, time_to_maturity)
            new_div_yield = flat.node_values[0] - shock
            if new_div_yield < 0:
                new_div_yield = 0.0
            env.div_yield = flat.with_node_values([new_div_yield])

    @staticmethod
    def get_stress_summary(
        original_env: PricingEnvironment, stressed_env: PricingEnvironment
    ) -> Dict[str, Any]:
        """
        Generate summary of changes between original and stressed environments.

        Args:
            original_env: Original pricing environment
            stressed_env: Stressed pricing environment

        Returns:
            Dictionary with before/after values and changes
        """
        summary = {}

        # Spot
        if original_env.spot_quote and stressed_env.spot_quote:
            orig_spot = original_env.spot_quote.spot
            new_spot = stressed_env.spot_quote.spot
            summary["spot"] = {
                "original": orig_spot,
                "stressed": new_spot,
                "change_abs": new_spot - orig_spot,
                "change_pct": (new_spot / orig_spot - 1.0) * 100,
            }

        # Volatility
        if original_env.vol_surface and stressed_env.vol_surface:
            if is_flat_vol_surface(original_env.vol_surface) and is_flat_vol_surface(
                stressed_env.vol_surface
            ):
                # the effective vols (an adjustment field folded in; the stored float when there is none)
                orig_vol = original_env.vol_surface.flattened().volatility
                new_vol = stressed_env.vol_surface.flattened().volatility
                summary["volatility"] = {
                    "original": orig_vol,
                    "stressed": new_vol,
                    "change_abs": new_vol - orig_vol,
                    "change_pct": (new_vol / orig_vol - 1.0) * 100,
                }

        # Rate
        if original_env.rate_curve and stressed_env.rate_curve:
            orig_rate = original_env.rate_curve.get_rate(1.0)
            new_rate = stressed_env.rate_curve.get_rate(1.0)
            summary["rate"] = {
                "original": orig_rate,
                "stressed": new_rate,
                "change_abs": new_rate - orig_rate,
                "change_bps": (new_rate - orig_rate) * 10000,
            }

        # Dividend yield
        if original_env.div_yield and stressed_env.div_yield:
            orig_div = original_env.get_div_yield(1.0)
            new_div = stressed_env.get_div_yield(1.0)
            summary["dividend_yield"] = {
                "original": orig_div,
                "stressed": new_div,
                "change_abs": new_div - orig_div,
                "change_bps": (new_div - orig_div) * 10000,
            }

        # Basis (carry) yield: derived from the carry object and the rate, r - q (0.19.0, D5)
        if original_env.rate_curve and stressed_env.rate_curve:
            orig_basis = original_env.get_basis_yield(1.0)
            new_basis = stressed_env.get_basis_yield(1.0)
            summary["basis_yield"] = {
                "original": orig_basis,
                "stressed": new_basis,
                "change_abs": new_basis - orig_basis,
                "change_bps": (new_basis - orig_basis) * 10000,
            }

        return summary

    @staticmethod
    def _tenor_to_years(bucket: Optional[str]) -> Optional[float]:
        if bucket is None:
            return None
        match = re.fullmatch(r"\s*(\d+(?:\.\d+)?)([YyMm])\s*", bucket)
        if not match:
            raise ValidationError(
                f"Invalid tenor bucket '{bucket}'. Use formats like '2Y' or '6M'."
            )
        value = float(match.group(1))
        unit = match.group(2).upper()
        if unit == "Y":
            return value
        if unit == "M":
            return value / 12.0
        return None


# Register default adapters for equity workflows.
StressApplicator.register_adapter("spot", StressApplicator._stress_spot)
StressApplicator.register_adapter("volatility", StressApplicator._stress_volatility)
StressApplicator.register_adapter("vol", StressApplicator._stress_volatility)
StressApplicator.register_adapter("rate", StressApplicator._stress_rate)
StressApplicator.register_adapter("key_rate", StressApplicator._stress_key_rate)
StressApplicator.register_adapter("spread", StressApplicator._stress_spread)
StressApplicator.register_adapter("dividend_yield", StressApplicator._stress_dividend)
StressApplicator.register_adapter("div_yield", StressApplicator._stress_dividend)
StressApplicator.register_adapter("dividend", StressApplicator._stress_dividend)
StressApplicator.register_adapter("basis", StressApplicator._stress_basis)


def _q_node_curve(div) -> bool:
    """A term dividend curve stressed node by node: a ``DividendCurve``, or a futures-built carry-invariant curve over
    one (its q nodes, re-wrapped on the build rate) -- the pre-0.19.0 term dividend of both.

    Only without a ``q_shift`` (on the object or on the base it wraps): the nodes then ARE the dividend view, so the
    stress and its ``max(0, .)`` floor act on it. A shifted curve (the 0.18 shift wrapper, which had no nodes) takes
    the flat rebuild from its dividend view at the stress tenor, as 0.18 did. The curve kind is the params predicate
    ``is_dividend_curve`` (spec A15), the same answer as the former ``yields`` / ``with_node_values`` probe on every
    concrete carry class."""
    return (is_dividend_curve(div)
            and getattr(div, "q_shift", 0.0) == 0.0
            and getattr(getattr(div, "base", None), "q_shift", 0.0) == 0.0)
