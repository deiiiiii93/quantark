"""Trade valuation for the RFQ solver: what a position is worth at a candidate of the unknown.

The number an RFQ solves is ``EquityPosition.get_trade_value``: signed quantity times product price, plus the cash
legs. A leg reads event probabilities, and event statistics cost several product prices on a grid engine, so a
``TradeValuer`` picks a ``ValuationRoute`` for the search:

- ``PRODUCT``: no legs, one engine price per candidate.
- ``FIXED_PRODUCT``: the unknown is a leg's term. The product and its events are solved once.
- ``FOLDED_SEARCH``: the legs fold into the engine's solve (``FoldMode.TOTAL``); a candidate costs one folded price.
- ``FIXED_EVENTS``: the legs do not fold, but the unknown is a cash term of the product
  (``QuoteableFieldAdapter.events_fixed``). The events, and so the legs' value, are solved once; a candidate costs one
  engine price.
- ``EVENT_ROUTE``: the events are solved at every candidate, as ``get_trade_value`` does.
- ``POSITION_FOLDING``: the position books its own ``cash_leg_folding``; it is valued as it says.

``FIXED_EVENTS`` and ``FOLDED_SEARCH`` only propose a solution (``is_shortcut``). ``exact`` values it on the event
route, and that value is what a quote reports.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

from quantark.cashleg import CashLeg, FoldMode, LegDirection, PricingResult, ensure_foldable, value_leg
from quantark.execution.errors import CapabilityError
from quantark.portfolio.equity.position import EquityPosition
from quantark.priceenv import PricingEnvironment
from quantark.rfq.models import RFQLegValue, RFQTarget, RFQTargetBasis
from quantark.rfq.registry import LegTermAdapter, QuoteableFieldAdapter
from quantark.util.enum import PostKOScheduleMode
from quantark.util.exceptions import ValidationError
from quantark.util.numerical import Tolerance, is_close

__all__ = ["TradeValuation", "TradeValuer", "UnitObjective", "ValuationRoute"]


class ValuationRoute(Enum):
    """How the search values a candidate (module docstring)."""

    PRODUCT = "product"
    FIXED_PRODUCT = "fixed_product"
    FIXED_EVENTS = "fixed_events"
    FOLDED_SEARCH = "folded_search"
    EVENT_ROUTE = "event_route"
    POSITION_FOLDING = "position_folding"


_SHORTCUTS = frozenset({ValuationRoute.FIXED_EVENTS, ValuationRoute.FOLDED_SEARCH})


@dataclass(frozen=True)
class TradeValuation:
    """A position's trade value at one candidate, with its breakdown (None where the position's folding has none)."""

    trade_value: float
    product_value: Optional[float]
    leg_values: Optional[Tuple[RFQLegValue, ...]]


def _takes_fold_overlay(position: EquityPosition) -> bool:
    """Whether folding this trade is a cheaper solve than its event statistics (``FOLDED_SEARCH``)."""
    from quantark.asset.equity.product.option import KnockInTerminationSnowballOption

    product, engine = position.product, position.engine
    if not getattr(engine, "supports_cash_leg_folding", False):
        return False
    if (isinstance(product, KnockInTerminationSnowballOption) or getattr(product, "has_reset_trigger", False)
            or getattr(product, "post_ko_mode", None) is PostKOScheduleMode.REBASED):
        return False
    try:
        ensure_foldable(position.cash_legs)
    except CapabilityError:
        return False
    return True


#: The miss a search aims for, as a fraction of the size of one unit (a QUAD price carries rounding noise of about 1e-12
#: of it)
UNIT_PRECISION = 1e-11


@dataclass(frozen=True)
class UnitObjective:
    """``candidate -> (trade value - target in cash) / |quantity|``: the miss in cash per unit of product.

    ``unit_size`` is how much money one unit is, at a candidate: no price is computed to a fixed amount of cash on a
    unit of any size. None on a plain request, which keeps the tolerances it always had."""

    value: Callable[[float], float]
    target: Callable[[float], float]
    quantity: float
    unit_size: Optional[Callable[[float], float]] = None

    def __call__(self, candidate: float) -> float:
        return (self.value(candidate) - self.target(candidate)) / self.quantity

    def on_target(self, candidate: float, miss: float, floor: float, precision: float = UNIT_PRECISION) -> bool:
        """Whether ``miss``, the objective at ``candidate``, is zero: to ``floor``, or to ``precision`` of the unit."""
        if is_close(miss, 0.0, abs_tol=floor):
            return True
        return self.unit_size is not None and is_close(miss, 0.0, abs_tol=precision * self.unit_size(candidate))

    def settle(self, bracket: Tuple[float, float], best: Tuple[float, float], floor: float) -> Optional[float]:
        """The solution when the search can narrow ``bracket`` no further: judged on the relative tolerance, since what
        is left is the rounding noise of the price. None when the value jumps over the target.

        ``best`` is the candidate with the smallest miss, and that miss."""
        if self.unit_size is not None:
            return best[0] if self.on_target(*best, floor, precision=Tolerance.RELATIVE) else None
        middle = 0.5 * (bracket[0] + bracket[1])
        on_target = is_close(self.value(middle) / self.quantity, self.target(middle) / self.quantity, abs_tol=floor)
        return middle if on_target else None


class TradeValuer:
    """Values a position under candidates of one unknown. The position and the market are never changed."""

    def __init__(self, position: EquityPosition, pricing_env: PricingEnvironment,
                 adapter: Union[QuoteableFieldAdapter, LegTermAdapter]) -> None:
        self.position = position
        self.pricing_env = pricing_env
        self.adapter = adapter
        self._refuse_a_leg_already_paid()
        self.route = self._choose_route()
        self._result: Optional[PricingResult] = None       # FIXED_PRODUCT: the product's one solve
        self._fixed_legs: Optional[float] = None           # FIXED_EVENTS: the legs' value
        self._exact: Dict[float, TradeValuation] = {}
        self._notional = abs(float(position.get_actual_notional(pricing_env)))    # as asked, whatever the unknown

    @property
    def is_shortcut(self) -> bool:
        """Whether ``route`` only proposes a solution that ``exact`` must confirm."""
        return self.route in _SHORTCUTS

    def _refuse_a_leg_already_paid(self) -> None:
        """A leg whose last flow is history at the valuation date is worth nothing at any candidate."""
        if not isinstance(self.adapter, LegTermAdapter):
            return
        alone = copy.copy(self.position)
        alone.cash_legs = [self.position.cash_legs[self.adapter.index]]
        if not alone.on_valuation_clock(self.pricing_env).cash_legs:
            raise ValidationError(f"{self.adapter.field_path}: this leg was paid before the valuation date, so the "
                                  "trade value does not depend on it")

    def _choose_route(self) -> ValuationRoute:
        position = self.position
        if not position.cash_legs:
            return ValuationRoute.PRODUCT
        if position.cash_leg_folding is not None:
            return ValuationRoute.POSITION_FOLDING
        if isinstance(self.adapter, LegTermAdapter):
            return ValuationRoute.FIXED_PRODUCT
        if not any(leg.requires_event_distribution() for leg in position.cash_legs):
            return ValuationRoute.EVENT_ROUTE            # no leg reads an event: the route costs one price
        if _takes_fold_overlay(position):
            return ValuationRoute.FOLDED_SEARCH          # one event solve in all; FIXED_EVENTS needs two
        return ValuationRoute.FIXED_EVENTS if self.adapter.events_fixed else ValuationRoute.EVENT_ROUTE

    # --- candidates ---------------------------------------------------------------------------------------------

    def at(self, candidate: float) -> Tuple[EquityPosition, PricingEnvironment]:
        """The position and the market with the unknown set to ``candidate``, seen from the valuation date."""
        position = copy.copy(self.position)
        if isinstance(self.adapter, LegTermAdapter):
            env = self.pricing_env
            position.cash_legs = self.adapter.with_value(position.cash_legs, candidate)
        else:
            position.product = copy.deepcopy(position.product)
            env = copy.deepcopy(self.pricing_env)
            self.adapter.set_value(position.product, env, candidate)
        return position.on_valuation_clock(env), env

    def search_value(self, candidate: float) -> float:
        """The trade value on ``route``."""
        if self.route is ValuationRoute.FIXED_EVENTS:
            position, env = self.at(candidate)
            if self._fixed_legs is None:
                result = self._event_solve(position, env)
                self._fixed_legs = sum(self._leg_pvs(position, env, result))
                return result.npv * position.quantity + self._fixed_legs
            return float(position.engine.price(position.product, env)) * position.quantity + self._fixed_legs
        if self.route is ValuationRoute.FOLDED_SEARCH:
            position, env = self.at(candidate)
            position = copy.copy(position)
            position.cash_leg_folding = FoldMode.TOTAL
            return float(position.get_trade_value(env))
        return self.exact(candidate).trade_value

    def exact(self, candidate: float) -> TradeValuation:
        """The position's own trade value at ``candidate``: its ``get_trade_value``, with the breakdown."""
        if candidate not in self._exact:
            self._exact[candidate] = self._value(*self.at(candidate))
        return self._exact[candidate]

    def _value(self, position: EquityPosition, env: PricingEnvironment) -> TradeValuation:
        """``get_trade_value``, operation for operation (the tests hold the two bitwise equal), split so one event
        solve can serve many candidates and so every leg keeps its own value: ``get_trade_value_breakdown`` keys them
        by ``leg_id``, which a replaced copy of a leg shares."""
        if not position.cash_legs or position.cash_leg_folding is not None:
            return self._value_own_way(position, env)
        if self.route is ValuationRoute.FIXED_PRODUCT:
            if self._result is None:
                self._result = self._event_solve(position, env)
            result = self._result
        else:
            result = self._event_solve(position, env)
        pvs = self._leg_pvs(position, env, result)
        product_value = result.npv * position.quantity
        return TradeValuation(trade_value=float(product_value + sum(pvs)), product_value=float(product_value),
                              leg_values=_leg_values(position.cash_legs, pvs))

    @staticmethod
    def _value_own_way(position: EquityPosition, env: PricingEnvironment) -> TradeValuation:
        value = float(position.get_trade_value(env))
        if not position.cash_legs:
            return TradeValuation(value, value, ())
        return TradeValuation(value, None, None)

    def breakdown(self, candidate: float) -> TradeValuation:
        """``exact``, with the breakdown a DRILLDOWN position gives on request (two more kinds of solve, so not
        during the search)."""
        valuation = self.exact(candidate)
        if valuation.leg_values is not None or self.position.cash_leg_folding is not FoldMode.DRILLDOWN:
            return valuation
        position, env = self.at(candidate)
        try:
            parts = position.get_trade_value_breakdown(env)
        except CapabilityError:
            return valuation
        pvs = [parts.leg_pvs[leg.leg_id].pv for leg in position.cash_legs]
        return TradeValuation(valuation.trade_value, float(parts.product_npv), _leg_values(position.cash_legs, pvs))

    @staticmethod
    def _event_solve(position: EquityPosition, env: PricingEnvironment) -> PricingResult:
        """The product's price and the events its legs read, from one solve (as ``get_trade_value`` asks for it)."""
        return position.engine.price_with_events(
            position.product, env,
            emit_distribution=any(leg.requires_event_distribution() for leg in position.cash_legs),
            streams=position._required_streams())

    @staticmethod
    def _leg_pvs(position: EquityPosition, env: PricingEnvironment, result: PricingResult) -> List[float]:
        unit_notional = position._get_unit_notional(env)
        return [value_leg(leg, result.event_distribution, env, unit_notional) for leg in position.cash_legs]

    # --- the target ---------------------------------------------------------------------------------------------

    def notional(self, candidate: float) -> float:
        """The trade's unsigned notional: quantity times initial price (else spot) times the contract multiplier."""
        position, env = self.at(candidate)
        return abs(float(position.get_actual_notional(env)))

    def basis_scale(self, basis: RFQTargetBasis, candidate: float) -> float:
        """Cash per one unit of ``basis`` at ``candidate``."""
        if basis is RFQTargetBasis.PER_UNIT:
            return float(self.position.quantity)
        if basis is RFQTargetBasis.NOTIONAL_FRACTION:
            return self.notional(candidate)
        return 1.0

    def is_plain(self, target: RFQTarget) -> bool:
        """One unit, no legs, a trade-value target: the product's own price, solved as it always was."""
        return (not self.position.cash_legs and is_close(self.position.quantity, 1.0, rel_tol=0.0, abs_tol=0.0)
                and target.basis is RFQTargetBasis.TRADE_VALUE)

    def unit_objective(self, value: Callable[[float], float], target: RFQTarget,
                       product_value: Optional[Callable[[float], Optional[float]]] = None) -> "UnitObjective":
        """The solver's objective with the trade value from ``value``; ``product_value``: the product's part of it,
        which is the size of a trade whose legs offset it."""
        quantity = abs(float(self.position.quantity))

        def cash(x: float) -> float:
            return target.value * self.basis_scale(target.basis, x)

        def unit_size(x: float) -> float:
            part = product_value(x) if product_value is not None else None
            return max(self._notional, abs(cash(x)), abs(part or 0.0)) / quantity

        return UnitObjective(value, cash, quantity, None if self.is_plain(target) else unit_size)


def _leg_values(legs: Sequence[CashLeg], pvs: Sequence[Any]) -> Tuple[RFQLegValue, ...]:
    return tuple(
        RFQLegValue(name=leg.name, leg_id=leg.leg_id, leg_type=type(leg).__name__,
                    direction="receive" if leg.direction is LegDirection.BUYER_RECEIVES else "pay", value=float(pv))
        for leg, pv in zip(legs, pvs))
