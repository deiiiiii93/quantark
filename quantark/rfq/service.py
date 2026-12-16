"""
RFQ quote solving service.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Tuple
from uuid import uuid4

from quantark.cashleg import AccrualLeg, BaseAmountMode
from quantark.portfolio.equity.position import EquityPosition
from quantark.priceenv import PricingEnvironment
from quantark.rfq.builders import (
    build_engine_from_termsheet,
    build_pricing_env_from_market_kwargs,
    build_product_from_termsheet,
)
from quantark.rfq.models import (
    RFQInputMode,
    RFQQuote,
    RFQQuoteStatus,
    RFQRequest,
    RFQTargetBasis,
    RFQUnknownSpec,
)
from quantark.rfq.registry import is_leg_path, resolve_leg_adapter, resolve_unknown_adapter
from quantark.rfq.valuation import TradeValuer, UnitObjective, ValuationRoute
from quantark.util.exceptions import PricingError, QuantArkException
from quantark.util.numerical import Tolerance, is_close, is_zero


@dataclass(frozen=True)
class _Solution:
    """A root of the objective; ``on_sight`` when a bound, the guess or a scan point was already on target."""

    value: float
    bracket: str
    on_sight: bool


class RFQService:
    """In-memory RFQ solver.

    Every request is valued as an ``EquityPosition`` (a product-only request is one unit without legs): the unknown
    is solved so that its ``get_trade_value`` hits the target, which the request states in cash, per unit or as a
    fraction of notional (``RFQTargetBasis``). ``price_tolerance`` is judged in cash per unit of product, so it
    does not depend on the quantity; a unit too large to be computed that finely is judged relative to its
    size (``quantark.rfq.valuation.UnitObjective``). ``engine_summary["valuation"]`` names the route the search took
    (``quantark.rfq.valuation``); a shortcut route is confirmed on the event route, and redone there if it misses.

    The unknown is solved by a safeguarded secant inside ``[lower_bound, upper_bound]``. When the bounds do not
    bracket the target (a price that is not monotone in the unknown, such as a knock-out option in vol), a bracket
    is first grown outward from the initial guess, if one is given; failing that, the interval is scanned at
    ``bracket_scan_points`` evenly spaced interior points and the solve runs in the bracket nearest the guess, or
    the lowest bracket without one. ``engine_summary["bracket"]`` says which:
    ``bounds`` or ``scan``. ``bracket_scan_points=0`` turns the scan off.
    """

    def __init__(
        self,
        *,
        price_tolerance: float = 1e-8,
        value_tolerance: float = 1e-10,
        max_iterations: int = 100,
        bracket_scan_points: int = 16,
    ) -> None:
        self.price_tolerance = price_tolerance
        self.value_tolerance = value_tolerance
        self.max_iterations = max_iterations
        self.bracket_scan_points = int(bracket_scan_points)

    def quote(self, request: RFQRequest) -> RFQQuote:
        """Solve a single-unknown RFQ request."""
        position, pricing_env = self._position_of(request)
        unknown, target = request.unknown, request.target
        if is_leg_path(unknown.field_path):
            adapter = resolve_leg_adapter(unknown, position.cash_legs)
        else:
            adapter = resolve_unknown_adapter(unknown, position.product, pricing_env)
        _warn_fractional_bases(position)

        valuer = TradeValuer(position, pricing_env, adapter)
        solution, route = self._solve_trade(valuer, request)
        valuation = valuer.breakdown(solution.value)
        if valuer.is_plain(target):
            # one unit, no legs: a point already on target reports the target itself
            achieved = target.value if solution.on_sight else valuation.trade_value
            notional = unit_residual = None
        else:
            achieved = valuation.trade_value / valuer.basis_scale(target.basis, solution.value)
            notional = valuer.notional(solution.value)
            unit_residual = valuer.unit_objective(lambda _: valuation.trade_value, target)(solution.value)

        return RFQQuote(
            quote_id=f"rfq-{uuid4().hex[:12]}",
            quoted_at=datetime.utcnow(),
            status=RFQQuoteStatus.SUCCESS,
            field_path=adapter.field_path,
            field_label=unknown.display_label or unknown.field_path,
            solved_value=solution.value,
            target_label=target.label,
            target_value=target.value,
            achieved_price=achieved,
            residual=achieved - target.value,
            engine_summary={
                "engine_class": type(position.engine).__name__,
                "engine_type": getattr(
                    getattr(position.engine, "engine_type", None),
                    "name",
                    str(getattr(position.engine, "engine_type", "unknown")),
                ),
                "bracket": solution.bracket,
                "valuation": route.value,
            },
            request_summary={
                "input_mode": request.input_mode.value,
                "product_type": type(position.product).__name__,
                "engine_class": type(position.engine).__name__,
                "field_path": unknown.field_path,
                "target_label": target.label.value,
                "target_basis": target.basis.value,
                "quantity": position.quantity,
                "cash_legs": len(position.cash_legs),
            },
            valid_until=request.valid_until,
            target_basis=target.basis,
            quantity=float(position.quantity),
            notional=notional,
            trade_value=valuation.trade_value,
            product_value=valuation.product_value,
            leg_values=valuation.leg_values,
            unit_residual=unit_residual,
        )

    @staticmethod
    def _position_of(request: RFQRequest) -> Tuple[EquityPosition, PricingEnvironment]:
        """The position a request quotes, and its market."""
        if request.input_mode is RFQInputMode.POSITION:
            assert request.position_input is not None
            return request.position_input.position, request.position_input.pricing_env
        if request.input_mode is RFQInputMode.OBJECT:
            assert request.object_input is not None
            product, engine = request.object_input.product, request.object_input.engine
            pricing_env, quantity, legs = request.object_input.pricing_env, 1.0, ()
        else:
            sheet = request.termsheet_input
            assert sheet is not None
            product = build_product_from_termsheet(sheet)
            pricing_env = build_pricing_env_from_market_kwargs(sheet.market_kwargs)
            engine = build_engine_from_termsheet(sheet)
            quantity, legs = sheet.quantity, sheet.cash_legs
        underlying = getattr(getattr(pricing_env, "spot_quote", None), "asset_name", None) or "RFQ"
        return EquityPosition(
            product=product, quantity=quantity, entry_price=0.0, underlying=underlying, engine=engine,
            entry_timestamp=getattr(pricing_env, "valuation_date", None), cash_legs=list(legs),
        ), pricing_env

    def _solve_trade(self, valuer: TradeValuer, request: RFQRequest) -> Tuple[_Solution, ValuationRoute]:
        """The solution and the valuation route it was accepted on."""
        exact = valuer.unit_objective(lambda x: valuer.exact(x).trade_value, request.target,
                                      lambda x: valuer.exact(x).product_value)
        if valuer.is_shortcut:
            try:
                solution = self._solve(valuer.unit_objective(valuer.search_value, request.target), request.unknown)
                if exact.on_target(solution.value, exact(solution.value), self.price_tolerance):
                    return solution, valuer.route
            except QuantArkException:
                pass                # the event route below decides, and reports, what is wrong with the request
            return self._solve(exact, request.unknown), ValuationRoute.EVENT_ROUTE
        return self._solve(exact, request.unknown), valuer.route

    def _solve(self, objective: UnitObjective, unknown: RFQUnknownSpec) -> _Solution:
        """A root of ``objective`` within the bounds of ``unknown``.

        Raises:
            PricingError: no sign change found, or no convergence within ``max_iterations``.
        """
        lower = unknown.lower_bound
        upper = unknown.upper_bound

        f_lower = objective(lower)
        if objective.on_target(lower, f_lower, self.price_tolerance):
            return _Solution(lower, "bounds", True)

        f_upper = objective(upper)
        if objective.on_target(upper, f_upper, self.price_tolerance):
            return _Solution(upper, "bounds", True)

        bracket = "bounds"
        x_low, x_high, y_low, y_high = lower, upper, f_lower, f_upper
        if f_lower * f_upper > 0:
            found = self._scan(objective, lower, upper, f_lower, f_upper, unknown.initial_guess)
            if found is None:
                raise PricingError(
                    "RFQ target is not bracketed by the supplied unknown bounds"
                )
            if len(found) == 1:
                return _Solution(found[0], "scan", True)
            x_low, x_high, y_low, y_high = found
            bracket = "scan"

        best = min(((x_low, y_low), (x_high, y_high)), key=lambda point: abs(point[1]))
        guess = unknown.initial_guess
        x_mid = guess if guess is not None and x_low < guess < x_high else None
        last_moved = None

        for _ in range(self.max_iterations):
            if x_mid is None or not (x_low < x_mid < x_high):
                if is_zero(y_high - y_low, tol=Tolerance.ZERO):
                    x_mid = 0.5 * (x_low + x_high)
                else:
                    secant = x_high - y_high * (x_high - x_low) / (y_high - y_low)
                    if x_low < secant < x_high:
                        x_mid = secant
                    else:
                        x_mid = 0.5 * (x_low + x_high)

            y_mid = objective(x_mid)
            if objective.on_target(x_mid, y_mid, self.price_tolerance):
                return _Solution(x_mid, bracket, False)
            if abs(y_mid) < abs(best[1]):
                best = (x_mid, y_mid)

            moved = "high" if y_low * y_mid < 0 else "low"
            if moved == "high":
                x_high = x_mid
                y_high = y_mid
            else:
                x_low = x_mid
                y_low = y_mid
            if moved == last_moved and objective.unit_size is not None:
                # Illinois rule: an end that stays put on a curved value makes the secant crawl, so it loses half its
                # weight. A plain request keeps the search, and so the digits, it always had
                if moved == "high":
                    y_low *= 0.5
                else:
                    y_high *= 0.5
            last_moved = moved

            if abs(x_high - x_low) <= self.value_tolerance:
                settled = objective.settle((x_low, x_high), best, self.price_tolerance)
                if settled is not None:
                    return _Solution(settled, bracket, False)
                break

            x_mid = None

        raise PricingError("RFQ solver did not converge within max_iterations")

    def _scan(
        self,
        objective: Any,
        lower: float,
        upper: float,
        f_lower: float,
        f_upper: float,
        guess: Any,
    ) -> Any:
        """A sign change of ``objective`` inside the bounds: ``(x_low, x_high, y_low, y_high)``, ``(x,)`` for a point
        already on the target, or None. Picks the bracket nearest ``guess``, else the lowest."""
        n = self.bracket_scan_points
        if n <= 0:
            return None
        if guess is not None and lower < guess < upper:
            local = self._expand_from(objective, lower, upper, guess)
            if local is not None:
                return local
        step = (upper - lower) / (n + 1)
        xs = [lower] + [lower + (i + 1) * step for i in range(n)] + [upper]
        ys = [f_lower] + [objective(x) for x in xs[1:-1]] + [f_upper]
        brackets = []
        for i in range(len(xs) - 1):
            if objective.on_target(xs[i], ys[i], self.price_tolerance):
                brackets.append((xs[i],))
            elif ys[i] * ys[i + 1] < 0:
                brackets.append((xs[i], xs[i + 1], ys[i], ys[i + 1]))
        if not brackets:
            return None
        if guess is None:
            return brackets[0]

        def distance(b: Tuple[float, ...]) -> float:
            if len(b) == 1:
                return abs(b[0] - guess)
            return 0.0 if b[0] <= guess <= b[1] else min(abs(b[0] - guess), abs(b[1] - guess))

        return min(brackets, key=distance)

    def _expand_from(self, objective: Any, lower: float, upper: float, guess: float) -> Any:
        """A bracket grown outward from ``guess`` (half-width doubling from 1/1000 of the bounds), so two roots
        close together around a guess are told apart; None when the growth reaches both bounds first."""
        y_guess = objective(guess)
        if objective.on_target(guess, y_guess, self.price_tolerance):
            return (guess,)
        width = (upper - lower) / 1000.0
        left, right = guess, guess
        y_left = y_right = y_guess
        while left > lower or right < upper:
            new_left, new_right = max(lower, guess - width), min(upper, guess + width)
            if new_right > right:
                y_new = objective(new_right)
                if y_new * y_right <= 0:
                    return (right, new_right, y_right, y_new)
                right, y_right = new_right, y_new
            if new_left < left:
                y_new = objective(new_left)
                if y_new * y_left <= 0:
                    return (new_left, left, y_new, y_left)
                left, y_left = new_left, y_new
            width *= 2.0
        return None


def _warn_fractional_bases(position: EquityPosition) -> None:
    """Warn about accrual legs on a fraction of notional in a sized trade: ``EquityPosition`` resolves the fraction on
    ONE unit's notional, while a leg is cash for the whole trade."""
    if is_close(abs(position.quantity), 1.0):
        return
    for i, leg in enumerate(position.cash_legs):
        if isinstance(leg, AccrualLeg) and leg.base.mode is not BaseAmountMode.ABSOLUTE:
            warnings.warn(
                f"cash leg {leg.name or i!r} accrues on a fraction of ONE unit's notional, but the trade has "
                f"{position.quantity:g} units; give its base as ABSOLUTE cash for the whole trade",
                UserWarning, stacklevel=3)


def quote_rfq(request: RFQRequest, **service_kwargs: Any) -> RFQQuote:
    """Convenience wrapper around RFQService.quote."""
    return RFQService(**service_kwargs).quote(request)
