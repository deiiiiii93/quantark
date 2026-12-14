"""
RFQ quote solving service.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Tuple
from uuid import uuid4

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
)
from quantark.rfq.registry import resolve_unknown_adapter
from quantark.util.exceptions import PricingError
from quantark.util.numerical import Tolerance, is_close, is_zero


@dataclass(frozen=True)
class _NormalizedRFQContext:
    product: Any
    pricing_env: Any
    engine: Any
    field_label: str
    request_summary: dict[str, Any]


class RFQService:
    """In-memory RFQ solver.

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
        context = self._normalize_request(request)
        adapter = resolve_unknown_adapter(
            request.unknown, context.product, context.pricing_env
        )
        solved_value, achieved_price, bracket = self._solve(
            context.product,
            context.pricing_env,
            context.engine,
            adapter,
            request,
        )
        residual = achieved_price - request.target.value

        return RFQQuote(
            quote_id=f"rfq-{uuid4().hex[:12]}",
            quoted_at=datetime.utcnow(),
            status=RFQQuoteStatus.SUCCESS,
            field_path=adapter.field_path,
            field_label=context.field_label,
            solved_value=solved_value,
            target_label=request.target.label,
            target_value=request.target.value,
            achieved_price=achieved_price,
            residual=residual,
            engine_summary={
                "engine_class": type(context.engine).__name__,
                "engine_type": getattr(
                    getattr(context.engine, "engine_type", None),
                    "name",
                    str(getattr(context.engine, "engine_type", "unknown")),
                ),
                "bracket": bracket,
            },
            request_summary=context.request_summary,
            valid_until=request.valid_until,
        )

    def _normalize_request(self, request: RFQRequest) -> _NormalizedRFQContext:
        if request.input_mode == RFQInputMode.OBJECT:
            object_input = request.object_input
            assert object_input is not None
            return _NormalizedRFQContext(
                product=object_input.product,
                pricing_env=object_input.pricing_env,
                engine=object_input.engine,
                field_label=request.unknown.display_label or request.unknown.field_path,
                request_summary={
                    "input_mode": request.input_mode.value,
                    "product_type": type(object_input.product).__name__,
                    "engine_class": type(object_input.engine).__name__,
                    "field_path": request.unknown.field_path,
                    "target_label": request.target.label.value,
                },
            )

        termsheet_input = request.termsheet_input
        assert termsheet_input is not None
        product = build_product_from_termsheet(termsheet_input)
        pricing_env = build_pricing_env_from_market_kwargs(
            termsheet_input.market_kwargs
        )
        engine = build_engine_from_termsheet(termsheet_input)
        return _NormalizedRFQContext(
            product=product,
            pricing_env=pricing_env,
            engine=engine,
            field_label=request.unknown.display_label or request.unknown.field_path,
            request_summary={
                "input_mode": request.input_mode.value,
                "product_type": type(product).__name__,
                "engine_class": type(engine).__name__,
                "field_path": request.unknown.field_path,
                "target_label": request.target.label.value,
            },
        )

    def _evaluate_candidate(
        self,
        base_product: Any,
        base_pricing_env: Any,
        engine: Any,
        adapter: Any,
        candidate: float,
    ) -> float:
        product = deepcopy(base_product)
        pricing_env = deepcopy(base_pricing_env)
        adapter.set_value(product, pricing_env, candidate)
        return float(engine.price(product, pricing_env))

    def _objective(
        self,
        base_product: Any,
        base_pricing_env: Any,
        engine: Any,
        adapter: Any,
        request: RFQRequest,
        candidate: float,
    ) -> float:
        return (
            self._evaluate_candidate(
                base_product, base_pricing_env, engine, adapter, candidate
            )
            - request.target.value
        )

    def _solve(
        self,
        base_product: Any,
        base_pricing_env: Any,
        engine: Any,
        adapter: Any,
        request: RFQRequest,
    ) -> Tuple[float, float, str]:
        lower = request.unknown.lower_bound
        upper = request.unknown.upper_bound

        def objective(x: float) -> float:
            return self._objective(base_product, base_pricing_env, engine, adapter, request, x)

        f_lower = objective(lower)
        if is_close(f_lower, 0.0, abs_tol=self.price_tolerance):
            return lower, request.target.value, "bounds"

        f_upper = objective(upper)
        if is_close(f_upper, 0.0, abs_tol=self.price_tolerance):
            return upper, request.target.value, "bounds"

        bracket = "bounds"
        x_low, x_high, y_low, y_high = lower, upper, f_lower, f_upper
        if f_lower * f_upper > 0:
            found = self._scan(objective, lower, upper, f_lower, f_upper, request.unknown.initial_guess)
            if found is None:
                raise PricingError(
                    "RFQ target is not bracketed by the supplied unknown bounds"
                )
            if len(found) == 1:
                return found[0], request.target.value, "scan"
            x_low, x_high, y_low, y_high = found
            bracket = "scan"

        guess = request.unknown.initial_guess
        x_mid = guess if guess is not None and x_low < guess < x_high else None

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

            y_mid = self._objective(
                base_product, base_pricing_env, engine, adapter, request, x_mid
            )
            if is_close(y_mid, 0.0, abs_tol=self.price_tolerance):
                achieved = self._evaluate_candidate(
                    base_product, base_pricing_env, engine, adapter, x_mid
                )
                return x_mid, achieved, bracket

            if y_low * y_mid < 0:
                x_high = x_mid
                y_high = y_mid
            else:
                x_low = x_mid
                y_low = y_mid

            if abs(x_high - x_low) <= self.value_tolerance:
                best = 0.5 * (x_low + x_high)
                achieved = self._evaluate_candidate(
                    base_product, base_pricing_env, engine, adapter, best
                )
                if is_close(
                    achieved, request.target.value, abs_tol=self.price_tolerance
                ):
                    return best, achieved, bracket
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
            if is_close(ys[i], 0.0, abs_tol=self.price_tolerance):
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
        if is_close(y_guess, 0.0, abs_tol=self.price_tolerance):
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


def quote_rfq(request: RFQRequest, **service_kwargs: Any) -> RFQQuote:
    """Convenience wrapper around RFQService.quote."""
    return RFQService(**service_kwargs).quote(request)
