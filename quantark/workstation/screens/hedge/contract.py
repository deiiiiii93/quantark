"""One hedged underlying: its futures contract and the ``quantark.hedging`` strategy that sizes the hedge.

Sizing calls the strategy exactly as backtest product replay does (``quantark.backtest.replay.engine``): the
proportional strategy gets the spot and the futures price, the legacy one only the multiplier. The screen therefore
shows the ticket a replay of the same book would trade.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Optional

from quantark.hedging import AutocallableDeltaHedgeStrategy, ProportionalFuturesDeltaHedgeStrategy
from quantark.util.exceptions import ValidationError

__all__ = ["HedgeContract"]


def _size(strategy: Any, multiplier: float, delta: float, spot: float, future: float) -> float:
    """Contracts to hold for a book delta (currency per index point), dispatched as product replay does."""
    if isinstance(strategy, ProportionalFuturesDeltaHedgeStrategy):
        return strategy.target_contracts(product_delta=float(delta), product_quantity=1.0,
                                         futures_multiplier=multiplier, spot=float(spot),
                                         futures_price=float(future))
    return strategy.target_contracts(product_delta=float(delta), product_quantity=1.0,
                                     futures_multiplier=multiplier)


@dataclass(frozen=True)
class HedgeContract:
    """The futures hedge of one grid underlying.

    Args:
        underlying: the grid's underlying name (the price board name of the index).
        contract: the futures contract code (the price board name of the future), e.g. ``IM2612``.
        multiplier: currency per index point per contract (IM 200, IC 200, IF 300).
        strategy: an ``AutocallableDeltaHedgeStrategy`` (or its proportional subclass) with ``round_contracts=True``;
            its ``delta_threshold`` is the band in lots.

    Raises:
        ValidationError: a blank name, a multiplier that is not positive, or a strategy HEDGE cannot size with.
    """

    underlying: str
    contract: str
    multiplier: float
    strategy: Any
    _twin: Any = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        for name in ("underlying", "contract"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValidationError(f"{name} must be a non-empty string, got {value!r}")
        multiplier = float(self.multiplier)
        if not math.isfinite(multiplier) or multiplier <= 0.0:
            raise ValidationError(f"multiplier must be finite and positive, got {self.multiplier!r}")
        object.__setattr__(self, "multiplier", multiplier)
        if not isinstance(self.strategy, AutocallableDeltaHedgeStrategy):
            raise ValidationError("a HEDGE strategy must be an AutocallableDeltaHedgeStrategy or "
                                  f"ProportionalFuturesDeltaHedgeStrategy, got {type(self.strategy).__name__}")
        if not self.strategy.round_contracts:
            raise ValidationError("a HEDGE strategy must round to whole contracts (round_contracts=True)")
        if getattr(self.strategy, "rounding", "nearest") != "nearest":
            raise ValidationError("HEDGE sizes to the nearest contract; a strategy with rounding='down' or a "
                                  "delta_limit is not supported")
        params = {**self.strategy.get_parameters(), "hedge_ratio": 1.0, "target_delta": 0.0,
                  "round_contracts": False}
        try:
            twin = type(self.strategy)(**params)
        except TypeError as exc:
            raise ValidationError(f"{type(self.strategy).__name__} cannot be rebuilt from its get_parameters() "
                                  f"(HEDGE needs an unrounded twin): {exc}") from exc
        object.__setattr__(self, "_twin", twin)

    def book_lots(self, delta: float, spot: float, future: Optional[float]) -> Optional[float]:
        """The book's delta in futures lots (negative for a short-delta book): unrounded, before the hedge ratio
        and target delta. None without a futures price when the sizing needs one."""
        if future is None and isinstance(self.strategy, ProportionalFuturesDeltaHedgeStrategy):
            return None
        return -_size(self._twin, self.multiplier, delta, spot, future if future is not None else spot)

    def target(self, delta: float, spot: float, future: Optional[float]) -> Optional[int]:
        """Whole contracts the strategy wants held; None without a futures price when the sizing needs one."""
        if future is None and isinstance(self.strategy, ProportionalFuturesDeltaHedgeStrategy):
            return None
        return int(_size(self.strategy, self.multiplier, delta, spot, future if future is not None else spot))

    def should_rebalance(self, held: float, target: float) -> bool:
        """The strategy's band: trade when the target is more than ``delta_threshold`` lots from the holding."""
        return bool(self.strategy.should_rebalance(float(held), float(target)))
