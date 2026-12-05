"""Thread-safe price board: staleness, rolling history, rejected prices, feed errors.

Times are aware datetimes supplied by the caller; the board has no clock.
"""

from __future__ import annotations

import threading
from collections import deque
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any, Deque, Dict, Mapping, Optional, Tuple

from quantark.util.exceptions import ValidationError
from quantark.util.numerical import is_valid_number


@dataclass(frozen=True)
class Quote:
    """Last good price of a name, its update time and whether it has aged out."""

    price: float
    at: datetime
    stale: bool


def _aware(at: Any, label: str) -> datetime:
    if not isinstance(at, datetime) or at.tzinfo is None or at.utcoffset() is None:
        raise ValidationError(f"{label} must be a timezone-aware datetime, got {at!r}")
    return at


def _positive_finite(x: Any, label: str) -> float:
    if isinstance(x, bool) or not isinstance(x, (int, float)) or not is_valid_number(float(x)) or x <= 0:
        raise ValidationError(f"{label} must be a finite positive number, got {x!r}")
    return float(x)


def _reject_reason(price: Any) -> Optional[str]:
    if isinstance(price, bool) or not isinstance(price, (int, float)):
        return f"not a number: {price!r}"
    if not is_valid_number(float(price)):
        return f"not finite: {price!r}"
    if price <= 0:
        return f"not positive: {price!r}"
    return None


class PriceBoard:
    """Latest good price per name, with staleness and bounded history."""

    def __init__(
        self,
        *,
        stale_after: float = 15.0,
        history_seconds: float = 3600.0,
        history_max: int = 7200,
    ) -> None:
        self._stale_after = timedelta(seconds=_positive_finite(stale_after, "stale_after"))
        self._history_span = timedelta(seconds=_positive_finite(history_seconds, "history_seconds"))
        if isinstance(history_max, bool) or not isinstance(history_max, int) or history_max < 1:
            raise ValidationError(f"history_max must be a positive int, got {history_max!r}")
        self._history_max = history_max
        self._lock = threading.Lock()
        self._last: Dict[str, Tuple[float, datetime]] = {}
        self._hist: Dict[str, Deque[Tuple[datetime, float]]] = {}
        self._error: Optional[str] = None
        self._last_ok: Optional[datetime] = None
        self._rejected: Dict[str, str] = {}

    def update(self, prices: Mapping[str, float], at: datetime) -> None:
        """Record a poll. Bad prices are rejected per name; an update clears any feed error."""
        _aware(at, "at")
        rejected: Dict[str, str] = {}
        accepted: Dict[str, float] = {}
        for name, price in prices.items():
            reason = _reject_reason(price)
            if reason is None:
                accepted[name] = float(price)
            else:
                rejected[str(name)] = reason
        with self._lock:
            for name, price in accepted.items():
                self._last[name] = (price, at)
                hist = self._hist.setdefault(name, deque(maxlen=self._history_max))
                hist.append((at, price))
                while hist and at - hist[0][0] > self._history_span:
                    hist.popleft()
            self._rejected = rejected
            self._error = None
            if accepted:
                self._last_ok = at

    def fail(self, message: str, at: datetime) -> None:
        """Record a feed failure; last prices are kept and simply age."""
        _aware(at, "at")
        with self._lock:
            self._error = str(message)

    def quote(self, name: str, now: datetime) -> Optional[Quote]:
        """Last good quote for ``name`` (stale once older than ``stale_after``), or None."""
        _aware(now, "now")
        with self._lock:
            entry = self._last.get(name)
        if entry is None:
            return None
        price, at = entry
        return Quote(price=price, at=at, stale=(now - at) > self._stale_after)

    def feed_status(self, now: datetime) -> Dict[str, Any]:
        """Feed health: ``ok``, ``error``, ``last_ok`` and per-name ``rejected`` reasons."""
        _aware(now, "now")
        with self._lock:
            return {
                "ok": self._error is None,
                "error": self._error,
                "last_ok": self._last_ok,
                "rejected": dict(self._rejected),
            }

    def history(self, name: str) -> Tuple[Tuple[datetime, float], ...]:
        """Rolling history of ``name`` as ``(at, price)`` pairs, oldest first, within ``history_seconds`` of the
        newest update of ANY name (so a name that stopped updating still ages out)."""
        with self._lock:
            hist = self._hist.get(name)
            if not hist:
                return ()
            latest = max(at for _, at in self._last.values())
            while hist and latest - hist[0][0] > self._history_span:
                hist.popleft()
            return tuple(hist)
