"""Price feeds for the workstation shell.

A feed is anything with ``poll() -> Mapping[str, float]``. It may also say where its prices come from with a
``source`` attribute: ``"live"`` (the default: a market feed), ``"manual"`` (typed by hand) or ``"replay"`` (a recorded
or simulated series). The page's bar shows it, so replayed prices never read as live. This module has no
dependency on ``quantark.execution``.
"""

from __future__ import annotations

import threading
from typing import Callable, Dict, Mapping, Protocol, Sequence, runtime_checkable

from quantark.util.exceptions import ValidationError
from quantark.util.numerical import is_valid_number


@runtime_checkable
class Feed(Protocol):
    """Source of the latest prices, keyed by name."""

    def poll(self) -> Mapping[str, float]:
        """Return the latest prices (may omit names)."""
        ...


def check_price(name: str, price: object) -> float:
    """Return ``price`` as a float or raise ``ValidationError`` (finite, > 0)."""
    if isinstance(price, bool) or not isinstance(price, (int, float)):
        raise ValidationError(f"price for {name!r} must be a number, got {price!r}")
    value = float(price)
    if not is_valid_number(value) or value <= 0.0:
        raise ValidationError(f"price for {name!r} must be finite and positive, got {price!r}")
    return value


def _check_name(name: object) -> str:
    if not isinstance(name, str) or not name:
        raise ValidationError(f"price name must be a non-empty string, got {name!r}")
    return name


FEED_SOURCES = ("live", "manual", "replay")


def feed_source(feed: object) -> str:
    """Where ``feed``'s prices come from: its ``source`` attribute, ``"live"`` when it has none.

    Raises:
        ValidationError: a ``source`` outside ``FEED_SOURCES``.
    """
    source = getattr(feed, "source", "live")
    if source not in FEED_SOURCES:
        raise ValidationError(f"feed source must be one of {list(FEED_SOURCES)}, got {source!r}")
    return source


class ManualFeed:
    """Feed whose prices are set by hand (thread-safe)."""

    source = "manual"

    def __init__(self, prices: Mapping[str, float] | None = None) -> None:
        self._lock = threading.Lock()
        self._prices: Dict[str, float] = {}
        for name, price in (prices or {}).items():
            self._prices[_check_name(name)] = check_price(name, price)

    def set(self, name: str, price: float) -> None:
        """Set one price; raises ``ValidationError`` for a bad name or price."""
        value = check_price(name, price)
        _check_name(name)
        with self._lock:
            self._prices[name] = value

    def poll(self) -> Dict[str, float]:
        """Return a copy of the current prices."""
        with self._lock:
            return dict(self._prices)


class ReplayFeed:
    """Feed replaying a fixed series per name, one value per poll. Its prices are never live."""

    source = "replay"

    def __init__(self, series: Mapping[str, Sequence[float]], *, loop: bool = True) -> None:
        if not isinstance(series, Mapping):
            raise ValidationError("series must be a mapping name -> sequence of prices")
        self._series: Dict[str, tuple] = {}
        for name, values in series.items():
            _check_name(name)
            if isinstance(values, (str, bytes)) or not isinstance(values, Sequence):
                raise ValidationError(f"series for {name!r} must be a sequence of prices")
            if len(values) == 0:
                raise ValidationError(f"series for {name!r} is empty")
            self._series[name] = tuple(check_price(name, v) for v in values)
        self._loop = bool(loop)
        self._pos = 0
        self._lock = threading.Lock()

    def poll(self) -> Dict[str, float]:
        """Return the next value per name; exhausted names are omitted when not looping."""
        with self._lock:
            i = self._pos
            self._pos += 1
        out: Dict[str, float] = {}
        for name, values in self._series.items():
            if self._loop:
                out[name] = values[i % len(values)]
            elif i < len(values):
                out[name] = values[i]
        return out


class _CallableFeed:
    def __init__(self, fn: Callable[[], Mapping[str, float]]) -> None:
        self._fn = fn

    def poll(self) -> Mapping[str, float]:
        return self._fn()


def as_feed(obj: object) -> Feed:
    """Return ``obj`` if it has ``poll``; wrap a plain callable; else ``ValidationError``."""
    if callable(getattr(obj, "poll", None)):
        return obj  # type: ignore[return-value]
    if callable(obj):
        return _CallableFeed(obj)
    raise ValidationError(f"cannot use {obj!r} as a feed: needs poll() or to be callable")
