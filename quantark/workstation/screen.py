"""The screen contract: what a screen gives the workstation shell.

A screen turns the shared prices, the clock and one tab's view into a JSON-ready snapshot, raises alerts, validates
view changes, may serve standalone HTML panels and supplies its own page script and styles. Screens are registered
in code (``serve([screen, ...], feed)``); this is not a plugin system.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Callable, Dict, List, Mapping, Optional, Tuple

from quantark.util.exceptions import ValidationError

__all__ = ["SEVERITIES", "Alert", "Screen", "ScreenContext"]

SEVERITIES = ("error", "warn", "info")          # most severe first


@dataclass(frozen=True, order=False)
class Alert:
    """One alert: a stable ``key`` (it clears when no longer raised), a ``severity`` and the text shown."""

    key: str
    severity: str
    text: str

    def __post_init__(self) -> None:
        if self.severity not in SEVERITIES:
            raise ValidationError(f"alert severity must be one of {list(SEVERITIES)}, got {self.severity!r}")
        if not isinstance(self.key, str) or not self.key:
            raise ValidationError(f"alert key must be a non-empty string, got {self.key!r}")

    def __lt__(self, other: "Alert") -> bool:
        return (SEVERITIES.index(self.severity), self.key) < (SEVERITIES.index(other.severity), other.key)


@dataclass(frozen=True)
class ScreenContext:
    """What the shell hands a screen when it starts: the clock, a way to ask for a push now, and where prices and
    time come from (``feed_source``: live, manual or replay; ``simulated_clock``: the clock is a demo clock)."""

    clock: Callable[[], datetime]
    notify: Callable[[], None]
    feed_source: str = "live"
    simulated_clock: bool = False


class Screen(ABC):
    """Base class of a workstation screen. ``name`` keys routes and views; ``mnemonic`` is shown as ``<GO>``."""

    name: str = ""
    mnemonic: str = ""

    def start(self, context: ScreenContext) -> None:
        """Start background work (an artifact watcher, say). Default: nothing."""

    def stop(self) -> None:
        """Stop background work. Default: nothing."""

    @abstractmethod
    def default_view(self) -> Dict[str, Any]:
        """The view a new tab starts with."""

    @abstractmethod
    def validate_view(self, view: Any) -> Dict[str, Any]:
        """The normalised view; raises ``ValidationError`` for a view this screen cannot show.

        ``None`` means every field at its default: the page posts it when a tab first switches to the screen."""

    @abstractmethod
    def snapshot(self, prices: Any, view: Mapping[str, Any], now: datetime) -> Dict[str, Any]:
        """JSON-ready data for one tab: raw numbers (NaN allowed; sent as null), no formatting."""

    def alerts(self, prices: Any, now: datetime) -> List[Alert]:
        """Alerts raised now; an alert absent from the list is cleared. Default: none."""
        return []

    def act(self, action: str, payload: Mapping[str, Any], prices: Any, now: datetime) -> Dict[str, Any]:
        """Carry out ``action`` (a side effect the page asked for, such as booking a fill) and return a JSON-ready
        result. ``prices`` is the shared price board, as ``snapshot`` gets it. Default: no actions.

        Raises:
            ValidationError: the screen has no such action, or refuses this one.
        """
        raise ValidationError(f"{self.name} has no actions")

    def upload(self, name: str, data: bytes, prices: Any, now: datetime) -> Dict[str, Any]:
        """Take a file the page uploaded (``POST /upload/<screen>?name=<file>``): ``name`` as the page gave it,
        ``data`` its bytes. Returns a JSON-ready result. Default: no uploads.

        Raises:
            ValidationError: the screen takes no uploads, or refuses this one.
        """
        raise ValidationError(f"{self.name} takes no uploads")

    def download(self, path: str, query: Mapping[str, str]) -> Optional[Tuple[str, str, bytes]]:
        """A file for ``GET /download/<screen>/<path>``: ``(filename, content type, bytes)``, or None (404).
        Default: None."""
        return None

    def panel(self, path: str, query: Mapping[str, str]) -> Optional[str]:
        """A complete, escaped HTML document for ``GET /panel/<name>/<path>``, or None (404). Default: None."""
        return None

    def script(self) -> str:
        """The screen's page script (plain JavaScript, no external request). Default: empty."""
        return ""

    def styles(self) -> str:
        """The screen's CSS. Default: empty."""
        return ""

    def version(self) -> int:
        """A number that changes when the screen's data changes (a new grid, say); the shell pushes on change."""
        return 0
