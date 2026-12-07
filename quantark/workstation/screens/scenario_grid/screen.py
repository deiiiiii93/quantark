"""``ScenarioGridScreen``: the scenario-grid screen of the workstation.

It reads a book from a book source (by default an ``ArtifactWatcher`` on a saved artifact), validates tab views
against it, builds snapshots with ``view.build_snapshot`` and raises alerts: a grid from a previous session, an
artifact that failed to load, a price that is stale, out of range or missing, and positions an underlying's total
does not cover (gate failures, uncovered positions, excluded legs).
"""
from __future__ import annotations

import threading
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Union

from quantark.workstation.page import static_text
from quantark.workstation.screen import Alert, Screen, ScreenContext
from quantark.workstation.screens.scenario_grid.horizon import horizon_model, instants
from quantark.workstation.screens.scenario_grid.panels import PANELS, THEMES, render_panel
from quantark.workstation.screens.scenario_grid.source import ArtifactWatcher, BookSource, pending_alert
from quantark.workstation.screens.scenario_grid.view import (build_snapshot, coverage_gaps, normalise_view,
                                                             price_state)

__all__ = ["ScenarioGridScreen"]

_PACKAGE = "quantark.workstation.screens.scenario_grid"


class ScenarioGridScreen(Screen):
    """The scenario-grid screen.

    Args:
        source: a path to a saved scenario-grid artifact (followed by an ``ArtifactWatcher``), or any book source
            with ``current() -> (ScenarioGridBook, version)``.
        interval: seconds between artifact checks (path sources only).

    Raises:
        ValidationError: the artifact cannot be found or loaded at start.
    """

    name = "scenario-grid"
    mnemonic = "SGRID"

    def __init__(self, source: Union[str, Path, BookSource], *, interval: float = 2.0) -> None:
        self.source = ArtifactWatcher(source, interval=interval) if isinstance(source, (str, Path)) else source
        self._clock = None
        self._warmed = 0
        self._warm_lock = threading.Lock()
        self._panels: Dict[tuple, str] = {}

    # --- lifecycle ----------------------------------------------------------------------------------------------

    def start(self, context: ScreenContext) -> None:
        """Start following the artifact; a swapped-in grid pushes to every tab."""
        self._clock = context.clock
        if hasattr(self.source, "start"):
            self.source.start(context.notify)
        self._book()

    def stop(self) -> None:
        """Stop following the artifact."""
        if hasattr(self.source, "stop"):
            self.source.stop()

    def _current(self):
        """The current ``(book, version)``, read once so the two always belong together; a new book has its lookup
        caches built here, off the first tab's request."""
        book, version = self.source.current()
        with self._warm_lock:
            if version != self._warmed:
                from quantark.execution.scenario_grid.query import query

                for grid in book.grids.values():
                    query(grid, float(grid.spot0), instants(grid)[0])
                self._warmed = version
        return book, version

    def _book(self):
        return self._current()[0]

    def version(self) -> int:
        """The book source's version: it changes when a new grid is swapped in."""
        return self.source.current()[1]

    # --- views and data -----------------------------------------------------------------------------------------

    def _now(self):
        if self._clock is None:
            from datetime import datetime, timezone

            return datetime.now(timezone.utc).astimezone()
        return self._clock()

    def default_view(self) -> Dict[str, Any]:
        """Every field at its default: the first underlying, NOW, a 0.5% ladder, the Split layout."""
        return {}

    def validate_view(self, view: Any) -> Dict[str, Any]:
        """The view normalised against the current grid; ``ValidationError`` for anything the grid does not hold."""
        return normalise_view(self._book(), view, self._now(), strict=True)

    def snapshot(self, prices: Any, view: Mapping[str, Any], now) -> Dict[str, Any]:
        """The tab's snapshot (see ``view.build_snapshot``) plus the artifact's version and load error."""
        book, version = self._current()
        data = build_snapshot(book, prices, view, now)
        path = getattr(self.source, "path", None)
        data["artifact"] = {"version": version, "error": getattr(self.source, "error", None),
                            "name": None if path is None else Path(path).name}
        return data

    def alerts(self, prices: Any, now) -> List[Alert]:
        """Previous session, load failure, price states and coverage, keyed so each clears when its cause does."""
        book = self._book()
        out: List[Alert] = []
        error = getattr(self.source, "error", None)
        if error:
            out.append(Alert("load", "error", f"artifact failed to load: {error}; still showing the last good grid"))
        reader = getattr(self.source, "pending_update", None)
        marker = None if reader is None else reader()
        if marker is not None:
            severity, text = pending_alert(marker, self.source.wall_clock(), self.source.stall_after)
            where = f" on {', '.join(marker.underlyings)}" if marker.underlyings else ""
            out.append(Alert("grid-update", severity, f"{text}; the grid shown is the book before it{where}"))
        horizon = horizon_model(book, now)
        if horizon.previous_session:
            built = min(g.built_at for g in book.grids.values())
            out.append(Alert("previous-session", "warn",
                             f"grid from a previous session (built {built.isoformat()}): rebuild it for today"))
        for name in sorted(book.grids):
            grid = book.grids[name]
            state, price, at = price_state(grid, prices, name, now)
            if state == "no_price":
                out.append(Alert(f"price:{name}", "warn", f"{name}: no price"))
            elif state == "stale":
                out.append(Alert(f"price:{name}", "warn", f"{name}: price stale since {at.isoformat()}"))
            elif state == "out_of_range":
                out.append(Alert(f"price:{name}", "warn",
                                 f"{name}: price {price!r} outside the grid's spot range "
                                 f"{float(grid.spots[0])!r}–{float(grid.spots[-1])!r}"))
            parts = coverage_gaps(grid)
            if parts:
                out.append(Alert(f"coverage:{name}", "warn", f"{name}: " + ", ".join(parts)))
        return out

    def panel(self, path: str, query: Mapping[str, str]) -> Optional[str]:
        """``<underlying>/<heatmap|gate|provenance>`` (``?theme=dark|light``): the report's drawing of one
        underlying, as a standalone document; None (404) for anything else."""
        name, _, view = path.rpartition("/")
        theme = query.get("theme", "dark")
        if view not in PANELS or theme not in THEMES:
            return None
        book, version = self._current()
        grid = book.grids.get(name)
        if grid is None:
            return None
        key = (version, name, view, theme)
        with self._warm_lock:
            cached = self._panels.get(key)
        if cached is None:
            cached = render_panel(grid, view, theme)
            with self._warm_lock:
                if any(k[0] != version for k in self._panels):
                    self._panels.clear()                       # a new grid: drop the old drawings
                self._panels[key] = cached
        return cached

    def script(self) -> str:
        """The screen's page script."""
        return static_text("screen.js", _PACKAGE)

    def styles(self) -> str:
        """The screen's CSS."""
        return static_text("screen.css", _PACKAGE)
