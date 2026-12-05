"""The scenario-grid screen: exposure per underlying at the latest price, drill-down to positions, a quick-check
spot ladder and a horizon slider, all read from a saved scenario-grid artifact with ``query``.

    from quantark.workstation import ManualFeed, serve
    from quantark.workstation.screens.scenario_grid import ScenarioGridScreen

    handle = serve([ScenarioGridScreen("book.npz")], ManualFeed())
"""
from quantark.workstation.screens.scenario_grid.screen import ScenarioGridScreen
from quantark.workstation.screens.scenario_grid.source import ArtifactWatcher, BookSource

__all__ = ["ArtifactWatcher", "BookSource", "ScenarioGridScreen"]
