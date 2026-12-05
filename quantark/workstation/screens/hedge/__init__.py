"""The HEDGE screen: futures hedge tickets for a scenario-grid book, sized by ``quantark.hedging`` strategies.

``HedgeContract`` names each underlying's futures contract and strategy; ``HedgeLedger`` records the holdings and
the fills booked from the screen; ``HedgeScreen`` serves them next to SGRID on one shared artifact::

    watcher = ArtifactWatcher("book.npz")
    hedge = HedgeScreen(watcher, [HedgeContract("000852.SH", "IM2612", 200.0, strategy)], ledger)
    handle = serve([ScenarioGridScreen(watcher), hedge], feed)

See ``docs/workstation/README.md``.
"""
from quantark.workstation.screens.hedge.contract import HedgeContract
from quantark.workstation.screens.hedge.ledger import HedgeLedger
from quantark.workstation.screens.hedge.screen import HedgeScreen

__all__ = ["HedgeContract", "HedgeLedger", "HedgeScreen"]
