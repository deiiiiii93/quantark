"""The HEDGE screen: one blotter row per hedged underlying, the selected row's ladder, fills and P&L, and BOOK.

It reads the same book source as SGRID (pass one ``ArtifactWatcher`` to both: the artifact loads once and a new grid
reaches both screens). Tickets are sized by each underlying's ``HedgeContract`` strategy; fills go to the
``HedgeLedger``. BOOK records a fill the trader made; nothing is sent to any market.
"""
from __future__ import annotations

import math
import threading
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

from quantark.util.exceptions import ValidationError
from quantark.util.numerical import is_close
from quantark.workstation.page import static_text
from quantark.workstation.screen import Alert, Screen, ScreenContext
from quantark.workstation.screens.hedge.contract import HedgeContract
from quantark.workstation.screens.hedge.ledger import HedgeLedger
from quantark.workstation.screens.hedge.view import LADDER_MOVES, hedge_row, ladder, markers, options_pnl
from quantark.workstation.screens.scenario_grid.source import ArtifactWatcher, BookSource, pending_alert
from quantark.workstation.screens.scenario_grid.view import coverage_gaps, provisional_ids

__all__ = ["HedgeScreen"]

_VIEW_KEYS = {"underlying"}
_PACKAGE = "quantark.workstation.screens.hedge"


def _signed(x: float, decimals: int) -> str:
    """``+1,234.5`` / ``\u22121,234.5`` / ``0.0``: an explicit sign and the true minus, and no sign on a figure
    that rounds to zero, as the page writes numbers."""
    text = f"{x:+,.{decimals}f}"
    if float(text.replace(",", "")) == 0.0:
        return text[1:]
    return text.replace("-", "\u2212")


def _positive(name: str, value: Any) -> Optional[float]:
    """None, or ``value`` as a float when it is a finite positive number (a bool is not)."""
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not value > 0.0:
        raise ValidationError(f"{name} must be a positive number, got {value!r}")
    return float(value)


def _fresh(prices: Any, name: str, now: datetime) -> Tuple[Optional[float], str]:
    """``(price, state)``: the price when fresh, else None with ``no price`` or ``stale since …``."""
    quote = prices.quote(name, now)
    if quote is None:
        return None, "no price"
    if quote.stale:
        return None, f"price stale since {quote.at.isoformat()}"
    return float(quote.price), "live"


class HedgeScreen(Screen):
    """Futures hedge tickets for a scenario-grid book.

    Args:
        source: an artifact path or a book source (share SGRID's ``ArtifactWatcher``).
        contracts: one ``HedgeContract`` per hedged underlying (each must have a grid in the book).
        ledger: the futures holdings and fills; it must value each contract with the contract's multiplier.
        ladder_moves: the ladder's spot moves (fractions); each lands on the nearest grid node.
        ticket_alert_minutes: a ticket left outstanding this long raises ``hedge-ticket:<underlying>``.
        basis_alert_bp: a limit on the basis move since the grid's build point, in bp of the index. For lots
            held since the build point it is the basis P&L in bp of their delta cash (the size cancels); lots
            booked later count from their own entry basis, so the two limits then do not scale one to one. Set
            it from the basis's own day-to-day moves: a limit near their median fires every other day.
        basis_alert_cash: a limit on the basis part of the futures P&L, either way. Each lot counts from the basis
            it was entered at: the opening lots from the opening futures price less the grid's ``spot0`` (so only
            for a grid built for the ledger's session), a fill from its price less the index price recorded with it.
            ``hedge-basis:<underlying>`` is raised when every limit given is met: with both, only a move that is
            unusual (bp) and material (cash). Off when neither is given.

    Raises:
        ValidationError: no contracts, an underlying twice, an underlying with no grid, or a ledger that does not
            know a contract or sizes it with another multiplier, or a basis limit that is not a positive number.
    """

    name = "hedge"
    mnemonic = "HEDGE"

    def __init__(self, source: Union[str, Path, BookSource], contracts: Sequence[HedgeContract],
                 ledger: HedgeLedger, *, ladder_moves: Sequence[float] = LADDER_MOVES,
                 ticket_alert_minutes: float = 5.0, basis_alert_bp: Optional[float] = None,
                 basis_alert_cash: Optional[float] = None) -> None:
        self.source = ArtifactWatcher(source) if isinstance(source, (str, Path)) else source
        contracts = list(contracts)
        if not contracts:
            raise ValidationError("HEDGE needs at least one HedgeContract")
        for c in contracts:
            if not isinstance(c, HedgeContract):
                raise ValidationError(f"contracts must be HedgeContract objects, got {type(c).__name__}")
        names = [c.underlying for c in contracts]
        if len(set(names)) != len(names):
            raise ValidationError(f"each underlying is hedged once, got {names}")
        book = self.source.current()[0]
        for c in contracts:
            if c.underlying not in book.grids:
                raise ValidationError(f"no scenario grid for {c.underlying!r}; the book has {sorted(book.grids)}")
            m = ledger.multiplier(c.contract)
            if m is None or not is_close(m, c.multiplier):
                raise ValidationError(f"the ledger values {c.contract} with multiplier {m!r}, "
                                      f"the contract says {c.multiplier!r}")
        minutes = float(ticket_alert_minutes)
        if not minutes > 0.0:
            raise ValidationError(f"ticket_alert_minutes must be positive, got {ticket_alert_minutes!r}")
        self.contracts: Dict[str, HedgeContract] = {c.underlying: c for c in contracts}
        self.ledger = ledger
        self.ladder_moves = tuple(float(m) for m in ladder_moves)
        self.ticket_alert = timedelta(minutes=minutes)
        self.basis_alert_bp = _positive("basis_alert_bp", basis_alert_bp)
        self.basis_alert_cash = _positive("basis_alert_cash", basis_alert_cash)
        self._clock = None
        self._since: Dict[str, datetime] = {}
        self._since_lock = threading.Lock()

    # --- lifecycle ----------------------------------------------------------------------------------------------

    def start(self, context: ScreenContext) -> None:
        """Follow the book source (idempotent when SGRID shares it)."""
        self._clock = context.clock
        if hasattr(self.source, "start"):
            self.source.start(context.notify)

    def stop(self) -> None:
        if hasattr(self.source, "stop"):
            self.source.stop()

    def version(self) -> int:
        return self.source.current()[1]

    # --- views --------------------------------------------------------------------------------------------------

    def default_view(self) -> Dict[str, Any]:
        return {}

    def validate_view(self, view: Any) -> Dict[str, Any]:
        """``{"underlying": <a hedged underlying>}``; the first one by default (``None`` means every default)."""
        if view is None:                      # the page posts null when a tab first switches to this screen
            view = {}
        if not isinstance(view, Mapping):
            raise ValidationError("a HEDGE view is a JSON object")
        unknown = set(view) - _VIEW_KEYS
        if unknown:
            raise ValidationError(f"unknown HEDGE view fields: {sorted(unknown)}")
        underlying = view.get("underlying", next(iter(self.contracts)))
        if not isinstance(underlying, str) or underlying not in self.contracts:
            raise ValidationError(f"underlying must be one of {list(self.contracts)}, got {underlying!r}")
        return {"underlying": underlying}

    # --- numbers ------------------------------------------------------------------------------------------------

    def _row(self, book: Any, contract: HedgeContract, prices: Any, now: datetime):
        """``(grid or None, row, future state)`` of one underlying at ``now``."""
        spot, _ = _fresh(prices, contract.underlying, now)
        future, future_state = _fresh(prices, contract.contract, now)
        held = self.ledger.quantity(contract.contract)
        grid = book.grids.get(contract.underlying)
        if grid is None:
            row = {"name": contract.underlying, "contract": contract.contract, "spot": spot, "future": future,
                   "basis": None, "book_delta": None, "book_gamma": None, "book_lots": None, "target": None,
                   "held": held, "net_lots": None, "gamma_lots_1pct": None, "ticket": None, "in_range": False,
                   "ticket_reason": "outside the grid: the current book has no grid for this underlying"}
        else:
            row = hedge_row(grid, contract, spot=spot, future=future, held=held, now=now)
        row.update(self._basis(grid, contract, row))
        return grid, row, future_state

    def _basis(self, grid: Any, contract: HedgeContract, row: Mapping[str, Any]) -> Dict[str, Optional[float]]:
        """The basis at the grid's build point (opening futures price less ``spot0``), its move since, and the
        basis part of the futures P&L: multiplier x the sum over the opening lots and every fill of lots x (basis
        now - basis at entry), a fill's entry basis being its price less the index price recorded with it. With
        F = S + basis this splits the futures P&L exactly. None where there is no reference (no grid, a grid from
        another session than the ledger's, no opening price for the contract) or, for the P&L only, a fill booked
        without an index price."""
        out: Dict[str, Optional[float]] = {"basis_ref": None, "basis_change": None, "basis_change_bp": None,
                                           "basis_pnl": None}
        opening = self.ledger.opening_price(contract.contract)
        if grid is None or opening is None or grid.built_at != self.ledger.opened_at:
            return out
        out["basis_ref"] = opening - float(grid.spot0)
        if row["basis"] is not None:
            out["basis_change"] = row["basis"] - out["basis_ref"]
            out["basis_change_bp"] = out["basis_change"] / row["spot"] * 1e4
            lots_and_entry = [(self.ledger.opening_lots(contract.contract), out["basis_ref"])]
            for fill in self.ledger.fills():
                if fill["contract"] == contract.contract:
                    spot = fill.get("spot")
                    if spot is None:
                        return out
                    lots_and_entry.append((float(fill["lots"]), float(fill["price"]) - float(spot)))
            out["basis_pnl"] = contract.multiplier * sum(lots * (row["basis"] - entry)
                                                         for lots, entry in lots_and_entry)
        return out

    def _basis_alerts(self, row: Mapping[str, Any]) -> bool:
        """Every basis limit given is met (none given: never). An unknown figure does not meet its limit."""
        checks = []
        if self.basis_alert_bp is not None:
            move = row["basis_change_bp"]
            checks.append(move is not None and abs(move) >= self.basis_alert_bp)
        if self.basis_alert_cash is not None:
            pnl = row["basis_pnl"]
            checks.append(pnl is not None and abs(pnl) >= self.basis_alert_cash)
        return bool(checks) and all(checks)

    def snapshot(self, prices: Any, view: Mapping[str, Any], now: datetime) -> Dict[str, Any]:
        """Rows for every underlying; ladder, fills, P&L and strategy for the selected one."""
        book, version = self.source.current()
        selected = view.get("underlying", next(iter(self.contracts)))
        rows, detail = [], None
        for name, contract in self.contracts.items():
            grid, row, _ = self._row(book, contract, prices, now)
            rows.append(row)
            if name == selected:
                detail = (grid, contract, row)
        grid, contract, row = detail
        steps = [] if grid is None else ladder(grid, contract, spot=row["spot"], future=row["future"],
                                                held=row["held"], now=now, moves=self.ladder_moves)
        if grid is None:
            options = {"value": None, "cash_events_between": None, "reason": row["ticket_reason"]}
        else:
            options = options_pnl(grid, opened_at=self.ledger.opened_at, spot=row["spot"], now=now)
        futures = self.ledger.pnl(contract.contract, row["future"])
        net = None if options["value"] is None or futures is None else options["value"] + futures
        return {
            "selected": selected, "rows": rows, "ladder": steps,
            "markers": [] if grid is None else markers(grid, now, row["spot"]),
            "log": [f for f in self.ledger.fills() if f["contract"] == contract.contract],
            "pnl": {"options": options["value"], "futures": futures, "net": net,
                    "cash_events_between": options["cash_events_between"], "reason": options["reason"]},
            "strategy": {"name": contract.strategy.name, "parameters": contract.strategy.get_parameters()},
            "ledger": {"name": self.ledger.path.name, "opened_at": self.ledger.opened_at.isoformat(),
                       "error": self.ledger.write_error},
            "artifact": {"version": version, "error": getattr(self.source, "error", None)},
        }

    def alerts(self, prices: Any, now: datetime) -> List[Alert]:
        """Futures prices, range, outstanding tickets, P&L reference and ledger writes, each keyed to clear."""
        book = self.source.current()[0]
        out: List[Alert] = []
        if self.ledger.write_error:
            out.append(Alert("hedge-ledger", "error", f"{self.ledger.write_error}; fills are kept in memory only"))
        reader = getattr(self.source, "pending_update", None)
        marker = None if reader is None else reader()
        for name, contract in self.contracts.items():
            grid, row, future_state = self._row(book, contract, prices, now)
            if marker is not None and (not marker.underlyings or name in marker.underlyings):
                severity, text = pending_alert(marker, self.source.wall_clock(), self.source.stall_after)
                out.append(Alert(f"hedge-pending:{name}", severity,
                                 f"{name}: {text}; the ticket sizes the book before it"))
            spot_state = _fresh(prices, name, now)[1]
            if spot_state != "live":                         # HEDGE may be served without SGRID: say it here too
                out.append(Alert(f"hedge-price:{name}", "warn", f"{name}: {spot_state}; no ticket"))
            if future_state != "live":
                out.append(Alert(f"hedge-price:{contract.contract}", "warn",
                                 f"{contract.contract}: {future_state}; no {name} ticket"))
            if row["in_range"] is False:
                out.append(Alert(f"hedge-range:{name}", "warn", f"{name}: {row['ticket_reason']}; no ticket"))
            if self._basis_alerts(row):
                pnl = row["basis_pnl"]
                made = ("an unknown part of the futures P&L (a fill has no index price)" if pnl is None else
                        f"{_signed(pnl, 0)} of the futures P&L (each lot from the basis it was entered at)")
                out.append(Alert(f"hedge-basis:{name}", "warn",
                                 f"{name}: basis {_signed(row['basis'], 1)} vs {_signed(row['basis_ref'], 1)} at "
                                 f"the build point ({_signed(row['basis_change'], 1)} pts, "
                                 f"{_signed(row['basis_change_bp'], 0)} bp); on {_signed(row['held'], 0)} "
                                 f"{contract.contract} the basis has made {made}"))
            gaps = [] if grid is None else coverage_gaps(grid)
            if gaps:                                         # the ticket sizes only what the grid covers
                out.append(Alert(f"hedge-book:{name}", "warn",
                                 f"{name}: ticket sizes a partial book: " + ", ".join(gaps)))
            provisional = [] if grid is None else provisional_ids(grid)
            if provisional:                                  # in the ticket, on terms that are not final yet
                out.append(Alert(f"hedge-provisional:{name}", "warn",
                                 f"{name}: ticket includes {len(provisional)} note(s) on provisional terms ("
                                 + ", ".join(provisional) + "): fixed-strike delta until the strike close"))
            if grid is not None and grid.built_at != self.ledger.opened_at:
                out.append(Alert(f"hedge-pnl:{name}", "warn",
                                 f"{name}: grid built {grid.built_at.isoformat()}, hedge ledger opened "
                                 f"{self.ledger.opened_at.isoformat()}: options P&L withheld"))
            with self._since_lock:
                if row["ticket"] is None:
                    self._since.pop(name, None)
                else:
                    since = self._since.setdefault(name, now)
                    if now - since > self.ticket_alert:
                        out.append(Alert(f"hedge-ticket:{name}", "warn",
                                         f"{name}: {row['ticket']:+d} {contract.contract} outstanding since "
                                         f"{since.isoformat()}"))
        return out

    # --- actions ------------------------------------------------------------------------------------------------

    def act(self, action: str, payload: Mapping[str, Any], prices: Any, now: datetime) -> Dict[str, Any]:
        """``book``: record a fill of ``lots`` at the current futures price if the holding is still
        ``expected_held`` (see ``HedgeLedger.book``). Payload ``{id, underlying, lots, expected_held}``."""
        if action != "book":
            raise ValidationError(f"HEDGE has no action {action!r}; it has 'book'")
        underlying = payload.get("underlying")
        if underlying not in self.contracts:
            raise ValidationError(f"underlying must be one of {list(self.contracts)}, got {underlying!r}")
        if "lots" not in payload:
            raise ValidationError("a booking names its lots")
        expected = payload.get("expected_held")
        if isinstance(expected, bool) or not isinstance(expected, (int, float)):
            raise ValidationError(f"expected_held must be the holding the ticket was shown for, got {expected!r}")
        contract = self.contracts[underlying]
        prior = self.ledger.find(payload.get("id"))
        if prior is not None:                 # a retry: the ledger returns the fill or refuses a reused id
            return self.ledger.book(payload.get("id"), contract.contract, payload["lots"], prior["price"], now,
                                    expected_held=float(expected))
        future, state = _fresh(prices, contract.contract, now)
        if future is None:
            raise ValidationError(f"no fresh futures price for {contract.contract} ({state}); not booked")
        _, row, _ = self._row(self.source.current()[0], contract, prices, now)
        return self.ledger.book(payload.get("id"), contract.contract, payload["lots"], future, now,
                                expected_held=float(expected),
                                extra={"underlying": underlying, "spot": row["spot"], "target": row["target"],
                                       "ticket": row["ticket"], "net_before": row["net_lots"]})

    # --- page ---------------------------------------------------------------------------------------------------

    def script(self) -> str:
        """The screen's page script (layout A: blotter, then the selected row's ladder beside its log and P&L)."""
        return static_text("screen.js", _PACKAGE)

    def styles(self) -> str:
        """The screen's CSS."""
        return static_text("screen.css", _PACKAGE)
