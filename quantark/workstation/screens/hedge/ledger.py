"""The HEDGE screen's futures ledger: opening holdings plus booked fills, kept in a local JSON file.

A booking is compare-and-set: it names the holding the trader saw and is refused if the ledger has moved since, so
two tabs, a double click or a retry cannot book one ticket twice. Each contract keeps its own single-leg
``quantark.hedging.FuturesHedgeBook``, so its P&L (realized plus open, average cost) is per contract.

Nothing here sends an order anywhere: the ledger records what the trader says was traded.
"""
from __future__ import annotations

import json
import math
import os
import threading
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple

from quantark.hedging import FuturesHedgeBook
from quantark.util.exceptions import ValidationError
from quantark.util.numerical import is_close

__all__ = ["HedgeLedger"]

_VERSION = 1


def _whole_lots(lots: Any, *, zero: bool = False) -> int:
    if isinstance(lots, bool) or not isinstance(lots, (int, float)):
        raise ValidationError(f"lots must be a whole number, got {lots!r}")
    if not math.isfinite(float(lots)) or float(lots) != int(lots) or (int(lots) == 0 and not zero):
        raise ValidationError(f"lots must be a {'' if zero else 'non-zero '}whole number, got {lots!r}")
    return int(lots)


_FILL_KEYS = {"id": str, "contract": str, "lots": int, "price": (int, float), "held_before": (int, float)}


def _check_fill(fill: Any) -> None:
    if not isinstance(fill, dict):
        raise TypeError(f"a fill is an object, got {fill!r}")
    for key, kind in _FILL_KEYS.items():
        if not isinstance(fill.get(key), kind) or isinstance(fill.get(key), bool):
            raise TypeError(f"fill {fill.get('id')!r}: {key} missing or of the wrong type")
    spot = fill.get("spot")             # optional: the index price at booking, the fill's basis entry (Δ BASIS)
    if spot is not None and (isinstance(spot, bool) or not isinstance(spot, (int, float))
                             or not math.isfinite(spot) or spot <= 0.0):
        raise TypeError(f"fill {fill.get('id')!r}: spot must be absent, null or a finite positive number, "
                        f"got {spot!r}")


class HedgeLedger:
    """Futures holdings for one session: the opening lots and every booked fill.

    Args:
        path: the JSON file. A missing file starts from ``opening``; an existing one is the record and wins.
        opened_at: the instant the opening holdings are marked at (the grid's build instant): it ties the ledger to
            one session, and the options P&L is only shown for a grid built at the same instant.
        multipliers: currency per index point per contract, for every contract the ledger may hold.
        opening: contract -> (lots, entry price) held at ``opened_at``.

    Raises:
        ValidationError: an unreadable file, a file for another session, or bad opening data.
    """

    def __init__(self, path: os.PathLike | str, *, opened_at: datetime,
                 multipliers: Mapping[str, float], opening: Mapping[str, Tuple[float, float]]) -> None:
        if not isinstance(opened_at, datetime) or opened_at.tzinfo is None:
            raise ValidationError("opened_at must be an aware datetime")
        self.path = Path(path)
        self.opened_at = opened_at
        self._multipliers = {str(c): float(m) for c, m in multipliers.items()}
        self._lock = threading.Lock()
        self.write_error: Optional[str] = None
        if self.path.exists():
            record = self._read()
        else:
            record = {"version": _VERSION, "opened_at": opened_at.isoformat(),
                      "opening": {c: {"lots": _whole_lots(l, zero=True), "price": float(p)}
                                  for c, (l, p) in opening.items()},
                      "fills": []}
        self._opening: Dict[str, Dict[str, float]] = record["opening"]
        self._fills: List[Dict[str, Any]] = list(record["fills"])
        self._books: Dict[str, FuturesHedgeBook] = {}
        for contract, leg in self._opening.items():
            self._trade(contract, leg["lots"], leg["price"])
        for fill in self._fills:
            self._trade(fill["contract"], fill["lots"], fill["price"])
        if not self.path.exists():
            self._write()

    # --- reading ----------------------------------------------------------------------------------------------

    def _read(self) -> Dict[str, Any]:
        try:
            record = json.loads(self.path.read_text(encoding="utf-8"))
            opened = datetime.fromisoformat(record["opened_at"])
            opening, fills = record["opening"], record["fills"]
            if not isinstance(opening, dict) or not isinstance(fills, list):
                raise TypeError("opening must be an object and fills a list")
            for leg in opening.values():
                _whole_lots(leg["lots"], zero=True)
                float(leg["price"])
            for fill in fills:
                _check_fill(fill)
        except Exception as exc:                       # JSON, key, type or lot errors: not a ledger
            raise ValidationError(f"cannot read the hedge ledger {self.path}: {exc}") from exc
        if opened != self.opened_at:
            raise ValidationError(f"the hedge ledger {self.path} is for the session opened at {opened.isoformat()}, "
                                  f"not {self.opened_at.isoformat()}")
        return record

    def _trade(self, contract: str, lots: float, price: float) -> None:
        if contract not in self._multipliers:
            raise ValidationError(f"no multiplier for contract {contract!r}")
        if is_close(float(lots), 0.0):
            return
        book = self._books.setdefault(contract, FuturesHedgeBook())
        book.trade(contract, float(lots), float(price), self._multipliers[contract])

    # --- queries ----------------------------------------------------------------------------------------------

    def multiplier(self, contract: str) -> Optional[float]:
        """The multiplier the ledger values ``contract`` with, or None for a contract it does not know."""
        return self._multipliers.get(contract)

    def opening_price(self, contract: str) -> Optional[float]:
        """The price ``contract``'s opening holding is marked at (at ``opened_at``), or None for no opening."""
        leg = self._opening.get(contract)
        return None if leg is None else float(leg["price"])

    def opening_lots(self, contract: str) -> float:
        """Lots of ``contract`` held at ``opened_at`` (0 for no opening)."""
        leg = self._opening.get(contract)
        return 0.0 if leg is None else float(leg["lots"])

    def find(self, booking_id: Any) -> Optional[Dict[str, Any]]:
        """The fill booked under ``booking_id`` (a copy), or None."""
        with self._lock:
            for fill in self._fills:
                if fill["id"] == booking_id:
                    return dict(fill)
        return None

    def quantity(self, contract: str) -> float:
        """Lots held in ``contract`` (0 if none)."""
        with self._lock:
            book = self._books.get(contract)
            return 0.0 if book is None else book.quantity(contract)

    def fills(self) -> List[Dict[str, Any]]:
        """The booked fills, oldest first (copies)."""
        with self._lock:
            return [dict(f) for f in self._fills]

    def pnl(self, contract: str, price: Optional[float]) -> Optional[float]:
        """Futures P&L of ``contract`` since the opening (realized plus open, at ``price``); None without a price."""
        if price is None:
            return None
        with self._lock:
            book = self._books.get(contract)
            return 0.0 if book is None else book.mark_to_market({contract: float(price)})

    # --- booking ----------------------------------------------------------------------------------------------

    def book(self, booking_id: str, contract: str, lots: Any, price: float, at: datetime, *,
             expected_held: float, extra: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
        """Record a fill of ``lots`` (signed: + buy, − sell) at ``price`` if the holding is still ``expected_held``.

        A repeat of an id already booked with the same contract, lots and expected holding returns that fill again
        and changes nothing (a retry).

        Raises:
            ValidationError: a reused id with other content, a holding that moved since the ticket was shown, an
                unknown contract, lots that are not a non-zero whole number, or a price that is not positive.
        """
        if not isinstance(booking_id, str) or not booking_id.strip():
            raise ValidationError("a booking id is a non-empty string")
        if contract not in self._multipliers:
            raise ValidationError(f"unknown contract {contract!r}")
        lots = _whole_lots(lots)
        price = float(price)
        if not math.isfinite(price) or price <= 0.0:
            raise ValidationError(f"price must be finite and positive, got {price!r}")
        with self._lock:
            for fill in self._fills:
                if fill["id"] == booking_id:
                    if (fill["contract"], fill["lots"]) == (contract, lots) and is_close(fill["held_before"],
                                                                                          float(expected_held)):
                        return dict(fill)
                    raise ValidationError(f"booking id {booking_id!r} reused for a different booking")
            book = self._books.get(contract)
            held = 0.0 if book is None else book.quantity(contract)
            if not is_close(held, float(expected_held)):
                raise ValidationError(f"the holding moved: {contract} is {held:g} lots, the ticket was for "
                                      f"{float(expected_held):g}; refresh and book again")
            fill = {"id": booking_id, "at": at.isoformat(), "contract": contract, "lots": lots, "price": price,
                    "held_before": held, "held_after": held + lots, **dict(extra or {})}
            try:
                _check_fill(fill)       # never write a fill the next read would refuse (e.g. a NaN spot in extra)
            except TypeError as exc:
                raise ValidationError(str(exc)) from exc
            self._trade(contract, lots, price)
            self._fills.append(fill)
            self._write()
            return dict(fill)

    def _write(self) -> None:
        """Rewrite the file atomically (temp file in the same folder, then replace); a failure is kept, not raised."""
        record = {"version": _VERSION, "opened_at": self.opened_at.isoformat(), "opening": self._opening,
                  "fills": self._fills}
        tmp = self.path.with_name(self.path.name + ".tmp")
        try:
            with open(tmp, "w", encoding="utf-8") as handle:
                json.dump(record, handle, indent=1)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp, self.path)
            self.write_error = None
        except OSError as exc:
            self.write_error = f"hedge ledger not saved to {self.path}: {exc}"
            try:
                tmp.unlink()
            except OSError:
                pass
