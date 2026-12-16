"""The RFQ row catalog: one flat row per RFQ, for a trader's workbook or an on-screen form.

A row is a trade seen by its holder: a product, a side and size (blank: long one unit), and optionally cash legs.

Each product the RFQ registry builds has a ``ProductSpec``: its columns, the unknowns a trader may solve for, the desk
default engine and the engines that price it. ``row_to_request`` turns one row (column name -> cell value) into a
term-sheet ``RFQRequest`` that ``RFQService`` solves.

Conventions (spec 2026-12-14 D3-D9):

- Contracts are new and dated: ``trade_date`` (blank: the valuation date) and a maturity (``tenor`` from the trade
  date, or ``maturity_date``). A trade date before the valuation date is refused: seasoned trades need fixings.
- Levels are in percent of a reference when ``levels`` is ``pct`` (the default): ``initial_price`` where the product
  has one (blank: spot), else spot. ``103``, ``"103%"`` and a percent-formatted spreadsheet cell all mean 103 %.
- Rates are fractions; ``"15%"`` reads as 0.15.
- The target is the trade's value (``target_basis`` trade: quantity times price, plus the legs; unit: per unit of
  product; notional: a fraction of the notional). For one unit without legs, trade and unit are the engine's raw price
  (which already includes the contract multiplier).
- Cash legs are the holder's: each typed leg says ``pay`` or ``receive``, and its number is never negative. Amounts are
  fractions of the TRADE's notional (initial price, else spot, times multiplier times quantity) or, with
  ``leg_amounts`` abs, cash for the whole trade.
- Every error names the column it comes from (``RowError.column``).
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field, replace
from datetime import date, datetime
from decimal import Decimal
from typing import Any, Callable, Dict, FrozenSet, List, Mapping, Optional, Sequence, Tuple

from quantark.asset.equity.product.option import (
    AsianObservationRecord,
    KnockInTerminationSnowballOption,
    ObservationSchedule,
    RangeAccrualObservationRecord,
)
from quantark.asset.equity.product.option.observation_schedule import ObservationRecord
from quantark.cashleg import AutocallableLegType, CashLeg, LegDirection, PaymentTrigger
from quantark.portfolio.equity.position import EquityPosition
from quantark.priceenv import PricingEnvironment
from quantark.rfq.builders import (
    build_engine_from_termsheet,
    build_pricing_env_from_market_kwargs,
    build_product_from_termsheet,
)
from quantark.rfq.legs import event_leg, margin_interest_leg, note_end_leg, premium_leg
from quantark.rfq.models import (
    RFQEngineSpec,
    RFQInputMode,
    RFQQuote,
    RFQRequest,
    RFQTarget,
    RFQTargetBasis,
    RFQTargetLabel,
    RFQTermsheetInput,
    RFQUnknownSpec,
)
from quantark.rfq.registry import is_leg_path
from quantark.rfq.schedule import (
    CALENDARS,
    DEFAULT_CALENDAR,
    FREQUENCIES,
    TradingCalendar,
    add_tenor,
    as_date,
    parse_dates,
    periodic_dates,
    trading_calendar,
    weekday_dates,
)
from quantark.util.enum import (
    AsianStrikeType,
    AveragingType,
    BarrierDirection,
    BarrierType,
    DoubleBarrierType,
    ObservationType,
    OptionType,
    TouchType,
)
from quantark.util.exceptions import ValidationError
from quantark.util.numerical import is_negative, is_positive, is_valid_number

__all__ = [
    "COMMON_COLUMNS",
    "Column",
    "LEVEL_MODES",
    "OUTPUT_COLUMNS",
    "PRODUCT_SPECS",
    "ProductSpec",
    "RowError",
    "RowRequest",
    "Unknown",
    "catalog_json",
    "product_spec",
    "quote_outputs",
    "row_to_request",
]

LEVEL_MODES = ("pct", "abs")
KI_MODES = ("daily", "continuous", "maturity", "none")
#: what a solve writes back to a row
OUTPUT_COLUMNS = ("status", "solved_value", "solved_abs", "achieved_price", "residual", "quote_id", "quoted_at",
                  "trade_value", "product_value", "legs_value", "leg_values", "error")


class RowError(ValidationError):
    """A row that cannot become an RFQ; ``column`` names the cell's column (None: the row as a whole)."""

    def __init__(self, column: Optional[str], message: str) -> None:
        self.column = column
        self.detail = message
        super().__init__(f"{column}: {message}" if column else message)


# --------------------------------------------------------------------------- columns


@dataclass(frozen=True)
class Column:
    """One column of a product's row.

    ``kind`` is one of ``number`` (a float; ``"15%"`` reads as 0.15), ``level`` (a price level: percent of the
    reference in ``pct`` mode), ``int``, ``text``, ``bool``, ``choice`` (one of ``choices``, case-insensitive),
    ``date``, ``dates`` (a list), ``tenor`` (``6M``, ``1Y``) or ``kv`` (``key=value; key=value``).
    ``amount`` marks a leg number that ``leg_amounts`` reads as a fraction or as cash: percent text means something
    only in the first case, so a reader must keep a %-formatted cell recognisable.
    """

    name: str
    kind: str
    required: bool = False
    default: Any = None
    choices: Tuple[str, ...] = ()
    help: str = ""
    group: str = "contract"
    amount: bool = False

    def to_json(self) -> Dict[str, Any]:
        """Plain data for a page or a workbook header."""
        default = self.default.isoformat() if isinstance(self.default, (date, datetime)) else self.default
        return {"name": self.name, "kind": self.kind, "required": self.required, "default": default,
                "choices": list(self.choices), "help": self.help, "group": self.group}


@dataclass(frozen=True)
class Unknown:
    """A field a trader may solve for.

    ``scale`` says how its numbers read: ``level`` (a price level, in the row's ``levels`` unit), ``rate`` (a
    fraction), ``abs`` (absolute), ``spot`` (absolute, with default bounds as multiples of spot), ``amount`` (a leg's
    amount, in the row's ``leg_amounts`` unit; ``bounds`` are fractions of the trade's notional). ``bounds`` are the
    default ``(lower, upper)``: a constant pair (for ``level``: percent points), or a function of the parsed row
    returning the row's own units.
    ``column`` is the row column that holds the field's value (None for market fields).
    """

    name: str
    field_path: str
    scale: str
    bounds: Any
    column: Optional[str] = None
    needs: Optional[Callable[["_Row"], Optional[str]]] = None

    def default_bounds(self, row: "_Row") -> Tuple[float, float]:
        """The default bounds in the row's units."""
        if callable(self.bounds):
            lower, upper = self.bounds(row)
            return float(lower), float(upper)
        lower, upper = self.bounds
        if self.scale == "level":
            return row.from_pct(float(lower)), row.from_pct(float(upper))
        if self.scale == "spot":
            return float(lower) * row.spot, float(upper) * row.spot
        if self.scale == "amount" and not row.legs_on_notional:
            return float(lower) * row.trade_notional, float(upper) * row.trade_notional
        return float(lower), float(upper)


@dataclass(frozen=True)
class ProductSpec:
    """A product's row: its sheet, columns, unknowns and engines."""

    product_type: str
    sheet: str
    title: str
    columns: Tuple[Column, ...]
    unknowns: Tuple[Unknown, ...]
    engines: Tuple[str, ...]
    example: Mapping[str, Any]
    build: Callable[["_Row"], Dict[str, Any]]
    reference: str = "spot"            # "initial_price" or "spot": what percent levels are a percent of
    dated: bool = True                 # trade_date + maturity; False: maturity only (futures)
    help: str = ""

    @property
    def default_engine(self) -> str:
        """The desk default: the first engine."""
        return self.engines[0]

    def column(self, name: str) -> Column:
        for column in self.columns:
            if column.name == name:
                return column
        raise KeyError(name)

    def unknown(self, name: str) -> Optional[Unknown]:
        for unknown in self.unknowns:
            if unknown.name == name:
                return unknown
        return None

    def to_json(self) -> Dict[str, Any]:
        """Plain data for the page's form and the workbook."""
        example = {k: (v.isoformat() if isinstance(v, (date, datetime)) else v) for k, v in self.example.items()}
        return {"product_type": self.product_type, "sheet": self.sheet, "title": self.title, "help": self.help,
                "reference": self.reference, "dated": self.dated,
                "columns": [c.to_json() for c in self.columns],
                "unknowns": [{"name": u.name, "scale": u.scale} for u in self.unknowns],
                "engines": list(self.engines), "default_engine": self.default_engine, "example": example}


# --------------------------------------------------------------------------- the parsed row


_PERCENT = re.compile(r"^\s*([-+]?\d+(?:\.\d*)?|[-+]?\.\d+)\s*%\s*$")
_TRUE = {"true", "yes", "y", "1", "t"}
_FALSE = {"false", "no", "n", "0", "f"}


def _blank(value: Any) -> bool:
    """None, an empty string, or a float NaN (an empty spreadsheet cell or a form's NaN)."""
    if isinstance(value, float) and math.isnan(value):
        return True
    return value is None or (isinstance(value, str) and not value.strip())


def _number(column: str, value: Any, *, percent_points: bool) -> float:
    """A finite float. ``"15%"`` is 0.15 for a rate and 15 for a level (``percent_points``)."""
    if isinstance(value, bool):
        raise RowError(column, f"must be a number, got {value!r}")
    if isinstance(value, str):
        text = value.strip().replace(",", "")
        match = _PERCENT.match(text)
        try:
            if match and not percent_points:
                number = float(Decimal(match.group(1)) / 100)        # decimal: "0.57%" is exactly 0.0057
            else:
                number = float(match.group(1) if match else text)
        except ValueError:
            raise RowError(column, f"must be a number, got {value!r}") from None
    elif isinstance(value, (int, float)):
        number = float(value)
    else:
        raise RowError(column, f"must be a number, got {value!r}")
    if not is_valid_number(number) or math.isinf(number):
        raise RowError(column, f"must be a finite number, got {value!r}")
    return number


def _parse(column: Column, value: Any) -> Any:
    name = column.name
    if column.kind in ("number", "level"):
        return _number(name, value, percent_points=column.kind == "level")
    if column.kind == "int":
        number = _number(name, value, percent_points=False)
        if not number.is_integer():
            raise RowError(name, f"must be a whole number, got {value!r}")
        return int(number)
    if column.kind == "text":
        if isinstance(value, float) and value.is_integer():
            value = int(value)
        text = str(value).strip()
        return text.lower() if column.name == "engine" else text
    if column.kind == "bool":
        if isinstance(value, bool):
            return value
        text = str(value).strip().lower()
        if text in _TRUE:
            return True
        if text in _FALSE:
            return False
        raise RowError(name, f"must be yes or no, got {value!r}")
    if column.kind == "choice":
        text = str(value).strip().lower()
        if text not in column.choices:
            raise RowError(name, f"must be one of {', '.join(column.choices)}, got {value!r}")
        return text
    if column.kind == "date":
        try:
            return as_date(value)
        except ValidationError as exc:
            raise RowError(name, str(exc)) from None
    if column.kind == "dates":
        try:
            return parse_dates(value)
        except ValidationError as exc:
            raise RowError(name, str(exc)) from None
    if column.kind == "tenor":
        text = str(value).strip().upper()
        try:
            add_tenor(date(2000, 1, 3), text)
        except ValidationError as exc:
            raise RowError(name, str(exc)) from None
        return text
    if column.kind == "kv":
        return _parse_kv(name, value)
    raise RowError(name, f"unknown column kind {column.kind!r}")


def _kv_value(text: str) -> Any:
    lowered = text.lower()
    if lowered in ("true", "false"):
        return lowered == "true"
    for cast in (int, float):
        try:
            return cast(text)
        except ValueError:
            pass
    return text


def _parse_kv(column: str, value: Any) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for part in re.split(r"[;\n]+", str(value)):
        if not part.strip():
            continue
        key, sep, raw = part.partition("=")
        if not sep or not key.strip() or not raw.strip():
            raise RowError(column, f"expected key=value pairs separated by ';', got {part.strip()!r}")
        out[key.strip()] = _kv_value(raw.strip())
    return out


class _Row:
    """A parsed row: typed values, the market, the reference, dates and level scaling."""

    def __init__(self, spec: ProductSpec, values: Dict[str, Any]) -> None:
        self.spec = spec
        self.values = values
        self.spot: float = 0.0
        self.reference: float = 0.0
        self.pct = True
        self.trade: date = date.min           # set by row_to_request before the product is built
        self.exercise: date = date.min
        self.calendar: TradingCalendar = trading_calendar(DEFAULT_CALENDAR)
        self.unknown: Optional[Unknown] = None
        self.given: FrozenSet[str] = frozenset()     # the columns the row fills in (defaults left out)
        self.percent_text: FrozenSet[str] = frozenset()
        self.trade_notional: float = 0.0      # unsigned, of the whole trade; set once the product is built

    @property
    def legs_on_notional(self) -> bool:
        """Whether leg amounts are fractions of the trade's notional (else cash)."""
        return self.values.get("leg_amounts") != "abs"

    def get(self, name: str) -> Any:
        return self.values.get(name)

    def need(self, name: str) -> Any:
        value = self.values.get(name)
        if value is None:
            raise RowError(name, "is required")
        return value

    def level(self, name: str, *, required: bool = True) -> Optional[float]:
        """A level column in the product's own units (percent points times the reference in ``pct`` mode).

        Raises:
            RowError: the typed level is not positive (the message quotes it as typed).
        """
        value = self.need(name) if required else self.values.get(name)
        if value is None:
            return None
        if not value > 0.0:
            raise RowError(name, f"must be a positive level, got {value:g}")
        return value * self.reference / 100.0 if self.pct else value

    def from_pct(self, points: float) -> float:
        """Percent points of the reference in the row's level unit (itself in ``pct`` mode)."""
        return points if self.pct else points * self.reference / 100.0

    def level_units(self, name: str) -> Optional[float]:
        """A level column as typed (percent points in ``pct`` mode)."""
        return self.values.get(name)

    @property
    def level_factor(self) -> float:
        return self.reference / 100.0 if self.pct else 1.0

    def dt(self, day: date) -> datetime:
        return datetime(day.year, day.month, day.day)

    def dates(self, cell: str, frequency: Optional[str], lockout: int = 0, end: Optional[date] = None) -> List[date]:
        """An explicit list from ``cell``, else the rule up to ``end`` (default the exercise date); nothing after
        ``end``, nothing on or before the trade date."""
        end = end or self.exercise
        explicit = self.values.get(cell)
        if explicit is not None:
            for day in explicit:
                if day <= self.trade or day > end:
                    raise RowError(cell, f"{day} must be after the trade date {self.trade} and on or before "
                                         f"{end}")
            return list(explicit)
        try:
            return periodic_dates(self.trade, end, frequency or "monthly", lockout, self.calendar)
        except ValidationError as exc:
            raise RowError("calendar" if "holiday calendar" in str(exc) else cell, str(exc)) from None

    def open_days(self) -> List[date]:
        """Every open day of the row's calendar after the trade date up to the exercise date."""
        try:
            return weekday_dates(self.trade, self.exercise, self.calendar)
        except ValidationError as exc:
            raise RowError("calendar", str(exc)) from None


# --------------------------------------------------------------------------- common columns

_TARGET_LABELS = tuple(label.value for label in RFQTargetLabel)

COMMON_COLUMNS: Tuple[Column, ...] = (
    Column("rfq_ref", "text", help="your reference for this RFQ (optional)", group="quote"),
    Column("underlying", "text", required=True, help="underlying name; a blank spot takes its live price",
           group="quote"),
    Column("spot", "number", help="blank: the live price of the underlying", group="market"),
    Column("valuation_date", "date", help="blank: today", group="market"),
    Column("rate", "number", required=True, help="flat risk-free rate, a fraction (0.02 or 2%)", group="market"),
    Column("div_yield", "number", default=0.0, help="flat dividend yield / carry q, a fraction", group="market"),
    Column("vol", "number", help="flat volatility, a fraction (0.20 or 20%)", group="market"),
    Column("unknown", "choice", required=True, help="the field to solve for", group="solve"),
    Column("lower", "number", help="lower bound of the unknown (blank: its default)", group="solve"),
    Column("upper", "number", help="upper bound of the unknown (blank: its default)", group="solve"),
    Column("guess", "number", help="first guess of the unknown (optional)", group="solve"),
    Column("target_label", "choice", default="price", choices=_TARGET_LABELS, group="solve",
           help="what the target is: price, premium or reoffer"),
    Column("target_value", "number", required=True, group="solve",
           help="the value to hit, in target_basis; for one unit without legs, the engine price of the product (it "
                "includes the contract multiplier)"),
    Column("target_basis", "choice", default="trade", choices=tuple(b.value for b in RFQTargetBasis), group="solve",
           help="trade: the holder's value of the whole trade in cash, legs included; unit: that per unit of product; "
                "notional: as a fraction of the notional (0.005 or 0.5%)"),
    Column("engine", "choice", help="blank: the desk default engine", group="engine"),
    Column("engine_params", "kv", help="engine parameters, e.g. grid_points=1001; num_paths=50000",
           group="engine"),
)

SIDES = ("buy", "sell")
_SIZE = (
    Column("side", "choice", default="buy", choices=SIDES, group="quote",
           help="the holder buys (is long) or sells the product"),
    Column("quantity", "number", help="units of product, positive (blank: 1, or from notional)", group="quote"),
    Column("notional", "number", group="quote",
           help="size in cash instead of quantity: units = notional / (initial price, else spot, x multiplier)"),
)
_LEVELS = Column("levels", "choice", default="pct", choices=LEVEL_MODES, group="quote",
                 help="pct: levels are % of the reference (initial price, or spot); abs: prices")
_CALENDAR = Column("calendar", "choice", default=DEFAULT_CALENDAR, choices=CALENDARS, group="dates",
                   help="exchange calendar of the schedule rules and the maturity roll: dates the exchange is "
                        "closed roll to its next open day; none skips weekends only")
_DATES = (
    Column("trade_date", "date", help="blank: the valuation date (new trades only)", group="dates"),
    Column("tenor", "tenor", help="e.g. 3M, 1Y, 2Y from the trade date (or give maturity_date)", group="dates"),
    Column("maturity_date", "date", help="the exercise date (overrides tenor)", group="dates"),
    _CALENDAR,
)
_MATURITY_ONLY = (
    Column("tenor", "tenor", help="e.g. 3M from the valuation date (or give maturity_date)", group="dates"),
    Column("maturity_date", "date", help="the futures maturity date (overrides tenor)", group="dates"),
    _CALENDAR,
)


def _choice(name: str, enum_type: Any, default: str, help: str = "", group: str = "contract") -> Column:
    return Column(name, "choice", default=default, choices=tuple(m.name.lower() for m in enum_type), help=help,
                  group=group)


_MULT = Column("contract_multiplier", "number", default=1.0, help="units of underlying per contract")
_OPTION_TYPE = _choice("option_type", OptionType, "call")

# --------------------------------------------------------------------------- cash legs

DIRECTIONS = ("pay", "receive")
_AT_END = "at_end"
#: event_trigger -> what it fires on, and whether the note needs a knock-in for it
_TRIGGERS: Dict[str, Tuple[PaymentTrigger, bool]] = {
    "ko": (PaymentTrigger.AT_KO, False),
    "ki": (PaymentTrigger.AT_KI, True),
    "maturity": (PaymentTrigger.AT_MATURITY_ANY, False),
    "maturity_no_ki": (PaymentTrigger.AT_MATURITY_NO_KO, False),
    "maturity_ki": (PaymentTrigger.AT_MATURITY_WITH_KI, True),
}
#: a knock-in termination snowball: a knock-in ends the note, so whatever reaches maturity never knocked in (the engines
#: book its knock-in ends as MATURITY_WITH_KI, which AT_MATURITY_ANY would pay too)
_KI_TERMINATION_TRIGGERS: Dict[str, Tuple[PaymentTrigger, bool]] = {
    "ko": (PaymentTrigger.AT_KO, False),
    "ki": (PaymentTrigger.AT_KI, True),
    "maturity": (PaymentTrigger.AT_MATURITY_NO_KO, False),
}


@dataclass(frozen=True)
class _NoteEndLeg:
    """A leg paid when the note ends: its column (also the leg's name), its type, and how it accrues. ``accrual``
    None: the row chooses in ``<column>_accrual``."""

    column: str
    leg_type: AutocallableLegType
    accrual: Optional[str]
    default_accrual: str = "flat"


_NOTE_END_LEGS = (
    _NoteEndLeg("backend_premium", AutocallableLegType.BACKEND_PREMIUM, "flat"),
    _NoteEndLeg("backend_interest", AutocallableLegType.BACKEND_INTEREST, "annual"),
    _NoteEndLeg("rebate_leg", AutocallableLegType.REBATE, None, "annual"),
    _NoteEndLeg("min_return", AutocallableLegType.MINIMUM_RETURN, None, "flat"),
)
#: leg column -> the cells that only mean something with it
_COMPANIONS: Dict[str, Tuple[str, ...]] = {
    "premium": ("premium_dir", "premium_date"),
    "margin_rate": ("margin_dir", "margin_base", "margin_frequency"),
    "backend_premium": ("backend_premium_dir",),
    "backend_interest": ("backend_interest_dir",),
    "rebate_leg": ("rebate_leg_dir", "rebate_leg_accrual"),
    "min_return": ("min_return_dir", "min_return_accrual"),
    "event_amount": ("event_dir", "event_trigger", "event_offset_days"),
}


def _dir(name: str) -> Column:
    return Column(name, "choice", choices=DIRECTIONS, help="the holder pays or receives this leg (always required "
                                                           "with it)")


def _basic_leg_columns(margin_help: str, frequencies: Tuple[str, ...]) -> Tuple[Column, ...]:
    return (
        Column("leg_amounts", "choice", default="notional", choices=("notional", "abs"),
               help="how premium and the other leg amounts read: notional: a fraction of the trade's notional (0.02 or "
                    "2%); abs: cash for the whole trade. Rates and margin_base are always fractions"),
        Column("premium", "number", amount=True, help="cash leg: a fixed premium or fee"),
        _dir("premium_dir"),
        Column("premium_date", "date", help="when the premium is paid (blank: the trade date)"),
        Column("margin_rate", "number", help="cash leg: annual interest (ACT/365) on the margin or prepayment, from "
                                             f"the trade date; {margin_help}. The margin itself is not exchanged"),
        _dir("margin_dir"),
        Column("margin_base", "number", default=1.0, help="the margin as a fraction of the notional (1 or 100%)"),
        Column("margin_frequency", "choice", default=frequencies[0], choices=frequencies,
               help="when margin interest is paid: periodically, or at_end, once"),
    )


_OPTION_LEGS = _basic_leg_columns("it accrues to maturity, whatever happens to the option", (_AT_END,) + FREQUENCIES)
_AMOUNT_HELP = "cash leg paid when the note ends, at a knock-out or at maturity: "


def _event_columns(triggers: Tuple[str, ...], trigger_help: str) -> Tuple[Column, ...]:
    return (
        Column("event_amount", "number", amount=True, help="cash leg: a fixed amount paid if event_trigger happens"),
        _dir("event_dir"),
        Column("event_trigger", "choice", default="ko", choices=triggers, help=trigger_help),
        Column("event_offset_days", "int", default=0, help="calendar days from the event's settlement to the payment"),
    )


def _note_leg_columns(accrues: bool) -> Tuple[Column, ...]:
    """The leg columns of an autocallable. ``accrues`` False (a knock-in termination snowball): no leg whose interest
    would have to accrue to an early knock-in end and be paid there."""
    stops = "it stops at the observation that ends the note"
    out = list(_basic_leg_columns(stops, (_AT_END,) + FREQUENCIES if accrues else FREQUENCIES))
    what = {"backend_premium": "a flat premium", "backend_interest": "annual interest on the notional",
            "rebate_leg": "a rebate", "min_return": "a minimum return"}
    for leg in _NOTE_END_LEGS:
        if leg.accrual == "annual" and not accrues:
            continue
        out.append(Column(leg.column, "number", amount=leg.accrual != "annual", help=_AMOUNT_HELP + what[leg.column]))
        out.append(_dir(f"{leg.column}_dir"))
        if leg.accrual is None and accrues:
            out.append(Column(f"{leg.column}_accrual", "choice", default=leg.default_accrual,
                              choices=("flat", "annual"),
                              help="flat: the amount itself; annual: per year from the trade date (ACT/365)"))
    if accrues:
        return tuple(out) + _event_columns(tuple(_TRIGGERS), "ko, ki, maturity (not knocked out), maturity_no_ki or "
                                                             "maturity_ki")
    return tuple(out) + _event_columns(tuple(_KI_TERMINATION_TRIGGERS), "ko, ki (the knock-in that ends the note) or "
                                                                        "maturity (neither before it)")


_LEG_UNKNOWNS: Tuple[Tuple[str, str, str], ...] = (
    ("premium", "cash_legs[premium].amount", "amount"),
    ("margin_rate", "cash_legs[margin].rate", "rate"),
    ("backend_premium", "cash_legs[backend_premium].rate", "amount"),
    ("backend_interest", "cash_legs[backend_interest].rate", "rate"),
    ("rebate_leg", "cash_legs[rebate_leg].rate", "amount"),
    ("min_return", "cash_legs[min_return].rate", "amount"),
    ("event_amount", "cash_legs[event].amount", "amount"),
)


def _with_legs(spec: "ProductSpec", columns: Tuple[Column, ...]) -> "ProductSpec":
    """``spec`` with leg columns and the leg terms a trader may solve for."""
    names = {c.name for c in columns}
    unknowns = tuple(Unknown(name, path, scale, (0.0, 1.0), column=name) for name, path, scale in _LEG_UNKNOWNS
                     if name in names)
    return replace(spec, columns=spec.columns + columns, unknowns=spec.unknowns + unknowns)


class _RowLegs:
    """The cash legs of a parsed row (spec 2026-12-16 D7-D9)."""

    def __init__(self, row: _Row, product: Any, env: PricingEnvironment) -> None:
        self.row = row
        self.product = product
        self.env = env

    def build(self) -> List[CashLeg]:
        """Every leg the row books, in column order."""
        row, names = self.row, {c.name for c in self.row.spec.columns}
        legs: List[CashLeg] = []
        for column, companions in _COMPANIONS.items():
            if column not in names:
                continue
            if row.get(column) is None:
                orphan = next((c for c in companions if c in row.given), None)
                if orphan is not None:
                    raise RowError(column, f"is required when {orphan} is given")
                continue
            self._check_number(column)
            legs.append(getattr(self, f"_{column}", self._note_end)(column))
        return legs

    # --- cells --------------------------------------------------------------------------------------------------

    def _check_number(self, name: str) -> None:
        row, value = self.row, self.row.get(name)
        if is_negative(value, tol=0.0):
            raise RowError(name, f"must not be negative, got {value:g}: the direction cell carries the sign")
        column = row.spec.column(name)
        if column.amount and not row.legs_on_notional:
            if name in row.percent_text:
                raise RowError(name, "is cash in leg_amounts=abs mode, got a percentage")
        elif value > 1.0 and name in row.given:
            raise RowError(name, f"is a fraction: {value:g} reads as {100.0 * value:g}%. Type 2% or 0.02 for two "
                                 "percent" + (", or set leg_amounts to abs for cash" if column.amount else ""))

    def _direction(self, name: str) -> LegDirection:
        value = self.row.get(name)
        if value is None:
            raise RowError(name, "is required: say whether the holder pays or receives this leg")
        return LegDirection.BUYER_PAYS if value == "pay" else LegDirection.BUYER_RECEIVES

    def _cash(self, name: str) -> float:
        """An amount column in cash for the whole trade."""
        value = self.row.get(name)
        return value * self.row.trade_notional if self.row.legs_on_notional else value

    # --- legs ---------------------------------------------------------------------------------------------------

    def _premium(self, column: str) -> CashLeg:
        row = self.row
        day = row.get("premium_date") or row.trade
        if day < row.trade:
            raise RowError("premium_date", f"{day} is before the trade date {row.trade}")
        return premium_leg(self._direction("premium_dir"), self._cash(column), day, self.env)

    def _margin_rate(self, column: str) -> CashLeg:
        row = self.row
        direction, base, frequency = self._direction("margin_dir"), row.need("margin_base"), row.need("margin_frequency")
        if not 0.0 < base <= 1.0:
            raise RowError("margin_base", f"must be a fraction of the notional in (0, 1], got {base:g}")
        payments = None
        if frequency != _AT_END:
            try:
                payments = periodic_dates(row.trade, row.exercise, frequency, 0, row.calendar)
            except ValidationError as exc:
                raise RowError("calendar", str(exc)) from None
        return self._on_note_end(lambda: margin_interest_leg(
            direction, row.get(column), base * row.trade_notional, self.product, self.env, row.trade, row.exercise,
            payments))

    def _note_end(self, column: str) -> CashLeg:
        row = self.row
        leg = next(item for item in _NOTE_END_LEGS if item.column == column)
        accrual = leg.accrual or row.get(f"{column}_accrual") or "flat"
        # an amount is booked as cash: the rate of a leg on a notional of 1
        notional, rate = (1.0, self._cash(column)) if row.spec.column(column).amount else (row.trade_notional,
                                                                                         row.get(column))
        return self._on_note_end(lambda: note_end_leg(
            self._direction(f"{column}_dir"), leg.leg_type, notional, rate, self.product, self.env, row.trade,
            row.exercise, annual=accrual == "annual", name=column))

    def _event_amount(self, column: str) -> CashLeg:
        row = self.row
        direction = self._direction("event_dir")
        ends_at_knock_in = isinstance(self.product, KnockInTerminationSnowballOption)
        triggers = _KI_TERMINATION_TRIGGERS if ends_at_knock_in else _TRIGGERS
        trigger, needs_knock_in = triggers[row.need("event_trigger")]
        if needs_knock_in and row.get("ki_monitoring") == "none":
            raise RowError("event_trigger", f"{row.get('event_trigger')} never happens: the row has no knock-in")
        offset = row.need("event_offset_days")
        if offset < 0:
            raise RowError("event_offset_days", f"must not be negative, got {offset}")
        return event_leg(direction, self._cash(column), trigger, offset)

    @staticmethod
    def _on_note_end(build: Callable[[], CashLeg]) -> CashLeg:
        try:
            return build()
        except RowError:
            raise
        except ValidationError as exc:
            # every other term is checked by now: what is left is a note that ends at maturity on two dates
            raise RowError("ko_dates", str(exc)) from None


# --------------------------------------------------------------------------- unknowns

_VOL = Unknown("vol", "pricing_env.vol_surface.volatility", "rate", (0.01, 2.0), column="vol")
#: the QUAD lattice refuses a near-zero vol on a daily knock-in (under-resolved step): autocalls search 5 %-100 %
_AUTOCALL_VOL = Unknown("vol", "pricing_env.vol_surface.volatility", "rate", (0.05, 1.0), column="vol")
_Q = Unknown("q", "pricing_env.div_yield.div_yield", "rate", (-0.5, 0.5), column="div_yield")


def _level_unknown(name: str, field_path: str, bounds: Any, column: Optional[str] = None, needs=None) -> Unknown:
    return Unknown(name, field_path, "level", bounds, column=column or name, needs=needs)


def _up_or_down(direction_up: Callable[["_Row"], bool]) -> Callable[["_Row"], Tuple[float, float]]:
    def bounds(row: "_Row") -> Tuple[float, float]:
        lower, upper = (100.01, 300.0) if direction_up(row) else (20.0, 99.99)
        return row.from_pct(lower), row.from_pct(upper)
    return bounds


def _ki_needed(row: "_Row") -> Optional[str]:
    return "the row has no knock-in (ki_monitoring none)" if row.get("ki_monitoring") == "none" else None


def _inside_barriers(row: "_Row") -> Tuple[float, float]:
    """A double-barrier strike lies strictly between its barriers (in the row's unit, so before any scaling)."""
    lower, upper = row.get("lower_barrier"), row.get("upper_barrier")
    if lower is None or upper is None or not lower < upper:
        return row.from_pct(20.0), row.from_pct(300.0)
    span = upper - lower
    return lower + 0.001 * span, upper - 0.001 * span


def _trigger_needed(row: "_Row") -> Optional[str]:
    return None if row.get("reset_trigger_barrier") is not None else "the row books no reset_trigger_barrier"


def _trigger_bounds(row: "_Row") -> Tuple[float, float]:
    ki, ko = row.get("ki_barrier"), row.get("ko_barrier")
    if ki is None or ko is None:
        return row.from_pct(20.0), row.from_pct(120.0)
    span = ko - ki
    return ki + 0.01 * span, ko - 0.01 * span


# --------------------------------------------------------------------------- per-product builders


def _vanilla_kwargs(row: _Row) -> Dict[str, Any]:
    return {"strike": row.level("strike"), "option_type": OptionType[row.need("option_type").upper()],
            "initial_date": row.dt(row.trade), "exercise_date": row.dt(row.exercise),
            "contract_multiplier": row.need("contract_multiplier")}


def _build_digital(row: _Row) -> Dict[str, Any]:
    return dict(_vanilla_kwargs(row), payout=row.need("payout"))


def _build_asian(row: _Row) -> Dict[str, Any]:
    kwargs = _vanilla_kwargs(row)
    dates = row.dates("avg_dates", row.get("avg_frequency"))
    kwargs.update(asian_strike_type=AsianStrikeType[row.need("asian_strike_type").upper()],
                  averaging_type=AveragingType[row.need("averaging_type").upper()],
                  initial_price=row.reference, num_observations=len(dates),
                  observation_records=[AsianObservationRecord(observation_date=row.dt(d)) for d in dates])
    return kwargs


def _build_barrier(row: _Row) -> Dict[str, Any]:
    return dict(_vanilla_kwargs(row), barrier=row.level("barrier"),
                barrier_type=BarrierType[row.need("barrier_type").upper()], rebate=row.need("rebate"),
                participation_rate=row.need("participation_rate"), pay_at_hit=row.need("pay_at_hit"))


def _build_double_barrier(row: _Row) -> Dict[str, Any]:
    return dict(_vanilla_kwargs(row), upper_barrier=row.level("upper_barrier"),
                lower_barrier=row.level("lower_barrier"),
                barrier_type=DoubleBarrierType[row.need("barrier_type").upper()], rebate=row.need("rebate"))


def _build_one_touch(row: _Row) -> Dict[str, Any]:
    return {"barrier": row.level("barrier"),
            "barrier_direction": BarrierDirection[row.need("barrier_direction").upper()],
            "touch_type": TouchType[row.need("touch_type").upper()], "rebate": row.need("rebate"),
            "payment_at_hit": row.need("payment_at_hit"), "exercise_date": row.dt(row.exercise)}


def _build_double_one_touch(row: _Row) -> Dict[str, Any]:
    return {"upper_barrier": row.level("upper_barrier"), "lower_barrier": row.level("lower_barrier"),
            "touch_type": TouchType[row.need("touch_type").upper()], "rebate": row.need("rebate"),
            "payment_at_hit": row.need("payment_at_hit"), "exercise_date": row.dt(row.exercise)}


def _records(row: _Row, dates: Sequence[date], level: float) -> ObservationSchedule:
    return ObservationSchedule(records=[ObservationRecord(observation_date=row.dt(d), barrier=level)
                                        for d in dates])


def _ki_config(row: _Row, allowed: Sequence[str]) -> Dict[str, Any]:
    mode = row.need("ki_monitoring")
    if mode not in allowed:
        raise RowError("ki_monitoring", f"{row.spec.title} allows {', '.join(allowed)}, got {mode!r}")
    if mode in ("none", "continuous") and row.get("ki_dates") is not None:
        raise RowError("ki_dates", f"has no use with ki_monitoring {mode}")
    if mode == "none":
        return {}
    ki = row.level("ki_barrier")
    if mode == "continuous":
        return {"ki_barrier": ki, "ki_observation_type": ObservationType.CONTINUOUS, "ki_continuous": True}
    if row.get("ki_dates") is not None:
        dates = row.dates("ki_dates", None)
    elif mode == "daily":
        dates = row.open_days()
    else:
        dates = [row.exercise]
    return {"ki_barrier": ki, "ki_observation_type": ObservationType.DISCRETE,
            "ki_observation_schedule": _records(row, dates, ki)}


def _barrier_config(row: _Row, ki_allowed: Sequence[str]) -> Dict[str, Any]:
    ko = row.level("ko_barrier")
    dates = row.dates("ko_dates", row.get("ko_frequency"), row.need("ko_lockout"))
    config = {"ko_barrier": ko, "ko_rate": row.need("ko_rate"), "ko_observation_type": ObservationType.DISCRETE,
              "ko_observation_schedule": _records(row, dates, ko)}
    config.update(_ki_config(row, ki_allowed))
    return config


def _snowball_kwargs(row: _Row, ki_allowed: Sequence[str] = KI_MODES) -> Dict[str, Any]:
    strike = row.level("strike", required=False)
    return {"initial_price": row.reference, "strike": row.reference if strike is None else strike,
            "initial_date": row.dt(row.trade), "exercise_date": row.dt(row.exercise),
            "contract_multiplier": row.need("contract_multiplier"),
            "barrier_config": _barrier_config(row, ki_allowed),
            "payoff_config": {"rebate_rate": row.need("rebate_rate"),
                              "include_principal": row.need("include_principal")},
            "accrual_config": {"is_annualized": row.need("is_annualized")}}


def _build_snowball(row: _Row) -> Dict[str, Any]:
    return _snowball_kwargs(row)


def _build_ki_termination(row: _Row) -> Dict[str, Any]:
    return _snowball_kwargs(row, ("daily", "maturity"))


def _build_ko_reset(row: _Row) -> Dict[str, Any]:
    trigger = row.level("reset_trigger_barrier", required=False)
    allowed = ("daily", "maturity") if trigger is not None else ("daily", "continuous", "maturity")
    kwargs = _snowball_kwargs(row, allowed)
    post_ko = row.level("post_ko_barrier")
    schedule_one_end = kwargs["barrier_config"]["ko_observation_schedule"].records[-1].observation_date.date()
    dates = row.dates("post_dates", row.get("post_frequency"), row.need("post_lockout"), end=schedule_one_end)
    kwargs["post_barrier_config"] = {"ko_barrier": post_ko, "ko_rate": row.need("post_ko_rate"),
                                     "ko_observation_type": ObservationType.DISCRETE,
                                     "ko_observation_schedule": _records(row, dates, post_ko)}
    if trigger is not None:
        kwargs["reset_trigger_barrier"] = trigger
        if row.get("post_trigger_rebate_rate") is not None:
            kwargs["post_trigger_rebate_rate"] = row.get("post_trigger_rebate_rate")
    elif row.get("post_trigger_rebate_rate") is not None:
        raise RowError("post_trigger_rebate_rate", "needs a reset_trigger_barrier")
    return kwargs


def _build_phoenix(row: _Row) -> Dict[str, Any]:
    kwargs = _snowball_kwargs(row)
    kwargs["coupon_config"] = {"coupon_barrier": row.level("coupon_barrier"),
                               "coupon_rate": row.need("coupon_rate"),
                               "memory_coupon": row.need("memory_coupon")}
    return kwargs


def _build_range_accrual(row: _Row) -> Dict[str, Any]:
    dates = row.dates("accrual_dates", row.get("accrual_frequency") or "daily")
    return {"initial_price": row.reference, "initial_date": row.dt(row.trade),
            "exercise_date": row.dt(row.exercise), "contract_multiplier": row.need("contract_multiplier"),
            "range_config": {"upper_barrier": row.level("upper_barrier"), "lower_barrier": row.level("lower_barrier"),
                             "accrual_rate": row.need("accrual_rate"),
                             "is_rate_annualized": row.need("is_rate_annualized")},
            "observation_records": [RangeAccrualObservationRecord(observation_date=row.dt(d)) for d in dates]}


def _build_futures(row: _Row) -> Dict[str, Any]:
    return {"underlying": row.need("underlying"), "maturity_date": row.dt(row.exercise),
            "multiplier": row.need("multiplier"), "basis": row.need("basis")}


# --------------------------------------------------------------------------- the specs


def _example(**values: Any) -> Dict[str, Any]:
    base = {"rfq_ref": "", "underlying": "000852.SH", "spot": 6150.0, "rate": 0.02, "div_yield": 0.0, "vol": 0.22,
            "target_label": "price", "tenor": "1Y", "levels": "pct"}
    base.update(values)
    return base


_FREQ = FREQUENCIES
_SNOWBALL_COLUMNS = (
    Column("initial_price", "number", help="reference price (blank: spot); levels in pct mode are % of it"),
    Column("strike", "level", help="blank: the initial price"),
    Column("ko_barrier", "level", required=True, help="knock-out level"),
    Column("ko_rate", "number", required=True, help="knock-out coupon, a fraction (annualized if is_annualized)"),
    Column("ko_frequency", "choice", default="monthly", choices=_FREQ, group="schedule"),
    Column("ko_lockout", "int", default=0, help="observation periods with no knock-out", group="schedule"),
    Column("ko_dates", "dates", help="explicit knock-out dates (override the rule)", group="schedule"),
    Column("ki_barrier", "level", help="knock-in level (required unless ki_monitoring is none)"),
    Column("ki_monitoring", "choice", default="daily", choices=KI_MODES, group="schedule",
           help="daily, continuous, maturity (European knock-in) or none"),
    Column("ki_dates", "dates", help="explicit knock-in dates (override daily / maturity)", group="schedule"),
    Column("rebate_rate", "number", default=0.0, help="coupon paid at maturity when neither knocked out nor in"),
    Column("include_principal", "bool", default=True, help="the price includes the returned principal"),
    Column("is_annualized", "bool", default=True, help="coupons are annual rates"),
    _MULT,
)
_SNOWBALL_UNKNOWNS = (
    Unknown("ko_rate", "barrier_config.ko_rate", "rate", (0.0, 2.0), column="ko_rate"),
    _level_unknown("ko_barrier", "barrier_config.ko_barrier", (80.0, 200.0)),
    _level_unknown("ki_barrier", "barrier_config.ki_barrier", (20.0, 99.0), needs=_ki_needed),
    _AUTOCALL_VOL, _Q,
)
_SNOWBALL_EXAMPLE = _example(unknown="ko_rate", ko_barrier=103.0, ko_rate=0.15, ko_frequency="monthly",
                             ko_lockout=2, ki_barrier=75.0, ki_monitoring="daily", include_principal=True,
                             target_value=6050.0)

_VANILLA_COLUMNS = (_OPTION_TYPE, Column("strike", "level", required=True), _MULT)

_SPECS: Tuple[ProductSpec, ...] = (
    ProductSpec(
        "european_vanilla_option", "European", "European vanilla", _VANILLA_COLUMNS,
        (_level_unknown("strike", "strike", (20.0, 300.0)), _VOL, _Q),
        ("black_scholes_engine", "european_quad_engine", "pdeengine", "european_mcengine"),
        _example(unknown="vol", option_type="call", strike=100.0, target_value=560.0), _vanilla_kwargs),
    ProductSpec(
        "american_option", "American", "American vanilla", _VANILLA_COLUMNS,
        (_level_unknown("strike", "strike", (20.0, 300.0)), _VOL, _Q),
        ("american_option_analytical_engine", "pdeengine", "american_option_mcengine"),
        _example(unknown="vol", option_type="put", strike=100.0, target_value=520.0), _vanilla_kwargs),
    ProductSpec(
        "cash_or_nothing_digital_option", "Digital", "Cash-or-nothing digital",
        _VANILLA_COLUMNS + (Column("payout", "number", required=True, help="cash paid in the money"),),
        (Unknown("payout", "payout", "abs", (1e-9, 1e9), "payout"), _VOL, _Q),
        ("digital_option_analytical_engine", "digital_option_mcengine"),
        _example(unknown="payout", option_type="call", strike=100.0, payout=1.0, target_value=0.25),
        _build_digital),
    ProductSpec(
        "asian_option", "Asian", "Asian option",
        _VANILLA_COLUMNS + (
            Column("initial_price", "number", help="reference price (blank: spot)"),
            _choice("asian_strike_type", AsianStrikeType, "fixed"),
            _choice("averaging_type", AveragingType, "arithmetic"),
            Column("avg_frequency", "choice", default="monthly", choices=_FREQ, group="schedule"),
            Column("avg_dates", "dates", help="explicit averaging dates (override the rule)", group="schedule")),
        (_level_unknown("strike", "strike", (20.0, 300.0)), _VOL, _Q),
        ("asian_option_analytical_engine", "asian_option_mcengine"),
        _example(unknown="strike", option_type="call", strike=100.0, target_value=300.0), _build_asian,
        reference="initial_price"),
    ProductSpec(
        "barrier_option", "Barrier", "Single barrier",
        _VANILLA_COLUMNS + (
            Column("barrier", "level", required=True), _choice("barrier_type", BarrierType, "up_out"),
            Column("rebate", "number", default=0.0, help="cash rebate (absolute)"),
            Column("participation_rate", "number", default=1.0),
            Column("pay_at_hit", "bool", default=False)),
        (_level_unknown("strike", "strike", (20.0, 300.0)),
         _level_unknown("barrier", "barrier",
                        _up_or_down(lambda r: str(r.get("barrier_type") or "").startswith("up"))),
         Unknown("rebate", "rebate", "abs", (0.0, 1e9), "rebate"), _VOL, _Q),
        ("barrier_analytical_engine", "pdeengine", "barrier_option_mcengine"),
        _example(unknown="barrier", option_type="call", strike=100.0, barrier=130.0, barrier_type="up_out",
                 target_value=200.0), _build_barrier),
    ProductSpec(
        "double_barrier_option", "DoubleBarrier", "Double barrier",
        _VANILLA_COLUMNS + (
            Column("upper_barrier", "level", required=True), Column("lower_barrier", "level", required=True),
            _choice("barrier_type", DoubleBarrierType, "knock_out"),
            Column("rebate", "number", default=0.0, help="cash rebate (absolute)")),
        (_level_unknown("strike", "strike", _inside_barriers),
         _level_unknown("upper_barrier", "upper_barrier", (100.01, 300.0)),
         _level_unknown("lower_barrier", "lower_barrier", (20.0, 99.99)),
         Unknown("rebate", "rebate", "abs", (0.0, 1e9), "rebate"), _VOL, _Q),
        ("double_barrier_option_analytical_engine", "pdeengine"),
        _example(unknown="upper_barrier", option_type="call", strike=100.0, upper_barrier=130.0,
                 lower_barrier=80.0, barrier_type="knock_out", target_value=100.0), _build_double_barrier),
    ProductSpec(
        "one_touch_option", "OneTouch", "One-touch / no-touch",
        (Column("barrier", "level", required=True), _choice("barrier_direction", BarrierDirection, "up"),
         Column("touch_type", "choice", default="one_touch", choices=("one_touch", "no_touch")),
         Column("rebate", "number", default=1.0, help="cash paid on touch (absolute)"),
         Column("payment_at_hit", "bool", default=True)),
        (_level_unknown("barrier", "barrier",
                        _up_or_down(lambda r: (r.get("barrier_direction") or "up") == "up")),
         Unknown("rebate", "rebate", "abs", (0.0, 1e9), "rebate"), _VOL, _Q),
        ("one_touch_analytical_engine", "pdeengine"),
        _example(unknown="barrier", barrier=120.0, barrier_direction="up", touch_type="one_touch", rebate=1.0,
                 target_value=0.3), _build_one_touch),
    ProductSpec(
        "double_one_touch_option", "DoubleOneTouch", "Double one-touch / no-touch",
        (Column("upper_barrier", "level", required=True), Column("lower_barrier", "level", required=True),
         Column("touch_type", "choice", default="double_one_touch",
                choices=("double_one_touch", "double_no_touch")),
         Column("rebate", "number", default=1.0, help="cash paid on touch (absolute)"),
         Column("payment_at_hit", "bool", default=True)),
        (_level_unknown("upper_barrier", "upper_barrier", (100.01, 300.0)),
         _level_unknown("lower_barrier", "lower_barrier", (20.0, 99.99)),
         Unknown("rebate", "rebate", "abs", (0.0, 1e9), "rebate"), _VOL, _Q),
        ("pdeengine",),
        _example(unknown="upper_barrier", upper_barrier=130.0, lower_barrier=80.0, touch_type="double_one_touch",
                 rebate=1.0, target_value=0.5), _build_double_one_touch),
    ProductSpec(
        "snowball_option", "Snowball", "Snowball", _SNOWBALL_COLUMNS,
        _SNOWBALL_UNKNOWNS + (Unknown("initial_price", "initial_price", "spot", (0.5, 2.0), "initial_price"),),
        ("snowball_quad_engine", "pdeengine", "snowball_mcengine"),
        _SNOWBALL_EXAMPLE, _build_snowball, reference="initial_price"),
    ProductSpec(
        "knock_in_termination_snowball_option", "KITermination", "Knock-in termination snowball",
        tuple(c if c.name != "ki_monitoring" else Column(
            "ki_monitoring", "choice", default="daily", choices=("daily", "maturity"), group="schedule",
            help="daily or maturity (a knock-in ends the note)") for c in _SNOWBALL_COLUMNS),
        _SNOWBALL_UNKNOWNS[:2] + (_level_unknown("ki_barrier", "barrier_config.ki_barrier", (20.0, 99.0)),)
        + _SNOWBALL_UNKNOWNS[3:] + (Unknown("initial_price", "initial_price", "spot", (0.5, 2.0), "initial_price"),),
        ("ki_termination_snowball_quad_engine", "pdeengine", "snowball_mcengine"),
        dict(_SNOWBALL_EXAMPLE), _build_ki_termination, reference="initial_price"),
    ProductSpec(
        "knock_out_reset_snowball_option", "KOReset", "Knock-out reset snowball",
        tuple(c if c.name != "ki_monitoring" else Column(
            "ki_monitoring", "choice", default="daily", choices=("daily", "continuous", "maturity"),
            group="schedule", help="daily, continuous or maturity (daily/maturity with a reset trigger)")
            for c in _SNOWBALL_COLUMNS) + (
            Column("post_ko_barrier", "level", required=True, help="schedule-2 knock-out level"),
            Column("post_ko_rate", "number", required=True, help="schedule-2 knock-out coupon"),
            Column("post_frequency", "choice", default="monthly", choices=_FREQ, group="schedule"),
            Column("post_lockout", "int", default=0, group="schedule"),
            Column("post_dates", "dates", help="explicit schedule-2 dates", group="schedule"),
            Column("reset_trigger_barrier", "level", help="optional separate reset trigger level"),
            Column("post_trigger_rebate_rate", "number", help="optional rebate once triggered")),
        _SNOWBALL_UNKNOWNS[:2] + (_level_unknown("ki_barrier", "barrier_config.ki_barrier", (20.0, 99.0)),)
        + _SNOWBALL_UNKNOWNS[3:] + (
            Unknown("post_ko_rate", "post_barrier_config.ko_rate", "rate", (0.0, 2.0), "post_ko_rate"),
            _level_unknown("reset_trigger_barrier", "reset_trigger_barrier", _trigger_bounds,
                           needs=_trigger_needed),
            Unknown("initial_price", "initial_price", "spot", (0.5, 2.0), "initial_price")),
        ("koreset_snowball_quad_engine", "pdeengine", "snowball_mcengine"),
        dict(_SNOWBALL_EXAMPLE, post_ko_barrier=100.0, post_ko_rate=0.03), _build_ko_reset,
        reference="initial_price"),
    ProductSpec(
        "phoenix_option", "Phoenix", "Phoenix",
        _SNOWBALL_COLUMNS + (
            Column("coupon_barrier", "level", required=True), Column("coupon_rate", "number", required=True,
                                                                     help="coupon per observation, a fraction"),
            Column("memory_coupon", "bool", default=True)),
        _SNOWBALL_UNKNOWNS + (
            Unknown("coupon_rate", "coupon_config.coupon_rate", "rate", (0.0, 1.0), "coupon_rate"),
            _level_unknown("coupon_barrier", "coupon_config.coupon_barrier", (20.0, 120.0)),
            Unknown("initial_price", "initial_price", "spot", (0.5, 2.0), "initial_price")),
        ("phoenix_quad_engine", "pdeengine", "phoenix_mcengine"),
        dict(_SNOWBALL_EXAMPLE, unknown="coupon_rate", ko_rate=0.0, coupon_barrier=80.0, coupon_rate=0.01,
             target_value=6100.0), _build_phoenix, reference="initial_price"),
    ProductSpec(
        "range_accrual_option", "RangeAccrual", "Range accrual",
        (Column("initial_price", "number", help="reference price (blank: spot)"),
         Column("upper_barrier", "level", required=True), Column("lower_barrier", "level", required=True),
         Column("accrual_rate", "number", required=True, help="accrual rate, a fraction"),
         Column("is_rate_annualized", "bool", default=False),
         Column("accrual_frequency", "choice", default="daily", choices=_FREQ, group="schedule"),
         Column("accrual_dates", "dates", help="explicit accrual dates", group="schedule"), _MULT),
        (Unknown("accrual_rate", "range_config.accrual_rate", "rate", (0.0, 2.0), "accrual_rate"),
         _level_unknown("upper_barrier", "range_config.upper_barrier", (100.01, 300.0)),
         _level_unknown("lower_barrier", "range_config.lower_barrier", (20.0, 99.99)),
         Unknown("initial_price", "initial_price", "spot", (0.5, 2.0), "initial_price"), _VOL, _Q),
        ("range_accrual_analytical_engine", "range_accrual_mcengine"),
        _example(unknown="accrual_rate", upper_barrier=110.0, lower_barrier=90.0, accrual_rate=0.05,
                 div_yield=0.02, target_value=200.0), _build_range_accrual, reference="initial_price"),
    ProductSpec(
        "futures", "Futures", "Index futures",
        (Column("multiplier", "number", default=1.0, help="index points to cash"),
         Column("basis", "number", default=0.0, help="basis in index points (absolute)")),
        (Unknown("basis", "basis", "spot", (-0.5, 0.5), "basis"), _Q),
        ("delta_one_engine",),
        {k: v for k, v in _example(unknown="q", tenor="3M", target_value=6170.0, vol=None).items()
         if k != "levels"}, _build_futures, dated=False),
)


_AUTOCALLABLES = ("snowball_option", "knock_in_termination_snowball_option", "knock_out_reset_snowball_option",
                  "phoenix_option")


def _with_common(spec: ProductSpec) -> ProductSpec:
    """``spec`` with the columns every sheet shares, and its cash legs (a future takes none)."""
    if spec.product_type in _AUTOCALLABLES:
        spec = _with_legs(spec, _note_leg_columns(spec.product_type != "knock_in_termination_snowball_option"))
    elif spec.product_type != "futures":
        spec = _with_legs(spec, _OPTION_LEGS)
    names = tuple(u.name for u in spec.unknowns)
    common: List[Column] = []
    for column in COMMON_COLUMNS:
        if column.name == "unknown":
            column = Column("unknown", "choice", required=True, choices=names, group="solve",
                            help="the field to solve for")
        elif column.name == "engine":
            # suggestions only: any registered engine name is accepted (no wrong-engine refusal)
            column = Column("engine", "text", choices=spec.engines, group="engine",
                            help=f"blank: {spec.engines[0]}; any registered engine name")
        elif column.name == "vol" and spec.product_type != "futures":
            column = Column("vol", "number", required=True, help=column.help, group="market")
        common.append(column)
    head = (_LEVELS,) if spec.product_type != "futures" else ()
    dates = _DATES if spec.dated else _MATURITY_ONLY
    columns = tuple(common) + _SIZE + head + dates + spec.columns
    seen = set()
    for column in columns:
        if column.name in seen:
            raise ValidationError(f"{spec.product_type}: column {column.name} twice")
        seen.add(column.name)
    return ProductSpec(spec.product_type, spec.sheet, spec.title, columns, spec.unknowns, spec.engines, spec.example,
                       spec.build, spec.reference, spec.dated, spec.help)


PRODUCT_SPECS: Dict[str, ProductSpec] = {s.product_type: _with_common(s) for s in _SPECS}


def product_spec(product_type: str) -> ProductSpec:
    """The spec of ``product_type`` (its canonical key or its sheet name, any case).

    Raises:
        RowError: no such product.
    """
    key = str(product_type or "").strip().lower()
    for spec in PRODUCT_SPECS.values():
        if key in (spec.product_type, spec.sheet.lower()):
            return spec
    raise RowError(None, f"unsupported product {product_type!r}; one of {', '.join(PRODUCT_SPECS)}")


def catalog_json() -> Dict[str, Any]:
    """Every product spec as plain data, in sheet order."""
    return {"products": [spec.to_json() for spec in PRODUCT_SPECS.values()], "levels": list(LEVEL_MODES),
            "outputs": list(OUTPUT_COLUMNS)}


# --------------------------------------------------------------------------- row -> request


@dataclass(frozen=True)
class RowRequest:
    """A row ready to solve: the request, where its spot came from, the typed inputs, and how to read the solved
    value back in the row's units (``solved_value = solved_abs / unknown_scale``). ``quantity`` is signed; ``notional``
    is the trade's, unsigned (None when the initial price is the unknown)."""

    request: RFQRequest
    spot_source: str
    inputs: Dict[str, Any]
    unknown_scale: float = 1.0
    unknown_unit: str = "abs"
    spot: float = 0.0
    valuation_date: Optional[date] = None
    extras: Dict[str, Any] = field(default_factory=dict)
    quantity: float = 1.0
    notional: Optional[float] = None
    target_basis: RFQTargetBasis = RFQTargetBasis.TRADE_VALUE


def _jsonable(value: Any) -> Any:
    if isinstance(value, (date, datetime)):
        return value.isoformat()
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, dict):
        return {k: _jsonable(v) for k, v in value.items()}
    return value


def _read_bounds(row: _Row, raw: Mapping[str, Any]) -> Tuple[float, float, Optional[float]]:
    """``(lower, upper, guess)`` of the row's unknown, in its units; fills the unknown's own blank cell with a
    placeholder (the guess, else the middle of the bounds) so that the trade can be built."""
    unknown, parsed = row.unknown, row.values
    assert unknown is not None
    # percent text is percent points for a pct-mode level
    points = unknown.scale == "level" and row.pct
    absolute = (unknown.scale in ("abs", "spot") or (unknown.scale == "level" and not row.pct)
                or (unknown.scale == "amount" and not row.legs_on_notional))
    typed: Dict[str, Optional[float]] = {}
    for name in ("lower", "upper", "guess"):
        value = raw.get(name)
        if absolute and name in row.percent_text:
            raise RowError(name, f"{unknown.name} is a price or cash in this row, got a percentage")
        typed[name] = None if _blank(value) else _number(name, value, percent_points=points)
    lower_u, upper_u = unknown.default_bounds(row)
    lower = typed["lower"] if typed["lower"] is not None else lower_u
    upper = typed["upper"] if typed["upper"] is not None else upper_u
    guess = typed["guess"]
    if not lower < upper:
        raise RowError("lower", f"must be below upper ({lower!r} >= {upper!r})")
    if guess is not None and not lower <= guess <= upper:
        raise RowError("guess", f"must lie in [{lower}, {upper}], got {guess!r}")
    if unknown.column is not None and parsed.get(unknown.column) is None:
        parsed[unknown.column] = guess if guess is not None else 0.5 * (lower + upper)
        if unknown.name == "initial_price":
            row.reference = parsed["initial_price"]
    return lower, upper, guess


def _unknown_unit(row: _Row) -> Tuple[float, str]:
    """``(scale, unit)``: the solved field over ``scale`` reads in ``unit``, as the trader types it."""
    unknown = row.unknown
    assert unknown is not None
    if unknown.scale == "level":
        return row.level_factor, f"% of {row.spec.reference}" if row.pct else "abs"
    if unknown.scale == "amount":
        # legs book an amount in cash
        return (row.trade_notional, "fraction of notional") if row.legs_on_notional else (1.0, "abs")
    return 1.0, "fraction" if unknown.scale == "rate" else "abs"


def _row_quantity(row: _Row, unit_notional: float) -> float:
    """The signed units of product: ``quantity``, or ``notional`` over one unit's notional; negative on a sale."""
    quantity, notional = row.get("quantity"), row.get("notional")
    if quantity is not None and notional is not None:
        raise RowError("notional", "give a quantity or a notional, not both")
    for name, value in (("quantity", quantity), ("notional", notional)):
        if name in row.percent_text:
            raise RowError(name, "is a number of units, got a percentage" if name == "quantity" else
                           "is cash, got a percentage")
        if value is not None and not is_positive(value, tol=0.0):
            raise RowError(name, f"must be positive, got {value:g}: side says who is long")
    if notional is not None:
        if not is_positive(unit_notional):
            raise RowError("notional", f"one unit has no notional ({unit_notional:g}); give a quantity")
        quantity = notional / unit_notional
    size = 1.0 if quantity is None else float(quantity)
    return -size if row.get("side") == "sell" else size


def _refuse_a_moving_notional(row: _Row) -> None:
    """The notional is a multiple of the initial price: while that is solved for, nothing may be sized on it."""
    if row.get("notional") is not None:
        raise RowError("notional", "moves with the initial_price being solved: give a quantity")
    for name in ("margin_rate", "backend_interest"):
        if row.get(name) is not None:
            raise RowError(name, "is interest on the notional, which moves with the initial_price being solved")
    if row.legs_on_notional and any(c.amount and row.get(c.name) is not None for c in row.spec.columns):
        raise RowError("leg_amounts", "fractions of the notional move with the initial_price being solved: type "
                                      "cash amounts with leg_amounts=abs")


def row_to_request(product_type: str, values: Mapping[str, Any], *,
                   spot_lookup: Optional[Callable[[str], Optional[float]]] = None,
                   today: Optional[date] = None) -> RowRequest:
    """One row -> a term-sheet ``RFQRequest``.

    Args:
        product_type: a ``PRODUCT_SPECS`` key or sheet name.
        values: column name -> cell value. Blank cells (None, '') take the column's default. Output columns are
            ignored; any other unknown column is an error.
        spot_lookup: called with the underlying when ``spot`` is blank; returns a price or None, or raises
            ``RowError`` (e.g. for a simulated feed).
        today: the valuation date when ``valuation_date`` is blank (default: the system date).

    Raises:
        RowError: a bad or missing cell (``column`` names it), or a row that cannot make a product.
    """
    spec = product_spec(product_type)
    names = {c.name for c in spec.columns}
    raw: Dict[str, Any] = {}
    for key, value in values.items():
        name = str(key).strip().lower()
        if name in OUTPUT_COLUMNS:
            continue
        if name not in names:
            raise RowError(name, f"is not a column of {spec.sheet}")
        raw[name] = value
    parsed: Dict[str, Any] = {}
    for column in spec.columns:
        value = raw.get(column.name)
        parsed[column.name] = column.default if _blank(value) else _parse(column, value)
    row = _Row(spec, parsed)
    row.given = frozenset(name for name, value in raw.items() if not _blank(value))
    row.percent_text = frozenset(name for name, value in raw.items() if isinstance(value, str) and "%" in value)
    unknown = spec.unknown(parsed["unknown"]) if parsed.get("unknown") else None
    for column in spec.columns:
        if column.required and parsed[column.name] is None and not (unknown and unknown.column == column.name):
            raise RowError(column.name, "is required")
    assert unknown is not None
    row.unknown = unknown
    if "target_value" in row.percent_text and parsed["target_basis"] != RFQTargetBasis.NOTIONAL_FRACTION.value:
        raise RowError("target_value", f"is cash when target_basis is {parsed['target_basis']}, got a percentage: set "
                                       "target_basis to notional for a share of the notional")
    if unknown.needs is not None:
        reason = unknown.needs(row)
        if reason:
            raise RowError("unknown", f"cannot solve {unknown.name}: {reason}")

    valuation = parsed["valuation_date"] or today or date.today()
    underlying = parsed["underlying"]
    if parsed["spot"] is not None:
        spot, spot_source = parsed["spot"], "typed"
    else:
        found = spot_lookup(underlying) if spot_lookup is not None else None
        if found is None:
            raise RowError("spot", f"no spot: type one or feed {underlying}")
        spot, spot_source = float(found), "feed"
    if not spot > 0.0:
        raise RowError("spot", f"must be positive, got {spot!r}")
    row.spot = spot
    row.pct = parsed.get("levels", "abs") == "pct"

    for column in spec.columns:             # "103%" is percent text: only a pct-mode level may hold it
        value = raw.get(column.name)
        if column.kind == "level" and not row.pct and isinstance(value, str) and "%" in value:
            raise RowError(column.name, f"is a price in levels=abs mode, got percent text {value!r}")

    if unknown.name == "initial_price":
        # the levels must not move with a placeholder initial price: solve it only against absolute levels
        if row.pct:
            raise RowError("unknown", "initial_price can only be solved with levels=abs (percent levels are "
                                      "percents of it)")
        if "strike" in names and parsed.get("strike") is None:
            raise RowError("strike", "type the strike when solving initial_price (blank means the initial price)")
        _refuse_a_moving_notional(row)
    if spec.reference == "initial_price" and parsed.get("initial_price") is None and unknown.name != "initial_price":
        parsed["initial_price"] = spot
    row.reference = parsed["initial_price"] if spec.reference == "initial_price" and parsed["initial_price"] \
        else spot

    leg_unknown = is_leg_path(unknown.field_path)
    if not leg_unknown:                     # a leg's bounds and placeholder may need the trade's notional: below
        lower, upper, guess = _read_bounds(row, raw)

    if spec.dated:
        trade = parsed["trade_date"] or valuation
        if trade < valuation:
            raise RowError("trade_date", f"seasoned trades are out of scope: trade_date {trade} is before the "
                                         f"valuation date {valuation}")
    else:
        trade = valuation
    row.calendar = trading_calendar(parsed["calendar"])
    try:
        if parsed["maturity_date"] is not None:
            exercise = row.calendar.roll(parsed["maturity_date"])
        elif parsed["tenor"] is not None:
            exercise = add_tenor(trade, parsed["tenor"], row.calendar)
        else:
            raise RowError("tenor", "give a tenor or a maturity_date")
    except RowError:
        raise
    except ValidationError as exc:
        raise RowError("calendar", str(exc)) from None
    if exercise <= trade:
        raise RowError("maturity_date", f"the exercise date {exercise} must be after the trade date {trade}")
    row.trade, row.exercise = trade, exercise

    try:
        product_kwargs = spec.build(row)
    except RowError:
        raise
    except (ValidationError, KeyError, ValueError, TypeError) as exc:
        raise RowError(None, f"cannot build the {spec.title}: {exc}") from None

    engine_name = parsed["engine"] or spec.default_engine
    market = {"valuation_date": datetime(valuation.year, valuation.month, valuation.day), "rate": parsed["rate"],
              "spot": spot, "asset_name": underlying, "dividend_yield": parsed["div_yield"]}
    if parsed.get("vol") is not None:
        market["volatility"] = parsed["vol"]
    engine_spec = RFQEngineSpec(engine_name=engine_name, params_kwargs=dict(parsed["engine_params"] or {}))
    termsheet = RFQTermsheetInput(product_type=spec.product_type, product_kwargs=product_kwargs,
                                  market_kwargs=market, engine_spec=engine_spec)
    try:
        engine = build_engine_from_termsheet(termsheet)
    except (ValidationError, TypeError, ValueError) as exc:
        column = "engine_params" if parsed["engine_params"] else "engine"
        raise RowError(column, str(exc)) from None
    try:
        product = build_product_from_termsheet(termsheet)
    except (ValidationError, TypeError, ValueError) as exc:
        raise RowError(None, f"invalid {spec.title}: {exc}") from None

    env = build_pricing_env_from_market_kwargs(market)
    unit_notional = EquityPosition(product=product, quantity=1.0, entry_price=0.0, underlying=underlying, engine=engine,
                                   entry_timestamp=env.valuation_date).get_actual_notional(env)
    quantity = _row_quantity(row, unit_notional)
    row.trade_notional = abs(quantity) * unit_notional
    if leg_unknown:
        lower, upper, guess = _read_bounds(row, raw)
        if is_negative(lower, tol=0.0):
            raise RowError("lower", f"must not be negative, got {lower:g}: the direction cell carries the sign")
    legs = _RowLegs(row, product, env).build()
    termsheet = replace(termsheet, quantity=quantity, cash_legs=legs)
    scale, unit = _unknown_unit(row)

    try:
        unknown_spec = RFQUnknownSpec(field_path=unknown.field_path, lower_bound=lower * scale,
                                      upper_bound=upper * scale,
                                      initial_guess=None if guess is None else guess * scale,
                                      display_label=unknown.name)
    except ValidationError as exc:
        raise RowError("lower", str(exc)) from None
    request = RFQRequest(input_mode=RFQInputMode.TERMSHEET, unknown=unknown_spec,
                         target=RFQTarget(label=RFQTargetLabel(parsed["target_label"]),
                                          value=parsed["target_value"], basis=RFQTargetBasis(parsed["target_basis"])),
                         termsheet_input=termsheet, metadata={"rfq_ref": parsed.get("rfq_ref") or ""})
    inputs = {k: _jsonable(v) for k, v in raw.items() if not _blank(v)}
    return RowRequest(request=request, spot_source=spot_source, inputs=inputs, unknown_scale=scale,
                      unknown_unit=unit, spot=spot, valuation_date=valuation, quantity=quantity,
                      notional=None if unknown.name == "initial_price" else row.trade_notional,
                      target_basis=request.target.basis)


def quote_outputs(row: RowRequest, quote: RFQQuote) -> Dict[str, Any]:
    """A solved row's output cells (``OUTPUT_COLUMNS``). ``leg_values`` is text: ``premium=-123; margin=45.6``."""
    legs = quote.leg_values
    return {
        "status": "solved",
        "solved_value": quote.solved_value / (row.unknown_scale or 1.0),
        "solved_abs": quote.solved_value,
        "achieved_price": quote.achieved_price,
        "residual": quote.residual,
        "quote_id": quote.quote_id,
        "quoted_at": quote.quoted_at.isoformat(),
        "trade_value": quote.trade_value,
        "product_value": quote.product_value,
        "legs_value": None if legs is None else float(sum(leg.value for leg in legs)),
        "leg_values": None if legs is None else "; ".join(f"{leg.name}={leg.value:.10g}" for leg in legs),
        "error": None,
    }
