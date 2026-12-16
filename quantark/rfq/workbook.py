"""The RFQ xlsx workbook: a template to fill, a reader, and a results writer.

One sheet per product (``ProductSpec.sheet``), one RFQ per row, header in row 1 (spec columns then output
columns). ``read_workbook`` turns the filled sheets into ``WorkbookRow`` records that ``catalog.row_to_request``
parses; a bad cell is the parser's error, so the reader passes raw cell values through. ``fill_results`` writes the
solve outputs back into the trader's own workbook; ``build_results_workbook`` builds a fresh one for form records.

openpyxl is imported lazily inside the functions.
"""
from __future__ import annotations

import io
import re
import zipfile
from dataclasses import dataclass
from datetime import date, datetime, time
from decimal import Decimal
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from quantark.rfq.catalog import OUTPUT_COLUMNS, PRODUCT_SPECS, ProductSpec
from quantark.util.exceptions import ValidationError

__all__ = ["WorkbookRow", "build_results_workbook", "build_template", "fill_results", "read_workbook"]

MAX_UNCOMPRESSED_BYTES = 64 * 1024 * 1024
TEMPLATE_ROWS = 500
#: a sheet whose used range runs past this row or column is refused before its cells are read (a stray cell far
#: away would otherwise make the reader walk a huge rectangle)
MAX_SHEET_ROWS = 20_000
MAX_SHEET_COLUMNS = 512
_FORMAT_LITERAL = re.compile(r'"[^"]*"|\\.')
_BOOL_CHOICES = ("yes", "no", "true", "false")
_LISTS_SHEET = "_lists"
#: besides leg amounts: columns that are not always fractions, so the parser must see that a cell shows a percentage
_UNIT_BY_ROW = frozenset({"quantity", "notional", "target_value", "lower", "upper", "guess"})

_README = (
    "QuantArk RFQ workbook",
    "",
    "One RFQ per row. Pick the sheet of the product, fill a row, upload the file on the RFQ screen.",
    "Row 2 of every sheet is an example; overwrite or delete it. Grey headers are outputs: leave them empty.",
    "",
    "Levels: the 'levels' column is pct (default) or abs. In pct mode every level column (strike, barriers, "
    "triggers) is in % of initial_price (or spot when the product has no initial price): 103, \"103%\" or a "
    "%-formatted cell all mean 103%. In abs mode levels are prices.",
    "Rates (ko_rate, coupon_rate, r, q, vol, ...) are fractions: 0.15 or 15%.",
    "Blank spot: the live price of the underlying. Blank trade_date: the valuation date (new trades only).",
    "Maturity: give a tenor (6M, 1Y, 2Y) or a maturity_date.",
    "Schedules come from the rule columns; an explicit date list overrides them (ISO dates separated by ; or ,).",
    "Calendar: rule dates and the maturity roll to the exchange's next open day (default china_sse, the Shanghai "
    "Stock Exchange; its holidays are known 2019-2030; for a later maturity set calendar to none, weekends only). "
    "Explicit dates are used as given.",
    "Blank engine: the desk default engine. Any registered engine name may be typed.",
    "",
    "Size: side says whether the holder buys (default) or sells the product. Give a quantity, or a notional in cash; "
    "blank: 1 unit. The notional of a unit is initial_price (else spot) x multiplier.",
    "Target: target_value is read in target_basis. trade (default): the holder's value of the whole trade in cash, "
    "legs included. unit: the same per unit of product. notional: as a fraction of the notional (0.5%). For 1 unit "
    "without legs, trade is the engine's raw price (it includes the contract multiplier).",
    "",
    "Cash legs (premium, margin interest, backend premium and interest, rebate, minimum return, an amount on an event) "
    "are booked by filling their column; leave a leg blank to leave it out. Every leg needs its _dir cell: pay or "
    "receive, as the holder sees it. The number itself is never negative, and side does not change it.",
    "leg_amounts is notional (default: premium and the other amounts are fractions of the whole trade's notional, "
    "0.02 or 2%) or abs (cash for the whole trade). margin_rate, margin_base and backend_interest are always "
    "fractions. Interest counts calendar days over 365 from the trade date and stops when the note ends.",
    "An amount on event_trigger ki of a KO-reset with a reset_trigger_barrier needs a Monte Carlo engine.",
    "A leg can be what you solve for: set unknown to its column, fill its _dir cell and leave the number blank.",
    "",
    "Output columns: status (queued, solving, solved, failed), solved_value (as typed), solved_abs (a price level or a "
    "leg amount in cash), "
    "achieved_price and residual (in target_basis), quote_id, quoted_at, trade_value (product_value + legs_value, in "
    "cash, for the holder), leg_values (one by one), error.",
)


@dataclass(frozen=True)
class WorkbookRow:
    """One RFQ row read from a workbook.

    ``columns`` maps column name to its column letter, so ``cell`` can name the cell of a bad value.
    """

    sheet: str
    row: int
    product_type: str
    values: Dict[str, Any]
    columns: Dict[str, str]

    def cell(self, column_name: str) -> str:
        """A1 reference of a column's cell in this row, e.g. ``Snowball!H7`` (``Snowball!7`` if absent)."""
        letter = self.columns.get(column_name)
        return f"{self.sheet}!{letter}{self.row}" if letter else f"{self.sheet}!{self.row}"


# --------------------------------------------------------------------------- helpers


def _check_zip(data: bytes) -> None:
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as zf:
            total = sum(info.file_size for info in zf.infolist())
    except (zipfile.BadZipFile, ValueError, OSError) as exc:
        raise ValidationError("not an xlsx workbook (not a valid zip archive)") from exc
    if total > MAX_UNCOMPRESSED_BYTES:
        raise ValidationError(f"workbook too large: {total} bytes uncompressed exceeds "
                              f"{MAX_UNCOMPRESSED_BYTES // (1024 * 1024)} MiB")


def _load(data: bytes, *, data_only: bool):
    from openpyxl import load_workbook

    _check_zip(data)
    try:
        return load_workbook(io.BytesIO(data), data_only=data_only)
    except ValidationError:
        raise
    except Exception as exc:  # openpyxl raises many types on a corrupt package
        raise ValidationError(f"cannot read workbook: {exc}") from exc


def _has_formulas(data: bytes) -> bool:
    """Whether any worksheet of the package holds a formula (an ``<f>`` element)."""
    with zipfile.ZipFile(io.BytesIO(data)) as zf:
        for name in zf.namelist():
            if name.startswith("xl/worksheets/") and name.endswith(".xml"):
                if re.search(rb"<(?:\w+:)?f[ >/]", zf.read(name)):
                    return True
    return False


def _dump(wb: Any) -> bytes:
    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()


def _cell_value(value: Any) -> Any:
    """A value openpyxl can store: ISO text for datetimes with a timezone, nothing for NaN."""
    if isinstance(value, datetime) and value.tzinfo is not None:
        return value.isoformat()
    if isinstance(value, float) and value != value:
        return None
    return value


def _styles():
    from openpyxl.styles import Alignment, Font, PatternFill

    return {
        "bold": Font(bold=True),
        "plain": Font(bold=False),
        "out_fill": PatternFill("solid", fgColor="D9D9D9"),
        "in_fill": PatternFill("solid", fgColor="F2F2F2"),
        "wrap": Alignment(wrap_text=True, vertical="top"),
    }


def _add_readme(wb: Any) -> None:
    ws = wb.active
    ws.title = "README"
    styles = _styles()
    for i, line in enumerate(_README, start=1):
        cell = ws.cell(i, 1, line)
        cell.alignment = styles["wrap"]
        if i == 1:
            cell.font = styles["bold"]
    ws.column_dimensions["A"].width = 110


def _width(column_name: str, kind: str) -> int:
    if kind in ("dates", "kv"):
        return 28
    if kind == "date":
        return 13
    return max(10, min(24, len(column_name) + 3))


class _Lists:
    """The hidden ``_lists`` sheet: one column per distinct dropdown list."""

    def __init__(self, wb: Any) -> None:
        self.ws = wb.create_sheet(_LISTS_SHEET)
        self.ws.sheet_state = "hidden"
        self._refs: Dict[Tuple[str, ...], str] = {}

    def ref(self, items: Sequence[str]) -> str:
        key = tuple(items)
        if key not in self._refs:
            from openpyxl.utils import get_column_letter

            idx = len(self._refs) + 1
            letter = get_column_letter(idx)
            for i, item in enumerate(key, start=1):
                self.ws.cell(i, idx, item)
            self._refs[key] = f"{_LISTS_SHEET}!${letter}$1:${letter}${len(key)}"
        return self._refs[key]


def _write_header(ws: Any, spec: ProductSpec, lists: _Lists) -> None:
    from openpyxl.comments import Comment
    from openpyxl.utils import get_column_letter
    from openpyxl.worksheet.datavalidation import DataValidation

    styles = _styles()
    for idx, col in enumerate(spec.columns, start=1):
        cell = ws.cell(1, idx, col.name)
        cell.font = styles["bold"] if col.required else styles["plain"]
        cell.fill = styles["in_fill"]
        note = col.help or col.name
        if col.default is not None:
            note += f" (default: {col.default})"
        cell.comment = Comment(note, "QuantArk")
        ws.column_dimensions[get_column_letter(idx)].width = _width(col.name, col.kind)
        letter = get_column_letter(idx)
        items = None
        if col.kind in ("choice", "text") and col.choices:
            items = col.choices
        elif col.kind == "bool":
            items = _BOOL_CHOICES
        if items:
            dv = DataValidation(type="list", formula1="=" + lists.ref(items), allow_blank=True)
            if col.name == "engine" or col.kind == "text":  # suggestions only: any registered engine name is allowed
                dv.showErrorMessage = False
                dv.errorStyle = "information"
            else:
                dv.showErrorMessage = True
            dv.add(f"{letter}2:{letter}{TEMPLATE_ROWS + 1}")
            ws.add_data_validation(dv)
    for offset, name in enumerate(OUTPUT_COLUMNS, start=len(spec.columns) + 1):
        cell = ws.cell(1, offset, name)
        cell.fill = styles["out_fill"]
        ws.column_dimensions[get_column_letter(offset)].width = 16 if name != "error" else 40
    ws.freeze_panes = "A2"


def _spec_for_sheet(title: str) -> Tuple[str, ProductSpec] | None:
    wanted = title.strip().lower()
    for key, spec in PRODUCT_SPECS.items():
        if spec.sheet.lower() == wanted:
            return key, spec
    return None


# --------------------------------------------------------------------------- public API


def build_template(*, valuation_date: Optional[date] = None) -> bytes:
    """The blank workbook: README, then one sheet per product with headers, comments, dropdowns, an example.

    Args:
        valuation_date: written into every example row (default: left blank, so a row is valued on the day it is
            read). Pin it for a check that must give the same schedules on any day.
    """
    from openpyxl import Workbook
    from openpyxl.utils import get_column_letter

    wb = Workbook()
    _add_readme(wb)
    lists = _Lists(wb)
    for spec in PRODUCT_SPECS.values():
        ws = wb.create_sheet(spec.sheet)
        _write_header(ws, spec, lists)
        for idx, col in enumerate(spec.columns, start=1):
            if col.name in spec.example:
                ws.cell(2, idx, _cell_value(spec.example[col.name]))
            elif col.name == "valuation_date" and valuation_date is not None:
                ws.cell(2, idx, valuation_date.isoformat())
    wb.move_sheet(_LISTS_SHEET, offset=len(wb.sheetnames))
    return _dump(wb)


def _is_percent_format(number_format: Any) -> bool:
    """A number format that shows the value x100 with a % sign (a quoted or escaped literal % does not)."""
    return "%" in _FORMAT_LITERAL.sub("", str(number_format or ""))


def read_workbook(data: bytes, *, max_rows: int = 500) -> List[WorkbookRow]:
    """Read every RFQ row of a filled workbook.

    Sheets are matched to products by title (case-insensitive); others are ignored. Output columns and unknown
    headers are ignored; fully blank rows are skipped. A %-formatted number in a ``level`` column is read in
    percent points (x100). Where the row decides the unit (leg amounts, the size, the target, the bounds) it is read as
    percent text, so that the parser can refuse it as cash.

    Raises:
        ValidationError: not an xlsx, too large, more than ``max_rows`` RFQ rows, a sheet used far past its rows,
            or a formula with no saved value (a workbook written by a program and never saved in Excel).
    """
    from openpyxl.utils import get_column_letter

    wb = _load(data, data_only=True)
    formulas = None                                   # the same workbook with formulas, loaded only when needed
    has_formulas = _has_formulas(data)
    out: List[WorkbookRow] = []
    for ws in wb.worksheets:
        match = _spec_for_sheet(ws.title)
        if match is None:
            continue
        if ws.max_row > MAX_SHEET_ROWS or ws.max_column > MAX_SHEET_COLUMNS:
            raise ValidationError(f"sheet {ws.title} is used down to row {ws.max_row}, column {ws.max_column} "
                                  f"(limit {MAX_SHEET_ROWS} rows, {MAX_SHEET_COLUMNS} columns): clear stray cells")
        key, spec = match
        kinds = {c.name: c.kind for c in spec.columns}
        as_text = {c.name for c in spec.columns if c.amount} | _UNIT_BY_ROW
        headers: Dict[int, str] = {}
        letters: Dict[str, str] = {}
        for cell in ws[1]:
            if not isinstance(cell.value, str):
                continue
            name = cell.value.strip().lower()
            if name in kinds and name not in letters:
                headers[cell.column] = name
                letters[name] = get_column_letter(cell.column)
        for cells in ws.iter_rows(min_row=2):
            values: Dict[str, Any] = {}
            row_no = cells[0].row if cells else 0
            for cell in cells:
                name = headers.get(cell.column)
                if name is None:
                    continue
                value = cell.value
                if value is None:
                    if not has_formulas:
                        continue
                    if formulas is None:
                        formulas = _load(data, data_only=False)
                    source = formulas[ws.title].cell(cell.row, cell.column).value
                    if isinstance(source, str) and source.startswith("="):
                        raise ValidationError(f"{ws.title}!{get_column_letter(cell.column)}{cell.row}: the formula "
                                              f"{source[:60]} has no saved value; open and save the workbook in "
                                              f"Excel, or type the value")
                    continue
                if isinstance(value, str) and not value.strip():
                    continue
                if ((kinds[name] == "level" or name in as_text) and isinstance(value, (int, float))
                        and not isinstance(value, bool) and _is_percent_format(cell.number_format)):
                    # decimal, so that the text reads back as exactly the number in the cell
                    value = f"{Decimal(repr(value)) * 100:f}%" if name in as_text else value * 100.0
                values[name] = value
            if not values:
                continue
            if len(out) >= max_rows:
                raise ValidationError(f"workbook has more than {max_rows} RFQ rows (limit {max_rows})")
            out.append(WorkbookRow(ws.title, row_no, key, values, dict(letters)))
    return out


def fill_results(data: bytes, results: Mapping[Tuple[str, int], Mapping[str, Any]]) -> bytes:
    """Write solve outputs into the output columns of the trader's own workbook.

    Args:
        data: the uploaded workbook (formatting, comments and extra columns are kept).
        results: ``(sheet, row) -> {output column: value}``; a missing output header is appended to row 1.
    """
    from openpyxl.utils import get_column_letter

    wb = _load(data, data_only=False)
    styles = _styles()
    by_title = {ws.title.lower(): ws for ws in wb.worksheets}
    heads: Dict[str, Dict[str, int]] = {}
    for (sheet, row), outputs in results.items():
        ws = by_title.get(str(sheet).lower())
        if ws is None:
            continue
        head = heads.get(ws.title)
        if head is None:
            head = {}
            for cell in ws[1]:
                if isinstance(cell.value, str) and cell.value.strip():
                    head.setdefault(cell.value.strip().lower(), cell.column)
            heads[ws.title] = head
        for name, value in outputs.items():
            if name not in OUTPUT_COLUMNS:
                continue
            if name not in head:
                col = max([ws.max_column] + list(head.values())) + 1
                while ws.cell(1, col).value is not None:
                    col += 1
                header = ws.cell(1, col, name)
                header.fill = styles["out_fill"]
                ws.column_dimensions[get_column_letter(col)].width = 16
                head[name] = col
            if isinstance(value, (datetime, date, time)):
                value = value.isoformat()
            ws.cell(row, head[name]).value = _cell_value(value)
    return _dump(wb)


def build_results_workbook(rows: Sequence[Tuple[str, Mapping[str, Any], Mapping[str, Any]]]) -> bytes:
    """A fresh workbook for form records: ``(product_type, input values, output values)`` per record."""
    from openpyxl import Workbook

    wb = Workbook()
    _add_readme(wb)
    lists = _Lists(wb)
    sheets: Dict[str, Any] = {}
    for product_type, inputs, outputs in rows:
        spec = PRODUCT_SPECS[product_type]
        ws = sheets.get(product_type)
        if ws is None:
            ws = wb.create_sheet(spec.sheet)
            _write_header(ws, spec, lists)
            sheets[product_type] = ws
        r = ws.max_row + 1
        for idx, col in enumerate(spec.columns, start=1):
            if col.name in inputs:
                ws.cell(r, idx, _cell_value(inputs[col.name]))
        for idx, name in enumerate(OUTPUT_COLUMNS, start=len(spec.columns) + 1):
            value = outputs.get(name)
            if isinstance(value, (datetime, date, time)):
                value = value.isoformat()
            ws.cell(r, idx, _cell_value(value))
    wb.move_sheet(_LISTS_SHEET, offset=len(wb.sheetnames))
    return _dump(wb)
