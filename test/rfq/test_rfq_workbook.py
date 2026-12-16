"""Tests for the RFQ workbook: template, reader, results writer (spec 2026-12-14 AC1, AC4)."""
from __future__ import annotations

import io
import zipfile
from datetime import date, datetime

import pytest

from quantark.rfq import RFQService
from quantark.rfq.catalog import OUTPUT_COLUMNS, PRODUCT_SPECS, RowError, quote_outputs, row_to_request
from quantark.rfq.schedule import as_date
from quantark.rfq.workbook import (
    WorkbookRow,
    build_results_workbook,
    build_template,
    fill_results,
    read_workbook,
)
from quantark.util.exceptions import ValidationError

TODAY = date(2026, 12, 14)


def _load(data: bytes):
    from openpyxl import load_workbook

    return load_workbook(io.BytesIO(data))


def _save(wb) -> bytes:
    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()


def _snowball_col(name: str) -> int:
    spec = PRODUCT_SPECS["snowball_option"]
    return [c.name for c in spec.columns].index(name) + 1


def test_template_layout():
    wb = _load(build_template())
    specs = list(PRODUCT_SPECS.values())
    assert wb.sheetnames[0] == "README"
    assert wb.sheetnames[1:1 + len(specs)] == [s.sheet for s in specs]
    assert len(specs) == 14
    for spec in specs:
        ws = wb[spec.sheet]
        expected = [c.name for c in spec.columns] + list(OUTPUT_COLUMNS)
        assert [c.value for c in ws[1]][:len(expected)] == expected
        for col in spec.columns:
            if spec.example.get(col.name) not in (None, ""):
                idx = expected.index(col.name) + 1
                assert ws.cell(2, idx).value is not None
        assert ws.freeze_panes == "A2"
    assert wb["_lists"].sheet_state == "hidden"


def test_template_dropdowns():
    wb = _load(build_template())
    spec = PRODUCT_SPECS["snowball_option"]
    ws = wb[spec.sheet]
    names = [c.name for c in spec.columns]
    from openpyxl.utils import get_column_letter

    def validation_for(colname):
        letter = get_column_letter(names.index(colname) + 1)
        for dv in ws.data_validations.dataValidation:
            if any(str(r).startswith(letter + "2") for r in dv.sqref.ranges):
                return dv
        return None

    dv = validation_for("unknown")
    assert dv is not None and dv.type == "list" and "_lists" in dv.formula1
    eng = validation_for("engine")
    assert eng is not None and "_lists" in eng.formula1
    assert not eng.showErrorMessage  # free text stays allowed


def test_template_round_trip_every_example_row():
    rows = read_workbook(build_template())
    assert len(rows) == 14
    assert [r.product_type for r in rows] == list(PRODUCT_SPECS)
    for r in rows:
        assert r.row == 2
        row_to_request(r.product_type, r.values, today=TODAY)


def _snowball_workbook(mutate) -> bytes:
    wb = _load(build_template())
    mutate(wb["Snowball"], wb)
    return _save(wb)


def test_percent_formatted_level_and_rate():
    def mutate(ws, wb):
        c = ws.cell(2, _snowball_col("ko_barrier"))
        c.value = 1.03
        c.number_format = "0%"
        r = ws.cell(2, _snowball_col("rate"))
        r.value = 0.15
        r.number_format = "0%"

    row = read_workbook(_snowball_workbook(mutate))[[s for s in PRODUCT_SPECS].index("snowball_option")]
    assert row.values["ko_barrier"] == pytest.approx(103.0)
    assert row.values["rate"] == 0.15


def test_datetime_survives_blank_rows_and_extra_column():
    def mutate(ws, wb):
        ws.cell(2, _snowball_col("trade_date")).value = datetime(2026, 12, 15)
        ws.cell(1, 200).value = "notes"
        ws.cell(2, 200).value = "hello"
        ws.cell(3, 200).value = "only a note"

    row = read_workbook(_snowball_workbook(mutate))[2 - 2 + [s for s in PRODUCT_SPECS].index("snowball_option")]
    assert row.values["trade_date"] == datetime(2026, 12, 15)
    assert "notes" not in row.values
    assert all(r.sheet != "Snowball" or r.row == 2 for r in read_workbook(_snowball_workbook(mutate)))


def test_bad_cell_reads_and_names_a1():
    def mutate(ws, wb):
        ws.cell(2, _snowball_col("ko_barrier")).value = "abc"
        ws.cell(3, _snowball_col("underlying")).value = "X"

    rows = [r for r in read_workbook(_snowball_workbook(mutate)) if r.sheet == "Snowball"]
    row = rows[0]
    assert row.values["ko_barrier"] == "abc"
    letter = __import__("openpyxl").utils.get_column_letter(_snowball_col("ko_barrier"))
    assert row.cell("ko_barrier") == f"Snowball!{letter}2"
    assert row.cell("nope") == "Snowball!2"
    assert len(rows) == 2 and rows[1].row == 3


def test_error_string_passes_through():
    def mutate(ws, wb):
        ws.cell(2, _snowball_col("vol")).value = "#VALUE!"

    row = [r for r in read_workbook(_snowball_workbook(mutate)) if r.sheet == "Snowball"][0]
    assert row.values["vol"] == "#VALUE!"


def test_refuses_non_xlsx_and_too_many_rows_and_zip_bomb():
    with pytest.raises(ValidationError):
        read_workbook(b"not a workbook")
    with pytest.raises(ValidationError, match="1"):
        read_workbook(build_template(), max_rows=1)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("big.bin", b"\0" * (65 * 1024 * 1024))
    with pytest.raises(ValidationError):
        read_workbook(buf.getvalue())
    with pytest.raises(ValidationError):
        fill_results(buf.getvalue(), {})


def test_fill_results():
    def mutate(ws, wb):
        ws.cell(1, 200).value = "notes"
        ws.cell(2, 200).value = "keep me"
        # drop an output header to prove it is re-appended
        n = len(PRODUCT_SPECS["snowball_option"].columns)
        ws.cell(1, n + len(OUTPUT_COLUMNS)).value = None

    data = _snowball_workbook(mutate)
    out = fill_results(data, {("Snowball", 2): {"status": "solved", "solved_value": 1.5, "quoted_at":
                                                 datetime(2026, 12, 14, 9, 30), "error": None}})
    ws = _load(out)["Snowball"]
    headers = {c.value: c.column for c in ws[1] if c.value}
    assert ws.cell(2, headers["status"]).value == "solved"
    assert ws.cell(2, headers["solved_value"]).value == 1.5
    assert ws.cell(2, headers["error"]).value is None
    assert ws.cell(2, headers["quoted_at"]).value is not None
    assert ws.cell(2, headers["notes"]).value == "keep me"
    assert set(OUTPUT_COLUMNS) <= set(headers)


def test_results_workbook_round_trips():
    spec = PRODUCT_SPECS["snowball_option"]
    out = build_results_workbook([("snowball_option", dict(spec.example), {"status": "solved", "solved_value": 2.0})])
    wb = _load(out)
    assert wb.sheetnames[0] == "README" and spec.sheet in wb.sheetnames
    rows = read_workbook(out)
    assert len(rows) == 1 and rows[0].product_type == "snowball_option"
    row_to_request("snowball_option", rows[0].values, today=TODAY)
    ws = wb[spec.sheet]
    headers = {c.value: c.column for c in ws[1]}
    assert ws.cell(2, headers["status"]).value == "solved"


def test_workbookrow_cell():
    r = WorkbookRow("S", 7, "snowball", {}, {"a": "H"})
    assert r.cell("a") == "S!H7"


# --- CP2 review ----------------------------------------------------------------------------------------------------

def test_a_formula_without_a_saved_value_is_refused_naming_its_cell():
    wb = _load(build_template())
    ws = wb["Snowball"]
    col = _snowball_col("div_yield")
    ws.cell(2, col).value = "=0.01+0.02"              # written by a script: no cached value
    from openpyxl.utils import get_column_letter
    with pytest.raises(ValidationError, match=rf"Snowball!{get_column_letter(col)}2: .*saved value"):
        read_workbook(_save(wb))


def test_a_literal_percent_format_does_not_scale_a_level():
    wb = _load(build_template())
    ws = wb["Snowball"]
    cell = ws.cell(2, _snowball_col("ko_barrier"))
    cell.value = 103
    cell.number_format = '0"%"'
    rows = [r for r in read_workbook(_save(wb)) if r.sheet == "Snowball"]
    assert rows[0].values["ko_barrier"] == 103


def test_a_stray_cell_far_down_is_refused_without_reading_the_rectangle():
    wb = _load(build_template())
    wb["Snowball"].cell(900_000, 1).value = "x"
    with pytest.raises(ValidationError, match="Snowball.*900000"):
        read_workbook(_save(wb))


def test_a_workbook_without_formulas_is_loaded_once(monkeypatch):
    import quantark.rfq.workbook as wbmod
    calls = []
    real = wbmod._load
    monkeypatch.setattr(wbmod, "_load", lambda data, data_only: calls.append(data_only) or real(data, data_only=data_only))
    read_workbook(build_template())
    assert calls == [True]


def test_template_example_rows_can_be_pinned_to_a_valuation_date():
    rows = read_workbook(build_template(valuation_date=date(2026, 12, 14)))
    assert len(rows) == len(PRODUCT_SPECS)
    assert all(as_date(r.values["valuation_date"]) == date(2026, 12, 14) for r in rows)
    assert all("valuation_date" not in r.values for r in read_workbook(build_template()))


# --- positions with cash legs (spec 2026-12-16 AC11) ----------------------------------------------------------------

LEG_CELLS = dict(side="sell", quantity=50, target_basis="notional", target_value=-0.98, premium=0.02,
                 premium_dir="receive", margin_rate=0.03, margin_dir="pay", margin_frequency="quarterly",
                 rebate_leg=0.01, rebate_leg_dir="pay", event_amount=0.002, event_dir="receive", event_trigger="maturity")


def _fill(ws, values, formats=None):
    for name, value in values.items():
        cell = ws.cell(2, _snowball_col(name))
        cell.value = value
        if name in (formats or {}):
            cell.number_format = formats[name]


def test_a_row_with_legs_round_trips_to_its_results():
    import warnings

    wb = _load(build_template())
    _fill(wb["Snowball"], LEG_CELLS, {"premium": "0.00%", "margin_rate": "0.0%", "target_value": "0.00%"})
    data = _save(wb)
    read = next(r for r in read_workbook(data) if r.product_type == "snowball_option")
    asked = row_to_request("snowball_option", read.values, today=TODAY)
    direct = row_to_request("snowball_option", {**PRODUCT_SPECS["snowball_option"].example, **LEG_CELLS}, today=TODAY)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        quote, same = RFQService().quote(asked.request), RFQService().quote(direct.request)
    assert quote.converged and quote.solved_value == same.solved_value
    outputs = quote_outputs(asked, quote)
    assert set(outputs) == set(OUTPUT_COLUMNS)
    ws = _load(fill_results(data, {(read.sheet, read.row): outputs}))["Snowball"]
    headers = {c.value: c.column for c in ws[1] if c.value}
    written = {name: ws.cell(2, headers[name]).value for name in OUTPUT_COLUMNS}
    assert written["status"] == "solved"
    assert written["trade_value"] == pytest.approx(-0.98 * 50 * 6150.0, abs=1e-5)
    assert written["trade_value"] == pytest.approx(written["product_value"] + written["legs_value"])
    parts = dict(part.split("=") for part in written["leg_values"].split("; "))
    assert list(parts) == ["premium", "margin", "rebate_leg", "event"]
    assert float(parts["premium"]) == pytest.approx(0.02 * 50 * 6150.0)
    assert sum(map(float, parts.values())) == pytest.approx(written["legs_value"], rel=1e-8)


@pytest.mark.parametrize("value", [0.07, 0.02, 0.0015, 0.0057, 0.0113, 0.1427])
def test_a_percent_formatted_amount(value):
    """It is a fraction of the notional, exactly the number typed, and never cash."""
    wb = _load(build_template())
    _fill(wb["Snowball"], {"premium": value, "premium_dir": "pay"}, {"premium": "0.00%"})
    read = next(r for r in read_workbook(_save(wb)) if r.product_type == "snowball_option")
    leg = row_to_request("snowball_option", read.values, today=TODAY).request.termsheet_input.cash_legs[0]
    assert leg.amount == value * 6150.0
    with pytest.raises(RowError, match="percentage") as err:
        row_to_request("snowball_option", {**read.values, "leg_amounts": "abs"}, today=TODAY)
    assert err.value.column == "premium"


def test_percent_formatted_targets_and_bounds():
    """0.5% typed as a target means something only as a share of the notional; a bound in % of the initial price is
    read like the level it bounds."""
    wb = _load(build_template())
    _fill(wb["Snowball"], {"target_value": 0.995, "unknown": "ko_barrier", "ko_barrier": None, "ko_rate": 0.15,
                           "lower": 1.01, "upper": 1.2}, dict.fromkeys(("target_value", "lower", "upper"), "0.0%"))
    read = next(r for r in read_workbook(_save(wb)) if r.product_type == "snowball_option")
    with pytest.raises(RowError) as err:
        row_to_request("snowball_option", read.values, today=TODAY)
    assert err.value.column == "target_value"
    asked = row_to_request("snowball_option", {**read.values, "target_basis": "notional"}, today=TODAY).request
    assert asked.target.value == 0.995
    assert asked.unknown.lower_bound == pytest.approx(1.01 * 6150.0)


def test_a_percent_formatted_size_is_refused():
    wb = _load(build_template())
    _fill(wb["Snowball"], {"notional": 0.5}, {"notional": "0%"})
    read = next(r for r in read_workbook(_save(wb)) if r.product_type == "snowball_option")
    with pytest.raises(RowError, match="percentage") as err:
        row_to_request("snowball_option", read.values, today=TODAY)
    assert err.value.column == "notional"


def test_readme_sheet_explains_every_shared_trade_column():
    text = "\n".join(str(c.value or "") for c in _load(build_template())["README"]["A"])
    for word in ("side", "quantity", "notional", "target_basis", "leg_amounts", "_dir", "trade_value", "leg_values"):
        assert word in text, word
