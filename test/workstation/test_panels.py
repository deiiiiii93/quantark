"""HEATMAP / GATE / PROVENANCE panels (T7, spec AC7 for panels): standalone escaped documents, no script."""
import dataclasses

import pytest

from workstation.synthetic import at, idx_grid, make_book

from quantark.execution.scenario_grid.contracts import MEASURES, UncoveredPosition
from quantark.util.exceptions import ValidationError
from quantark.workstation.screens.scenario_grid.panels import PANELS, render_panel

HOSTILE_NAME = "<b>X</b>&co"
HOSTILE_ID = '"><script>alert(1)</script>'
HOSTILE_REASON = "<img src=x onerror=alert(2)>"


@pytest.fixture()
def hostile_grid():
    grid = idx_grid(name=HOSTILE_NAME)
    first = dataclasses.replace(grid.positions[0], position_id=HOSTILE_ID, product_type="<i>Snow</i>")
    return dataclasses.replace(grid, positions=(first,) + grid.positions[1:],
                               uncovered=(UncoveredPosition("u<1>", "Asian", HOSTILE_REASON),))


@pytest.mark.parametrize("view", PANELS)
@pytest.mark.parametrize("theme", ["dark", "light"])
def test_each_panel_is_one_document_without_script_or_external_request(view, theme):
    text = render_panel(idx_grid(), view, theme)
    assert text.lower().startswith("<!doctype html>") and text.count("<html") == 1
    assert f'data-theme="{theme}"' in text
    lowered = text.lower()
    for banned in ("<script", "http://", "https://", "<link", "@import", " src=", "url(http"):
        assert banned not in lowered, banned


def test_heatmap_panel_draws_every_measure():
    text = render_panel(idx_grid(), "heatmap", "dark")
    for measure in MEASURES:
        assert f'id="u0-{measure}"' in text
    assert text.count('class="chart heat"') == len(MEASURES)


def test_gate_panel_lists_positions_failures_and_uncovered():
    text = render_panel(idx_grid(), "gate", "dark")
    for pid in ("sb1", "ph1", "kin", "bad", "asian"):
        assert pid in text
    assert "FAILED" in text and "DESK → MAP ENGINE" in text and "MC only" in text


def test_provenance_panel_carries_units_and_provenance():
    text = render_panel(idx_grid(), "provenance", "light")
    assert "GRID PROVENANCE" in text and "Asia/Shanghai" in text and "theta gap" in text


@pytest.mark.parametrize("view", PANELS)
def test_hostile_text_never_reaches_a_panel_as_markup(hostile_grid, view):
    text = render_panel(hostile_grid, view, "dark")
    for raw in (HOSTILE_NAME, HOSTILE_ID, HOSTILE_REASON, "<i>Snow</i>", "u<1>"):
        assert raw not in text, (view, raw)
    assert "&lt;b&gt;X&lt;/b&gt;&amp;co" in text


def test_bad_view_or_theme_is_refused():
    with pytest.raises(ValidationError):
        render_panel(idx_grid(), "lookup", "dark")
    with pytest.raises(ValidationError):
        render_panel(idx_grid(), "gate", "pink")


def test_screen_serves_panels_by_underlying_and_view(tmp_path):
    from quantark.execution.scenario_grid.artifact import save_scenario_grid
    from quantark.workstation import ScreenContext
    from quantark.workstation.screens.scenario_grid import ScenarioGridScreen

    path = save_scenario_grid(make_book(), tmp_path / "b.npz")
    screen = ScenarioGridScreen(path, interval=3600)
    screen.start(ScreenContext(clock=lambda: at(0, 10, 10), notify=lambda: None))
    try:
        assert "GRID PROVENANCE" in screen.panel("IDX/provenance", {"theme": "light"})
        assert 'data-theme="dark"' in screen.panel("SMILE/gate", {})
        for bad in ("NOPE/gate", "IDX/lookup", "IDX", "", "IDX/gate/extra"):
            assert screen.panel(bad, {}) is None, bad
        assert screen.panel("IDX/gate", {"theme": "pink"}) is None
    finally:
        screen.stop()
