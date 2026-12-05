"""Page code (T8, spec AC7 page half): a static scan of every script and style the workstation serves.

The page draws server data with ``textContent`` only and loads nothing from outside the loopback server.
"""
import re
from pathlib import Path

import pytest

import quantark.workstation as workstation_pkg

STATIC = sorted(Path(workstation_pkg.__file__).parent.rglob("static/*"))
SCRIPTS = [p for p in STATIC if p.suffix in (".js", ".html")]
BANNED_JS = ("innerHTML", "outerHTML", "insertAdjacentHTML", "document.write", "eval(", "new Function",
             "setAttribute(\"on", "srcdoc", "javascript:")


def test_static_files_are_found():
    names = {p.name for p in STATIC}
    assert {"frame.html", "frame.js", "frame.css", "screen.js", "screen.css"} <= names


@pytest.mark.parametrize("path", SCRIPTS, ids=lambda p: p.name)
def test_no_markup_parsing_sinks(path):
    text = path.read_text(encoding="utf-8")
    for banned in BANNED_JS:
        assert banned not in text, (path.name, banned)


@pytest.mark.parametrize("path", STATIC, ids=lambda p: p.name)
def test_nothing_is_loaded_from_outside(path):
    text = path.read_text(encoding="utf-8").lower()
    assert not re.search(r"https?://", text), path.name
    assert "@import" not in text and "<link" not in text, path.name


def test_scenario_grid_page_draws_the_three_layouts_and_iframes_its_panels():
    js = next(p for p in STATIC if p.name == "screen.js").read_text(encoding="utf-8")
    for layout in ("split", "blotter", "ladder"):
        assert f'"{layout}"' in js
    assert "/panel/scenario-grid/" in js and "encodeURIComponent" in js
    assert "textContent" in js


def test_the_bar_names_a_replayed_feed_and_a_simulated_clock():
    js = next(p for p in STATIC if p.name == "frame.js").read_text(encoding="utf-8")
    for text in ("FEED LIVE", "FEED MANUAL", "FEED REPLAY", "SIM CLOCK", "simulated_clock"):
        assert text in js, text


def test_the_slider_cannot_stay_latched_and_posts_the_stop_it_previewed():
    js = next(p for p in STATIC if p.name == "screen.js").read_text(encoding="utf-8")
    for text in ('"pointerup"', '"pointercancel"', '"blur"', "function endDrag", "previewed"):
        assert text in js, text


def test_rendered_page_has_every_script_once(tmp_path):
    from workstation.synthetic import make_book

    from quantark.execution.scenario_grid.artifact import save_scenario_grid
    from quantark.workstation.page import render_page
    from quantark.workstation.screens.scenario_grid import ScenarioGridScreen

    screen = ScenarioGridScreen(save_scenario_grid(make_book(), tmp_path / "b.npz"), interval=3600)
    page = render_page([screen], token="tok", manual=True)
    assert page.count('QA.register("scenario-grid"') == 1
    assert "/*@" not in page and "@BOOT@" not in page
