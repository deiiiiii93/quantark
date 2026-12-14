"""Page code (T8, spec AC7 page half): a static scan of every script and style the workstation serves.

The page draws server data with ``textContent`` only and loads nothing from outside the loopback server.
"""
import re
from pathlib import Path

import pytest

import quantark.workstation as workstation_pkg

STATIC = sorted(Path(workstation_pkg.__file__).parent.rglob("static/*"))
SCRIPTS = [p for p in STATIC if p.suffix in (".js", ".html")]
SGRID_JS = Path(workstation_pkg.__file__).parent / "screens" / "scenario_grid" / "static" / "screen.js"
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
    js = SGRID_JS.read_text(encoding="utf-8")
    for layout in ("split", "blotter", "ladder"):
        assert f'"{layout}"' in js
    assert "/panel/scenario-grid/" in js and "encodeURIComponent" in js
    assert "textContent" in js


def test_the_bar_names_a_replayed_feed_and_a_simulated_clock():
    js = next(p for p in STATIC if p.name == "frame.js").read_text(encoding="utf-8")
    for text in ("FEED LIVE", "FEED MANUAL", "FEED REPLAY", "SIM CLOCK", "simulated_clock"):
        assert text in js, text


def test_provisional_notes_are_flagged_on_the_row_and_on_each_position():
    js = SGRID_JS.read_text(encoding="utf-8")
    assert js.count("st.provisional") >= 2 and '" PROV"' in js and js.count('flag("PROV"') == 2


def test_the_slider_cannot_stay_latched_and_posts_the_stop_it_previewed():
    js = SGRID_JS.read_text(encoding="utf-8")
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


def test_the_hedge_page_is_scanned_and_books_with_an_id_and_the_holding_it_showed():
    js_path = Path(workstation_pkg.__file__).parent / "screens" / "hedge" / "static" / "screen.js"
    assert js_path in SCRIPTS
    js = js_path.read_text(encoding="utf-8")
    # the holding sent is the one the lots box was filled against, not the newest one (else a stale box in a second
    # tab passes compare-and-set after the first tab booked: a double fill)
    assert ('api.postAction("book", { id: row.pending, underlying: name, lots: lots, '
            'expected_held: row.heldShown })') in js
    assert "if (row.heldShown !== r.held) {" in js                  # a holding change resets the box, even in focus
    assert "row.pending !== null) return" in js                     # a second click while one is in flight: nothing
    assert "document.activeElement !== row.lots" in js              # a lots box being edited is not overwritten
    assert "set(c.dbasis, signed(r.basis_change, 1));" in js        # the basis move since the build point
    assert "dbasis: 1" in js                                        # ... hidden on a phone with the other figures
    assert "signed(r.basis_change_bp, 0)" in js                     # ... and the same move in bp of the index
    assert "tickets fix delta, not basis" in js                     # its P&L is named under the futures P&L


def test_the_hedge_screen_serves_its_script_and_styles():
    from quantark.workstation.screens.hedge.screen import HedgeScreen

    assert 'QA.register("hedge"' in HedgeScreen.script(None) and ".hg-book" in HedgeScreen.styles(None)


RFQ_JS = Path(workstation_pkg.__file__).parent / "screens" / "rfq" / "static" / "screen.js"


def test_the_frame_uploads_and_downloads_with_the_token_header_never_in_a_url():
    js = next(p for p in STATIC if p.name == "frame.js").read_text(encoding="utf-8")
    assert "upload: upload" in js and "download: download" in js
    assert '"/upload/" + encodeURIComponent(active) + "?name=" + encodeURIComponent(' in js
    assert '"/download/" + encodeURIComponent(active) + "/"' in js
    assert js.count('"X-Workstation-Token": boot.token') == 3          # JSON posts, uploads, downloads
    assert "token=" not in js                                          # the token never enters a URL
    assert "URL.revokeObjectURL" in js                                 # a downloaded blob is released


def test_the_rfq_page_is_scanned_builds_its_form_from_the_catalog_and_keeps_engines_free_text():
    assert RFQ_JS in SCRIPTS
    js = RFQ_JS.read_text(encoding="utf-8")
    assert 'QA.register("rfq"' in js
    assert 'api.postAction("catalog"' in js and 'api.postAction("submit"' in js
    assert "api.upload(" in js and 'api.download("template.xlsx")' in js and 'api.download("batch/"' in js
    assert 'el("datalist")' in js                                      # engine names are suggestions, not a choice
    assert "SIM \\u2014 TYPE SPOT" in js                               # a simulated feed never fills spot
    assert "MAX_UPLOAD = 8 * 1024 * 1024" in js and "f.size > MAX_UPLOAD" in js      # refused before sending
    assert "if (ui.blotterKey === key) return;" in js and "scroll.scrollTop = top;" in js   # no reset every second
    assert "if (ui.detailKey === key) return;" in js
    assert "if (!document.body.contains(form)) return;" in js       # a late catalog posts no view for another screen
    assert "textContent" in js


def test_the_rfq_screen_serves_its_script_and_styles():
    from quantark.workstation.screens.rfq import RFQScreen

    assert 'QA.register("rfq"' in RFQScreen.script(None) and ".rq-table" in RFQScreen.styles(None)
