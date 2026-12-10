"""Existing autocallables keep their prices while the 0.20 variants are added (spec 2026-12-10 AC5).

The pins were captured on the base commit by ``test/data/capture_five_products_guard.py`` (same-machine references;
compared with ``GOLDEN_REL_TOL`` because CI runs on another architecture). Byte equality is checked on one machine by
running the capture script on base and branch and diffing the files.
"""
import json
import sys
from pathlib import Path

import pytest

DATA = Path(__file__).resolve().parents[3] / "data"
sys.path.insert(0, str(DATA))
sys.path.insert(0, str(DATA.parent))

from capture_five_products_guard import capture  # noqa: E402
from golden_compare import close  # noqa: E402

PINS = json.loads((DATA / "five_products_bitwise_guard.json").read_text())


@pytest.fixture(scope="module")
def live():
    return capture()


@pytest.mark.parametrize("key", sorted(PINS))
def test_existing_autocallable_price_unchanged(live, key):
    assert close(live[key], PINS[key]), f"{key}: {live[key]!r} vs pinned {PINS[key]!r}"
