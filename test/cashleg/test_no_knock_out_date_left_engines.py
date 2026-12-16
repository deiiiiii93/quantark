"""Every snowball and Phoenix engine with its last knock-out date behind: the same note as one whose only knock-out
(and coupon) ahead cannot be reached, so the chances of ending knocked in or not are that note's."""
import math
import sys
from importlib import util
from pathlib import Path

import numpy as np
import pytest

from quantark.asset.equity.product.option.observation_schedule import ObservationRecord
from quantark.cashleg import EventType

_PATH = Path(__file__).parent / "event_stats_baseline" / "cases.py"
_SPEC = util.spec_from_file_location("_no_knock_out_date_left_cases", _PATH)
cases = util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = cases
_SPEC.loader.exec_module(cases)

STREAMS = frozenset({EventType.KO, EventType.KI, EventType.MATURITY_NO_KO, EventType.MATURITY_WITH_KI})
PRODUCTS = {"snowball": ("snowball_cki", "snowball_dki"), "phoenix": ("phoenix_mem_instant", "phoenix_nomem_instant",
                                                                       "phoenix_mem_expiry", "phoenix_nomem_expiry")}
CASES = [(e, p) for family, products in PRODUCTS.items() for e in cases.ENGINES if e.endswith("_" + family)
         for p in products]


def _priced(engine_id, product_id, *levels):
    """The case with one knock-out (and coupon) record per level, six months ahead: ``(price, pricing result)``."""
    engine, product, env = cases.Case(engine_id, product_id).fresh()
    if product_id.endswith("dki"):                     # the knock-in dates were the knock-out ones: keep them
        assert product.barrier_config.ki_observation_schedule.records
    schedule = product.barrier_config.ko_observation_schedule
    schedule.records[:] = [ObservationRecord(observation_time=0.5, barrier=level) for level in levels]
    if not levels:
        object.__setattr__(schedule, "monitoring_ended", True)         # as ``time_shift`` leaves a note past its last one
    if "phoenix" in product_id:
        # one level for every coupon date (a list must name one per date, and there may be none)
        object.__setattr__(product.coupon_config, "coupon_barrier", levels[0] if levels else 80.0)
    product.validate()
    result = engine.price_with_events(product, env, streams=STREAMS)
    return engine.price(product, env), result


@pytest.mark.parametrize("engine_id,product_id", CASES)
def test_ends_as_the_note_whose_knock_out_cannot_be_reached(engine_id, product_id):
    price, result = _priced(engine_id, product_id)
    expected_price, expected = _priced(engine_id, product_id, 1e5)
    assert result.npv == price
    mc = engine_id.startswith("mc_")
    chance = 4.0 * math.sqrt(0.5 / 4096) if mc else 3e-3
    assert price == pytest.approx(expected_price, rel=0.02 if mc else 1e-3)
    p, q = result.event_distribution.probabilities, expected.event_distribution.probabilities
    assert p[EventType.KO].size == 0
    assert 0.05 < p[EventType.MATURITY_WITH_KI] == pytest.approx(q[EventType.MATURITY_WITH_KI], abs=chance)
    assert p[EventType.MATURITY_NO_KO] == pytest.approx(q[EventType.MATURITY_NO_KO], abs=chance)
    assert float(np.sum(p[EventType.KI])) == pytest.approx(p[EventType.MATURITY_WITH_KI], abs=1e-3)
