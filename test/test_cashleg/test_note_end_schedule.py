"""``note_end_schedule``: when a note can end, without a solve, on the axis every engine's event route uses."""
import warnings
from datetime import date

import numpy as np
import pytest

from quantark.asset.equity.product.option import EuropeanVanillaOption
from quantark.cashleg import EventType, note_end_schedule
from quantark.execution.errors import CapabilityError
from quantark.rfq.builders import (build_engine_from_termsheet, build_pricing_env_from_market_kwargs,
                                   build_product_from_termsheet)
from quantark.rfq.catalog import PRODUCT_SPECS, row_to_request
from quantark.util.enum import OptionType
from test_cashleg._autocallable_helpers import make_env

STREAMS = frozenset({EventType.KO, EventType.MATURITY_NO_KO, EventType.MATURITY_WITH_KI})
AUTOCALLS = ("snowball_option", "knock_in_termination_snowball_option", "knock_out_reset_snowball_option",
             "phoenix_option")
CASES = [(p, {}) for p in AUTOCALLS] + [
    ("knock_out_reset_snowball_option", {"ko_dates": "2027-03-16; 2027-06-16; 2027-09-16", "post_frequency": "monthly"}),
    ("knock_out_reset_snowball_option", {"reset_trigger_barrier": 85.0})]


@pytest.fixture(autouse=True)
def _quiet():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        yield


@pytest.mark.parametrize("family", ["quad", "pde", "mc"])
@pytest.mark.parametrize("product_type,extra", CASES)
def test_schedule_is_every_engines_event_axis(product_type, extra, family):
    spec = PRODUCT_SPECS[product_type]
    values = dict(spec.example, engine=next(e for e in spec.engines if family in e), **extra)
    if family == "mc":
        values["engine_params"] = "num_paths=2000; seed=7"
    sheet = row_to_request(product_type, values, today=date(2026, 12, 16)).request.termsheet_input
    note, env = build_product_from_termsheet(sheet), build_pricing_env_from_market_kwargs(sheet.market_kwargs)
    ends = note_end_schedule(note, env)
    dist = build_engine_from_termsheet(sheet).price_with_events(note, env, streams=STREAMS).event_distribution
    np.testing.assert_allclose([e.determination_time for e in ends.knock_outs], dist.stream_times[EventType.KO],
                               rtol=0, atol=1e-12)
    np.testing.assert_allclose([e.payment_time for e in ends.knock_outs], dist.payment_times_for(EventType.KO),
                               rtol=0, atol=1e-12)
    assert ends.maturity_no_ki.payment_time == pytest.approx(dist.payment_times_for(EventType.MATURITY_NO_KO), abs=1e-12)
    knocked_in = np.max(dist.payment_times_for(EventType.MATURITY_WITH_KI))      # per record on a KI termination
    assert ends.maturity_ki.payment_time == pytest.approx(knocked_in, abs=1e-12)


def test_a_product_without_knock_outs_is_refused():
    vanilla = EuropeanVanillaOption(strike=100.0, option_type=OptionType.CALL, maturity=1.0)
    with pytest.raises(CapabilityError, match="EuropeanVanillaOption"):
        note_end_schedule(vanilla, make_env())
