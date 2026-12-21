"""Intraday event statistics and the next-KO probability (spec .ship 2026-12-21-intraday-ko-probability)."""
from __future__ import annotations

import json
from datetime import datetime

import numpy as np
import pytest

from quantark.intraday.capability import INTRADAY_CAPABILITIES
from quantark.intraday.events import EventPhase
from quantark.intraday.request import IntradayValuationRequest
from quantark.intraday.result import IntradayValuationResult, _jsonable
from quantark.util.exceptions import ValidationError
from intraday.conftest import SHANGHAI

_QUAD_V2_STATS = {"SnowballQuadEngineV2", "PhoenixQuadEngineV2", "KOResetSnowballQuadEngineV2",
                  "KITerminationSnowballQuadEngineV2"}


# --- T1: the public surface ---------------------------------------------------------------------------------------

def test_the_request_flag_is_off_by_default(sse_sessions):
    from intraday.conftest import flat_env
    from quantark.intraday.profile import VarianceProfile
    ts = datetime(2026, 9, 15, 14, 55, tzinfo=SHANGHAI)
    profile = VarianceProfile("desk", "1", 244, 0.25, (0.35, 0.35), (0.05,))
    req = IntradayValuationRequest(product=None, pricing_env=flat_env(ts), session_calendar=sse_sessions,
                                   variance_profile=profile)
    assert req.event_statistics is False
    on = IntradayValuationRequest(product=None, pricing_env=flat_env(ts), session_calendar=sse_sessions,
                                  variance_profile=profile, event_statistics=True)
    assert on.event_statistics is True


def test_only_the_four_quad_v2_discrete_rows_deliver_event_statistics():
    rows = [r for r in INTRADAY_CAPABILITIES if "event_statistics" in r.outputs]
    assert {r.engine_class_path.rsplit(".", 1)[-1] for r in rows} == _QUAD_V2_STATS
    assert all(r.monitoring == "discrete" and r.status == "supported" for r in rows)
    assert len(rows) == 4


def _result(**over):
    kw = dict(price=1.0, contingent_pv=1.0, pending_receivable_pv=0.0, paid_cash=0.0, units="price_per_contract",
              valuation_timestamp=datetime(2026, 9, 15, 14, 55, tzinfo=SHANGHAI), phase=EventPhase.BEFORE,
              provisional=False, assumptions=(), continuous_assumption=None, lifecycle={}, cashflows=(), greeks=(),
              profile_identity=(), session_identity=(), market_snapshot_id="m", context_identity="c", engine="e",
              method="m")
    kw.update(over)
    return IntradayValuationResult(**kw)


def test_result_defaults_carry_no_statistics():
    r = _result()
    assert r.event_statistics is None and r.next_ko_probability is None and r.next_ko_event_id is None


@pytest.mark.parametrize("p", [-1e-9, 1.0 + 1e-9, float("nan"), float("inf")])
def test_result_refuses_a_probability_outside_the_unit_interval(p):
    with pytest.raises(ValidationError):
        _result(next_ko_probability=p, next_ko_event_id="ko:1")


def test_result_needs_an_event_id_exactly_with_a_probability():
    assert _result(next_ko_probability=0.0, next_ko_event_id="ko:1").next_ko_probability == 0.0
    assert _result(next_ko_probability=np.float64(1.0), next_ko_event_id="ko:1").next_ko_probability == 1.0
    with pytest.raises(ValidationError):
        _result(next_ko_probability=0.5)
    with pytest.raises(ValidationError):
        _result(next_ko_event_id="ko:1")


def test_jsonable_turns_numpy_into_python():
    out = _jsonable({"a": np.array([0.5, 1.0]), "b": np.float64(0.25), "c": np.bool_(True), "d": np.array([True])})
    assert json.loads(json.dumps(out)) == {"a": [0.5, 1.0], "b": 0.25, "c": True, "d": [True]}
