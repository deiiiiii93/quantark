import json
import math
from datetime import date
from pathlib import Path

import pytest

from quantark.util.exceptions import ValidationError
from quantark.volcalibration.admission import AdmissionError, AdmissionReason
from quantark.volcalibration.normalize.settlement import SettlementNormalizer
from quantark.volcalibration.snapshot import QuoteSnapshot

ROOT = Path(__file__).resolve().parents[2]
SETTLE = ROOT / "test/volcalibration/data/mo_settlement_snapshot_20260430.json"


def _snapshot(spot=6000.0):
    return QuoteSnapshot.from_legacy_settlement(
        json.loads(SETTLE.read_text()),
        trade_date=date(2026, 4, 30),
        spot=spot,
        symbol="000852.SH",
    )


def test_settlement_normalizer_builds_a_quoteset_with_a_universe():
    qs = SettlementNormalizer().normalize(_snapshot())
    assert qs.convention == "listed_strike"
    assert len(qs.expiries) >= 2
    assert [e.T for e in qs.expiries] == sorted(e.T for e in qs.expiries)
    assert set(qs.universe) >= {
        "node_count",
        "expiry_count",
        "filtered_quote_counts",
        "excluded_expiries",
    }
    assert qs.universe["node_count"] == sum(len(e.nodes) for e in qs.expiries)


def test_maturity_is_calendar_days_over_365_not_the_snapshot_field():
    qs = SettlementNormalizer().normalize(_snapshot())
    for e in qs.expiries:
        days = round(e.T * 365.0)
        assert e.T == pytest.approx(days / 365.0, abs=1e-15)
        assert 7 <= days <= 365


def test_both_otm_wings_are_present_in_every_admitted_expiry():
    qs = SettlementNormalizer().normalize(_snapshot())
    for e in qs.expiries:
        strikes = [n.strike for n in e.nodes]
        assert min(strikes) < e.forward, f"{e.expiry_label}: no put wing"
        assert max(strikes) >= e.forward, f"{e.expiry_label}: no call wing"


def test_zero_open_interest_quotes_are_filtered_and_counted():
    payload = json.loads(SETTLE.read_text())
    for quote in payload["expiries"][0]["quotes"]:
        quote["oi"] = 0
    snap = QuoteSnapshot.from_legacy_settlement(
        payload, trade_date=date(2026, 4, 30), spot=6000.0, symbol="X"
    )
    qs = SettlementNormalizer().normalize(snap)
    counts = qs.universe["filtered_quote_counts"]
    assert counts.get("zero_selected_open_interest", 0) > 0
    excluded = {row["expiry_date"] for row in qs.universe["excluded_expiries"]}
    assert excluded  # that expiry dropped out entirely


def test_third_friday_mismatch_is_rejected():
    payload = json.loads(SETTLE.read_text())
    payload["expiries"][0]["expiry_date"] = "2026-05-14"  # a Thursday
    snap = QuoteSnapshot.from_legacy_settlement(
        payload, trade_date=date(2026, 4, 30), spot=6000.0, symbol="X"
    )
    with pytest.raises(AdmissionError) as exc:
        SettlementNormalizer().normalize(snap)
    assert exc.value.reason is AdmissionReason.INVALID_SNAPSHOT


# ---------------------------------------------------------------------------
# parity_rate: the forward from the strikes closest to the index, at a given rate
# ---------------------------------------------------------------------------
RATE, SPOT, FORWARDS = 0.02, 6000.0, {"2606": 5900.0, "2609": 5750.0}


def _parity_snapshot(broken_above=None, strikes=range(5000, 7001, 200)):
    """Two expiries exactly on parity at ``RATE``; above ``broken_above`` every put settles 200 points too high."""
    from quantark.volcalibration.normalize.settlement import third_friday
    from quantark.volmodels.black_scholes import bs_call_price

    trade_date, expiries = date(2026, 4, 30), []
    for month, forward in FORWARDS.items():
        expiry = third_friday(month)
        T = (expiry - trade_date).days / 365.0
        df, quotes = math.exp(-RATE * T), []
        for strike in map(float, strikes):
            call = df * forward * bs_call_price(1.0, strike / forward, T, 0.25, 0.0, 0.0)
            put = call - df * (forward - strike) + (200.0 if broken_above is not None and strike > broken_above else 0.0)
            quotes += [dict(contract=f"MO{month}-{t}-{strike:.0f}", type=t, strike=strike, settlement=p, volume=10, oi=10)
                       for t, p in (("C", call), ("P", put))]
        expiries.append(dict(contract_month=month, expiry_date=expiry.isoformat(), quotes=quotes))
    payload = json.loads(SETTLE.read_text())
    payload["expiries"] = expiries
    return QuoteSnapshot.from_legacy_settlement(payload, trade_date=trade_date, spot=SPOT, symbol="000852.SH")


def _forwards(quote_set):
    return [e.forward for e in quote_set.expiries]


def test_both_ways_agree_when_every_strike_is_on_parity():
    line, near = SettlementNormalizer().normalize(_parity_snapshot()), SettlementNormalizer(parity_rate=RATE).normalize(_parity_snapshot())
    assert _forwards(line) == pytest.approx(list(FORWARDS.values()), rel=1e-9)
    assert _forwards(near) == pytest.approx(list(FORWARDS.values()), rel=1e-12)
    for a, b in zip(line.expiries, near.expiries):
        assert b.r == pytest.approx(RATE, abs=1e-14) and b.q == pytest.approx(a.q, abs=1e-8)
        assert [n.iv for n in b.nodes] == pytest.approx([0.25] * len(b.nodes), abs=1e-6)   # the IV solver's accuracy
    assert all(e.diagnostics["n_pairs"] == 5.0 for e in near.expiries)


def test_marks_off_parity_far_from_the_index_move_only_the_line():
    snapshot = _parity_snapshot(broken_above=6500.0)
    near = SettlementNormalizer(parity_rate=RATE).normalize(snapshot)
    assert _forwards(near) == pytest.approx(list(FORWARDS.values()), rel=1e-12)
    line = SettlementNormalizer(min_expiries=1, max_abs_implied_rate=10.0, max_rmse_over_forward=1.0).normalize(snapshot)
    assert min(abs(f / g - 1.0) for f, g in zip(_forwards(line), FORWARDS.values())) > 0.002


def test_a_single_bad_near_strike_does_not_move_the_median():
    snapshot = _parity_snapshot(broken_above=6200.0)      # 5600 .. 6400 are used; 6400 is the one off parity
    near = SettlementNormalizer(parity_rate=RATE).normalize(snapshot)
    assert _forwards(near) == pytest.approx(list(FORWARDS.values()), rel=1e-12)
    # and the expiry passes the gate although the RMS over the five strikes is above it
    assert all(e.diagnostics["parity_rmse_over_forward"] > 0.01 for e in near.expiries)


def test_the_gate_still_drops_an_expiry_whose_near_strikes_disagree():
    snapshot = _parity_snapshot(broken_above=5900.0)      # three of the five are 200 points off, two are not
    payload = {q["contract"]: q for e in snapshot.expiries for q in e["quotes"]}
    for name, quote in payload.items():
        if "-P-6400" in name:
            quote["settlement"] += 200.0                   # and not by the same amount: no majority agrees
    with pytest.raises(AdmissionError, match="parity_quality_gate_failed"):
        SettlementNormalizer(parity_rate=RATE).normalize(snapshot)


def test_too_few_strikes_near_the_index_drops_the_expiry_by_name():
    snapshot = _parity_snapshot(strikes=(4000, 4500, 5900, 6100, 7500, 8000))
    with pytest.raises(AdmissionError, match="fewer_than_three_pairs_near_spot"):
        SettlementNormalizer(parity_rate=RATE).normalize(snapshot)


@pytest.mark.parametrize("bad", [dict(parity_rate=float("nan")), dict(parity_rate=0.02, parity_strikes=2)])
def test_bad_parity_settings_are_refused(bad):
    with pytest.raises(ValidationError):
        SettlementNormalizer(**bad)


def test_the_artifact_names_the_parity_forward_only_when_it_is_set():
    from quantark.volcalibration.surface import SurfaceLimits, build_artifact

    payload = json.loads(SETTLE.read_text())
    snapshot = _snapshot(spot=float(sorted(q["strike"] for q in payload["expiries"][0]["quotes"])[len(payload["expiries"][0]["quotes"]) // 2]))
    default = build_artifact(SettlementNormalizer().normalize(snapshot), snapshot)
    assert "parity_forward" not in default["admission"]
    limits = SurfaceLimits(parity_rate=RATE)
    near = build_artifact(SettlementNormalizer(parity_rate=RATE).normalize(snapshot), snapshot, limits=limits)
    assert near["admission"]["parity_forward"] == {"method": "median_over_strikes_nearest_spot", "rate": RATE, "strikes": 5}
    assert all(row["r"] == pytest.approx(RATE, abs=1e-12) for row in near["per_expiry"])
