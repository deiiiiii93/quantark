"""Horizon model (T4, spec AC3). Expected stops, sides and ranges are literals, never derived through screen code."""
from datetime import timezone

import pytest

from workstation.synthetic import at, idx_grid, make_book, smile_grid

from quantark.workstation.screens.scenario_grid.horizon import fixing_crossed, horizon_model, in_range, side_for

NOW = at(0, 10, 10)


def _ids(stops):
    return [s.id for s in stops]


def test_stops_are_the_union_of_stored_instants_split_by_local_date(book):
    h = horizon_model(book, NOW)
    assert _ids(h.one_day) == ["2026-09-15T10:30:00+08:00", "2026-09-15T11:00:00+08:00", "2026-09-15T11:30:00+08:00",
                               "2026-09-15T13:00:00+08:00", "2026-09-15T13:30:00+08:00", "2026-09-15T13:45:00+08:00",
                               "2026-09-15T14:00:00+08:00", "2026-09-15T14:30:00+08:00", "2026-09-15T15:00:00+08:00"]
    assert _ids(h.closes) == ["2026-09-16T15:00:00+08:00", "2026-09-17T15:00:00+08:00", "2026-09-18T15:00:00+08:00"]
    assert [s.label for s in h.one_day][:2] == ["10:30", "11:00"]
    assert [s.label for s in h.closes] == ["09-16 15:00", "09-17 15:00", "09-18 15:00"]
    assert h.now_available and h.one_day_available and not h.previous_session
    assert h.now_reason is None and h.one_day_reason is None


def test_a_stop_is_marked_only_where_a_position_has_a_fixing(book):
    h = horizon_model(book, NOW)
    marked = [s.id for s in h.one_day + h.closes if s.fixing]
    assert marked == ["2026-09-15T13:45:00+08:00", "2026-09-15T15:00:00+08:00", "2026-09-16T15:00:00+08:00",
                      "2026-09-18T15:00:00+08:00"]          # 09-17 is a before/after pair with no fixing


def test_now_given_in_another_timezone_splits_the_same_way(book):
    assert _ids(horizon_model(book, NOW.astimezone(timezone.utc)).one_day)[0] == "2026-09-15T10:30:00+08:00"


def test_a_stop_at_now_is_kept_and_stops_before_now_are_not_offered(book):
    h = horizon_model(book, at(0, 13, 45))
    assert _ids(h.one_day)[0] == "2026-09-15T13:45:00+08:00"
    assert "2026-09-15T13:30:00+08:00" not in _ids(h.one_day + h.closes)


def test_side_is_given_only_to_a_grid_with_a_fixing_at_that_instant():
    idx, smile = idx_grid(), smile_grid()
    assert side_for(smile, at(0, 13, 45), "after") == "after"
    assert side_for(smile, at(0, 13, 45), "before") == "before"
    assert side_for(idx, at(0, 13, 45), "after") is None          # IDX does not even store 13:45
    assert side_for(smile, at(1, 15), "after") is None            # a close pair without a fixing in SMILE
    assert side_for(idx, at(1, 15), "after") == "after"           # sb1 fixes at the 09-16 close
    assert side_for(idx, at(0, 10, 30), "after") is None


def test_range_is_per_grid():
    idx, smile = idx_grid(), smile_grid()
    assert in_range(idx, at(0, 9, 45)) and not in_range(smile, at(0, 9, 45))   # SMILE was built at 10:00
    assert in_range(idx, at(3, 15)) and not in_range(smile, at(3, 15))         # SMILE's horizon ends 09-17
    assert in_range(smile, at(2, 15)) and not in_range(smile, at(2, 15, 1))


def test_now_is_available_while_any_grid_covers_it(book):
    assert horizon_model(book, at(0, 9, 45)).now_available                    # IDX covers it, SMILE does not
    late = horizon_model(book, at(3, 16))
    assert not late.now_available and "outside" in late.now_reason
    assert late.one_day == () and late.closes == ()


def test_previous_session_disables_one_day_and_puts_today_in_closes(book):
    h = horizon_model(book, at(1, 10))
    assert h.previous_session and not h.one_day_available and h.one_day == ()
    assert "PREVIOUS SESSION" in h.one_day_reason
    assert _ids(h.closes) == ["2026-09-16T15:00:00+08:00", "2026-09-17T15:00:00+08:00", "2026-09-18T15:00:00+08:00"]


def test_one_grid_from_a_previous_session_marks_the_whole_book():
    book = make_book(IDX=idx_grid(built=at(-1, 15)), SMILE=smile_grid())
    h = horizon_model(book, NOW)
    assert h.previous_session and h.one_day == ()
    assert _ids(h.closes)[0] == "2026-09-15T10:30:00+08:00"     # today's remaining stops move to CLOSES


def test_one_day_is_empty_after_the_last_stop_today(book):
    h = horizon_model(book, at(0, 15, 5))
    assert h.one_day == () and not h.one_day_available and "no stop left today" in h.one_day_reason


def test_fixing_crossed_counts_events_after_now_up_to_the_horizon():
    idx, smile = idx_grid(), smile_grid()
    assert not fixing_crossed(idx, NOW, at(0, 15), "before")
    assert fixing_crossed(idx, NOW, at(0, 15), "after")
    assert fixing_crossed(idx, NOW, at(1, 15), "before")          # today's close is on the way
    assert not fixing_crossed(smile, NOW, at(0, 13, 45), "before")
    assert fixing_crossed(smile, NOW, at(0, 13, 45), "after")
    assert fixing_crossed(smile, NOW, at(0, 14), None)
    assert not fixing_crossed(smile, at(0, 13, 45), at(0, 14), None)   # an event AT now is not after now


def test_horizon_with_an_empty_grid():
    """An incremental update can leave an underlying with no positions (every trade unwound): still a grid."""
    from dataclasses import replace

    empty = replace(idx_grid(), positions=(), uncovered=())
    h = horizon_model(make_book(IDX=empty, SMILE=smile_grid()), NOW)
    assert h.now_available and h.closes


def test_naive_now_is_refused(book):
    from quantark.util.exceptions import ValidationError
    with pytest.raises(ValidationError):
        horizon_model(book, at(0, 10).replace(tzinfo=None))
