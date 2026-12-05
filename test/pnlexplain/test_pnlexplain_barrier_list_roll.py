"""The contract-roll check accepts per-observation BarrierConfig lists trimmed by ageing (0.19.1, #18).

``BarrierConfig.time_shift`` now cuts ``ko_barrier`` / ``ko_rate`` / ``ki_barrier`` lists to their side's surviving
observations (a spent side keeps its last value as a scalar). A rolled contract is still the same contract; any other
change to those lists is a replacement.
"""
from __future__ import annotations

from dataclasses import replace

from quantark.pnlexplain.equity.fingerprints import _rolled_equal, _static_terms
from quantark.asset.equity.product.option.snowball_config import BarrierConfig
from quantark.util.enum import ObservationType


def _config(**kw):
    base = dict(ko_barrier=[105.0, 104.0, 103.0, 102.0], ko_rate=[0.1, 0.11, 0.12, 0.13],
                ko_observation_type=ObservationType.DISCRETE, ko_observation_dates=[0.25, 0.5, 0.75, 1.0],
                ki_barrier=[80.0, 79.0], ki_observation_type=ObservationType.DISCRETE,
                ki_observation_dates=[0.1, 0.2])
    base.update(kw)
    return BarrierConfig(**base)


def _rolled(a, b):
    return _rolled_equal(_static_terms(a), _static_terms(b))


def test_an_aged_config_is_the_same_contract():
    original = _config()
    aged = _config(ko_barrier=[103.0, 102.0], ko_rate=[0.12, 0.13], ki_barrier=79.0,
                   ko_observation_dates=[0.25, 0.5], ki_observation_dates=[])
    assert _rolled(original, aged)
    assert _rolled(original, original)


def test_changed_levels_are_a_replacement():
    original = _config()
    assert not _rolled(original, _config(ko_barrier=[104.0, 102.0], ko_observation_dates=[0.25, 0.5]))
    assert not _rolled(original, _config(ko_rate=[0.12, 0.14], ko_observation_dates=[0.25, 0.5]))
    assert not _rolled(original, _config(ki_barrier=80.0))           # a spent side keeps its LAST value
    assert not _rolled(original, replace(original, disable_ko_after_ki=True))


# -- final review: a trimmed list must match its side's surviving records in the new contract -----------------------

def _scheduled(ko_levels, ko_times, ki_levels, ki_times, ko_barrier, ki_barrier):
    from quantark.asset.equity.product.option.observation_schedule import ObservationRecord, ObservationSchedule

    def schedule(levels, times):
        return ObservationSchedule(records=[ObservationRecord(observation_time=t, barrier=b)
                                            for t, b in zip(times, levels)])

    return _config(ko_barrier=ko_barrier, ko_rate=0.1, ki_barrier=ki_barrier,
                   ko_observation_dates=list(ko_times), ki_observation_dates=list(ki_times),
                   ko_observation_schedule=schedule(ko_levels, ko_times),
                   ki_observation_schedule=schedule(ki_levels, ki_times))


KO_LEVELS = [105.0, 104.0, 103.0, 102.0]
KI_LEVELS = [80.0, 79.0]


def _original():
    return _scheduled(KO_LEVELS, [0.25, 0.5, 0.75, 1.0], KI_LEVELS, [0.1, 0.2], list(KO_LEVELS), list(KI_LEVELS))


def _aged(ko_barrier, ki_barrier=79.0, ko_kept=2, ki_kept=0):
    return _scheduled(KO_LEVELS[4 - ko_kept:], [0.25, 0.5, 0.75, 1.0][4 - ko_kept:], KI_LEVELS[2 - ki_kept:],
                      [0.1, 0.2][2 - ki_kept:], ko_barrier, ki_barrier)


def test_a_list_trimmed_to_its_surviving_records_is_a_roll():
    assert _rolled(_original(), _aged([103.0, 102.0]))
    assert _rolled(_original(), _aged(102.0, ko_kept=0))                  # KO side spent: its last value


def test_the_scalar_form_needs_a_spent_side():
    """[105, 104, 103, 102] -> 102 while two KO observations remain: observation 3's level changed (103 -> 102)."""
    assert not _rolled(_original(), _aged(102.0))
    assert not _rolled(_original(), _aged([103.0, 102.0], ki_barrier=79.0, ki_kept=1))   # KI side live: list


def test_a_suffix_of_the_wrong_length_is_a_replacement():
    assert not _rolled(_original(), _aged([102.0]))                       # two KO records survive, one level
    assert not _rolled(_original(), _aged([104.0, 103.0, 102.0]))
