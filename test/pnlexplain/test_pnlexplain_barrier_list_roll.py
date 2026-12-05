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
