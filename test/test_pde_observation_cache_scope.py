"""The snowball family's observation caches are read once per solve scope, not once per time step.

The LRU key of these caches carries the whole product's frozen token (tens of thousands of nodes for a daily-KI
note), and a tuple re-hashes on every ``get`` / ``move_to_end``: read per step, that hashing was two thirds of a
24M snowball's scenario-grid build (measured 2026-12-06). The values are read from the solve's market-scope memo
instead, so the LRU is touched a bounded number of times per solve whatever the step count.
"""
import math
from collections import OrderedDict

import numpy as np
import pytest

from quantark.asset.equity.engine.pde import SnowballPDESolver
from quantark.asset.equity.engine.pde.snowball_pde_solver import latest_observation_time, observation_remains
from quantark.asset.equity.param import PDEParams
from quantark.util.numerical.time_nodes import same_instant

#: LRU reads one solve may make: a handful per scope, never one per step (a solve marches hundreds of steps).
MAX_LRU_READS_PER_SOLVE = 24


class CountingCache(OrderedDict):
    """An LRU that counts the reads that hash its key."""

    def __init__(self):
        super().__init__()
        self.reads = 0

    def get(self, key, default=None):
        self.reads += 1
        return super().get(key, default)

    def move_to_end(self, key, last=True):
        self.reads += 1
        return super().move_to_end(key, last)


def test_snowball_observation_caches_are_read_per_solve_not_per_step(snowball_daily_ki, pricing_env):
    reference = SnowballPDESolver(PDEParams()).price(snowball_daily_ki, pricing_env)
    solver = SnowballPDESolver(PDEParams())
    solver._ko_records_cache, solver._ki_profile_cache = CountingCache(), CountingCache()
    price = solver.price(snowball_daily_ki, pricing_env)
    assert price == reference                                  # bitwise: the memo returns the LRU's own objects
    assert 0 < solver._ko_records_cache.reads <= MAX_LRU_READS_PER_SOLVE
    assert 0 < solver._ki_profile_cache.reads <= MAX_LRU_READS_PER_SOLVE


def test_ko_reset_observation_caches_are_read_per_solve_not_per_step(ko_reset_product, pricing_env):
    from quantark.asset.equity.engine.pde import KOResetSnowballPDESolver

    reference = KOResetSnowballPDESolver(PDEParams()).price(ko_reset_product, pricing_env)
    solver = KOResetSnowballPDESolver(PDEParams())
    solver._pre_ko_records_cache, solver._post_ko_records_cache = CountingCache(), CountingCache()
    price = solver.price(ko_reset_product, pricing_env)
    assert price == reference
    assert 0 < solver._pre_ko_records_cache.reads <= MAX_LRU_READS_PER_SOLVE
    assert solver._post_ko_records_cache.reads <= MAX_LRU_READS_PER_SOLVE


def test_a_disabled_cache_still_resolves_on_every_read(snowball_daily_ki, pricing_env):
    solver = SnowballPDESolver(PDEParams(cache_enabled=False))
    solver._ko_records_cache, solver._ki_profile_cache = CountingCache(), CountingCache()
    solver.price(snowball_daily_ki, pricing_env)
    assert solver._ko_records_cache.reads == 0 and len(solver._ko_records_cache) == 0
    assert solver._ki_profile_cache.reads == 0 and len(solver._ki_profile_cache) == 0


def _scan(times, now):
    """The shipped test: is any observation at or after ``now``."""
    return any(t is not None and (float(t) > now or same_instant(float(t), now)) for t in times)


@pytest.mark.parametrize("seed", range(20))
def test_latest_observation_time_answers_exactly_what_the_scan_answers(seed):
    rng = np.random.default_rng(seed)
    times = list(rng.uniform(0.0, 2.0, size=int(rng.integers(0, 40))))
    times += [None, float("nan")] if seed % 2 else []
    latest = latest_observation_time(times)
    probes = list(rng.uniform(-0.1, 2.1, size=50))
    for t in [x for x in times if x is not None and not math.isnan(x)]:
        probes += [t, t - 5e-11, t + 5e-11, t - 2e-10, t + 2e-10, math.nextafter(t, 3.0), math.nextafter(t, -3.0)]
    for now in probes:
        assert observation_remains(latest, now) == _scan(times, now), (times, now)


def test_latest_observation_time_edge_lists():
    assert latest_observation_time([]) is None
    assert latest_observation_time([None, float("nan")]) is None
    assert observation_remains(None, 0.0) is False
    assert observation_remains(latest_observation_time([float("inf")]), 1e9) is True
    assert observation_remains(latest_observation_time([float("-inf")]), -1e9) is False
