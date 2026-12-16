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

from quantark.asset.equity.engine.pde import KOResetSnowballPDESolver, PhoenixPDESolver, SnowballPDESolver
from quantark.asset.equity.engine.pde.snowball_pde_solver import latest_observation_time, observation_remains
from quantark.asset.equity.param import PDEParams
from quantark.asset.equity.product.option.phoenix_config import CouponBarrierConfig
from quantark.asset.equity.product.option.phoenix_option import PhoenixOption
from quantark.asset.equity.product.option.snowball_config import BarrierConfig
from quantark.asset.equity.product.option.snowball_option import SnowballOption
from quantark.util.enum import ObservationType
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


def _note(kind, ko_rate=0.15):
    config = BarrierConfig(
        ko_barrier=103.0, ko_rate=ko_rate, ko_observation_type=ObservationType.DISCRETE,
        ko_observation_dates=[i / 12 for i in range(1, 13)], ki_barrier=75.0,
        ki_observation_type=ObservationType.DISCRETE, ki_observation_dates=[i / 252 for i in range(1, 253)])
    terms = dict(initial_price=100.0, strike=100.0, maturity=1.0, barrier_config=config)
    if kind == "phoenix":
        return PhoenixOption(coupon_config=CouponBarrierConfig(coupon_barrier=80.0, coupon_rate=0.01), **terms)
    return SnowballOption(**terms)


@pytest.mark.parametrize("kind,solver_class", [("snowball", SnowballPDESolver), ("phoenix", PhoenixPDESolver)])
def test_an_engine_never_reads_the_records_of_another_contract_with_the_same_id(kind, solver_class, pricing_env):
    """An RFQ search prices throwaway copies on one engine, and Python gives a freed copy's id to the next one. A
    25 % Phoenix read the records of a 5 % one that way (a CI solve did not converge, 2026-12-16)."""
    solver, note = solver_class(PDEParams()), _note(kind, 0.05)
    low = solver.price(note, pricing_env)
    high = solver_class(PDEParams()).price(_note(kind, 0.25), pricing_env)
    assert high - low > 1.0
    note.__dict__.update(_note(kind, 0.25).__dict__)            # the same id now names another contract
    assert solver.price(note, pricing_env) == high


def test_a_product_known_by_its_id_alone_is_not_kept_after_the_solve(pricing_env):
    """A product without a content key costs a new resolve per solve; it never leaves records for its id."""
    class Keyless(PhoenixOption):
        cache_key = None

    phoenix, keyless = _note("phoenix"), _note("phoenix")
    keyless.__class__ = Keyless
    solver = PhoenixPDESolver(PDEParams())
    assert solver.price(keyless, pricing_env) == PhoenixPDESolver(PDEParams()).price(phoenix, pricing_env)
    assert len(solver._ko_records_cache) == len(solver._ki_profile_cache) == 0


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
