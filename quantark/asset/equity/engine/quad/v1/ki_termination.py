"""
QUAD V1 engine for the knock-in-termination snowball (spec 2026-12-10 N1): a discrete knock-in ENDS the note.

The snowball's two-state recursion (``SnowballQuadEngine``), with the knocked-in state read differently. The note has
no knocked-in state: a knock-in observed on a record strictly before any knock-out terminates it and pays
``get_knock_in_settlement(S)`` on that record's close, at the record's settlement. So the second surface ``v_in`` is
the TERMINATION TARGET (as on the PDE, ``ki_termination_snowball_pde_solver.py``):

* at each discrete knock-in record t_i it is SEEDED (``_seed_knocked_in``) with the record's termination cash
  ``g(S) DF(t_i -> settlement_i)`` (``g = get_knock_in_settlement``) on the points the observation is applied to --
  the lattice, or the exact first step's quadrature nodes -- before every other stage of that instant;
* the snowball's own observation then runs unchanged (``_apply_observation``): the knock-out on both surfaces (so a
  knock-out observed at the same instant wins the tie on the target too, D12(c)), then the knock-in, which writes the
  target into the not-knocked-in surface below the barrier with the snowball's own cell-average projection;
* elsewhere the target is scratch: nothing reads it before the next record overwrites it (its maturity seed is zero),
  and the note is never knocked in at valuation -- a knock-in at the valuation instant is a termination decided on
  the known spot (``KnockInTerminationSnowballOption.decide_observations_at_valuation``).

Without knock-in records nothing is seeded and the recursion is the plain snowball's.

Statistics (family ``"ki_termination"``, spec A1): the forward adjoint pass of the march (``adjoint.forward_pass``)
transposes the seed (``EventStep.seed_in``): the dual the knock-in moves onto the target at record i prices that
record's termination, ``dual . seed_i`` its discounted cash, its sum over ``DF(t_i)`` its probability -- the
snowball's first knock-in mass at the record (``statistics.knock_in_table``), so the per-record termination table and
the knock-in table are one set of numbers. ``pv`` is ``price()``.

Not implemented (``NotImplementedError``, TODO(owner)): knock-in records sharing one env instant,
the BGK knock-in approximation, the stacked statistics route. Continuous knock-in monitoring is refused by the
product.
"""
from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np

from quantark.asset.equity.engine.event_stats import (
    EventStatistics,
    KnockInStatistics,
    ReceivablesTable,
    build_ki_termination_cash_ledger,
)
from quantark.asset.equity.engine.pde.core.statistics import event_statistics as es
from quantark.asset.equity.engine.pde.core.statistics.ki_termination import (
    termination_tables,
    with_termination_survival,
)
from quantark.asset.equity.engine.quad.v1 import statistics as v1_statistics
from quantark.asset.equity.engine.quad.v1.adapters import resolve_structured_payment_timings
from quantark.asset.equity.engine.quad.v1.march import _node_sweep
from quantark.asset.equity.engine.quad.v1.snowball import SnowballQuadEngine
from quantark.asset.equity.engine.settlement_support import resolve_terminal_timing
from quantark.asset.equity.product.option.ki_termination_snowball_option import KnockInTerminationSnowballOption
from quantark.asset.equity.product.option.observation_schedule import (
    ResolvedObservationRecord,
    at_valuation_instant,
    same_instant_ko_groups,
)
from quantark.priceenv.term_sampling import make_df_fn
from quantark.util.enum import ObservationType, ProtectionType
from quantark.util.enum.engine_enums import KnockInMonitoringMode
from quantark.util.exceptions import PricingError, ValidationError
from quantark.util.numerical import Tolerance, same_instant, validate_positive

__all__ = ["KITerminationSnowballQuadEngine"]

_FAMILY = "ki_termination"

#: clear-all bound of the per-solve settlement memo (the lattice and the exact first step's nodes)
_SETTLEMENT_MEMO_MAX_ENTRIES = 8


def _terminates(product) -> bool:
    return isinstance(product, KnockInTerminationSnowballOption)


class KITerminationSnowballQuadEngine(SnowballQuadEngine):
    """QUAD V1 for ``KnockInTerminationSnowballOption``: the not-knocked-in surface + the termination target (module
    doc). Any other snowball is priced as ``SnowballQuadEngine`` prices it."""

    @staticmethod
    def _fresh_solve_caches() -> dict:
        caches = SnowballQuadEngine._fresh_solve_caches()
        caches["_settlement_memo"] = {}
        return caches

    # --- cash-leg folding --------------------------------------------------------------------------------------

    #: the folded cash per knock-in record of a running folded solve, by observation time; empty on every other call
    _fold_ki: Dict[float, float] = {}

    def _bound_ki(self, product, pricing_env, fold) -> Dict[float, float]:
        if fold is None or not product.has_ki_barrier:
            return {}
        records = self._fold_in_life(product.resolve_ki_settlements(pricing_env), product.get_maturity(pricing_env))
        amounts = fold.bind_ki_terminations([(float(r.observation_time), float(r.settlement_time)) for r in records])
        return {float(r.observation_time): float(a) for r, a in zip(records, amounts)}

    def _folded_ki(self, record) -> float:
        if not self._fold_ki:
            return 0.0
        t = float(record.observation_time)
        return next(v for key, v in self._fold_ki.items() if same_instant(key, t))

    def _bind_ki_terminal(self, fold, terminal) -> float:
        """No knocked-in maturity: the note ends at its knock-in records (``_bound_ki``)."""
        return 0.0 if fold.ki_terminations else super()._bind_ki_terminal(fold, terminal)

    def _validate_product(self, product) -> None:
        super()._validate_product(product)
        if not (_terminates(product) and product.has_ki_barrier):
            return
        config = product.barrier_config
        if config.ki_continuous or config.ki_observation_type != ObservationType.DISCRETE:
            # a config changed since construction (the product refuses continuous monitoring there)
            raise ValidationError("KnockInTerminationSnowballOption supports DISCRETE knock-in monitoring only")
        if self._ki_monitoring_mode() is KnockInMonitoringMode.BGK_APPROXIMATION:
            # TODO(owner): the BGK shift replaces the records by a continuous barrier, which has no termination
            # settlement on a record's close.
            raise NotImplementedError(
                "KnockInMonitoringMode.BGK_APPROXIMATION is not implemented for a KnockInTerminationSnowballOption"
            )

    @classmethod
    def _shared_ki_instants(cls, product, ki_records) -> dict:
        shared = super()._shared_ki_instants(product, ki_records)
        if shared and _terminates(product):
            # TODO(owner): knock-in records sharing an env instant terminate on the first breached record in contract
            # order, each with its own settlement: a piecewise seed per instant and the statistics' split.
            raise NotImplementedError(
                "knock-in records sharing one instant are not implemented for a KnockInTerminationSnowballOption on "
                "the QUAD V1 engine"
            )
        return shared

    def _shared_ko_instants(self, product, ko_records) -> dict:
        """The plain Snowball's same-instant knock-out groups (0.16.0 D6): the knock-out leg is the snowball's."""
        if _terminates(product):
            return self._instants_of(ko_records, lambda records: same_instant_ko_groups(
                records, bool(product.is_reverse))[0])
        return super()._shared_ko_instants(product, ko_records)

    # --- the valuation instant ---------------------------------------------------------------------------------

    def _is_knocked_in_at_valuation(self, product, spot, pricing_env, ki_continuous, ki_records=()) -> bool:
        """Never for this product: a knock-in at the valuation instant terminates the note (decided before the
        march, ``_valuation_termination``)."""
        if _terminates(product):
            return False
        return super()._is_knocked_in_at_valuation(product, spot, pricing_env, ki_continuous, ki_records)

    @staticmethod
    def _valuation_termination(product, pricing_env):
        """The product's decision at the valuation instant when a knock-in record there terminates the note (a
        knock-out there wins the tie), else ``None``."""
        if not product.has_ki_barrier:
            return None
        records = product.resolve_ki_observations(pricing_env)
        if not any(rec.observation_time is not None and at_valuation_instant(rec.observation_time)
                   for rec in records):
            return None
        decision = product.decide_observations_at_valuation(float(pricing_env.spot), pricing_env)
        return decision if decision.terminated_at_knock_in else None

    @staticmethod
    def _termination_value_now(decision, pricing_env) -> float:
        """A termination the valuation instant decided: its settlement amount, discounted from the knock-in record's
        settlement."""
        settlement_time = decision.ki_record.settlement_time
        amount = float(decision.settlement_amount)
        if settlement_time is not None and settlement_time > 0.0:
            return amount * float(pricing_env.get_discount_factor(settlement_time))
        return amount

    def _recording_settlements(self, product, pricing_env, ko_records):
        if _terminates(product) and product.has_ki_barrier:
            return [*ko_records, *product.resolve_ki_settlements(pricing_env)]
        return ko_records

    def _price_once(self, product, pricing_env, *, fold=None) -> float:
        if not _terminates(product):
            return super()._price_once(product, pricing_env, fold=fold)
        if pricing_env is None:
            raise PricingError("PricingEnvironment is required for KITerminationSnowballQuadEngine.")
        self._validate_product(product)
        self._settlement_memo = {}
        spot = pricing_env.spot
        maturity = product.get_maturity(pricing_env)
        validate_positive(spot, "spot")
        validate_positive(maturity, "maturity", allow_zero=True)
        self._require_resolvable_time(maturity)
        if maturity <= 0.0:
            if getattr(self, "record_backward_grids", False):
                self._backward_grids = {}
            self._refuse_expired_fold(fold)
            return self._expired_value(product, pricing_env)
        decision = self._valuation_termination(product, pricing_env)
        if decision is not None:
            if getattr(self, "record_backward_grids", False):
                self._backward_grids = {}
            value = self._termination_value_now(decision, pricing_env)
            if fold is not None:
                bound = self._bound_ki(product, pricing_env, fold)
                record = decision.ki_record
                cash = next(v for t, v in bound.items() if same_instant(t, float(record.observation_time)))
                value += cash * self._termination_unit(pricing_env, record)
            return value
        self._fold_ki = self._bound_ki(product, pricing_env, fold)
        try:
            return super()._price_once(product, pricing_env, fold=fold)
        finally:
            self._fold_ki = {}

    @staticmethod
    def _expired_value(product, pricing_env) -> float:
        """Zero time to maturity: the pending observations decided on the spot -- a knock-out (it wins a tie), else a
        knock-in that terminates the note, else the never-knocked-in redemption at its payment."""
        spot = float(pricing_env.spot)
        decision = product.decide_observations_at_valuation(spot, pricing_env)
        if decision.knocked_out:
            record = decision.ko_record
            settlement = record.settlement_time
            discount = (pricing_env.get_discount_factor(settlement)
                        if settlement is not None and settlement > 0.0 else 1.0)
            return float(record.payoff) * float(discount)
        if decision.terminated_at_knock_in:
            return KITerminationSnowballQuadEngine._termination_value_now(decision, pricing_env)
        redemption = product.get_payoff(spot, pricing_env, knocked_in=False)
        return float(redemption) * float(resolve_terminal_timing(product, pricing_env).payment_df)

    # --- the termination target --------------------------------------------------------------------------------

    def _terminal_cash_surfaces(self, product, pricing_env, spot_grid):
        """``(target, not knocked in)`` at maturity: the target is empty there (a maturity knock-in record seeds it
        at its observation), the not-knocked-in redemption is the snowball's."""
        if not _terminates(product):
            return super()._terminal_cash_surfaces(product, pricing_env, spot_grid)
        v0_cash = self._maturity_payoff_v0_cash(product, pricing_env, spot_grid)
        return np.zeros(np.shape(spot_grid), dtype=float), v0_cash

    def _settlement_on(self, product, pricing_env, spot_values) -> np.ndarray:
        """``get_knock_in_settlement`` on ``spot_values`` (one product call per point), memoised per solve."""
        points = np.ascontiguousarray(spot_values, dtype=float)
        memo = self.__dict__.setdefault("_settlement_memo", {})
        key = (id(product), id(pricing_env), points.tobytes())
        hit = memo.get(key)
        if hit is None or hit[0] is not product or hit[1] is not pricing_env:
            if len(memo) >= _SETTLEMENT_MEMO_MAX_ENTRIES:
                memo.clear()
            values = _node_sweep(product, points,
                                 lambda s: product.get_knock_in_settlement(float(s), pricing_env))
            values.setflags(write=False)
            hit = memo[key] = (product, pricing_env, values)
        return hit[2]

    def _termination_unit(self, pricing_env, record) -> float:
        """One paid at the record's settlement (its observation when it resolves none), valued at its observation:
        ``DF(t_i -> settlement_i)``."""
        t = float(record.observation_time)
        settlement = t if record.settlement_time is None else float(record.settlement_time)
        return float(self._ko_discount(t, settlement, make_df_fn(pricing_env)))

    def _termination_cash(self, product, pricing_env, spot_values, record) -> np.ndarray:
        """Extend a constant breach branch across the cut for the jump quadrature.

        A fixed-loss note reaches its put floor exactly at the highest KI.
        Sampling the unfloored put on the two safe-side stencil nodes would
        charge a spot-dependent amount even though every KI pays the floor.
        """
        discount = self._termination_unit(pricing_env, record)
        if (product.payoff_config.protection_type == ProtectionType.PARTIAL
                and product.airbag_config.airbag_barrier is None):
            barrier = float(record.barrier)
            inside = np.nextafter(barrier, np.inf if product.is_reverse else 0.0)
            if ((inside > product.strike if product.is_reverse else inside < product.strike)
                    and product.get_knock_in_settlement_delta(inside, pricing_env) == 0.0):
                cash = product.get_knock_in_settlement(barrier, pricing_env) + self._folded_ki(record)
                return np.full_like(spot_values, cash * discount, dtype=float)
        cash = self._settlement_on(product, pricing_env, spot_values)
        if self._fold_ki:
            cash = cash + self._folded_ki(record)
        return cash * discount

    def _seed_knocked_in(self, product, pricing_env, spot_values, ki_record, v_in):
        if ki_record is None or not _terminates(product):
            return super()._seed_knocked_in(product, pricing_env, spot_values, ki_record, v_in)
        return self._termination_cash(product, pricing_env, spot_values, ki_record)

    def _knocked_in_seed_log(self, product, pricing_env, spot_values, ki_record) -> Optional[dict]:
        if ki_record is None or not _terminates(product):
            return super()._knocked_in_seed_log(product, pricing_env, spot_values, ki_record)
        return {"cash": self._termination_cash(product, pricing_env, spot_values, ki_record)}

    def _knocked_in_seed_levels(self, product, pricing_env, ki_record) -> list:
        """The settlement's kinks (strike, airbag, where the loss reaches the floor): ``g`` is the knocked-in maturity
        redemption, so they are its ``_terminal_levels``."""
        if ki_record is None or not _terminates(product):
            return super()._knocked_in_seed_levels(product, pricing_env, ki_record)
        return self._terminal_levels(product, pricing_env)

    # --- statistics --------------------------------------------------------------------------------------------

    def _compute_event_stats(self, product, pricing_env, *, streams=None, pv=None, _route=None):
        if not _terminates(product):
            return super()._compute_event_stats(product, pricing_env, streams=streams, pv=pv, _route=_route)
        if self._resolve_v1_route(_route) == "stacked":
            # TODO(owner): the stacked route marches one backward column per outcome; the per-record termination
            # split would need two columns per knock-in record.
            raise NotImplementedError(
                "the stacked QUAD V1 statistics route has no per-record knock-in termination split; the forward "
                "adjoint pass reads it"
            )
        if pricing_env is None:
            raise PricingError("PricingEnvironment is required for KITerminationSnowballQuadEngine.")
        self._validate_product(product)
        self._settlement_memo = {}
        maturity = product.get_maturity(pricing_env)
        validate_positive(maturity, "maturity", allow_zero=True)
        if maturity > 0.0:
            decision = self._valuation_termination(product, pricing_env)
            if decision is not None:
                return self._terminated_statistics(product, pricing_env, decision, pv=pv)
        return super()._compute_event_stats(product, pricing_env, streams=streams, pv=pv, _route=_route)

    def _statistics_of_seeded_march(self, product) -> bool:
        return _terminates(product)

    @staticmethod
    def _termination_records(product, pricing_env) -> List[ResolvedObservationRecord]:
        """The knock-in records ahead with their settlements, ascending in time."""
        records = product.resolve_ki_settlements(pricing_env) if product.has_ki_barrier else []
        return sorted((r for r in records if r.observation_time is not None), key=lambda r: float(r.observation_time))

    def _seeded_march_statistics(self, product, pricing_env, *, pv, observations, maturity, terminal, log, forward,
                                 horizon, ki_records) -> EventStatistics:
        """The march's outcomes with the knock-in termination split per record (module doc)."""
        unavailable: Dict[str, str] = {}
        records = self._termination_records(product, pricing_env)
        if records:
            total, expected_time, ki_table, reason = v1_statistics.knock_in_table(
                product, pricing_env, log, horizon=horizon, continuous=False, ki_records=ki_records, result=forward)
            times = np.array([float(r.observation_time) for r in records], dtype=float)
            if ki_table.times.size != times.size or np.any(np.abs(ki_table.times - times) >= Tolerance.ZERO):
                raise PricingError("the forward pass's knock-in rows are not the product's knock-in settlement records")
            if reason is not None:
                unavailable["knock_in.expected_time"] = reason
            probability = np.asarray(ki_table.probability, dtype=float)
            cash = self._seeded_cash(forward, times)
        else:
            probability = cash = np.zeros(0)
        termination, ki_settlement = termination_tables(records, pricing_env, probability, cash, observations,
                                                        terminal)
        if records:
            knock_in = KnockInStatistics(probability=total, probability_no_ko=ki_settlement.probability,
                                         expected_time=expected_time,
                                         expected_loss=_expected_loss(product, pricing_env, termination))
        else:
            knock_in, ki_table = es.knock_in_fields(es.KnockInRule.NO_KNOCK_IN, want=True, probability_no_ko=0.0,
                                                    expected_loss=0.0, unavailable=unavailable)
        lifetime = (float(np.sum(observations.probability * observations.times))
                    + maturity.probability * maturity.time + float(np.sum(termination.probability * termination.times)))
        return _assemble(pv, observations, maturity, ki_settlement, knock_in, ki_table, termination, lifetime,
                         unavailable)

    @staticmethod
    def _seeded_cash(forward, times: np.ndarray) -> np.ndarray:
        """The discounted termination cash per record: the seed's mass at the record's step (zero where nothing
        knocks in there: a record at the valuation instant, decided before the march)."""
        cash = np.zeros(times.size)
        used = set()
        for k, x in enumerate(times):
            hit = np.flatnonzero(np.abs(forward.times - x) < Tolerance.ZERO)
            if hit.size and int(hit[0]) in forward.seeded_in:
                cash[k] = forward.seeded_in[int(hit[0])]["cash"]
                used.add(int(hit[0]))
        stray = sorted(set(forward.seeded_in) - used)
        if stray:
            raise PricingError(f"seeded knock-in steps at t = {forward.times[stray].tolist()} are not the product's "
                               "knock-in records")
        return cash

    def _decided_statistics(self, product, pricing_env, observations, *, pv, streams, terminal, coupons=None,
                            unavailable=None):
        """A knock-out decided at the valuation instant (it wins a tie with a knock-in there): the snowball's
        knocked-out outcome, with a zero termination row per knock-in record."""
        if not _terminates(product):
            return super()._decided_statistics(product, pricing_env, observations, pv=pv, streams=streams,
                                               terminal=terminal, coupons=coupons, unavailable=unavailable)
        unavailable = {} if unavailable is None else unavailable
        maturity = es.outcome_row(pricing_env, time=float(terminal.determination_time),
                                  payment_time=float(terminal.payment_time), date=terminal.determination_date,
                                  payment_date=terminal.payment_date, probability=0.0, discounted=0.0)
        records = self._termination_records(product, pricing_env)
        n = len(records)
        termination, ki_settlement = termination_tables(records, pricing_env, np.zeros(n), np.zeros(n), observations,
                                                        terminal)
        rule = es.knock_in_rule(product, knocked_out_now=True, knocked_in_now=False)
        knock_in, ki_table = es.knock_in_fields(rule, want=True, probability_no_ko=0.0, expected_loss=0.0,
                                                unavailable=unavailable, forward=None,
                                                valuation_dates=es.at_valuation_dates(product, pricing_env))
        lifetime = float(np.sum(observations.probability * observations.times))
        return _assemble(pv, observations, maturity, ki_settlement, knock_in, ki_table, termination, lifetime,
                         unavailable)

    def _terminated_statistics(self, product, pricing_env, decision, *, pv=None) -> EventStatistics:
        """A knock-in decided at valuation terminated the note: one termination row of probability 1 on the deciding
        record (its settlement amount, discounted from the record's settlement), every other outcome 0."""
        value = self._termination_value_now(decision, pricing_env)
        ko_records = product.resolve_ko_observations(pricing_env)
        observations = es.observation_table(pricing_env, ko_records, np.zeros(len(ko_records)))
        terminal = resolve_structured_payment_timings(product, pricing_env, ko_records).terminal
        maturity = es.outcome_row(pricing_env, time=float(terminal.determination_time),
                                  payment_time=float(terminal.payment_time), date=terminal.determination_date,
                                  payment_date=terminal.payment_date, probability=0.0, discounted=0.0)
        records = self._termination_records(product, pricing_env)
        deciding = decision.ki_record
        row = next((k for k, r in enumerate(records) if r is deciding), None)
        if row is None:
            row = next(k for k, r in enumerate(records) if at_valuation_instant(r.observation_time))
        probability = np.zeros(len(records))
        cash = np.zeros(len(records))
        probability[row] = 1.0
        cash[row] = value
        termination, ki_settlement = termination_tables(records, pricing_env, probability, cash, observations,
                                                        terminal)
        unavailable: Dict[str, str] = {}
        knock_in, ki_table = es.knock_in_fields(es.KnockInRule.KNOCKED_IN_NOW, want=True, probability_no_ko=1.0,
                                                expected_loss=_expected_loss(product, pricing_env, termination),
                                                unavailable=unavailable,
                                                valuation_dates=es.at_valuation_dates(product, pricing_env))
        lifetime = float(np.sum(termination.probability * termination.times))
        return _assemble(value if pv is None else pv, observations, maturity, ki_settlement, knock_in, ki_table,
                         termination, lifetime, unavailable)

    def __repr__(self) -> str:
        return "KITerminationSnowballQuadEngine()"


def _expected_loss(product, env, termination) -> float:
    """``Σ_i principal DF(settlement_i) P_i - cash_i``: the discounted downside of each termination at its own
    settlement (``principal`` 0 when excluded)."""
    principal = (float(product.initial_price) * float(product.contract_multiplier)
                 if product.payoff_config.include_principal else 0.0)
    df = np.array([float(env.get_discount_factor(float(t))) for t in termination.payment_times], dtype=float)
    return float(np.sum(principal * df * termination.probability) - np.sum(termination.discounted_cash))


def _assemble(pv, observations, maturity, ki_settlement, knock_in, ki_table, termination, lifetime,
              unavailable) -> EventStatistics:
    # a termination ends the note: it leaves the knock-out rows' survival too (one at a row's instant included)
    observations = with_termination_survival(observations, termination)
    receivables = ReceivablesTable.empty()
    ledger = build_ki_termination_cash_ledger(observations=observations, maturity=maturity, termination=termination,
                                              receivables=receivables)
    return EventStatistics(
        product_family=_FAMILY, pv=float(pv), observations=observations, coupons=None, maturity=maturity,
        ki_settlement=ki_settlement, knock_in=knock_in, ki_table=ki_table, termination=termination,
        receivables=receivables, ledger=ledger, expected_lifetime=float(lifetime),
        provenance=v1_statistics.PROVENANCE, unavailable=unavailable)
