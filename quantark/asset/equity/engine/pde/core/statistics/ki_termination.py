"""Event statistics of the knock-in-termination snowball on the PDE (spec 2026-12-10 N1, A1; family
``"ki_termination"``).

The value's two-surface march with the snowball's columns (``SnowballStatistics``): KO_0..KO_{n-1}, KIS, M0, M1, U0
per surface. The knocked-in surface is the termination TARGET (``ki_termination_snowball_pde_solver.py``): at each
knock-in record the statistics block of that surface is seeded -- every column 0, ``M1`` the record's termination
cash ``g(S) DF(t_i -> settlement_i)``, ``KIS`` the probability unit ``1 / DF(0, t_i)`` -- before the instant's
knock-out and knock-in stages, which then run on the block as on the value. So ``value = Σ_k payoff_k KO_k + M0 +
M1`` node for node, as on the snowball; the maturity row reads ``M0`` / ``U0``.

The split of the termination by knock-in record (the ``termination`` table) is the forward adjoint pass's
(``adjoint.forward_pass``): the exact transpose of the march carries the readout weights forward, and the duals the
knock-in stage moves onto the target at record ``i`` (after a same-instant knock-out took its share) price that
record's termination: probability ``Σ duals / DF(0, t_i)``, cash ``duals . seed_i``; the not-knocked-in surface's
knock-in-side row (a certain termination at the next record while one remains) adds its absorbed dual to the next
record, its cash at the row's value. The ``ki_settlement`` row is the total of the rows, placed at the last record
(as the MC's). Never pruned: the termination is the product's own outcome.
"""
from __future__ import annotations

from dataclasses import replace
from typing import Dict

import numpy as np

from quantark.asset.equity.engine.event_stats import (
    EventStatistics,
    KnockInStatistics,
    OutcomeRow,
    ReceivablesTable,
    TerminationDistribution,
    build_ki_termination_cash_ledger,
    ki_termination_observation_survival,
)
from quantark.asset.equity.engine.settlement_support import resolve_terminal_timing
from quantark.util.exceptions import PricingError
from quantark.util.numerical import Tolerance, same_instant

from . import adjoint
from . import event_statistics as es
from .snowball import SnowballBreach, SnowballStatistics
from .terminal import knocked_out_event_statistics as _snowball_knocked_out

__all__ = ["KITerminationStatistics", "KITerminationBreach", "knocked_out_event_statistics",
           "terminated_event_statistics", "with_termination_survival"]

_FAMILY = "ki_termination"


class KITerminationBreach(SnowballBreach):
    """The snowball's knock-out targets, plus the termination seed of the target surface's block."""

    def seed_termination(self, block, cash, record):
        """Overwrite ``block`` (the target surface's statistics columns) with ``record``'s termination: the cash in
        the knocked-in maturity column, the probability unit in ``KIS``, every other column 0."""
        s = self.stats
        L = s.layout
        block[...] = 0.0
        block[:, L.kis] = s.probability_unit(float(record.observation_time))
        block[:, L.maturity[1]] = cash


class KITerminationStatistics(SnowballStatistics):

    family = _FAMILY
    #: the forward pass keeps the knock-in stage's duals per instant (``ForwardResult.ki_duals``)
    records_knock_in_duals = True

    def __init__(self, prepared, streams):
        super().__init__(prepared, streams)
        records = (self.solver._get_cached_ki_settlements(self.env, self.product)
                   if self.product.has_ki_barrier else [])
        self.ki_records = sorted((r for r in records if r.observation_time is not None),
                                 key=lambda r: float(r.observation_time))

    def _breach(self):
        return KITerminationBreach(self)

    def probability_unit(self, t: float) -> float:
        """The ``KIS`` value at time ``t`` of a termination certain there: ``1 / DF(0, t)`` (its readout at the
        valuation instant is then the probability)."""
        return 1.0 / float(self.env.get_discount_factor(float(t)))

    # --- the march hooks ------------------------------------------------------------

    def terminal(self, states):
        """The value adapter's terminal stages on the block: the alive surface's maturity, the target seeded at a
        maturity knock-in record (else empty), then the snowball's terminal knock-out / knock-in in its order."""
        solver, product, env, L = self.solver, self.product, self.env, self.layout
        v0, v1 = states["stats_v0"], states["stats_v1"]
        num_t = len(self.t)
        tmp = np.zeros((len(self.x), 1))
        solver._set_terminal_condition_v0(tmp, self.x, self.s, product, env)
        v0[:, L.maturity[0]] = tmp[:, -1]
        v0[:, L.maturity_unit[0]] = 1.0
        v1[...] = 0.0
        record = solver._terminal_ki_record if product.has_ki_barrier else None
        if record is not None:
            solver._seed_termination(v1, record, self.s, product, env, self.breach)
        is_terminal_ki = product.has_ki_barrier and (num_t - 1) in solver._ki_observation_indices
        terminal_ko = solver._has_terminal_ko and solver._ko_terminal_record is not None
        ko_last = terminal_ko and is_terminal_ki and solver._ko_jump_goes_last(product)
        cols, names = self._ko_targets(v0, v1)
        if terminal_ko and not ko_last:
            solver._terminal_knock_out(cols, self.s, product, env, breach=self.breach, surfaces=names)
        if is_terminal_ki:
            solver._ki_columns(v0, v1, self.s, num_t - 1, num_t, product)
        if ko_last:
            solver._terminal_knock_out(cols, self.s, product, env, breach=self.breach, surfaces=names)

    def _ki_rows(self, current, r_lo0, r_up0, r_lo1, r_up1, edges, knocked_in_edge):
        """The snowball's unit rows, except the not-knocked-in surface's knock-in edge where the price's row
        terminates the note: there ``KIS`` is the probability unit at the row's time (the termination is certain
        at the next record)."""
        super()._ki_rows(current, r_lo0, r_up0, r_lo1, r_up1, edges, knocked_in_edge)
        if knocked_in_edge:
            r_lo0[self.layout.kis] = self.probability_unit(current)

    # --- the readout ----------------------------------------------------------------

    def read_statistics(self, states, captures, pv):
        L, env, product, solver = self.layout, self.env, self.product, self.solver
        at = self._reader(states, captures)
        observations = es.observation_table(env, self.ko_records, np.array([at(c) for c in L.ko]))
        terminal = resolve_terminal_timing(product, env)
        det = float(terminal.determination_time)
        maturity = es.outcome_row(env, probability=at(L.maturity_unit[0]) / float(env.get_discount_factor(det)),
                                  discounted=at(L.maturity[0]), time=det, payment_time=float(terminal.payment_time),
                                  date=terminal.determination_date, payment_date=terminal.payment_date)
        unavailable: Dict[str, str] = {}
        if self.ki_records:
            probability, cash, knock_in, ki_table = self._forward_split(states, captures, unavailable)
        else:
            probability = cash = np.zeros(0)
            knock_in, ki_table = es.knock_in_fields(es.KnockInRule.NO_KNOCK_IN, want=True, probability_no_ko=0.0,
                                                    expected_loss=0.0, unavailable=unavailable)
        termination, ki_settlement = termination_tables(self.ki_records, env, probability, cash, observations,
                                                        terminal)
        if self.ki_records:
            knock_in = KnockInStatistics(probability=knock_in.probability, probability_no_ko=ki_settlement.probability,
                                         expected_time=knock_in.expected_time,
                                         expected_loss=_expected_loss(product, env, termination))
        lifetime = (float(np.sum(observations.probability * observations.times)) + maturity.probability * det
                    + float(np.sum(termination.probability * termination.times)))
        return _assemble(solver, pv, observations, maturity, ki_settlement, knock_in, ki_table, termination,
                         lifetime, unavailable)

    def _forward_split(self, states, captures, unavailable):
        """``(probability, discounted cash)`` per knock-in record, and the knock-in fields, from one forward pass."""
        runner = getattr(self, "forward_runner", None)
        result = runner() if runner is not None else adjoint.forward_pass(self, states, captures)
        self.forward_runner = lambda: result
        try:
            probability_total, expected_time, ki_table, reason = adjoint.knock_in_from_forward_pass(
                self, states, captures)
        finally:
            if runner is None:
                del self.forward_runner
            else:
                self.forward_runner = runner
        times = np.array([float(r.observation_time) for r in self.ki_records], dtype=float)
        if ki_table.times.size != times.size or np.any(np.abs(ki_table.times - times) >= Tolerance.ZERO):
            raise PricingError("the forward pass's knock-in rows are not the product's knock-in settlement records")
        if reason is not None:
            unavailable["knock_in.expected_time"] = reason
        probability = np.asarray(ki_table.probability, dtype=float)
        cash = self._termination_cash(result)
        knock_in = KnockInStatistics(probability=probability_total, probability_no_ko=probability_total,
                                     expected_time=expected_time, expected_loss=0.0)
        return probability, cash, knock_in, ki_table

    def _termination_cash(self, result) -> np.ndarray:
        """The discounted termination cash per record: the knock-in stage's duals against the record's seed, plus
        each knock-in-side row's absorbed dual at that row's value, on the next record at or after the row."""
        solver, product, env = self.solver, self.product, self.env
        layout, tau, t = self.prepared.layout, float(self.tau), result.times
        times = np.array([float(r.observation_time) for r in self.ki_records], dtype=float)
        cash = np.zeros(times.size)
        duals = result.ki_duals or {}
        for k, record in enumerate(self.ki_records):
            j = (result.column_of(float(record.observation_time)) if result.column_of is not None
                 else adjoint._column_of(layout, float(record.observation_time), tau))
            moved = duals.get(j)
            if moved is not None:
                seed = solver._termination_cash(product, env, self.s, record)
                cash[k] += float(moved @ seed)
        row_of_step = np.searchsorted(times, t[:-1] - Tolerance.ZERO, side="left")
        for j in np.flatnonzero(result.ki_edge[:-1] != 0.0):
            row = int(row_of_step[j])
            if row >= times.size:
                raise PricingError(f"knock-in-side edge mass at t = {float(t[j])!r} after the last knock-in record")
            lower, _ = self._value_rows("v0", int(j), tau - float(t[j]))
            cash[row] += float(result.ki_edge[j]) * float(lower.value)
        return cash


# --- the tables -----------------------------------------------------------------------------------------------


def termination_tables(records, env, probability, cash, observations, terminal):
    """``(TerminationDistribution, ki_settlement row)`` from the per-record probability and discounted cash: cash to
    pay at each record's settlement; survival after each record drops by every knock-out at or before it (a
    knock-out at the record's own instant wins the tie) and every termination; the row is their total at the last
    record (no record: a zero row at the terminal timing)."""
    times = np.array([float(r.observation_time) for r in records], dtype=float)
    payment = np.array([float(r.settlement_time) for r in records], dtype=float)
    probability = np.asarray(probability, dtype=float)
    cash = np.asarray(cash, dtype=float)
    to_pay = es.to_pay(env, cash, payment) if times.size else np.zeros(0)
    ko_times = np.asarray(observations.times, dtype=float)
    ko_probability = np.asarray(observations.probability, dtype=float)
    order = np.argsort(ko_times, kind="stable")
    cumulative_ko = np.concatenate([[0.0], np.cumsum(ko_probability[order])])
    ko_by_row = cumulative_ko[np.searchsorted(ko_times[order], times + Tolerance.ZERO, side="right")]
    termination = TerminationDistribution(
        times=times, payment_times=payment, dates=es.all_dates(r.observation_date for r in records),
        payment_dates=es.all_dates(r.settlement_date for r in records), event=("ki_settlement",) * int(times.size),
        probability=probability, discounted_cash=cash, cash_to_pay=to_pay, survival_times=times,
        survival=1.0 - ko_by_row - np.cumsum(probability))
    if times.size:
        last = records[int(np.argmax(times))]
        timing = dict(time=float(last.observation_time), payment_time=float(last.settlement_time),
                      date=last.observation_date, payment_date=last.settlement_date)
    else:
        timing = dict(time=float(terminal.determination_time), payment_time=float(terminal.payment_time),
                      date=terminal.determination_date, payment_date=terminal.payment_date)
    ki_settlement = OutcomeRow(probability=float(np.sum(probability)), discounted_cash=float(np.sum(cash)),
                               cash_to_pay=float(np.sum(to_pay)), **timing)
    return termination, ki_settlement


def with_termination_survival(observations, termination):
    """``observations`` with the knock-in-termination survival: after each knock-out row it drops by every
    termination at or before the row's instant too (``ki_termination_observation_survival``: one at the row's own
    instant counts, the knock-out having won the tie). A note terminated at valuation reads 0 on every row."""
    return replace(observations, survival=ki_termination_observation_survival(
        observations.times, observations.probability, termination.times, termination.probability))


def _expected_loss(product, env, termination) -> float:
    """``Σ_i principal DF(settlement_i) P_i - cash_i``: the discounted downside of each termination at its own
    settlement (``principal`` 0 when excluded)."""
    principal = (float(product.initial_price) * float(product.contract_multiplier)
                 if product.payoff_config.include_principal else 0.0)
    df = np.array([float(env.get_discount_factor(float(t))) for t in termination.payment_times], dtype=float)
    return float(np.sum(principal * df * termination.probability) - np.sum(termination.discounted_cash))


def _assemble(solver, pv, observations, maturity, ki_settlement, knock_in, ki_table, termination, lifetime,
              unavailable) -> EventStatistics:
    observations = with_termination_survival(observations, termination)
    receivables = ReceivablesTable.empty()
    ledger = build_ki_termination_cash_ledger(observations=observations, maturity=maturity, termination=termination,
                                              receivables=receivables)
    return EventStatistics(
        product_family=_FAMILY, pv=float(pv), observations=observations, coupons=None, maturity=maturity,
        ki_settlement=ki_settlement, knock_in=knock_in, ki_table=ki_table, termination=termination,
        receivables=receivables, ledger=ledger, expected_lifetime=float(lifetime),
        provenance=solver._native_provenance(), unavailable=unavailable)


# --- terminal outcomes at the valuation instant ------------------------------------------------------------------


def knocked_out_event_statistics(solver, product, env, request, decision, pv=None) -> EventStatistics:
    """A knock-out decided at valuation (it wins a tie with a knock-in there): the snowball's knocked-out outcome,
    with a zero termination row per knock-in record."""
    stats = _snowball_knocked_out(solver, product, env, request, decision, pv=pv)
    records = sorted((r for r in (solver._get_cached_ki_settlements(env, product) if product.has_ki_barrier else [])
                      if r.observation_time is not None), key=lambda r: float(r.observation_time))
    n = len(records)
    terminal = resolve_terminal_timing(product, env)
    termination, ki_settlement = termination_tables(records, env, np.zeros(n), np.zeros(n), stats.observations,
                                                    terminal)
    return _assemble(solver, stats.pv, stats.observations, stats.maturity, ki_settlement, stats.knock_in,
                     stats.ki_table, termination, stats.expected_lifetime, dict(stats.unavailable))


def terminated_event_statistics(solver, product, env, request, decision, pv=None) -> EventStatistics:
    """A knock-in decided at valuation terminated the note: one termination row of probability 1 on the deciding
    record (its settlement amount, discounted from the record's settlement), every other outcome 0."""
    value = solver._termination_value_now(decision, env) if pv is None else float(pv)
    if pv is None and request.external_pv is not None:
        value = float(request.external_pv)
    tau = float(product.get_maturity(env))
    ko_records = solver._filter_observations_by_tau(product.resolve_ko_observations(env), tau)
    observations = es.observation_table(env, ko_records, np.zeros(len(ko_records)))
    terminal = resolve_terminal_timing(product, env)
    det = float(terminal.determination_time)
    maturity = es.outcome_row(env, probability=0.0, discounted=0.0, time=det,
                              payment_time=float(terminal.payment_time), date=terminal.determination_date,
                              payment_date=terminal.payment_date)
    records = sorted((r for r in solver._get_cached_ki_settlements(env, product) if r.observation_time is not None),
                     key=lambda r: float(r.observation_time))
    deciding = decision.ki_record
    row = next((k for k, r in enumerate(records) if r is deciding), None)
    if row is None:
        row = next(k for k, r in enumerate(records) if same_instant(r.observation_time, deciding.observation_time))
    probability = np.zeros(len(records))
    cash = np.zeros(len(records))
    probability[row] = 1.0
    cash[row] = solver._termination_value_now(decision, env)
    termination, ki_settlement = termination_tables(records, env, probability, cash, observations, terminal)
    unavailable: Dict[str, str] = {}
    knock_in, ki_table = es.knock_in_fields(es.KnockInRule.KNOCKED_IN_NOW, want=True, probability_no_ko=1.0,
                                            expected_loss=_expected_loss(product, env, termination),
                                            unavailable=unavailable,
                                            valuation_dates=es.at_valuation_dates(product, env))
    lifetime = float(np.sum(termination.probability * termination.times))
    return _assemble(solver, value, observations, maturity, ki_settlement, knock_in, ki_table, termination, lifetime,
                     unavailable)
