"""The KO-reset statistics in the value mode (spec 3B §5.4; decision 6; unified event statistics T12).

Columns per surface (``ColumnLayout(n_pre, n_post, ki=False, leg=True, two_maturities=True)``): the
pre-schedule knock-outs ``KO_pre`` (the not-knocked-in surface fires them), the post-schedule ones
``KO_post`` (the knocked-in surface), the two maturity legs ``M_pre``, ``M_post`` and the two maturity units
``U_pre``, ``U_post`` (one paid at that maturity's determination). The not-knocked-in surface is staged exactly
as the value's: zero above the pre-schedule maturity, seeded there.

The termination outcomes (DESIGN §4.1): a knock-out on either schedule, the maturity of the first schedule never
knocked in (``M_pre``/``U_pre``, the maturity row) and the maturity of the second schedule knocked in and never
knocked out (``M_post``/``U_post``, the knock-in settlement row). ABSOLUTE schedules only: the PDE refuses
REBASED (DESIGN §4.9a).

A reset trigger (spec 2026-12-10 N4, D13) adds a third block ``stats_vt`` on the same columns, marched as the value's
triggered surface: its schedule-2 knock-outs fill ``KO_post``, its maturity (triggered, never knocked in: the
post-trigger rebate at schedule 1's maturity) ``M_pre``/``U_pre`` -- the maturity row is every never-knocked-out,
never-knocked-in note, triggered or not -- and its knock-in carries ``M_post``/``U_post`` across. The family stays
``"ko_reset"``; ``"trigger_probability"`` is named in ``unavailable`` (``TRIGGER_PROBABILITY_NOT_REPORTED``). The
forward adjoint pass transposes the two-surface march only: with a trigger the knock-in path statistics are reported
unavailable (``TRIGGER_KNOCK_IN_PATH_UNAVAILABLE``).
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np

from quantark.asset.equity.engine.event_stats import TRIGGER_PROBABILITY_NOT_REPORTED
from quantark.asset.equity.engine.settlement_support import first_schedule_settlement, resolve_terminal_timing
from quantark.util.exceptions import ValidationError
from quantark.util.numerical import Tolerance, is_close, same_instant

from ..groups import VALUE, Backend, ColumnGroup
from . import adjoint
from . import event_statistics as es
from .columns import ColumnLayout
from .rows import knocks_in, knocks_out
from .snowball import SnowballBreach, SnowballStatistics

__all__ = ["KOResetStatistics", "KOResetBreach", "TRIGGER_KNOCK_IN_PATH_UNAVAILABLE"]

#: why a KO-reset with a reset trigger reports no knock-in path statistics on the PDE engine
TRIGGER_KNOCK_IN_PATH_UNAVAILABLE = (
    "undefined: the forward adjoint pass transposes the two-surface march; the reset trigger's third surface "
    "(triggered, not knocked in) is not transposed (an open item)"
)


class KOResetBreach(SnowballBreach):
    """Snowball's knock-out target -- the record's column found by surface (``"alive"``: the pre
    schedule, ``"ki"``: the post schedule) -- and the staged seed of the not-knocked-in block."""

    def seed(self, block):
        # the value's _v0_seed_values: _set_terminal_condition_v0 at the pre-schedule maturity,
        # recomputed so the statistics-only path needs no value terminal (decision 14)
        s, L = self.stats, self.stats.layout
        tmp = np.zeros((block.shape[0], 1))
        s.solver._set_terminal_condition_v0(tmp, s.x, s.s, s.product, s.env)
        out = np.zeros_like(block)
        out[:, L.maturity[0]] = tmp[:, -1]
        out[:, L.maturity_unit[0]] = 1.0
        return out

    def seed_triggered(self, block):
        """The triggered block's staged seed: ``_set_terminal_condition_vt`` at the pre-schedule maturity (the
        value's ``_vt_seed_values``), on the maturity row's columns."""
        s, L = self.stats, self.stats.layout
        tmp = np.zeros((block.shape[0], 1))
        s.solver._set_terminal_condition_vt(tmp, s.x, s.s, s.product, s.env)
        out = np.zeros_like(block)
        out[:, L.maturity[0]] = tmp[:, -1]
        out[:, L.maturity_unit[0]] = 1.0
        return out


class KOResetStatistics(SnowballStatistics):

    family = "ko_reset"

    @classmethod
    def create(cls, prepared, streams):
        stats = cls(prepared, streams)
        return None if stats.layout.n_ko + stats.layout.n_post == 0 else stats

    def __init__(self, prepared, streams):
        super().__init__(prepared, streams)
        self.has_trigger = bool(getattr(self.product, "has_reset_trigger", False))
        if self.has_trigger:
            # the triggered block marches beside the two (discrete knock-in with a trigger: no interface)
            self.group = ColumnGroup("stats", ("stats_v0", "stats_v1", "stats_vt"), Backend.BANDED, VALUE,
                                     rolling=True)
            self.triggered_at_valuation = bool(prepared.solve_state.get("triggered", False))
            self._edge_knocks_in_vt = {}

    def _layout(self):
        # the value's own records (their payoffs and settlements), each schedule cut to [0, tau]
        solver, env, product = self.solver, self.env, self.product
        self.ko_records = solver._filter_observations_by_tau(solver._get_cached_pre_ko_records(env, product), self.tau)
        self.post_records = solver._filter_observations_by_tau(
            solver._get_cached_post_ko_records(env, product), self.tau)
        # the knocked-in settlement unit is U_post (no KIS); the outcomes are never pruned (DESIGN §4.9b)
        return ColumnLayout(len(self.ko_records), len(self.post_records), ki=False, leg=True,
                            two_maturities=True)

    def _breach(self):
        return KOResetBreach(self)

    def _shared_instants(self):
        """``{(surface, time): [(record, column), ...]}`` of every instant holding two or more records of one schedule
        (0.16.0 D14): a record of such an instant resolves by itself (contract index), not by its time."""
        shared = self.__dict__.get("_kor_shared")
        if shared is None:
            shared = self._kor_shared = {}
            for surface, records, cols in (("alive", self.ko_records, self.layout.ko),
                                           ("ki", self.post_records, self.layout.post_ko)):
                for k, rec in enumerate(records):
                    members = [(r, int(cols[i])) for i, r in enumerate(records)
                               if same_instant(r.observation_time, rec.observation_time)]
                    if len(members) > 1:
                        shared[(surface, float(rec.observation_time))] = members
        return shared

    def column_of_record(self, record_or_time, surface="alive"):
        if surface == "trig":
            surface = "ki"          # the triggered surface fires schedule 2, as the knocked-in one
        t = float(getattr(record_or_time, "observation_time", record_or_time))
        records, cols = ((self.ko_records, self.layout.ko) if surface == "alive"
                         else (self.post_records, self.layout.post_ko))
        shared = self._shared_instants()
        if shared and not isinstance(record_or_time, (int, float)):
            members = shared.get((surface, t))
            if members is not None:
                for rec, col in members:
                    if rec is record_or_time:
                        return col
                for rec, col in members:
                    if rec == record_or_time:
                        return col
        for k, rec in enumerate(records):
            if same_instant(rec.observation_time, t):
                return int(cols[k])
        raise ValidationError(f"no {surface} statistics column for the knock-out record at t={t}")

    # --- the march hooks ------------------------------------------------------------

    def allocate(self, states):
        super().allocate(states)
        if self.has_trigger:
            states["stats_vt"] = np.zeros((len(self.x), self.n_cols))

    def terminal(self, states):
        if self.has_trigger:
            return self._terminal_with_trigger(states)
        # KOResetAdapter.terminal: V1's terminal, V0 staged or seeded, then the terminal events
        solver, product, env, L = self.solver, self.product, self.env, self.layout
        v0, v1 = states["stats_v0"], states["stats_v1"]
        num_t = len(self.t)
        tmp = np.zeros((len(self.x), 1))
        solver._set_terminal_condition_v1(tmp, self.x, self.s, product, env)
        v1[:, L.maturity[1]] = tmp[:, -1]
        v1[:, L.maturity_unit[1]] = 1.0
        pre_maturity = float(product.get_pre_maturity_time(env))
        staged = bool(solver._pre_ko_observation_indices and pre_maturity < self.tau
                      and not same_instant(pre_maturity, self.tau))
        self.seed_idx = max(solver._pre_ko_observation_indices) if staged else None
        if not self.prepared.request.price:
            # the value terminal sets the seed index the stages read; a statistics-only march has none
            solver._v0_seed_idx = self.seed_idx
        if not staged:
            solver._set_terminal_condition_v0(tmp, self.x, self.s, product, env)
            v0[:, L.maturity[0]] = tmp[:, -1]
            v0[:, L.maturity_unit[0]] = 1.0

        pre_terminal_ko = solver._has_pre_terminal_ko and solver._pre_ko_terminal_record is not None
        pre_ko_last = pre_terminal_ko and solver._pre_ko_goes_last()
        if pre_terminal_ko and not pre_ko_last:
            solver._terminal_ko_single_columns([v0], self.s, product, env, solver._pre_ko_terminal_record, "alive",
                                               breach=self.breach)
        if (solver._has_post_terminal_ko and solver._post_ko_terminal_record is not None
                and not product.barrier_config.disable_ko_after_ki):
            solver._terminal_ko_single_columns([v1], self.s, product, env, solver._post_ko_terminal_record, "ki",
                                               breach=self.breach)
        if product.has_ki_barrier and not staged and (
                solver._ki_continuous or (num_t - 1) in solver._ki_observation_indices):
            solver._ki_columns(v0, v1, self.s, num_t - 1, num_t, product)
        if pre_ko_last:
            solver._terminal_ko_single_columns([v0], self.s, product, env, solver._pre_ko_terminal_record, "alive",
                                               breach=self.breach)

    def step_events(self, states, captures, j):
        # no event table: every step takes the inline stages, the seed included; no t=0 capture
        # (the KO-reset reads the post-event column 0, KOResetAdapter._t0_readout)
        solver = self.solver
        if self.has_trigger:
            solver._three_surface_events(states["stats_v0"], states["stats_v1"], states["stats_vt"], self.s, j,
                                         len(self.t), solver._total_tau - (self.tau - self.t[j]), self.product,
                                         self.env, breach=self.breach)
            return
        solver._two_surface_events(states["stats_v0"], states["stats_v1"], self.s, j, len(self.t),
                                   solver._total_tau - (self.tau - self.t[j]), self.product, self.env,
                                   breach=self.breach)

    # --- the reset trigger's third block (spec 2026-12-10 N4) ----------------------------------------------------

    def _terminal_with_trigger(self, states):
        """``KOResetAdapter._terminal_with_trigger`` on the blocks: V1's terminal; V0 and VT staged together or
        seeded (both on the maturity row's columns); the terminal events (``_three_surface_terminal``)."""
        solver, product, env, L = self.solver, self.product, self.env, self.layout
        v0, v1, vt = states["stats_v0"], states["stats_v1"], states["stats_vt"]
        num_t = len(self.t)
        tmp = np.zeros((len(self.x), 1))
        solver._set_terminal_condition_v1(tmp, self.x, self.s, product, env)
        v1[:, L.maturity[1]] = tmp[:, -1]
        v1[:, L.maturity_unit[1]] = 1.0
        pre_maturity = float(product.get_pre_maturity_time(env))
        staged = bool(solver._pre_ko_observation_indices and pre_maturity < self.tau
                      and not same_instant(pre_maturity, self.tau))
        self.seed_idx = max(solver._pre_ko_observation_indices) if staged else None
        if not self.prepared.request.price:
            solver._v0_seed_idx = self.seed_idx
        if not staged:
            solver._set_terminal_condition_v0(tmp, self.x, self.s, product, env)
            v0[:, L.maturity[0]] = tmp[:, -1]
            v0[:, L.maturity_unit[0]] = 1.0
            solver._set_terminal_condition_vt(tmp, self.x, self.s, product, env)
            vt[:, L.maturity[0]] = tmp[:, -1]
            vt[:, L.maturity_unit[0]] = 1.0
        solver._three_surface_terminal(v0, v1, vt, self.s, num_t, product, env, staged, breach=self.breach)

    def rows(self, j, v_next):
        """The two blocks' rows (``SnowballStatistics.rows``), then with a trigger the triggered block's: the value's
        VT rows allocated by their terms (a knock-out edge to its schedule-2 record's column, the knock-in edge it
        knocks in on to ``M_post``, a no-event edge to ``M_pre``) and its maturity units by the price's own label of
        each row (D23), as the not-knocked-in block's."""
        lower, upper = super().rows(j, v_next)
        if not self.has_trigger:
            return lower, upper
        solver, L = self.solver, self.layout
        w = self.n_cols
        tau_rem = self.tau - self.t[j]
        current = solver._total_tau - tau_rem
        lo, up = self._value_rows("vt", j, tau_rem)
        r_lo, r_up = np.zeros(w), np.zeros(w)
        knocked_in_edge = knocks_in(lo)           # standard direction only with a trigger: the lower edge
        self._edge_knocks_in_vt[j] = knocked_in_edge
        self._fill_cash(r_up, up, "trig")
        self._fill_cash(r_lo, lo, "trig", knocked_in_edge)
        det_post = solver._df_between_times(self.env, current, solver._total_tau)
        pre_maturity = self._pre_maturity_time()
        alive = current <= pre_maturity or same_instant(current, pre_maturity)
        det_pre = solver._df_between_times(self.env, current, pre_maturity) if alive else 0.0
        u_pre, u_post = int(L.maturity_unit[0]), int(L.maturity_unit[1])
        r_lo[u_pre], r_lo[u_post] = (0.0, det_post) if knocked_in_edge else (det_pre, 0.0)
        r_up[u_pre], r_up[u_post] = (0.0 if knocks_out(up) else det_pre), 0.0
        return np.concatenate([lower, r_lo]), np.concatenate([upper, r_up])

    def _spot_block(self, states, captures):
        if self.has_trigger and not self.knocked_in_at_valuation and self.triggered_at_valuation:
            return states["stats_vt"]
        return super()._spot_block(states, captures)

    def _knock_in(self, ki_settlement, unavailable, states, captures):
        if not self.has_trigger:
            return super()._knock_in(ki_settlement, unavailable, states, captures)
        unavailable["trigger_probability"] = TRIGGER_PROBABILITY_NOT_REPORTED

        def refused():
            # TODO(owner): a three-surface forward pass (alive -> triggered -> knocked in, the transition's piecewise
            # projection transposed, the triggered surface's knock-in edge) gives the knock-in path statistics.
            raise adjoint.AdjointUnavailable(TRIGGER_KNOCK_IN_PATH_UNAVAILABLE)

        rule = es.knock_in_rule(self.product, knocked_out_now=False, knocked_in_now=self.knocked_in_at_valuation)
        loss = es.expected_loss(self.product, self.env, probability=ki_settlement.probability,
                                discounted_cash=ki_settlement.discounted_cash, payment_time=ki_settlement.payment_time)
        return es.knock_in_fields(rule, want=self.want_ki_path, probability_no_ko=ki_settlement.probability,
                                  expected_loss=loss, unavailable=unavailable, forward=refused,
                                  valuation_dates=es.at_valuation_dates(self.product, self.env))

    # --- the forward adjoint pass's stage plans (unified event statistics T13) ----------------------------------

    def knock_in_horizon(self) -> float:
        """The knock-in monitors the not-knocked-in surface, which lives up to the first schedule's maturity."""
        return float(self.product.get_pre_maturity_time(self.env))

    def adjoint_stages(self, j, ops):
        if j == len(self.t) - 1:
            return self._adjoint_terminal(ops)
        return self._adjoint_two_surface(j, ops)

    def _adjoint_two_surface(self, j, ops):
        """``KOResetSnowballPDESolver._two_surface_events`` at ``j``: the staged seed, the first schedule on the
        not-knocked-in surface, the second on the knocked-in one, the knock-in (while the first lives)."""
        solver, product = self.solver, self.product
        stages = []
        seed = solver._v0_seed_idx
        if seed is not None and j == seed:
            stages.append(adjoint.Seed(adjoint.ALIVE))
        pre = solver._pre_ko_observation_indices.get(j)
        pre_last = pre is not None and solver._pre_ko_goes_last()
        pre_group = solver._pre_ko_groups.get(j) if solver._pre_ko_groups else None
        post_group = solver._post_ko_groups.get(j) if solver._post_ko_groups else None

        def pre_ko():
            if pre_group is not None:   # a same-instant group: the march's one stage (0.16.0 D14)
                return self._adjoint_ko_group(j, pre_group, [adjoint.ALIVE], ops)
            return self._adjoint_ko_columns(j, pre, [adjoint.ALIVE], ops)

        if pre is not None and not pre_last:
            stages += pre_ko()
        post = solver._post_ko_observation_indices.get(j)
        if post is not None and not product.barrier_config.disable_ko_after_ki:
            stages += (self._adjoint_ko_group(j, post_group, [adjoint.KI], ops) if post_group is not None
                       else self._adjoint_ko_columns(j, post, [adjoint.KI], ops))
        if (seed is None or j <= seed) and self._adjoint_ki_applies(j):
            stages.append(self._adjoint_ki_columns(j, ops))
        if pre_last:
            stages += pre_ko()
        return stages

    def _adjoint_terminal(self, ops):
        """``terminal``'s events (the not-knocked-in surface takes none when it is staged)."""
        solver, product = self.solver, self.product
        num_t = len(self.t)
        staged = self.seed_idx is not None
        pre_terminal = solver._has_pre_terminal_ko and solver._pre_ko_terminal_record is not None
        pre_last = pre_terminal and solver._pre_ko_goes_last()
        stages = []

        def terminal_ko(record, group, surface):
            if group is not None:       # the maturity instant's group (0.16.0 D14)
                return self._adjoint_terminal_ko_group(group, [surface], ops)
            return self._adjoint_terminal_ko(record, [surface], ops)

        if pre_terminal and not pre_last:
            stages += terminal_ko(solver._pre_ko_terminal_record, solver._pre_ko_terminal_group, adjoint.ALIVE)
        if (solver._has_post_terminal_ko and solver._post_ko_terminal_record is not None
                and not product.barrier_config.disable_ko_after_ki):
            stages += terminal_ko(solver._post_ko_terminal_record, solver._post_ko_terminal_group, adjoint.KI)
        if not staged and self._adjoint_ki_applies(num_t - 1):
            stages.append(self._adjoint_ki_columns(num_t - 1, ops))
        if pre_last:
            stages += terminal_ko(solver._pre_ko_terminal_record, solver._pre_ko_terminal_group, adjoint.ALIVE)
        return stages

    def _probability_rows(self, j, current, rows, edges):
        """The maturity units' rows, in determination units, each labelled by the price's own row there (D23): the
        knocked-in surface matures on the post schedule unless its knock-out-side row knocks out (the price's
        knocked-in rows never do); the not-knocked-in surface knocks in at its knock-in edge where the price's row
        knocks in (a post-schedule maturity then), else matures on the first schedule (``U_pre``, while that
        surface lives), and knocks out at the other."""
        solver, product, L = self.solver, self.product, self.layout
        r_lo0, r_up0, r_lo1, r_up1 = rows
        lo0, up0, lo1, up1 = edges
        det_post = solver._df_between_times(self.env, current, solver._total_tau)
        pre_maturity = self._pre_maturity_time()
        alive = current <= pre_maturity or same_instant(current, pre_maturity)
        det_pre = solver._df_between_times(self.env, current, pre_maturity) if alive else 0.0
        ko1, ki1 = (r_lo1, r_up1) if product.is_reverse else (r_up1, r_lo1)
        ko0, ki0 = (r_lo0, r_up0) if product.is_reverse else (r_up0, r_lo0)
        ko_edge1 = lo1 if product.is_reverse else up1
        knocked_in_edge = self._edge_knocks_in[j]
        u_pre, u_post = int(L.maturity_unit[0]), int(L.maturity_unit[1])
        ki1[u_post] = det_post
        ko1[u_post] = 0.0 if knocks_out(ko_edge1) else det_post
        ki0[u_pre], ki0[u_post] = (0.0, det_post) if knocked_in_edge else (det_pre, 0.0)
        ko0[u_pre], ko0[u_post] = 0.0, 0.0
        for r in (r_lo1, r_up1):
            r[u_pre] = 0.0

    def _pre_maturity_time(self) -> float:
        """The first schedule's maturity (``get_pre_maturity_time``), resolved once per statistics group -- one per
        solve -- rather than on every step's rows (T25: it resolves the whole first schedule)."""
        pre = self.__dict__.get("_pre_maturity")
        if pre is None:
            pre = self._pre_maturity = float(self.product.get_pre_maturity_time(self.env))
        return pre

    # --- the readout ------------------------------------------------------------

    def _maturity_timing(self, terminal):
        """``(pre, post)`` timing dicts of the two maturities: the first schedule's end (paid on the explicit settlement
        date when booked, else after the terminal delay -- ``first_schedule_settlement``; its dates its last record's
        when that record sits at it) and the product's terminal."""
        product, env = self.product, self.env
        delay = float(terminal.payment_time) - float(terminal.determination_time)
        pre_maturity = float(product.get_pre_maturity_time(env))
        last_pre = self.ko_records[-1] if self.ko_records else None
        pre_det_date = (last_pre.observation_date
                        if last_pre is not None and same_instant(float(last_pre.observation_time), pre_maturity)
                        else None)
        # paid on the explicit settlement date when booked (spec D33), else the terminal delay after its maturity
        settlement = first_schedule_settlement(product, env, terminal)
        pre_pay_date = (settlement.payment_date if settlement.settlement_date_governs
                        else pre_det_date if is_close(delay, 0.0) else None)
        pre = dict(time=pre_maturity, payment_time=settlement.payment_time, date=pre_det_date,
                   payment_date=pre_pay_date)
        post = dict(time=float(self.tau), payment_time=float(self.tau) + delay, date=terminal.determination_date,
                    payment_date=terminal.payment_date)
        return pre, post

    def read_statistics(self, states, captures, pv):
        """``EventStatistics`` (ABSOLUTE): both schedules on one observation table tagged ``pre``/``post`` (the pre
        record first at a tie), survival with the F5 drop of the first schedule's maturity mass at its own
        determination; the maturity row is the first schedule's end never knocked in, the knock-in settlement
        row the notes knocked in and never knocked out by the second schedule, at the exercise date and its
        settlement (owner ruling 2026-11-27; DESIGN §4.2, §4.4, §4.5)."""
        L, env, product = self.layout, self.env, self.product
        at = self._reader(states, captures)
        records = list(self.ko_records) + list(self.post_records)
        n_pre, n_post = len(self.ko_records), len(self.post_records)
        unit = np.array([at(c) for c in L.ko] + [at(c) for c in L.post_ko], dtype=float)
        times = np.array([float(r.observation_time) for r in records], dtype=float)
        tags = np.r_[np.zeros(n_pre), np.ones(n_post)]
        order = np.lexsort((tags, times))
        schedule = ["pre"] * n_pre + ["post"] * n_post
        observations = es.observation_table(env, records, unit, schedule=schedule, order=order)
        terminal = resolve_terminal_timing(product, env)
        pre_timing, post_timing = self._maturity_timing(terminal)
        maturity = es.outcome_row(env, probability=at(L.maturity_unit[0]) / float(env.get_discount_factor(
            pre_timing["time"])), discounted=at(L.maturity[0]), **pre_timing)
        ki_settlement = es.outcome_row(env, probability=at(L.maturity_unit[1]) / float(env.get_discount_factor(
            post_timing["time"])), discounted=at(L.maturity[1]), **post_timing)
        obs_times = observations.times
        if obs_times.size and maturity.time < float(obs_times[-1]) - Tolerance.ZERO:
            # F5: the first schedule's maturity mass leaves the survival at its own determination
            observations = replace(observations, survival=observations.survival - np.where(
                obs_times >= maturity.time, maturity.probability, 0.0))
        unavailable = {}
        knock_in, ki_table = self._knock_in(ki_settlement, unavailable, states, captures)
        lifetime = (float(np.sum(observations.probability * obs_times)) + maturity.probability * maturity.time
                    + ki_settlement.probability * ki_settlement.time)
        return es.assemble(family=self.family, pv=pv, observations=observations, coupons=None, maturity=maturity,
                           ki_settlement=ki_settlement, knock_in=knock_in, ki_table=ki_table,
                           expected_lifetime=lifetime, provenance=self.solver._native_provenance(),
                           unavailable=unavailable)
