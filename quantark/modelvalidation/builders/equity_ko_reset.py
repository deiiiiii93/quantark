"""Certification builders for the KO-reset snowball family.

The same three arms as the snowball and phoenix studies, over a payoff whose
hard part is a *regime switch*: the trade runs a pre-KI KO schedule to
maturity_pre, and only once it knocks in does it switch to a second, lower KO
schedule running on to maturity_post. Two value surfaces therefore live on
different horizons, which is exactly where the deterministic engines went wrong
before (audit #13: the not-yet-KI surface was matured on the post-KI schedule).

Flat-BSM market data and the central-difference Greek helper are shared with
``equity_snowball``; see the note there. One structural choice is pinned rather
than exposed: the post-KI schedule is ABSOLUTE, because the REBASED mode is
rejected outright by the quadrature engine and so cannot be certified against
the same benchmark.
"""

from __future__ import annotations

import dataclasses

from typing import Any, Mapping, Sequence

from quantark.asset.equity.engine.mc.snowball_mc_engine import SnowballMCEngine
from quantark.asset.equity.engine.pde.grid.config import resolved_grid_evidence
from quantark.asset.equity.engine.pde.ko_reset_snowball_pde_solver import (
    KOResetSnowballPDESolver,
)
from quantark.asset.equity.engine.quad.v1.ko_reset import (
    KOResetSnowballQuadEngine,
)
from quantark.asset.equity.param import MCParams, PDEParams, QuadParams
from quantark.asset.equity.param.engine_params import QUAD_READOUT_MODES
from quantark.asset.equity.product.option import (
    create_ko_reset_snowball,
    generate_ko_observation_dates,
)
from quantark.asset.equity.product.option.ko_reset_snowball_option import (
    KnockOutResetSnowballOption,
    PostKOScheduleMode,
)
from quantark.util.enum.engine_enums import MonteCarloMethod
from quantark.util.exceptions import ValidationError

from quantark.modelvalidation.builders.equity_snowball import (
    _COARSER_ACCURACY,
    _QUAD_NON_NUMERIC,
    _central_difference_greeks,
    make_environment,
)
from quantark.modelvalidation.candidate import CandidateResult, LadderRung
from quantark.modelvalidation.builders.pde_declared import (
    PDE_GREEKS_RECORD,
    declared_pde_params,
    pde_bump_greeks,
    pde_greeks_bump,
    environment_day_count,
    refuse_case_day_count,
)
from quantark.modelvalidation.engine_config import engine_config
from quantark.modelvalidation.reference import BatchResult
from quantark.modelvalidation.registry import register_builder
from quantark.modelvalidation.study import SamplingPolicy

_PRODUCT_KEYS = (
    "initial_price",
    "strike",
    "maturity_pre",
    "maturity_post",
    "pre_ko_barrier",
    "pre_ko_rate",
    "post_ko_barrier",
    "post_ko_rate",
    "ki_barrier",
    "ki_continuous",
    "contract_multiplier",
    # Variant knobs. Absent, they leave the product exactly as the original
    # certification built it, so the already-certified cells keep their identity.
    "ki_monitoring",
    "pre_ko_stepdown",
    "post_ko_stepdown",
    "parachute",
    "ki_stepdown",
    "disable_ko_after_ki",
)

#: How the knock-in barrier is watched over the pre-KI horizon. ``european``
#: is unreachable through ``ki_frequency`` -- one observation, at maturity_pre.
_KI_MONITORING = ("continuous", "discrete", "european")

#: Both schedules are monthly; the helper's own defaults. Barrier vectors must
#: be exactly as long as the schedule they price, so their length is derived
#: from the same generator rather than assumed.
_FREQUENCY = "monthly"

_REQUIRED_PRODUCT_KEYS = (
    "initial_price",
    "strike",
    "maturity_pre",
    "maturity_post",
    "ki_barrier",
)

#: See ``equity_snowball._REFERENCE_KEYS``.
_REFERENCE_KEYS: frozenset = frozenset()


@register_builder("equity.ko_reset_snowball", kind="product")
def build_ko_reset_product_spec(params: Mapping[str, Any]) -> dict:
    """Validate a KO-reset snowball product spec."""
    spec = dict(params)
    unknown = set(spec) - set(_PRODUCT_KEYS)
    if unknown:
        raise ValidationError(
            f"Unknown equity.ko_reset_snowball product keys: {sorted(unknown)}; "
            f"expected a subset of {_PRODUCT_KEYS}"
        )
    for key in _REQUIRED_PRODUCT_KEYS:
        if key not in spec:
            raise ValidationError(f"equity.ko_reset_snowball product is missing {key!r}")
    if float(spec["maturity_post"]) < float(spec["maturity_pre"]):
        raise ValidationError(
            "maturity_post must not precede maturity_pre: the post-KI schedule "
            "runs on from the pre-KI one"
        )

    monitoring = spec.get("ki_monitoring")
    if monitoring is not None and str(monitoring) not in _KI_MONITORING:
        raise ValidationError(
            f"ki_monitoring must be one of {_KI_MONITORING}, got {monitoring!r}"
        )

    ki_stepdown = float(spec.get("ki_stepdown", 0.0))
    if ki_stepdown and str(spec.get("ki_monitoring", "")) != "discrete":
        raise ValidationError(
            "ki_stepdown requires ki_monitoring='discrete': both deterministic "
            "engines refuse a per-observation KI barrier under continuous monitoring."
        )

    ki_barrier = float(spec["ki_barrier"])
    parachute = bool(spec.get("parachute", False))
    for barrier_key, stepdown_key, maturity_key, may_land in (
        ("pre_ko_barrier", "pre_ko_stepdown", "maturity_pre", parachute),
        ("post_ko_barrier", "post_ko_stepdown", "maturity_post", False),
    ):
        rate = float(spec.get(stepdown_key, 0.0))
        if rate < 0.0:
            raise ValidationError(f"{stepdown_key} must be non-negative, got {rate}")
        schedule = _ko_schedule(spec, barrier_key, stepdown_key, maturity_key,
                                parachute=may_land)
        if not isinstance(schedule, list):
            continue
        # Only a parachute may land the FINAL pre-KI barrier on the KI level.
        # Anything else crossing it is a different product, not a step-down.
        live = schedule[:-1] if may_land else schedule
        if live and min(live) <= ki_barrier:
            raise ValidationError(
                f"{stepdown_key}={rate} walks below the ki_barrier "
                f"({ki_barrier}): {barrier_key} reaches {min(live)}. Crossing "
                "barriers is a different product, not a step-down."
            )
    return spec


def _ko_schedule(
    spec: Mapping[str, Any],
    barrier_key: str,
    stepdown_key: str,
    maturity_key: str,
    parachute: bool = False,
):
    """One KO schedule: a scalar when flat, a per-observation list when not.

    Staying scalar in the flat case is what keeps the originally certified
    cells byte-identical rather than merely equivalent.
    """
    if barrier_key not in spec:
        return None
    barrier = float(spec[barrier_key])
    rate = float(spec.get(stepdown_key, 0.0))
    if rate == 0.0 and not parachute:
        return barrier

    count = len(
        generate_ko_observation_dates(
            maturity=float(spec[maturity_key]), frequency=_FREQUENCY, skip_first=0
        )
    )
    step = rate * float(spec["initial_price"])
    levels = [barrier - step * i for i in range(count)]
    if parachute:
        # At the final pre-KI observation the KO barrier drops onto the KI
        # barrier, so anything that never knocked in necessarily knocks out.
        levels[-1] = float(spec["ki_barrier"])
    return levels


def _ki_kwargs(spec: Mapping[str, Any]) -> dict:
    """KI monitoring for ``create_ko_reset_snowball``.

    ``ki_monitoring`` wins over ``ki_continuous`` when both are present, which
    they always are once a case override meets a study block that sets the
    older key -- rejecting the combination would make the newer key unusable
    here. ``ki_continuous`` stays supported because a banked certificate
    hashes a case that spells monitoring that way.
    """
    monitoring = spec.get("ki_monitoring")
    if monitoring is None:
        return {"ki_continuous": bool(spec.get("ki_continuous", True))}
    monitoring = str(monitoring)
    if monitoring not in _KI_MONITORING:
        raise ValidationError(
            f"ki_monitoring must be one of {_KI_MONITORING}, got {monitoring!r}"
        )
    if monitoring == "continuous":
        return {"ki_continuous": True}
    if monitoring == "european":
        return {
            "ki_continuous": False,
            "ki_observation_dates": [float(spec["maturity_pre"])],
        }
    # Discrete. A stepping KI moves the schedule from the helper's daily grid
    # to monthly: a level per month is what "0.5% per month" describes, and a
    # daily schedule would need the same twelve levels repeated twenty-one
    # times each.
    if float(spec.get("ki_stepdown", 0.0)):
        return {
            "ki_continuous": False,
            "ki_observation_dates": generate_ko_observation_dates(
                maturity=float(spec["maturity_pre"]), frequency=_FREQUENCY,
                skip_first=0,
            ),
        }
    return {"ki_continuous": False}


def _ki_schedule(spec: Mapping[str, Any]):
    """The KI barrier: scalar when flat, per-observation list when stepping."""
    barrier = float(spec["ki_barrier"])
    rate = float(spec.get("ki_stepdown", 0.0))
    if rate == 0.0:
        return barrier
    count = len(
        generate_ko_observation_dates(
            maturity=float(spec["maturity_pre"]), frequency=_FREQUENCY, skip_first=0
        )
    )
    step = rate * float(spec["initial_price"])
    return [barrier - step * i for i in range(count)]


def make_ko_reset(spec: Mapping[str, Any]) -> KnockOutResetSnowballOption:
    """Build a KO-reset snowball with an ABSOLUTE post-KI schedule.

    The variants reach both schedules: ``ki_monitoring`` selects continuous /
    discrete / European knock-in over the pre-KI horizon, ``pre_ko_stepdown``
    and ``post_ko_stepdown`` turn either flat barrier into a declining
    schedule, and ``parachute`` drops the FINAL pre-KI KO barrier onto the KI
    barrier -- so at maturity_pre a trade that never knocked in necessarily
    knocks out.
    """
    kwargs: dict[str, Any] = dict(
        initial_price=float(spec["initial_price"]),
        strike=float(spec["strike"]),
        maturity_pre=float(spec["maturity_pre"]),
        maturity_post=float(spec["maturity_post"]),
        contract_multiplier=float(spec.get("contract_multiplier", 1.0)),
        ki_barrier=_ki_schedule(spec),
        post_ko_mode=PostKOScheduleMode.ABSOLUTE,
        disable_ko_after_ki=bool(spec.get("disable_ko_after_ki", False)),
        **_ki_kwargs(spec),
    )
    for key in ("pre_ko_rate", "post_ko_rate"):
        if key in spec:
            kwargs[key] = float(spec[key])
    parachute = bool(spec.get("parachute", False))
    for barrier_key, stepdown_key, maturity_key, may_land in (
        ("pre_ko_barrier", "pre_ko_stepdown", "maturity_pre", parachute),
        ("post_ko_barrier", "post_ko_stepdown", "maturity_post", False),
    ):
        schedule = _ko_schedule(spec, barrier_key, stepdown_key, maturity_key,
                                parachute=may_land)
        if schedule is not None:
            kwargs[barrier_key] = schedule
    return create_ko_reset_snowball(**kwargs)


class _KOResetArm:
    """Shared spec handling for every arm of this study."""

    def __init__(
        self,
        environment_params: Mapping[str, Any],
        product_params: Mapping[str, Any],
        quantities: Sequence[str],
        params: Mapping[str, Any],
    ) -> None:
        self.environment_params = dict(environment_params)
        self.product_params = dict(product_params)
        self.quantities = tuple(quantities)
        self._params = dict(params)

    def _specs(self, case) -> tuple[dict, dict]:
        refuse_case_day_count(self.environment_params, case.environment_params)
        environment = dict(self.environment_params)
        environment.update(case.environment_params)
        product = dict(self.product_params)
        product.update(case.product_params)
        # A variant is expressed as a case override, which the study-level
        # validator never sees. Validate the merged spec here or a typo builds
        # a different product and gets certified under the wrong case name.
        build_ko_reset_product_spec(product)
        return environment, product


class KOResetMCReference(_KOResetArm):
    """Paired-RQMC benchmark: one randomization per batch, shared across bumps."""

    def __init__(self, sampling: SamplingPolicy, **kwargs) -> None:
        super().__init__(**kwargs)
        self.sampling = sampling
        unsupported = set(self._params) - _REFERENCE_KEYS
        if unsupported:
            raise ValidationError(
                f"equity.ko_reset_snowball.mc_rqmc does not support "
                f"{sorted(unsupported)}. SnowballMCEngine builds its time grid "
                "from the observation schedule, so these would be banked as "
                "benchmark settings but never applied."
            )

    def config(self) -> Mapping[str, Any]:
        return {
            "engine": "SnowballMCEngine",
            "method": MonteCarloMethod.RANDOMIZED_QUASI.value,
            "paths_per_batch": self.sampling.paths_per_batch,
            "greeks": "paired central difference (common random numbers)",
        }

    def identity(self, case) -> Mapping[str, Any]:
        environment, product = self._specs(case)
        return {
            "builder": "equity.ko_reset_snowball.mc_rqmc",
            "case": case.name,
            "environment": environment,
            "product": product,
            "quantities": list(self.quantities),
            "params": dict(self._params),
            "config": dict(self.config()),
            "sampling": {
                "paths_per_batch": self.sampling.paths_per_batch,
                "min_batches": self.sampling.min_batches,
                "max_batches": self.sampling.max_batches,
                "seed": self.sampling.seed,
                "bump": self.sampling.bump,
            },
        }

    def run_batch(self, case, batch_index: int) -> BatchResult:
        environment, product_spec = self._specs(case)
        product = make_ko_reset(product_spec)
        seed = self.sampling.seed + batch_index

        def price_at(spot: float) -> float:
            engine = SnowballMCEngine(
                params=MCParams(
                    seed=seed,
                    num_paths=self.sampling.paths_per_batch,
                    use_qmc=True,
                    rqmc_min_batches=1,
                    rqmc_max_batches=1,
                    rqmc_paths_mode="per_batch",
                ),
                method=MonteCarloMethod.RANDOMIZED_QUASI,
            )
            return engine.price(product, make_environment(environment, spot))

        values = _central_difference_greeks(
            price_at, float(environment["spot"]), self.sampling.bump
        )
        return BatchResult(index=batch_index, seed=seed, values=values)


class KOResetPDECandidate(_KOResetArm):
    """Two-surface PDE solver; delta and gamma are the risk module's central-difference bump."""

    def __init__(
        self,
        environment_params: Mapping[str, Any],
        product_params: Mapping[str, Any],
        quantities: Sequence[str],
        params: Mapping[str, Any],
    ) -> None:
        # the declared params, loaded once: a key the engine rejects fails the study here
        self._pde_params = declared_pde_params(params)
        super().__init__(environment_params=environment_params, product_params=product_params,
                         quantities=quantities, params=params)

    @property
    def greeks_bump(self) -> float:
        """The relative spot bump of this arm's delta and gamma (the study ties it to ``sampling.bump``)."""
        return pde_greeks_bump(self._pde_params)

    def name(self) -> str:
        return "equity.ko_reset_snowball.pde"

    def params(self) -> Mapping[str, Any]:
        return {
            **self._params,
            "engine": "KOResetSnowballPDESolver",
            "grid": resolved_grid_evidence(self._pde_params,
                                   day_count=environment_day_count(self.environment_params)),
            "greeks": PDE_GREEKS_RECORD,
        }

    def _engine(self, accuracy: str) -> KOResetSnowballPDESolver:
        """The solver this candidate runs at ``accuracy``: the declared params, re-profiled."""
        return KOResetSnowballPDESolver(params=dataclasses.replace(self._pde_params, accuracy=accuracy))

    def _greeks(self, case, accuracy: str) -> dict:
        environment, product_spec = self._specs(case)
        solver = self._engine(accuracy)
        return pde_bump_greeks(solver, make_ko_reset(product_spec), make_environment(environment), solver.params)

    def evaluate_target(self, case) -> CandidateResult:
        """The shipped target output without the convergence ladder.

        An anchor pins the target values only, so ``assert_anchors`` calls this
        and skips the coarse rung ``evaluate`` would solve and discard.
        """
        return CandidateResult(values=self._greeks(case, self._pde_params.accuracy))

    def evaluate(self, case) -> CandidateResult:
        accuracy = self._pde_params.accuracy
        values = self._greeks(case, accuracy)
        coarser = _COARSER_ACCURACY[accuracy]
        rungs = [LadderRung(axis="accuracy", level="target", values=values)]
        if coarser != accuracy:
            rungs.append(
                LadderRung(axis="accuracy", level="medium", values=self._greeks(case, coarser))
            )
        return CandidateResult(values=values, ladders=tuple(rungs))


class KOResetQuadCandidate(_KOResetArm):
    """Quadrature engine; Greeks by central difference on the same bump width."""

    @property
    def greeks_bump(self) -> float:
        """The relative spot bump of this arm's central difference (the study ties it to ``sampling.bump``)."""
        return float(self._params.get("bump", 0.01))

    def name(self) -> str:
        """The default readout keeps the name it has always had.

        A decision is recorded per candidate name, so a study certifying
        both readouts needs two names; suffixing only the non-default one
        leaves every banked certificate matching.

        Whole-cell barrier alignment follows the same rule. Its suffix
        carries the stretch budget rather than a bare flag, because two
        budgets are two different lattices and must not share a decision.
        """
        readout = str(self._params.get("readout", "legacy_linear"))
        base = "equity.ko_reset_snowball.quad" if readout == "legacy_linear" else f"equity.ko_reset_snowball.quad.{readout}"
        stretch = self._params.get("align_cell_stretch")
        return base if stretch is None else f"{base}.stretch_{float(stretch):g}"

    def _engine_params(self, grid_points: int) -> QuadParams:
        """The quadrature settings this candidate prices with.

        The readout mode has to come through here as well as through
        ``params()``: ``params()`` spreads the declared settings into the
        recorded configuration, so naming a mode in the study YAML moves
        the identity hash whether or not the engine ever sees it. A
        candidate that recorded a mode it did not price with would issue a
        certificate for a configuration nobody measured.
        """
        readout = str(self._params.get("readout", "legacy_linear"))
        if readout not in QUAD_READOUT_MODES:
            raise ValidationError(
                f"readout must be one of {list(QUAD_READOUT_MODES)}, got {readout!r}"
            )
        # Refuse at study-load time what the engine would refuse mid-run.
        # An unsupported mode otherwise surfaces as an ERROR cell after the
        # references have already been paid for.
        supported = tuple(KOResetSnowballQuadEngine.supported_readouts)
        if readout not in supported:
            raise ValidationError(
                f"KOResetSnowballQuadEngine does not support readout={readout!r}; "
                f"it supports {list(supported)}"
            )
        # Same contract as the readout above: a setting that reaches
        # params() must also reach the engine, or the certificate would
        # describe a lattice nobody priced on. QuadParams validates the
        # budget, so a bad one is refused at study-load time.
        stretch = self._params.get("align_cell_stretch")
        return QuadParams(
            grid_points=int(grid_points),
            readout=readout,
            align_cell_stretch=None if stretch is None else float(stretch),
        )

    def params(self) -> Mapping[str, Any]:
        grid_points = int(self._params.get("grid_points", 1001))
        return {
            **self._params,
            "engine": "KOResetSnowballQuadEngine",
            "grid": engine_config(
                self._engine_params(grid_points), exclude=_QUAD_NON_NUMERIC
            ),
        }

    def _greeks(self, case, grid_points: int) -> dict:
        environment, product_spec = self._specs(case)
        product = make_ko_reset(product_spec)
        bump = self.greeks_bump

        def price_at(spot: float) -> float:
            engine = KOResetSnowballQuadEngine(params=self._engine_params(grid_points))
            return engine.price(product, make_environment(environment, spot))

        return _central_difference_greeks(price_at, float(environment["spot"]), bump)

    def evaluate(self, case) -> CandidateResult:
        grid_points = int(self._params.get("grid_points", 1001))
        values = self._greeks(case, grid_points)
        medium_points = (grid_points - 1) // 2 + 1
        rungs = [LadderRung(axis="grid_points", level="target", values=values)]
        if medium_points >= 11 and medium_points != grid_points:
            rungs.append(
                LadderRung(
                    axis="grid_points", level="medium", values=self._greeks(case, medium_points)
                )
            )
        return CandidateResult(values=values, ladders=tuple(rungs))


@register_builder("equity.ko_reset_snowball.mc_rqmc", kind="reference")
def build_ko_reset_mc_reference(
    environment_params, product_params, sampling, quantities, params
) -> KOResetMCReference:
    return KOResetMCReference(
        sampling=sampling,
        environment_params=environment_params,
        product_params=product_params,
        quantities=quantities,
        params=params,
    )


@register_builder("equity.ko_reset_snowball.pde", kind="candidate")
def build_ko_reset_pde_candidate(
    environment_params, product_params, quantities, params
) -> KOResetPDECandidate:
    return KOResetPDECandidate(
        environment_params=environment_params,
        product_params=product_params,
        quantities=quantities,
        params=params,
    )


@register_builder("equity.ko_reset_snowball.quad", kind="candidate")
def build_ko_reset_quad_candidate(
    environment_params, product_params, quantities, params
) -> KOResetQuadCandidate:
    return KOResetQuadCandidate(
        environment_params=environment_params,
        product_params=product_params,
        quantities=quantities,
        params=params,
    )
