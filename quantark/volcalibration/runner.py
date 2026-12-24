"""Orchestration: per-date surface build and per-date calibration.

The runner is a loop, not a framework.  It owns three things the stage
functions deliberately do not: an advisory lock so two invocations cannot
interleave writes, a *checkable* resume rule so "already built" is verified
rather than inferred from a filename's existence, and the freshness status an
agent reads to decide what to do next.
"""

from __future__ import annotations

import csv
import fcntl
import hashlib
import json
import math
import os
import time
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack, contextmanager
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence

from quantark.util.exceptions import QuantArkException, ValidationError
from quantark.volcalibration.admission import AdmissionError, AdmissionReason
from quantark.volcalibration.config import RunConfig
from quantark.volcalibration.snapshot import (
    CONVENTION_FX_DELTA,
    CONVENTION_LISTED,
    PRICE_FIELD_SETTLEMENT,
    QuoteSnapshot,
)
from quantark.volcalibration.store import (
    BUILDER_SCHEMA_VERSION,
    PROVENANCE_GRANDFATHERED,
    StoreLayout,
    atomic_write_bytes,
    atomic_write_json,
    builder_fingerprint,
    load_calibration_manifest,
    load_surface_manifest,
    read_json,
    save_calibration_manifest,
    save_surface_manifest,
    serialize_artifact,
    surface_record,
)
from quantark.volcalibration.surface import SurfaceLimits, build_artifact

Logger = Callable[[str], None]


def _null_log(message: str) -> None:
    return None


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


# --------------------------------------------------------------- normalizers


def surface_limits_for(config: RunConfig) -> SurfaceLimits:
    """The run config's surface knobs, as the stage functions consume them."""
    surface = config.surface
    return SurfaceLimits(
        min_expiries=int(surface.min_expiries),
        min_strikes_per_expiry=int(surface.min_strikes_per_expiry),
        min_common_strikes=int(surface.min_common_strikes),
        extrapolation=str(surface.extrapolation),
        max_abs_implied_rate=float(surface.max_abs_implied_rate),
        max_rmse_over_forward=float(surface.max_rmse_over_forward),
        parity_rate=surface.parity_rate,
        parity_strikes=int(surface.parity_strikes),
    )


def normalizer_for(convention: str, price_field: str, limits: SurfaceLimits):
    """The one pluggable stage: quote convention -> normalizer.

    Listed-live and listed-settlement are separate normalizers rather than one
    with a flag: they disagree on the price field, the liquidity rule, the
    maturity derivation, the expiry-date check and the IV-inversion units, so a
    parameterized version could select combinations no real venue produces.

    ``limits`` carries the parity gate, which the normalizer *enforces* and the
    artifact only records; both sides read the same object so a stored surface
    cannot claim thresholds it was not admitted under.
    """
    if convention == CONVENTION_LISTED:
        if price_field == PRICE_FIELD_SETTLEMENT:
            from quantark.volcalibration.normalize.settlement import (
                SettlementNormalizer,
            )

            return SettlementNormalizer(
                min_expiries=limits.min_expiries,
                max_abs_implied_rate=limits.max_abs_implied_rate,
                max_rmse_over_forward=limits.max_rmse_over_forward,
                parity_rate=limits.parity_rate,
                parity_strikes=limits.parity_strikes,
            )
        from quantark.volcalibration.normalize.listed import ListedNormalizer

        return ListedNormalizer()
    if convention == CONVENTION_FX_DELTA:
        from quantark.volcalibration.normalize.fxdelta import FxDeltaNormalizer

        return FxDeltaNormalizer()
    raise ValidationError(f"no normalizer for convention {convention!r}")


# ------------------------------------------------------------- the resume rule


def _reason_is_builder_owned(reason: Optional[str]) -> bool:
    """Was this exclusion written by the builder, or by something else?

    ``example/case_studies/mo_volmodels/exclude_thin_surfaces.py`` marks two dates excluded
    for a study-level reason the builder has no vocabulary for, and keeps their
    artifacts on disk.  Rebuilding such a record would silently re-admit a
    surface a human decided to exclude, so the discriminator is the reason
    itself -- data, not a hardcoded date list.
    """
    if reason is None:
        return True
    try:
        AdmissionReason(reason)
    except ValueError:
        return False
    return True


def artifact_is_intact(layout: StoreLayout, record: Mapping[str, Any]) -> bool:
    """Does this record's artifact exist on disk with the sha it claims?

    A manifest record is a claim about a file.  Checking only the record would
    let a deleted or corrupted artifact be reported ``current`` -- and an
    existing calibration record for the same date would keep it that way, so
    the failure surfaces in a consumer rather than in the pipeline that owns
    it.  This check applies to grandfathered records too: their exemption is
    from re-deriving metadata, not from having to exist.
    """
    if record.get("status") != "ok":
        return True  # an excluded date is not expected to have an artifact
    path = layout.artifact_path(str(record.get("date", "")))
    try:
        data = path.read_bytes()
    except OSError:
        return False
    recorded = record.get("artifact_sha256")
    if not recorded:
        return False
    return hashlib.sha256(data).hexdigest() == str(recorded)


def surface_record_is_current(
    record: Mapping[str, Any],
    *,
    snapshot_sha: Optional[str],
    snapshot_content_sha: Optional[str] = None,
    symbol: Optional[str] = None,
    price_field: str,
    fingerprint: str,
) -> bool:
    """Is this record still valid for the current inputs and config?

    This judges the *metadata* only; the artifact it refers to is checked
    separately by :func:`artifact_is_intact`, because the two failures want
    different explanations.

    ``snapshot_content_sha`` and ``symbol`` are compared only when the record
    carries them.  They postdate the legacy migration, so a migrated record has
    neither, and demanding them would rebuild all 787 admitted artifacts to
    prove something their bytes already settle.  Every record this builder
    writes carries both, so the exemption shrinks to zero as history is
    rebuilt for other reasons.
    """
    if not record:
        return False
    if record.get("provenance") == PROVENANCE_GRANDFATHERED:
        # Trusted as-is: the artifact bytes are the pinned object, and a
        # rebuild would destroy them to prove a property nobody doubts.
        return True
    if record.get("status") == "excluded" and not _reason_is_builder_owned(
        record.get("reason")
    ):
        return True
    # Both sides being None is not a match: a snapshot with no declared digest
    # would otherwise be permanently "current" and never re-read after an edit.
    recorded_sha = record.get("snapshot_sha256")
    if recorded_sha is None or snapshot_sha is None:
        return False
    if recorded_sha != snapshot_sha:
        return False
    recorded_content = record.get("snapshot_content_sha256")
    if recorded_content is not None and recorded_content != snapshot_content_sha:
        # The vendor digest covers the source file; this covers everything the
        # canonical snapshot carries, including the spot, which arrives from a
        # separate cache and can be corrected on its own.
        return False
    recorded_symbol = record.get("symbol")
    if recorded_symbol is not None and symbol is not None:
        if recorded_symbol != symbol:
            return False
    return bool(
        record.get("price_field") == price_field
        and record.get("builder_fingerprint") == fingerprint
        and int(record.get("builder_schema_version", -1)) == BUILDER_SCHEMA_VERSION
    )


def _snapshot_field(layout: StoreLayout, tag: str, *keys: str) -> Optional[Any]:
    """Read one nested field out of a snapshot on disk; None if unreadable."""
    try:
        payload: Any = json.loads(
            layout.snapshot_path(tag).read_text(encoding="utf-8")
        )
    except (OSError, json.JSONDecodeError):
        return None
    for key in keys:
        if not isinstance(payload, Mapping):
            return None
        payload = payload.get(key)
    return payload


def _snapshot_sha_on_disk(layout: StoreLayout, tag: str) -> Optional[str]:
    sha = _snapshot_field(layout, tag, "source", "sha256")
    return str(sha) if sha else None


def _snapshot_content_sha_on_disk(layout: StoreLayout, tag: str) -> Optional[str]:
    """Digest of the canonical snapshot file; None when it is unreadable."""
    try:
        return hashlib.sha256(layout.snapshot_path(tag).read_bytes()).hexdigest()
    except OSError:
        return None


def plan_surface_dates(
    layout: StoreLayout,
    records: Mapping[str, Mapping[str, Any]],
    config: RunConfig,
    *,
    tags: Optional[Sequence[str]] = None,
    force: bool = False,
) -> List[str]:
    """Which dates a surface run would build. Writes nothing."""
    candidates = list(tags) if tags is not None else layout.available_snapshot_dates()
    fingerprint = builder_fingerprint(config.surface.fingerprint_payload())
    pending: List[str] = []
    for tag in sorted(candidates):
        record = records.get(tag, {})
        if force:
            # --force is the documented way to demand a verified rebuild, and
            # it overrides both bounded exceptions above.
            pending.append(tag)
            continue
        if surface_record_is_current(
            record,
            snapshot_sha=_snapshot_sha_on_disk(layout, tag),
            snapshot_content_sha=_snapshot_content_sha_on_disk(layout, tag),
            symbol=config.underlying.symbol,
            price_field=config.underlying.price_field,
            fingerprint=fingerprint,
        ) and artifact_is_intact(layout, record):
            continue
        pending.append(tag)
    return pending


# ----------------------------------------------------------- the build worker


def _remove_stale_artifact(artifact_dir: Path, tag: str) -> None:
    """A re-excluded date must not leave a stale artifact for globbing consumers."""
    try:
        (artifact_dir / f"mo_iv_surface_{tag}.json").unlink()
    except FileNotFoundError:
        pass


def _check_snapshot_identity(
    snapshot: QuoteSnapshot,
    *,
    tag: str,
    symbol: str,
    convention: str,
    price_field: str,
) -> None:
    """Is this snapshot the one we asked for?

    The runner takes the date from the *filename* and the store from the run
    config, so a valid but misplaced snapshot -- a wrong-date file, another
    underlying's, a live book where settlement marks were configured -- would
    otherwise be built and recorded under the wrong identity. Nothing about the
    payload is trusted to match its location until it is checked.
    """
    actual = snapshot.trade_date.strftime("%Y%m%d")
    if actual != tag:
        raise AdmissionError(
            AdmissionReason.INVALID_SNAPSHOT,
            f"snapshot at {tag}.json declares trade_date {actual}",
        )
    if symbol and snapshot.symbol != symbol:
        raise AdmissionError(
            AdmissionReason.INVALID_SNAPSHOT,
            f"snapshot declares symbol {snapshot.symbol!r}, run config expects "
            f"{symbol!r}",
        )
    if snapshot.convention != convention:
        raise AdmissionError(
            AdmissionReason.INVALID_SNAPSHOT,
            f"snapshot declares convention {snapshot.convention!r}, run config "
            f"expects {convention!r}",
        )
    if snapshot.price_field != price_field:
        raise AdmissionError(
            AdmissionReason.PRICE_FIELD_MISMATCH,
            f"snapshot declares price_field {snapshot.price_field!r}, run config "
            f"expects {price_field!r}",
        )


def build_one_surface(task: Mapping[str, Any]) -> Dict[str, Any]:
    """Worker: build and atomically write one date's artifact.

    Module-level and plain-data-argued so ``ProcessPoolExecutor`` can pickle it.
    A per-date failure returns an ``excluded`` record rather than raising: one
    inadmissible date must not abort a backfill of eight hundred.
    """
    tag = task["tag"]
    artifact_dir = task["artifact_dir"]
    price_field = task["price_field"]
    limits = task["limits"]
    record = surface_record(
        tag,
        status="excluded",
        symbol=task["symbol"],
        price_field=price_field,
        fingerprint=task["fingerprint"],
    )
    try:
        raw = Path(task["snapshot_path"]).read_bytes()
        record["snapshot_content_sha256"] = hashlib.sha256(raw).hexdigest()
        payload = json.loads(raw.decode("utf-8"))
        snapshot = QuoteSnapshot.from_payload(payload)
        record["snapshot_sha256"] = snapshot.sha256
        _check_snapshot_identity(
            snapshot,
            tag=tag,
            symbol=task["symbol"],
            convention=task["convention"],
            price_field=price_field,
        )
        normalizer = normalizer_for(task["convention"], price_field, limits)
        artifact = build_artifact(
            normalizer.normalize(snapshot),
            snapshot,
            sabr_beta=float(task["sabr_beta"]),
            limits=limits,
        )
        data = serialize_artifact(artifact)
    except AdmissionError as exc:
        _remove_stale_artifact(Path(artifact_dir), tag)
        record["reason"] = exc.reason.value
        record["detail"] = exc.detail
        return record
    except (OSError, json.JSONDecodeError) as exc:
        _remove_stale_artifact(Path(artifact_dir), tag)
        record["reason"] = AdmissionReason.MISSING_SOURCE.value
        record["detail"] = f"{type(exc).__name__}: {exc}"
        return record
    except Exception as exc:
        # Deliberately broad, as stage 03's worker was: a malformed nested
        # field raises KeyError/TypeError/ValueError from deep inside a
        # normalizer, and letting that escape `pool.map` aborts the whole
        # batch and discards every record it had produced.  One bad date must
        # cost one date.
        _remove_stale_artifact(Path(artifact_dir), tag)
        record["reason"] = AdmissionReason.UNEXPECTED_ERROR.value
        record["detail"] = f"{type(exc).__name__}: {exc}"
        return record

    atomic_write_bytes(Path(artifact_dir) / f"mo_iv_surface_{tag}.json", data)
    record.update(
        status="ok",
        reason=None,
        detail=None,
        n_expiries=len(artifact["maturities"]),
        artifact_sha256=hashlib.sha256(data).hexdigest(),
    )
    return record


# -------------------------------------------------------------- the surface loop


def run_surface_stage(
    layout: StoreLayout,
    config: RunConfig,
    *,
    tags: Optional[Sequence[str]] = None,
    force: bool = False,
    log: Logger = _null_log,
) -> Dict[str, Dict[str, Any]]:
    """Build every pending date, persist the manifest, return all records."""
    _payload, stored = load_surface_manifest(layout)
    records: Dict[str, Dict[str, Any]] = {
        tag: dict(record) for tag, record in stored.items()
    }
    pending = plan_surface_dates(layout, records, config, tags=tags, force=force)
    if not pending:
        log("surfaces: nothing to build")
        return records

    fingerprint = builder_fingerprint(config.surface.fingerprint_payload())
    limits = surface_limits_for(config)
    # Resolved BEFORE any artifact is written: this can fail, and failing after
    # the workers have written files would leave them orphaned with their
    # manifest records discarded.
    source_class = _resolve_source_class(layout, pending)
    layout.surface_dir.mkdir(parents=True, exist_ok=True)
    tasks = [
        {
            "tag": tag,
            "snapshot_path": str(layout.snapshot_path(tag)),
            "artifact_dir": str(layout.surface_dir),
            "symbol": config.underlying.symbol,
            "convention": config.underlying.convention,
            "price_field": config.underlying.price_field,
            "sabr_beta": float(config.surface.sabr_beta),
            "limits": limits,
            "fingerprint": fingerprint,
        }
        for tag in pending
    ]

    results: List[Dict[str, Any]] = []
    if len(tasks) > 1 and int(config.workers) > 1:
        with ProcessPoolExecutor(max_workers=int(config.workers)) as pool:
            for record in pool.map(build_one_surface, tasks):
                results.append(record)
                log(_surface_line(record))
    else:
        for task in tasks:
            record = build_one_surface(task)
            results.append(record)
            log(_surface_line(record))

    for record in results:
        records[record["date"]] = record

    present = sorted(records)
    save_surface_manifest(
        layout,
        records,
        config=config.surface.fingerprint_payload(),
        window={"start": present[0], "end": present[-1]},
        price_field=config.underlying.price_field,
        source_class=source_class,
    )
    return records


def _surface_line(record: Mapping[str, Any]) -> str:
    suffix = f" ({record['reason']})" if record.get("reason") else ""
    return f"{record['date']}: {record['status']}{suffix}"


def _resolve_source_class(
    layout: StoreLayout, tags: Sequence[str]
) -> Optional[str]:
    """The vendor label the snapshots declare, or the one already recorded.

    Read from the snapshot rather than configured: the manifest's ``source``
    field is provenance, and provenance is what the data says about itself.

    When no pending snapshot is readable -- a batch where every date fails --
    the manifest's existing ``source`` stands, and failing that the field is
    written ``null``.  Recording an honest absence is right here; raising would
    discard every per-date failure record the batch just produced, which is the
    output that explains what went wrong.
    """
    for tag in tags:
        vendor = _snapshot_field(layout, tag, "source", "vendor")
        if vendor:
            return str(vendor)
    previous = read_json(layout.surface_manifest, default={})
    recorded = previous.get("source") if isinstance(previous, Mapping) else None
    return str(recorded) if recorded else None


# ------------------------------------------------- Heston temporal smoothing

HESTON_PARAMETER_NAMES = ("v0", "kappa", "theta", "sigma", "rho")
HESTON_STRUCTURAL_PARAMETER_NAMES = ("kappa", "theta", "sigma", "rho")


def heston_params_payload(record: Mapping[str, Any]) -> Optional[Dict[str, float]]:
    """Extract a complete Heston vector from a calibration record."""
    try:
        payload = {name: float(record[name]) for name in HESTON_PARAMETER_NAMES}
    except (KeyError, TypeError, ValueError):
        return None
    if not all(math.isfinite(value) for value in payload.values()):
        return None
    return payload


def heston_vector(payload: Mapping[str, float]):
    return tuple(float(payload[name]) for name in HESTON_PARAMETER_NAMES)


def heston_feller_diagnostics(payload: Mapping[str, float]) -> Dict[str, Any]:
    """2*kappa*theta vs sigma^2 -- the ratio and the verdict."""
    numerator = 2.0 * float(payload["kappa"]) * float(payload["theta"])
    denominator = float(payload["sigma"]) ** 2
    return {
        "feller_ratio": numerator / denominator,
        "feller_satisfied": bool(numerator >= denominator),
    }


def raw_heston_from_calibration_record(
    record: Mapping[str, Any],
) -> Optional[Dict[str, float]]:
    """The independent daily Heston fit stored for one date.

    Temporal records carry the raw fit explicitly.  Legacy independent records
    use the governed Heston variant itself, which lets an opt-in transition
    seed its EWMA from already-audited history.
    """
    temporal = record.get("temporal_scheme", {})
    if isinstance(temporal, Mapping):
        raw = temporal.get("raw_heston")
        if isinstance(raw, Mapping):
            extracted = heston_params_payload(raw)
            if extracted is not None:
                return extracted
    variants = record.get("variants", {})
    if not isinstance(variants, Mapping):
        return None
    heston = variants.get("heston", {})
    if not isinstance(heston, Mapping) or heston.get("status") != "ok":
        return None
    governed = heston.get("record", {})
    if not isinstance(governed, Mapping):
        return None
    return heston_params_payload(governed)


def structural_ewma_before(
    calibration_records: Mapping[str, Mapping[str, Any]],
    *,
    before_date: str,
    span: int,
) -> Optional[Dict[str, Any]]:
    """Recursive span-N EWMA of prior admitted raw structural Heston fits."""
    alpha = 2.0 / (float(span) + 1.0)
    state: Optional[Dict[str, float]] = None
    source_dates: List[str] = []
    for trade_date, record in sorted(calibration_records.items()):
        if trade_date >= before_date or record.get("status") != "ok":
            continue
        raw = raw_heston_from_calibration_record(record)
        if raw is None:
            continue
        if not heston_feller_diagnostics(raw)["feller_satisfied"]:
            raise ValidationError(
                f"{trade_date}: historical raw Heston seed violates the "
                "Feller constraint"
            )
        if state is None:
            state = {name: raw[name] for name in HESTON_STRUCTURAL_PARAMETER_NAMES}
        else:
            state = {
                name: alpha * raw[name] + (1.0 - alpha) * state[name]
                for name in HESTON_STRUCTURAL_PARAMETER_NAMES
            }
        source_dates.append(trade_date)
    if state is None:
        return None
    return {
        "parameters": state,
        "span": int(span),
        "alpha": alpha,
        "observation_count": len(source_dates),
        "first_source_date": source_dates[0],
        "last_source_date": source_dates[-1],
    }


def update_structural_ewma(
    prior: Optional[Mapping[str, Any]],
    raw_heston: Mapping[str, float],
    *,
    trade_date: str,
    span: int,
) -> Dict[str, Any]:
    """Add today's raw structural fit to a prior EWMA state."""
    alpha = 2.0 / (float(span) + 1.0)
    if prior is None:
        parameters = {
            name: float(raw_heston[name])
            for name in HESTON_STRUCTURAL_PARAMETER_NAMES
        }
        count = 1
        first_source_date = trade_date
    else:
        prior_parameters = prior["parameters"]
        parameters = {
            name: alpha * float(raw_heston[name])
            + (1.0 - alpha) * float(prior_parameters[name])
            for name in HESTON_STRUCTURAL_PARAMETER_NAMES
        }
        count = int(prior["observation_count"]) + 1
        first_source_date = str(prior["first_source_date"])
    return {
        "parameters": parameters,
        "span": int(span),
        "alpha": alpha,
        "observation_count": count,
        "first_source_date": first_source_date,
        "last_source_date": trade_date,
    }


def combine_daily_v0_and_structure(
    raw_heston: Mapping[str, float],
    structural_state: Mapping[str, Any],
) -> Dict[str, float]:
    """The reference vector: today's unaveraged v0 over smoothed structure."""
    return {
        "v0": float(raw_heston["v0"]),
        **{
            name: float(structural_state["parameters"][name])
            for name in HESTON_STRUCTURAL_PARAMETER_NAMES
        },
    }


# ----------------------------------------------------------- date selection


def calibration_record_is_current(
    record: Mapping[str, Any],
    surface_record_: Mapping[str, Any],
    config: Mapping[str, Any],
    variants: Sequence[str],
) -> bool:
    """Does this record already cover today's surface, config and variants?"""
    return bool(
        record.get("status") == "ok"
        and record.get("surface_sha") == surface_record_.get("artifact_sha256")
        and record.get("config") == config
        and all(
            record.get("variants", {}).get(variant, {}).get("status") == "ok"
            for variant in variants
        )
    )


def select_calibration_dates(
    surface_records: Mapping[str, Mapping[str, Any]],
    calibration_records: Mapping[str, Mapping[str, Any]],
    *,
    config: Mapping[str, Any],
    backfill: bool,
    max_dates: Optional[int],
    baseline_date: Optional[str],
    start_date: Optional[str],
    end_date: Optional[str],
    variants: Sequence[str],
    temporal_smoothing: bool = False,
) -> List[str]:
    """Resumable calibration work, without an accidental multi-year bootstrap.

    Under ``temporal_smoothing`` each date's Heston fit is regularized toward
    an EWMA of every prior admitted fit, so recalibrating one date makes every
    later record stale even though its own surface, config and variants still
    match.  The dependency is a suffix, so the selection is extended to one.
    """
    eligible = [
        trade_date
        for trade_date, record in sorted(surface_records.items())
        if (
            record.get("status") == "ok"
            and (start_date is None or trade_date >= start_date)
            and (end_date is None or trade_date <= end_date)
        )
    ]
    if not eligible:
        return []
    if baseline_date is not None and not backfill:
        eligible = [d for d in eligible if d >= baseline_date]

    stale = [
        trade_date
        for trade_date in eligible
        if not calibration_record_is_current(
            calibration_records.get(trade_date, {}),
            surface_records[trade_date],
            config,
            variants,
        )
    ]
    if temporal_smoothing and stale:
        # Everything at or after the earliest stale date inherits its EWMA.
        earliest = min(stale)
        stale = [d for d in eligible if d >= earliest]
    if not backfill:
        latest_existing = max(calibration_records) if calibration_records else None
        if (
            latest_existing is not None
            and calibration_records[latest_existing].get("config") == config
        ):
            # Incremental operation for an established configuration starts at
            # its latest record.  Older surfaces need an explicit backfill.
            stale = [d for d in stale if d >= latest_existing]
        else:
            # First use of a new opt-in scheme bootstraps only the latest
            # admitted surface: a scheduler config change must not turn into
            # an accidental multi-year SLV backfill.
            stale = stale[-1:]
    if max_dates is not None:
        stale = stale[:max_dates]
    return stale


# ------------------------------------------------------- the calibration loop


def calibrate_one_surface(
    trade_date: str,
    *,
    layout: StoreLayout,
    config: RunConfig,
    calibration_records: Optional[Mapping[str, Mapping[str, Any]]] = None,
) -> Dict[str, Any]:
    """Calibrate every configured variant for one admitted surface."""
    from quantark.param.vol.surface_history import IvSurfaceArtifact
    from quantark.volcalibration.calibrate import VolModelCalibrator

    calibration = config.calibration
    variants = tuple(calibration.variants)
    artifact = IvSurfaceArtifact.from_file(layout.artifact_path(trade_date))
    base_config = calibration.calibrator_config(layout.calibration_cache)
    started = _utc_now()
    variant_records: Dict[str, Dict[str, Any]] = {}
    temporal_audit: Optional[Dict[str, Any]] = None

    if calibration.temporal_smoothing:
        calibrator, temporal_audit = _temporal_calibrator(
            trade_date,
            artifact=artifact,
            calibration=calibration,
            base_config=base_config,
            calibration_records=calibration_records or {},
        )
    else:
        calibrator = VolModelCalibrator(base_config)

    for variant in variants:
        variant_started = time.perf_counter()
        if (
            temporal_audit is not None
            and temporal_audit.get("status") == "failed"
            and variant != "localvol"
        ):
            # Local Vol stays independently diagnosable; the two
            # Heston-dependent variants fail closed on the raw-fit dependency.
            variant_records[variant] = {
                "status": "failed",
                "elapsed_seconds": time.perf_counter() - variant_started,
                "error_type": "DependencyError",
                "error": (
                    "raw daily Heston calibration failed: "
                    f"{temporal_audit['raw_heston']['error']}"
                ),
            }
            continue
        try:
            model = calibrator.calibrate(variant, artifact)
        except Exception as exc:  # fail-closed, but keep every attempted record
            variant_records[variant] = {
                "status": "failed",
                "elapsed_seconds": time.perf_counter() - variant_started,
                "error_type": type(exc).__name__,
                "error": str(exc),
            }
        else:
            variant_records[variant] = {
                "status": "ok",
                "elapsed_seconds": time.perf_counter() - variant_started,
                "record": dict(model.record),
            }

    completed = _utc_now()
    status = (
        "ok"
        if all(item.get("status") == "ok" for item in variant_records.values())
        else "failed"
    )
    record = {
        "date": trade_date,
        "surface_sha": artifact.sha256,
        "surface_path": str(artifact.path),
        "status": status,
        "started_at": started.isoformat(),
        "completed_at": completed.isoformat(),
        "elapsed_seconds": (completed - started).total_seconds(),
        "config": calibration.manifest_payload(),
        "variants": variant_records,
    }
    if temporal_audit is not None:
        record["temporal_scheme"] = temporal_audit
    return record


def _temporal_calibrator(
    trade_date: str,
    *,
    artifact,
    calibration,
    base_config,
    calibration_records: Mapping[str, Mapping[str, Any]],
):
    """Build the EWMA-regularized calibrator and its audit block."""
    from quantark.volcalibration.calibrate import VolModelCalibrator
    from quantark.volcalibration.config import TEMPORAL_SCHEME

    raw_calibrator = VolModelCalibrator(base_config)
    raw_started = time.perf_counter()
    try:
        raw_model = raw_calibrator.calibrate("heston", artifact)
    except Exception as exc:
        audit = {
            "name": TEMPORAL_SCHEME,
            "status": "failed",
            "raw_heston": {
                "status": "failed",
                "elapsed_seconds": time.perf_counter() - raw_started,
                "error_type": type(exc).__name__,
                "error": str(exc),
            },
        }
        return raw_calibrator, audit

    raw_record = dict(raw_model.record)
    raw_heston = heston_params_payload(raw_record)
    if raw_heston is None:
        raise ValidationError(
            f"{trade_date}: raw Heston record has no complete parameter vector"
        )
    if not heston_feller_diagnostics(raw_heston)["feller_satisfied"]:
        raise ValidationError(
            f"{trade_date}: raw Heston calibration violates the Feller constraint"
        )

    span = int(calibration.structural_ewma_span)
    prior = structural_ewma_before(
        calibration_records, before_date=trade_date, span=span
    )
    updated = update_structural_ewma(
        prior, raw_heston, trade_date=trade_date, span=span
    )
    # Pure Heston is regularized toward the prior structural state; on the
    # first observation, bootstrap against today's raw fit.
    heston_reference = combine_daily_v0_and_structure(raw_heston, prior or updated)
    # SLV consumes the state *after* incorporating today's raw fit.
    slv_heston = combine_daily_v0_and_structure(raw_heston, updated)
    slv_feller = heston_feller_diagnostics(slv_heston)
    if not slv_feller["feller_satisfied"]:
        raise ValidationError(
            f"{trade_date}: structural EWMA produced a Feller-violating "
            "SLV Heston vector"
        )

    from dataclasses import replace as _replace

    temporal_config = _replace(
        base_config,
        heston_temporal_reference=heston_vector(heston_reference),
        heston_temporal_regularization=float(
            calibration.heston_temporal_regularization
        ),
        slv_heston_override=heston_vector(slv_heston),
    )
    audit = {
        "name": TEMPORAL_SCHEME,
        "status": "ok",
        "daily_parameters": ["v0"],
        "structural_parameters": list(HESTON_STRUCTURAL_PARAMETER_NAMES),
        "raw_heston": raw_record,
        "prior_structural_ewma": prior,
        "updated_structural_ewma": updated,
        "heston_temporal_reference": heston_reference,
        "heston_temporal_regularization": float(
            calibration.heston_temporal_regularization
        ),
        "slv_heston": slv_heston,
        "slv_heston_feller_ratio": slv_feller["feller_ratio"],
        "slv_heston_feller_satisfied": slv_feller["feller_satisfied"],
    }
    return VolModelCalibrator(temporal_config), audit


def run_calibration_stage(
    layout: StoreLayout,
    config: RunConfig,
    *,
    surface_records: Mapping[str, Mapping[str, Any]],
    backfill: bool = False,
    max_dates: Optional[int] = None,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    log: Logger = _null_log,
) -> Dict[str, Dict[str, Any]]:
    """Calibrate every selected admitted surface, persisting after each date."""
    base_payload, stored = load_calibration_manifest(layout)
    records: Dict[str, Dict[str, Any]] = {
        tag: dict(record) for tag, record in stored.items()
    }
    payload = config.calibration.manifest_payload()
    selected = select_calibration_dates(
        surface_records,
        records,
        config=payload,
        backfill=backfill,
        max_dates=max_dates,
        baseline_date=base_payload.get("baseline_date")
        or (min(records) if records else None),
        start_date=start_date,
        end_date=end_date,
        variants=tuple(config.calibration.variants),
        temporal_smoothing=bool(config.calibration.temporal_smoothing),
    )
    if (
        selected
        and not records
        and not backfill
        and base_payload.get("baseline_date") is None
    ):
        base_payload["baseline_date"] = selected[0]

    if not selected:
        log("calibration: nothing to do")
        return records

    for tag in selected:
        log(f"{tag}: calibrating {', '.join(config.calibration.variants)}")
        record = calibrate_one_surface(
            tag, layout=layout, config=config, calibration_records=records
        )
        records[tag] = record
        # Persist after every date: an interrupted backfill resumes from here.
        save_calibration_manifest(layout, base_payload, records, config=payload)
        log(f"{tag}: {record['status']} [{record['elapsed_seconds']:.2f}s]")
    return records


# ------------------------------------------------------- lock and exit codes

EXIT_CURRENT = 0
EXIT_FAILED = 1
EXIT_NON_CURRENT = 2
EXIT_LOCKED = 75

STATUS_SCHEMA_VERSION = 1
STATUS_CACHE_MAX_AGE_DAYS = 4


class LockBusy(QuantArkException):
    """Another invocation owns the runtime lock."""


@contextmanager
def acquire_lock(path):
    """A non-blocking advisory lock covering the whole daily transaction."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("a+", encoding="utf-8") as handle:
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            handle.seek(0)
            owner = handle.read().strip()
            detail = f" ({owner})" if owner else ""
            raise LockBusy(f"calibration pipeline already running{detail}") from exc
        handle.seek(0)
        handle.truncate()
        handle.write(
            json.dumps(
                {
                    "pid": os.getpid(),
                    "started_at": _utc_now().isoformat(),
                    "cwd": os.getcwd(),
                },
                sort_keys=True,
                separators=(",", ":"),
            )
        )
        handle.flush()
        os.fsync(handle.fileno())
        try:
            yield
        finally:
            handle.seek(0)
            handle.truncate()
            handle.flush()
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


# ------------------------------------------------------------------- status


def load_trading_dates(spot_csv, *, as_of=None) -> List[str]:
    """Trade-date tags from a spot cache CSV, ascending and de-duplicated."""
    path = Path(spot_csv)
    if not path.is_file():
        raise ValidationError(f"spot trading-calendar cache is missing: {path}")
    tags: List[str] = []
    try:
        with path.open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                raw = str(row.get("date", "")).strip()
                if not raw:
                    continue
                try:
                    parsed = date.fromisoformat(raw)
                except ValueError:
                    continue
                if as_of is None or parsed <= as_of:
                    tags.append(parsed.strftime("%Y%m%d"))
    except OSError as exc:
        raise ValidationError(f"cannot read spot calendar {path}: {exc}") from exc
    unique = sorted(set(tags))
    if not unique:
        raise ValidationError(f"spot calendar {path} has no usable dates")
    return unique


def _latest(records: Mapping[str, Mapping[str, Any]], *, status, require) -> Optional[str]:
    candidates = [
        tag
        for tag, record in records.items()
        if record.get("status") == status and require(tag)
    ]
    return max(candidates) if candidates else None


def trading_day_lag(
    trading_dates: Sequence[str], latest: Optional[str], expected: str
) -> Optional[int]:
    if latest is None:
        return None
    index = {value: position for position, value in enumerate(trading_dates)}
    if latest not in index or expected not in index:
        return None
    return max(0, index[expected] - index[latest])


def build_status(
    layout: StoreLayout,
    config: RunConfig,
    *,
    as_of,
    run_id: Optional[str] = None,
    last_error: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """The freshness payload an agent reads to decide what to do next."""
    snapshots = layout.available_snapshot_dates()
    if config.spot_csv is not None:
        trading_dates = load_trading_dates(config.spot_csv, as_of=as_of)
        calendar_source = str(config.spot_csv)
        spot_cache_latest = trading_dates[-1]
        cache_age_days = (
            as_of - date.fromisoformat(_iso_tag(trading_dates[-1]))
        ).days
    else:
        # No calendar: "expected" is the newest snapshot we hold.  The status
        # names which of the two it is rather than implying a freshness check
        # that did not run.
        if not snapshots:
            raise ValidationError(
                f"{layout.snapshots_dir} holds no snapshots and no paths.spot_csv "
                "is configured, so there is no trade date to report on"
            )
        trading_dates = snapshots
        calendar_source = "snapshots_on_disk"
        spot_cache_latest = None
        cache_age_days = None
    expected = trading_dates[-1]

    _surface_payload, surface_records = load_surface_manifest(layout)
    _calibration_payload, calibration_records = load_calibration_manifest(layout)

    snapshot_latest = max(snapshots) if snapshots else None
    surface_latest = _latest(
        surface_records,
        status="ok",
        require=lambda tag: layout.artifact_path(tag).is_file(),
    )
    calibration_latest = _latest(
        calibration_records, status="ok", require=lambda tag: True
    )

    expected_surface = surface_records.get(expected, {})
    expected_calibration = calibration_records.get(expected, {})
    has_snapshot = expected in snapshots

    # `current` must mean "a run would do nothing", so it is judged with the
    # same predicates the planners use.  Reading only `status` would report
    # exit 0 after a snapshot was re-published or the config moved, while
    # `--plan` on the same store scheduled work.
    surface_metadata_current = surface_record_is_current(
        expected_surface,
        snapshot_sha=_snapshot_sha_on_disk(layout, expected),
        snapshot_content_sha=_snapshot_content_sha_on_disk(layout, expected),
        symbol=config.underlying.symbol,
        price_field=config.underlying.price_field,
        fingerprint=builder_fingerprint(config.surface.fingerprint_payload()),
    )
    surface_ok = bool(
        expected_surface.get("status") == "ok"
        and surface_metadata_current
        and artifact_is_intact(layout, expected_surface)
    )
    calibration_ok = calibration_record_is_current(
        expected_calibration,
        expected_surface,
        config.calibration.manifest_payload(),
        tuple(config.calibration.variants),
    )

    if last_error is not None:
        overall = "failed"
    elif cache_age_days is not None and cache_age_days > STATUS_CACHE_MAX_AGE_DAYS:
        overall = "market_cache_stale"
    elif not has_snapshot:
        overall = "snapshot_pending"
    elif (
        expected_surface.get("status") == "excluded" and surface_metadata_current
    ):
        # Only a *current* exclusion is the permanent kind the agent contract
        # tells callers not to retry.  A stale one -- the snapshot was
        # corrected, or the config moved -- is work a run would redo, so
        # reporting it as excluded would tell an agent to give up on a date
        # that is about to succeed.
        overall = "surface_excluded"
    elif not surface_ok:
        overall = "surface_pending"
    elif expected_calibration.get("status") == "failed":
        overall = "calibration_failed"
    elif not calibration_ok:
        overall = "calibration_pending"
    else:
        overall = "current"

    return {
        "schema_version": STATUS_SCHEMA_VERSION,
        "module": "quantark.volcalibration",
        "pipeline": config.name,
        "overall_status": overall,
        "generated_at": _utc_now().isoformat(),
        "as_of_date": as_of.isoformat(),
        "run_id": run_id,
        "expected_trade_date": expected,
        "config": config.echo(),
        "grandfathered_surface_dates": sum(
            1
            for record in surface_records.values()
            if record.get("provenance") == PROVENANCE_GRANDFATHERED
        ),
        "freshness": {
            "calendar_source": calendar_source,
            "spot_cache_latest": spot_cache_latest,
            "spot_cache_calendar_age_days": cache_age_days,
            "spot_cache_max_age_days": STATUS_CACHE_MAX_AGE_DAYS,
            "snapshot_latest": snapshot_latest,
            "snapshot_lag_trading_days": trading_day_lag(
                trading_dates, snapshot_latest, expected
            ),
            "surface_latest": surface_latest,
            "surface_lag_trading_days": trading_day_lag(
                trading_dates, surface_latest, expected
            ),
            "calibration_latest": calibration_latest,
            "calibration_lag_trading_days": trading_day_lag(
                trading_dates, calibration_latest, expected
            ),
        },
        "expected_date_records": {
            "snapshot": {"date": expected, "present": has_snapshot},
            "surface": expected_surface or None,
            "calibration": expected_calibration or None,
        },
        "last_error": dict(last_error) if last_error is not None else None,
    }


def _iso_tag(tag: str) -> str:
    return f"{tag[:4]}-{tag[4:6]}-{tag[6:]}"


def status_exit_code(status: Mapping[str, Any]) -> int:
    """0 current, 1 failure, 2 non-current but fail-closed."""
    overall = status.get("overall_status")
    if overall == "current":
        return EXIT_CURRENT
    if overall in ("failed", "calibration_failed"):
        return EXIT_FAILED
    return EXIT_NON_CURRENT


# ------------------------------------------------------------ the transaction


def run_pipeline(
    config: RunConfig,
    *,
    as_of,
    tags: Optional[Sequence[str]] = None,
    backfill: bool = False,
    max_dates: Optional[int] = None,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    force: bool = False,
    skip_surfaces: bool = False,
    skip_calibration: bool = False,
    log: Logger = _null_log,
):
    """One locked, atomic, resumable run. Returns ``(exit_code, status)``.

    ``LockBusy`` propagates uncaught: writing a status file while another
    process owns the transaction would corrupt its view of the store.
    """
    layout = StoreLayout.from_config(config)
    layout.runtime_dir.mkdir(parents=True, exist_ok=True)
    run_id = _utc_now().isoformat()
    with ExitStack() as locks:
        # Both roots, in a fixed order: two configs can share a history_dir
        # while holding different runtime locks, and the surface artifacts are
        # the shared resource.
        for lock_path in layout.lock_paths():
            locks.enter_context(acquire_lock(lock_path))
        try:
            if skip_surfaces:
                _payload, surface_records = load_surface_manifest(layout)
            else:
                surface_records = run_surface_stage(
                    layout, config, tags=tags, force=force, log=log
                )
            if not skip_calibration:
                run_calibration_stage(
                    layout,
                    config,
                    surface_records=surface_records,
                    backfill=backfill,
                    max_dates=max_dates,
                    start_date=start_date,
                    end_date=end_date,
                    log=log,
                )
            status = build_status(layout, config, as_of=as_of, run_id=run_id)
        except QuantArkException as exc:
            status = build_status(
                layout,
                config,
                as_of=as_of,
                run_id=run_id,
                last_error={"error_type": type(exc).__name__, "message": str(exc)},
            )
        atomic_write_json(layout.status, status)
        return status_exit_code(status), status
