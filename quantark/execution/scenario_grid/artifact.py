"""Scenario-grid artifact: one ``.npz`` file, numeric arrays plus a JSON manifest (spec D13, A15).

Layout (loadable with numpy and the standard library alone, no pickle anywhere):

* ``manifest``  a 0-d unicode array holding strict JSON (schema ``scenario-grid/v1``, see
  ``docs/execution/schemas/scenario-grid.v1.schema.json``). It carries everything that is not an array and maps
  indices to names: underlying ``i`` is ``u{i}``, its position ``j`` is ``u{i}/p{j}``.
* ``u{i}/spots`` and ``u{i}/theta_gap_seconds``                         float64 ``(n_spot,)`` / ``(n_col,)``
* ``u{i}/p{j}/values/{state}`` and ``u{i}/p{j}/arrears_unit/{state}``   float64 ``(n_measure, n_col, n_spot)``
* ``u{i}/p{j}/live``                                                    bool ``(n_col,)``

Non-finite floats in the manifest are encoded as the strings ``"NaN"``, ``"Infinity"`` and ``"-Infinity"`` so the
manifest stays strict JSON; finite floats are JSON numbers, which round-trip exactly. Timestamps are ISO 8601
with a ``+HH:MM`` offset.

This module imports numpy, the standard library and the contracts only, so loading needs no engine.
"""
from __future__ import annotations

import json
import math
import os
import tempfile
import zipfile
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Union

import numpy as np

from quantark.execution.scenario_grid.contracts import (MEASURES, SCHEMA_VERSION, ColumnSide, GateRecord, GateSample,
                                                        GridColumn, PositionGrid, RealizedPnl, ScenarioGridBook,
                                                        UncoveredPosition, UnderlyingScenarioGrid)
from quantark.util.exceptions import ValidationError

__all__ = ["load_scenario_grid", "save_scenario_grid"]

_NON_FINITE = {"NaN": math.nan, "Infinity": math.inf, "-Infinity": -math.inf}


def _enc(x: Any) -> Union[float, str]:
    """A float as a strict-JSON value (non-finite values become strings)."""
    x = float(x)
    if math.isnan(x):
        return "NaN"
    if math.isinf(x):
        return "Infinity" if x > 0 else "-Infinity"
    return x


def _dec(x: Any) -> float:
    """Inverse of ``_enc``."""
    if isinstance(x, str):
        return _NON_FINITE[x]
    if isinstance(x, bool) or not isinstance(x, (int, float)):
        raise TypeError(f"expected a number, got {x!r}")
    return float(x)


def _stamp(value: datetime) -> str:
    return value.isoformat()


def _opt_stamp(value: Optional[datetime]) -> Optional[str]:
    return None if value is None else _stamp(value)


def _opt_time(raw: Optional[str]) -> Optional[datetime]:
    return None if raw is None else datetime.fromisoformat(raw)


def _opt_enc(x: Optional[float]) -> Union[float, str, None]:
    return None if x is None else _enc(x)


def _opt_dec(x: Any) -> Optional[float]:
    return None if x is None else _dec(x)


def _array_key(*parts: Any) -> str:
    return "/".join(str(p) for p in parts)


def _position_manifest(position: PositionGrid, gate: GateRecord) -> Dict[str, Any]:
    return {
        "position_id": position.position_id, "product_type": position.product_type,
        "quantity": _enc(position.quantity), "unit_notional": _enc(position.unit_notional),
        "contract_multiplier": _enc(position.contract_multiplier), "mesh": position.mesh,
        "states": list(position.states), "default_state": position.default_state,
        "legs_excluded": bool(position.legs_excluded),
        "pending_receivable_pv0": _enc(position.pending_receivable_pv0), "paid_cash0": _enc(position.paid_cash0),
        "arrears0": _enc(position.arrears0), "arrears_count0": int(position.arrears_count0),
        "arrears_period_cash": _enc(position.arrears_period_cash), "resolution": position.resolution,
        "solve_seconds": _enc(position.solve_seconds),
        "continuous_levels": [_enc(v) for v in position.continuous_levels],
        "ki_levels": [_enc(v) for v in position.ki_levels],
        "desk_engine": position.desk_engine, "map_engine": position.map_engine,
        "event_levels": {str(int(k)): [_enc(v) for v in levels] for k, levels in position.event_levels.items()},
        "has_arrears_unit": position.arrears_unit is not None,
        "terms_fingerprint": position.terms_fingerprint, "state_fingerprint": position.state_fingerprint,
        "added_at": _opt_stamp(position.added_at), "provisional_terms": bool(position.provisional_terms),
        "opened_at": _opt_stamp(position.opened_at), "opened_spot": _opt_enc(position.opened_spot),
        "opened_value": _opt_enc(position.opened_value), "realized_pnl": _enc(position.realized_pnl),
        "gate": {
            "passed": bool(gate.passed), "skipped": int(gate.skipped),
            "shared_mesh_failed": bool(gate.shared_mesh_failed), "skip_reasons": list(gate.skip_reasons),
            "shared_mesh_note": gate.shared_mesh_note,
            "samples": [{"spot": _enc(s.spot), "timestamp": _stamp(s.timestamp), "pv_grid": _enc(s.pv_grid),
                         "pv_ref": _enc(s.pv_ref), "delta_grid": _enc(s.delta_grid),
                         "delta_ref": _enc(s.delta_ref), "pv_gap_bp": _enc(s.pv_gap_bp),
                         "delta_gap": _enc(s.delta_gap), "delta_tol": _enc(s.delta_tol), "passed": bool(s.passed)}
                        for s in gate.samples],
        },
    }


def save_scenario_grid(book: ScenarioGridBook, path: Union[str, Path]) -> Path:
    """Write ``book`` to one ``.npz`` artifact and return its path (``.npz`` is appended when missing).

    The write is atomic. Afterwards any pending-update marker beside the artifact is removed: it described an update
    of the file this save replaced (a rebuild clears a failed or stalled update's alert)."""
    path = Path(path)
    if path.suffix != ".npz":
        path = path.with_name(path.name + ".npz")
    arrays: Dict[str, np.ndarray] = {}
    underlyings: List[Dict[str, Any]] = []
    for i, grid in enumerate(book.grids.values()):
        arrays[_array_key(f"u{i}", "spots")] = np.asarray(grid.spots, dtype=np.float64)
        arrays[_array_key(f"u{i}", "theta_gap_seconds")] = np.asarray(grid.theta_gap_seconds, dtype=np.float64)
        positions = []
        for j, position in enumerate(grid.positions):
            base = f"u{i}/p{j}"
            for state in position.states:
                arrays[_array_key(base, "values", state)] = np.asarray(position.values[state], dtype=np.float64)
                if position.arrears_unit is not None:
                    arrays[_array_key(base, "arrears_unit", state)] = np.asarray(position.arrears_unit[state],
                                                                                 dtype=np.float64)
            arrays[_array_key(base, "live")] = np.asarray(position.live, dtype=np.bool_)
            positions.append(_position_manifest(position, position.gate))
        underlyings.append({
            "underlying": grid.underlying, "built_at": _stamp(grid.built_at), "spot0": _enc(grid.spot0),
            "measures": list(grid.measures),
            "columns": [{"timestamp": _stamp(c.timestamp), "side": ColumnSide(c.side).value, "tau": _enc(c.tau)}
                        for c in grid.columns],
            "provenance": dict(grid.provenance), "build_seconds": _enc(grid.build_seconds),
            "uncovered": [{"position_id": u.position_id, "product_type": u.product_type, "reason": u.reason,
                           "terms_fingerprint": u.terms_fingerprint, "state_fingerprint": u.state_fingerprint,
                           "zero_quantity": bool(u.zero_quantity)} for u in grid.uncovered],
            "realized": [{"position_id": r.position_id, "amount": _enc(r.amount), "closed_at": _stamp(r.closed_at),
                          "cash_outside": bool(r.cash_outside)} for r in grid.realized],
            "updated_at": _opt_stamp(grid.updated_at),
            "positions": positions,
        })
    manifest = {"schema": SCHEMA_VERSION, "provenance": dict(book.provenance), "underlyings": underlyings}
    arrays["manifest"] = np.array(json.dumps(manifest, allow_nan=False))
    # Atomic: write a temp file beside the target, then rename over it, so a reader never sees a half-written file.
    try:
        mode = path.stat().st_mode & 0o7777
    except FileNotFoundError:
        mode = 0o644                            # NamedTemporaryFile creates 0600
    handle = tempfile.NamedTemporaryFile(dir=path.parent, prefix=path.name, suffix=".tmp", delete=False)
    try:
        with handle:
            np.savez_compressed(handle, **arrays)
            handle.flush()
            os.fsync(handle.fileno())           # durable before the rename: a crash never leaves a renamed stub
        os.chmod(handle.name, mode)
        os.replace(handle.name, path)
    except BaseException:
        try:
            os.unlink(handle.name)
        except FileNotFoundError:
            pass
        raise
    from quantark.execution.scenario_grid.pending import clear_pending

    clear_pending(path)
    return path


def _array(archive: Mapping[str, np.ndarray], files: frozenset, key: str, shape: tuple, dtype: Any) -> np.ndarray:
    if key not in files:
        raise ValidationError(f"scenario-grid artifact is missing the array {key!r}")
    value = archive[key]
    if value.shape != shape:
        raise ValidationError(f"scenario-grid artifact array {key!r} has shape {value.shape}, expected {shape}")
    value = value.astype(dtype, copy=False)
    value.setflags(write=False)                 # a grid is read-only: lookups cache views of these arrays
    return value


def _gate_record(raw: Mapping[str, Any]) -> GateRecord:
    samples = tuple(GateSample(spot=_dec(s["spot"]), timestamp=datetime.fromisoformat(s["timestamp"]),
                               pv_grid=_dec(s["pv_grid"]), pv_ref=_dec(s["pv_ref"]),
                               delta_grid=_dec(s["delta_grid"]), delta_ref=_dec(s["delta_ref"]),
                               pv_gap_bp=_dec(s["pv_gap_bp"]), delta_gap=_dec(s["delta_gap"]),
                               delta_tol=_dec(s["delta_tol"]), passed=bool(s["passed"])) for s in raw["samples"])
    return GateRecord(passed=bool(raw["passed"]), samples=samples, skipped=int(raw["skipped"]),
                      shared_mesh_failed=bool(raw["shared_mesh_failed"]), skip_reasons=tuple(raw["skip_reasons"]),
                      shared_mesh_note=str(raw["shared_mesh_note"]))


def _position(raw: Mapping[str, Any], base: str, archive: Mapping[str, np.ndarray], files: frozenset,
              shape: tuple) -> PositionGrid:
    states = tuple(raw["states"])
    values = {s: _array(archive, files, _array_key(base, "values", s), shape, np.float64) for s in states}
    unit = None
    if raw["has_arrears_unit"]:
        unit = {s: _array(archive, files, _array_key(base, "arrears_unit", s), shape, np.float64) for s in states}
    live = _array(archive, files, _array_key(base, "live"), (shape[1],), np.bool_)
    return PositionGrid(
        position_id=raw["position_id"], product_type=raw["product_type"], quantity=_dec(raw["quantity"]),
        unit_notional=_dec(raw["unit_notional"]), contract_multiplier=_dec(raw["contract_multiplier"]),
        mesh=raw["mesh"], gate=_gate_record(raw["gate"]), states=states, default_state=raw["default_state"],
        values=values, live=live,
        event_levels={int(k): tuple(_dec(v) for v in levels) for k, levels in raw["event_levels"].items()},
        legs_excluded=bool(raw["legs_excluded"]), pending_receivable_pv0=_dec(raw["pending_receivable_pv0"]),
        paid_cash0=_dec(raw["paid_cash0"]), arrears_unit=unit, arrears0=_dec(raw["arrears0"]),
        arrears_count0=int(raw["arrears_count0"]), arrears_period_cash=_dec(raw["arrears_period_cash"]),
        resolution=raw["resolution"], solve_seconds=_dec(raw["solve_seconds"]),
        continuous_levels=tuple(_dec(v) for v in raw["continuous_levels"]),
        ki_levels=tuple(_dec(v) for v in raw.get("ki_levels", ())),      # absent in grids saved before the field
        desk_engine=str(raw["desk_engine"]), map_engine=str(raw["map_engine"]),
        terms_fingerprint=str(raw.get("terms_fingerprint", "")), state_fingerprint=str(raw.get("state_fingerprint", "")),
        added_at=_opt_time(raw.get("added_at")), provisional_terms=bool(raw.get("provisional_terms", False)),
        opened_at=_opt_time(raw.get("opened_at")), opened_spot=_opt_dec(raw.get("opened_spot")),
        opened_value=_opt_dec(raw.get("opened_value")), realized_pnl=_dec(raw.get("realized_pnl", 0.0)))


def _underlying(raw: Mapping[str, Any], i: int, archive: Mapping[str, np.ndarray],
                files: frozenset) -> UnderlyingScenarioGrid:
    columns = tuple(GridColumn(timestamp=datetime.fromisoformat(c["timestamp"]), side=ColumnSide(c["side"]),
                               tau=_dec(c["tau"])) for c in raw["columns"])
    measures = tuple(raw["measures"])
    if measures != MEASURES:
        # The names index the value arrays and become ids in the report; a file is never trusted to define them.
        raise ValidationError(f"scenario-grid artifact measures must be exactly {list(MEASURES)}, got {list(measures)!r}")
    if f"u{i}/spots" not in files:
        raise ValidationError(f"scenario-grid artifact is missing the array 'u{i}/spots'")
    spots = archive[f"u{i}/spots"].astype(np.float64, copy=False)
    if spots.ndim != 1:
        raise ValidationError(f"scenario-grid artifact array 'u{i}/spots' has shape {spots.shape}, expected 1-D")
    spots.setflags(write=False)
    gaps = _array(archive, files, _array_key(f"u{i}", "theta_gap_seconds"), (len(columns),), np.float64)
    shape = (len(measures), len(columns), len(spots))
    positions = tuple(_position(p, f"u{i}/p{j}", archive, files, shape) for j, p in enumerate(raw["positions"]))
    return UnderlyingScenarioGrid(
        underlying=raw["underlying"], built_at=datetime.fromisoformat(raw["built_at"]), spot0=_dec(raw["spot0"]),
        spots=spots, columns=columns, theta_gap_seconds=gaps, positions=positions,
        uncovered=tuple(UncoveredPosition(u["position_id"], u["product_type"], u["reason"],
                                          str(u.get("terms_fingerprint", "")), str(u.get("state_fingerprint", "")),
                                          bool(u.get("zero_quantity", False))) for u in raw["uncovered"]),
        provenance=dict(raw["provenance"]), build_seconds=_dec(raw["build_seconds"]), measures=measures,
        realized=tuple(RealizedPnl(r["position_id"], _dec(r["amount"]), datetime.fromisoformat(r["closed_at"]),
                                   bool(r.get("cash_outside", False))) for r in raw.get("realized", ())),
        updated_at=_opt_time(raw.get("updated_at")))


def load_scenario_grid(path: Union[str, Path]) -> ScenarioGridBook:
    """Read a ``ScenarioGridBook`` written by ``save_scenario_grid``; every array comes back bit for bit."""
    path = Path(path)
    if not path.exists():
        raise ValidationError(f"scenario-grid artifact not found: {path}")
    try:
        archive = np.load(path, allow_pickle=False)
    except (OSError, ValueError, zipfile.BadZipFile) as exc:
        raise ValidationError(f"{path} is not a readable scenario-grid artifact: {exc}") from exc
    with archive:
        files = frozenset(archive.files)
        if "manifest" not in files:
            raise ValidationError(f"{path} has no 'manifest' entry: not a scenario-grid artifact")
        try:
            manifest = json.loads(str(archive["manifest"]))
        except ValueError as exc:
            raise ValidationError(f"{path}: the manifest is not valid JSON: {exc}") from exc
        schema = manifest.get("schema") if isinstance(manifest, dict) else None
        if schema != SCHEMA_VERSION:
            raise ValidationError(f"{path}: unsupported scenario-grid schema {schema!r}, expected {SCHEMA_VERSION!r}")
        try:
            grids = {}
            for i, raw in enumerate(manifest["underlyings"]):
                grids[raw["underlying"]] = _underlying(raw, i, archive, files)
            return ScenarioGridBook(grids=grids, provenance=dict(manifest["provenance"]))
        except ValidationError:
            raise
        except (KeyError, TypeError, ValueError, AttributeError) as exc:
            raise ValidationError(f"{path}: malformed scenario-grid manifest ({type(exc).__name__}: {exc})") from exc
