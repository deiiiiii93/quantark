"""How a dataclass field enters a value identity (``value_tree``, ``canonical_tree``).

A field marked ``metadata={"identity": "omit_if_default"}`` is left out of the identity while its identity value equals
its identity default, so adding such a field moves no saved fingerprint. Two optional metadata keys refine it:

- ``"identity_value"``: ``callable(obj) -> value`` recorded in place of the attribute (a setting resolved against a
  process default records what the run will actually use);
- ``"identity_default"``: the identity value that is omitted (default: the field's own default).

``PDEParams.march_backend`` uses both: it records the RESOLVED march backend and is omitted when that is PYTHON, so a
NUMBA march -- asked for explicitly or through ``QUANTARK_PDE_MARCH_BACKEND`` -- never shares an identity with the
default march, and the default march's identities are those from before the field existed.
"""
from __future__ import annotations

import dataclasses
from typing import Any, Tuple

__all__ = ["identity_entry"]

_OMITTED: Tuple[bool, Any] = (False, None)


def identity_entry(obj: Any, f: dataclasses.Field) -> Tuple[bool, Any]:
    """``(included, value)`` of field ``f`` of ``obj`` in a value identity."""
    metadata = f.metadata
    if metadata.get("identity") != "omit_if_default":
        return True, getattr(obj, f.name)
    resolve = metadata.get("identity_value")
    value = resolve(obj) if resolve is not None else getattr(obj, f.name)
    default = metadata.get("identity_default", f.default)
    if default is not dataclasses.MISSING and value == default:
        return _OMITTED
    return True, value
