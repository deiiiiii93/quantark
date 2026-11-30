"""What a params market object declares about itself, so engines ask instead of testing class names.

Spec 0.19.0 §C6 / amendment A3. A *law* is declared only where it is exactly known for the declaring
class (``type(obj) is`` that class); ``None`` means "no declared law", not "not polynomial".
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple


@dataclass(frozen=True)
class CumulativeLaw:
    """The cumulative quantity is a polynomial of ``degree`` in T between consecutive ``knots``.

    For a rate curve the cumulative quantity is ``-ln DF(T)``; knot 0 is implicit. ``knots`` are the raw
    pillar times the declaring curve carries (a ``T = 0`` pillar included); consumers clip to their window.
    """

    knots: Tuple[float, ...]
    degree: int
