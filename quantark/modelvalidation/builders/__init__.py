"""Builtin builders.

Importing this package registers every builder the shipped studies need. The
registry grows one engine family at a time: a new certification adds its own
module here, and nothing is registered speculatively.
"""

from __future__ import annotations

from quantark.modelvalidation.builders import equity_ki_termination  # noqa: F401
from quantark.modelvalidation.builders import equity_ko_reset  # noqa: F401
from quantark.modelvalidation.builders import equity_phoenix  # noqa: F401
from quantark.modelvalidation.builders import equity_snowball  # noqa: F401
from quantark.modelvalidation.builders import equity_snowball_localvol  # noqa: F401
from quantark.modelvalidation.builders import equity_snowball_vol  # noqa: F401
from quantark.modelvalidation.builders import european_selftest  # noqa: F401
from quantark.modelvalidation.builders import intraday_common  # noqa: F401
from quantark.modelvalidation.builders import intraday_gaussian_reference  # noqa: F401
from quantark.modelvalidation.builders import intraday_snowball  # noqa: F401

__all__: list[str] = [
    "equity_ki_termination",
    "equity_ko_reset",
    "equity_phoenix",
    "equity_snowball",
    "equity_snowball_localvol",
    "equity_snowball_vol",
    "european_selftest",
    "intraday_common",
    "intraday_gaussian_reference",
    "intraday_snowball",
]
