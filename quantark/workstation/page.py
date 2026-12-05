"""The workstation page: the shell's frame plus each screen's script and styles, as one document.

The document makes no external request. Boot data (the POST token, the screen list, whether prices can be typed in)
travels in a ``<script type="application/json">`` block, encoded so that no ``<``, ``>`` or ``&`` appears in it.
"""
from __future__ import annotations

from importlib import resources
from typing import Sequence

from quantark.util.exceptions import ValidationError
from quantark.workstation.hub import encode_message
from quantark.workstation.screen import Screen

__all__ = ["render_page", "static_text"]


def static_text(name: str, package: str = "quantark.workstation") -> str:
    """A text file shipped in ``<package>/static``."""
    return resources.files(package).joinpath("static", name).read_text(encoding="utf-8")


def _checked(code: str, closing: str, what: str) -> str:
    if closing in code.lower():
        raise ValidationError(f"{what} must not contain {closing!r}")
    return code


def render_page(screens: Sequence[Screen], *, token: str, manual: bool) -> str:
    """The full page for ``screens``; ``token`` is the per-start POST token, ``manual`` shows the price box."""
    boot = encode_message({"token": token, "manual": bool(manual),
                           "screens": [{"name": s.name, "mnemonic": s.mnemonic} for s in screens]})
    styles = "\n".join([static_text("frame.css")]
                       + [_checked(s.styles(), "</style", f"styles of screen {s.name!r}") for s in screens])
    scripts = "\n".join([static_text("frame.js")]
                        + [_checked(s.script(), "</script", f"script of screen {s.name!r}") for s in screens])
    page = static_text("frame.html")
    for marker, value in (("/*@STYLES@*/", styles), ("@BOOT@", boot), ("/*@SCRIPTS@*/", scripts)):
        if page.count(marker) != 1:
            raise ValidationError(f"frame.html must hold {marker} exactly once")
        page = page.replace(marker, value)
    return page
