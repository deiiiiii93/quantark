"""The workstation moved to a package of its own, ``quantark-workstation``; this module only says so."""
import sys

_MOVED = """the workstation is not part of quantark any more. It is the package quantark-workstation now:
  install it:  pip install quantark-workstation
  import it:   import quantark_workstation   (was: quantark.workstation)
  start it:    quantark-workstation book.npz (was: python -m quantark.workstation book.npz)"""

# ``python -m quantark.workstation`` imports this package before it looks for ``__main__``, and would hide an ImportError
# behind a message of its own. While it looks, ``sys.argv[0]`` is "-m"; ``orig_argv`` tells whose command it is.
if sys.argv[:1] == ["-m"] and any(__name__ in arg for arg in getattr(sys, "orig_argv", [__name__])):
    print(f"error: {_MOVED}", file=sys.stderr)
    raise SystemExit(2)
raise ImportError(_MOVED)
