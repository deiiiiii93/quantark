"""The code of ``quantark/rfq/README.md`` runs as printed."""
import re
import warnings
from pathlib import Path

import quantark.rfq

README = Path(quantark.rfq.__file__).with_name("README.md")


def test_the_guides_code_runs():
    blocks = re.findall(r"```python\n(.*?)```", README.read_text(encoding="utf-8"), flags=re.S)
    assert len(blocks) >= 3
    scope: dict = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for block in blocks:
            exec(compile(block, str(README), "exec"), scope)
