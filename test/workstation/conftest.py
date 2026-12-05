"""Fixtures for the workstation screen tests; the synthetic books live in ``synthetic.py``."""
import pytest

from workstation.synthetic import make_book


@pytest.fixture()
def book():
    """The two-underlying synthetic book (see ``synthetic.py``)."""
    return make_book()
