"""Shared helpers for the demo notebooks (NOT part of the mlscratch library).

    from nbutils import data, checks, style
    from nbutils.guard import pending

Everything here uses only NumPy, Pandas and plotting libraries.
"""
from . import checks, data, guard, style  # noqa: F401
from .guard import pending  # noqa: F401
