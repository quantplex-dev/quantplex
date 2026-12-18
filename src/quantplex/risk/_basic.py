"""Book-core risk functions.

The book core uses the Python standard library only: lists and floats, with a
missing observation stored as ``None``. This release defines none of those
functions. Their flat names are reserved here so a framework subpackage cannot
take the same name. A function added to this module under one of those names
is re-exported by :mod:`quantplex.risk`.
"""

from __future__ import annotations

# Flat names the book core relies on. Not callables in this release.
BOOK_CORE_NAMES: tuple[str, ...] = (
    "simple_returns",
    "log_returns",
    "aggregate_returns",
    "volatility",
    "drawdown",
    "max_drawdown",
    "sharpe_ratio",
    "downside_deviation",
)
