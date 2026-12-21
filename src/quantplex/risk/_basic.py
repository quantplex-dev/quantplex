"""Book-core risk functions.

The book core uses the Python standard library only: lists and floats, with a
missing observation stored as ``None``. This release defines none of those
functions. Their flat names are reserved here so a framework subpackage cannot
take the same name. A function added to this module under one of those names
is re-exported by :mod:`quantplex.risk`.

``simple_returns`` and ``log_returns`` are not in this list. They belong to
``quantplex.returns``.
"""

from __future__ import annotations

# Flat names the book core relies on. Not callables in this release.
BOOK_CORE_NAMES: tuple[str, ...] = (
    "annualised_vol",
    "downside_deviation",
    "rolling_vol",
    "sharpe_ratio",
    "max_drawdown",
    "recovery_date",
    "longest_losing_streak",
    "tail_quantile",
)
