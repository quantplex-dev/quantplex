"""Day-count year fractions reused by risk contracts.

This module re-exports :func:`quantplex.dates.year_fraction`. The clock is
never read.
"""

from __future__ import annotations

from quantplex.dates.year_fraction import DAY_COUNTS as DAY_COUNTS
from quantplex.dates.year_fraction import year_fraction as year_fraction

__all__ = ["DAY_COUNTS", "year_fraction"]
