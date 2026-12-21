"""Calendar dates and year fractions.

This package uses the standard library only. ``year_fraction`` takes an
explicit ``day_count``. The library never reads the clock.
"""

from __future__ import annotations

from quantplex.dates.year_fraction import DAY_COUNTS as DAY_COUNTS
from quantplex.dates.year_fraction import year_fraction as year_fraction

__all__ = ["DAY_COUNTS", "year_fraction"]
