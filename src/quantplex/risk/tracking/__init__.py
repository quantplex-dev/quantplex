"""Read-only tracking error and profit-and-loss attribution.

This release does not compute those measures. Importing the subpackage
requires the ``risk`` extra.
"""

from __future__ import annotations

from quantplex.risk import _optional

_optional.require_risk_extra("quantplex.risk.tracking")

__all__: list[str] = []
