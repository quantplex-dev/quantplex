"""Read-only stress and value-at-risk measurement.

This release does not compute those measures. Importing the subpackage
requires the ``risk`` extra.
"""

from __future__ import annotations

from quantplex.risk import _optional

_optional.require_risk_extra("quantplex.risk.stress")

__all__: list[str] = []
