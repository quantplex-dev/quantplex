"""Read-only exposure measurement.

This release does not compute exposure. Importing the subpackage requires the
``risk`` extra.
"""

from __future__ import annotations

from quantplex.risk import _optional

_optional.require_risk_extra("quantplex.risk.exposure")

__all__: list[str] = []
