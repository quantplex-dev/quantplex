"""Read-only derivatives measurement.

This release does not price options or report sensitivities. Importing the
subpackage requires the ``risk`` extra.
"""

from __future__ import annotations

from quantplex.risk import _optional

_optional.require_risk_extra("quantplex.risk.derivatives")

__all__: list[str] = []
