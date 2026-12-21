"""Read-only policy monitoring.

Framework types for this area live in this subpackage, not as flat names on
:mod:`quantplex.risk`. This release does not define them. Importing the
subpackage requires the ``risk`` extra.
"""

from __future__ import annotations

from quantplex.risk import _optional

_optional.require_risk_extra("quantplex.risk.policy")

__all__: list[str] = []
