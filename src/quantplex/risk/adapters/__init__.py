"""Pluggable data adapters for the read-only risk framework.

This release does not define adapter protocols. Importing the subpackage
requires the ``risk`` extra.
"""

from __future__ import annotations

from quantplex.risk import _optional

_optional.require_risk_extra("quantplex.risk.adapters")

__all__: list[str] = []
