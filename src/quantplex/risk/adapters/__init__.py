"""Pluggable data adapters for the read-only risk framework.

Phase 1 freezes the positions and factor-model protocols and a
vendor-neutral flat-file adapter. Importing the subpackage requires the
``risk`` extra.

``import quantplex`` and ``import quantplex.risk`` stay dependency-free.
"""

from __future__ import annotations

from quantplex.risk import _optional

_optional.require_risk_extra("quantplex.risk.adapters")

from quantplex.risk.adapters.flatfile import FlatFileAdapter as FlatFileAdapter
from quantplex.risk.adapters.protocols import FactorModelAdapter as FactorModelAdapter
from quantplex.risk.adapters.protocols import PositionsAdapter as PositionsAdapter

__all__ = [
    "FactorModelAdapter",
    "FlatFileAdapter",
    "PositionsAdapter",
]
