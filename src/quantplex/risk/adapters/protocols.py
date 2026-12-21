"""Data-adapter protocols used by Phase 1 measurement modules.

Only positions and factor-model loading are frozen here. Holdings files,
point-in-time fundamentals, option chains, borrow and volume, and margin
reports stay undefined until a module needs them.

The protocols are vendor-neutral. They load the table contracts in
:mod:`quantplex.risk.schema`. They do not name a commercial feed.

``@runtime_checkable`` checks method names only. It does not check
argument names, types, or return values.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Protocol, runtime_checkable

from quantplex.risk.schema.factors import FactorModelBundle
from quantplex.risk.schema.positions import Positions


@runtime_checkable
class PositionsAdapter(Protocol):
    """Load a frozen positions snapshot."""

    def load_positions(
        self,
        *,
        as_of: object,
        timestamp: object,
        parameters: Mapping[str, Any],
        input_hashes: Mapping[str, str] | None = None,
        on_missing: str = "raise",
    ) -> Positions:
        """Return a :class:`~quantplex.risk.schema.Positions` contract."""
        ...


@runtime_checkable
class FactorModelAdapter(Protocol):
    """Load a frozen factor-model bundle."""

    def load_factor_model(
        self,
        *,
        as_of: object,
        timestamp: object,
        parameters: Mapping[str, Any],
        input_hashes: Mapping[str, str] | None = None,
        on_missing: str = "raise",
    ) -> FactorModelBundle:
        """Return a :class:`~quantplex.risk.schema.FactorModelBundle`."""
        ...
