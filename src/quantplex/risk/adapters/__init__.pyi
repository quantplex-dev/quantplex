"""Type stub for :mod:`quantplex.risk.adapters`."""

from quantplex.risk.adapters.flatfile import FlatFileAdapter as FlatFileAdapter
from quantplex.risk.adapters.protocols import FactorModelAdapter as FactorModelAdapter
from quantplex.risk.adapters.protocols import PositionsAdapter as PositionsAdapter

__all__ = [
    "FactorModelAdapter",
    "FlatFileAdapter",
    "PositionsAdapter",
]
