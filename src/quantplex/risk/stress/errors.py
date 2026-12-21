"""Explicit errors for read-only stress measurement."""

from __future__ import annotations

from quantplex.risk.schema.errors import SchemaError


class StressError(SchemaError):
    """A stress input, window, model, or simulation check failed."""


class ReturnIndexError(StressError):
    """The return index is not a unique, sorted, UTC datetime index."""


class WindowError(StressError):
    """The estimation window policy, length, or minimum sample is invalid."""


class ModelError(StressError):
    """The volatility model, decay, mean, or distribution is invalid."""


class HorizonError(StressError):
    """The horizon is missing or is not an integer greater than or equal to 1."""


class ConfidenceError(StressError):
    """The confidence level is outside the open interval ``(0, 1)``."""


class TrafficLightError(StressError):
    """A traffic-light helper received an input outside its declared scope."""


class BacktestError(StressError):
    """A VaR backtest input, alignment, or exception-count check failed."""
