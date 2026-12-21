"""Explicit errors for read-only exposure measurement."""

from __future__ import annotations

from quantplex.risk.schema.errors import SchemaError


class ExposureError(SchemaError):
    """An exposure input, translation, or look-through check failed."""


class MissingFxRateError(ExposureError):
    """A local currency has no caller-supplied rate into the base currency."""

    def __init__(self, currency: str, *, base_currency: str) -> None:
        self.currency = currency
        self.base_currency = base_currency
        super().__init__(f"missing FX rate for {currency} into base currency {base_currency}")


class MissingBetaError(ExposureError):
    """A holding has no caller-supplied beta."""

    def __init__(self, identifier: str) -> None:
        self.identifier = identifier
        super().__init__(f"missing beta for identifier {identifier!r}")


class MissingHoldingsError(ExposureError):
    """An ETF in the book has no constituent snapshot."""

    def __init__(self, etf: str) -> None:
        self.etf = etf
        super().__init__(f"missing ETF holdings for {etf!r}")


class UnmappedConstituentError(ExposureError):
    """A constituent is unmapped, residual, or leaves a weight gap."""

    def __init__(self, message: str) -> None:
        super().__init__(message)


class StaleHoldingsError(ExposureError):
    """Portfolio and ETF constituent snapshots differ by more than the tolerance."""

    def __init__(self, etf: str, message: str) -> None:
        self.etf = etf
        super().__init__(message)


class FutureHoldingsError(ExposureError):
    """A constituent snapshot is dated after the positions snapshot."""

    def __init__(self, etf: str, message: str) -> None:
        self.etf = etf
        super().__init__(message)


class LeverageError(ExposureError):
    """A leveraged or inverse ETF was not given an explicit leverage factor."""

    def __init__(self, etf: str) -> None:
        self.etf = etf
        super().__init__(
            f"leveraged or inverse ETF {etf!r} requires an explicit leverage factor; "
            "it is not treated as 1x"
        )


class ReconciliationError(ExposureError):
    """Look-through market value does not reconcile to NAV within the declared tolerance."""
