"""Explicit errors for read-only tracking measurement."""

from __future__ import annotations

from quantplex.risk.schema.errors import SchemaError


class TrackingError(SchemaError):
    """A tracking input, translation, alignment, or reconciliation check failed."""


class AlignmentError(TrackingError):
    """Series or tables could not be aligned by identifier or UTC timestamp."""


class DuplicateColumnError(TrackingError):
    """An input table has duplicate column labels."""

    def __init__(self, table: str) -> None:
        self.table = table
        super().__init__(f"table {table!r}: duplicate column names")


class CurrencyError(TrackingError):
    """A currency code, FX rate, or local-versus-base translation was invalid."""


class MissingFxRateError(CurrencyError):
    """A local currency has no caller-supplied rate into the base currency."""

    def __init__(self, currency: str, *, base_currency: str) -> None:
        self.currency = currency
        self.base_currency = base_currency
        super().__init__(f"missing FX rate for {currency} into base currency {base_currency}")


class ReturnUnitError(TrackingError):
    """A declared return unit is missing, unknown, or mixed across inputs."""


class AnnualisationError(TrackingError):
    """An annualisation factor is missing, non-positive, or outside the accepted range."""


class ReconciliationError(TrackingError):
    """Live P&L and the independent ledger P&L differ by more than the declared tolerance."""
