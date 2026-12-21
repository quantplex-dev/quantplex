"""Explicit validation errors for risk table contracts.

Each error names the offending column or constraint so a caller can see
which part of the contract failed.
"""

from __future__ import annotations


class SchemaError(ValueError):
    """A table, identifier, timestamp, or provenance record failed validation."""


class ColumnError(SchemaError):
    """A column failed a contract check.

    Parameters
    ----------
    column :
        Column name.
    message :
        What failed.
    """

    def __init__(self, column: str, message: str) -> None:
        self.column = column
        super().__init__(f"column {column!r}: {message}")


class MissingColumnError(ColumnError):
    """A required column is absent."""

    def __init__(self, column: str) -> None:
        super().__init__(column, "required column is missing")


class UnexpectedColumnError(ColumnError):
    """A column is not part of the contract."""

    def __init__(self, column: str) -> None:
        super().__init__(column, "column is not part of the contract")


class DtypeError(ColumnError):
    """A column dtype does not match the contract."""

    def __init__(self, column: str, expected: str, actual: str) -> None:
        self.expected = expected
        self.actual = actual
        super().__init__(column, f"dtype must be {expected}, got {actual}")


class NullabilityError(ColumnError):
    """A non-nullable column contains a missing value."""

    def __init__(self, column: str) -> None:
        super().__init__(column, "null values are not allowed")


class UnitError(ColumnError):
    """A column unit is missing or does not match the contract."""

    def __init__(self, column: str, message: str) -> None:
        super().__init__(column, message)


class IndexConstraintError(SchemaError):
    """An index constraint failed.

    Parameters
    ----------
    constraint :
        Constraint name, such as ``uniqueness`` or ``timezone``.
    message :
        What failed.
    """

    def __init__(self, constraint: str, message: str) -> None:
        self.constraint = constraint
        super().__init__(f"index constraint {constraint!r}: {message}")


class DuplicateIndexError(IndexConstraintError):
    """The index contains duplicate labels."""

    def __init__(self) -> None:
        super().__init__("uniqueness", "index labels must be unique")


class TimezoneError(SchemaError):
    """A timestamp or datetime index has the wrong timezone."""


class IndexTimezoneError(IndexConstraintError, TimezoneError):
    """The index timezone does not match the contract."""

    def __init__(self, message: str) -> None:
        IndexConstraintError.__init__(self, "timezone", message)


class AsOfError(SchemaError):
    """An ``as_of`` value is not a date or a timezone-aware timestamp."""


class NaiveTimestampError(AsOfError):
    """A timezone-naive datetime or timestamp was rejected."""


class MixedTimezoneError(AsOfError):
    """Naive and timezone-aware ``as_of`` values were mixed."""


class IdentifierError(SchemaError):
    """A security identifier label is malformed."""


class CheckDigitError(IdentifierError):
    """A security identifier failed check-digit validation."""


class MissingDataError(SchemaError):
    """Missing values were present and ``on_missing`` is ``raise``."""

    def __init__(self, column: str) -> None:
        self.column = column
        super().__init__(f"column {column!r}: missing values with on_missing='raise'")


class ProvenanceError(SchemaError):
    """A run record is missing, malformed, or does not match its table."""


class StaleRunRecordError(ProvenanceError):
    """A run record's table hash does not match the table it was found on."""


class AlignmentError(SchemaError):
    """Security identifiers or factor names are not aligned across tables."""


class CovarianceError(SchemaError):
    """Factor covariance is not symmetric or not positive semi-definite."""


class ReturnUnitError(SchemaError):
    """A return unit is missing or does not match the declared unit."""


class AnnualisationError(SchemaError):
    """A covariance horizon or annualisation factor does not match."""
