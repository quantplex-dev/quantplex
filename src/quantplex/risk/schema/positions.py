"""Frozen positions contract.

A positions table is a holdings snapshot: one row per identifier, with
quantity in shares, market value as a currency amount, optional weight as a
decimal fraction, and a currency code. The snapshot is read-only.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date
from typing import Any, Literal

import pandas as pd

from quantplex.risk.schema.errors import IdentifierError, SchemaError
from quantplex.risk.schema.ids import IdentifierKind, validate_identifier
from quantplex.risk.schema.provenance import (
    RunRecord,
    attach_run_record,
    hash_table,
    snapshot_as_of,
    verify_run_record,
)
from quantplex.risk.schema.tables import (
    ColumnSpec,
    TableSpec,
    Unit,
    check_currency_code,
    check_on_missing,
    column_sum,
    copy_frame,
    normalize_as_of,
)

POSITIONS_SPEC = TableSpec(
    name="positions",
    columns=(
        ColumnSpec("identifier_kind", "string", False, Unit.LABEL),
        ColumnSpec("quantity", "float64", False, Unit.SHARES),
        ColumnSpec("market_value", "float64", False, Unit.CURRENCY_AMOUNT),
        ColumnSpec("weight", "float64", True, Unit.WEIGHT),
        ColumnSpec("currency", "string", False, Unit.CURRENCY_CODE),
    ),
    index_unique=True,
    index_timezone=None,
    index_name="identifier",
)


@dataclass(frozen=True, eq=False)
class Positions:
    """Immutable holdings snapshot.

    Construct with :meth:`from_table`. The stored frame is a frozen copy.
    :attr:`table` returns a fresh copy, so mutating the caller's source
    frame or a returned frame cannot change the contract.
    """

    _as_of: date | pd.Timestamp
    _table: pd.DataFrame
    _run: RunRecord
    _on_missing: Literal["raise", "propagate"]

    @classmethod
    def from_table(
        cls,
        table: pd.DataFrame,
        *,
        as_of: object,
        timestamp: object,
        parameters: Mapping[str, Any],
        input_hashes: Mapping[str, str] | None = None,
        on_missing: str = "raise",
    ) -> Positions:
        """Validate ``table`` and return a frozen positions contract.

        Parameters
        ----------
        table :
            Holdings table indexed by identifier.
        as_of :
            :class:`datetime.date` or timezone-aware timestamp.
        timestamp :
            Caller-supplied timezone-aware UTC timestamp for the run record.
        parameters :
            Must include ``conventions`` and ``seed``.
        input_hashes :
            Optional input checksums.
        on_missing :
            Policy used by aggregations. ``raise`` or ``propagate``.
        """
        policy = check_on_missing(on_missing)
        as_of_value = normalize_as_of(as_of)
        canonical = _canonical_position_table(table)
        frozen = POSITIONS_SPEC.validate(canonical, on_missing=policy)
        _validate_position_identifiers(frozen)
        record = RunRecord.build(
            frozen,
            timestamp=timestamp,
            parameters=parameters,
            input_hashes=input_hashes,
            as_of=snapshot_as_of(as_of_value),
            contract="positions",
            on_missing=policy,
        )
        attached = attach_run_record(frozen, record)
        return cls(
            _as_of=as_of_value,
            _table=attached,
            _run=record,
            _on_missing=policy,
        )

    @property
    def as_of(self) -> date | pd.Timestamp:
        """Snapshot date or timezone-aware timestamp."""
        return self._as_of

    @property
    def table(self) -> pd.DataFrame:
        """Defensive copy of the holdings table, including the run record."""
        return copy_frame(self._table)

    @property
    def run(self) -> RunRecord:
        """Provenance record for :attr:`table`."""
        return self._run

    @property
    def on_missing(self) -> Literal["raise", "propagate"]:
        """Missing-data policy used by aggregations."""
        return self._on_missing

    def verify(self) -> RunRecord:
        """Check that the stored table still matches its run record."""
        return verify_run_record(self._table, self._run)

    def total_market_value(self, *, on_missing: str | None = None) -> float:
        """Sum market value. Missing values follow ``on_missing``."""
        policy = self._on_missing if on_missing is None else check_on_missing(on_missing)
        return column_sum(self._table["market_value"], on_missing=policy, column="market_value")

    def total_quantity(self, *, on_missing: str | None = None) -> float:
        """Sum quantity in shares. Missing values follow ``on_missing``."""
        policy = self._on_missing if on_missing is None else check_on_missing(on_missing)
        return column_sum(self._table["quantity"], on_missing=policy, column="quantity")

    def weight_sum(self, *, on_missing: str | None = None) -> float:
        """Sum weights as decimal fractions. Missing values follow ``on_missing``."""
        policy = self._on_missing if on_missing is None else check_on_missing(on_missing)
        return column_sum(self._table["weight"], on_missing=policy, column="weight")

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Positions):
            return NotImplemented
        return (
            self._as_of == other._as_of
            and self._on_missing == other._on_missing
            and hash_table(self._table) == hash_table(other._table)
            and self._run == other._run
        )


def _canonical_position_table(table: pd.DataFrame) -> pd.DataFrame:
    copied = copy_frame(table)
    if "identifier_kind" not in copied.columns:
        raise SchemaError("column 'identifier_kind': required column is missing")
    labels: list[str] = []
    for identifier, kind in zip(copied.index, copied["identifier_kind"], strict=True):
        if not isinstance(identifier, str):
            raise IdentifierError("positions index labels must be identifier strings")
        try:
            scheme = IdentifierKind(str(kind))
        except ValueError as exc:
            raise IdentifierError(f"unknown identifier kind {kind!r}") from exc
        labels.append(validate_identifier(identifier, scheme).value)
    copied.index = pd.Index(labels, name=copied.index.name)
    return copied


def _validate_position_identifiers(table: pd.DataFrame) -> None:
    for identifier, kind in zip(table.index, table["identifier_kind"], strict=True):
        if not isinstance(identifier, str):
            raise IdentifierError("positions index labels must be identifier strings")
        try:
            scheme = IdentifierKind(str(kind))
        except ValueError as exc:
            raise IdentifierError(f"unknown identifier kind {kind!r}") from exc
        canonical = validate_identifier(identifier, scheme).value
        if canonical != identifier:
            raise IdentifierError("positions index labels must be stored canonically")
    currencies = table["currency"]
    if bool(currencies.isna().any()):
        raise SchemaError("column 'currency': null values are not allowed")
    for currency in currencies:
        check_currency_code(currency)
