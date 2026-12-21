"""Frozen ETF constituents contract.

A constituents table is a holdings snapshot of one fund: one row per
constituent identifier, with weight as a decimal fraction. The snapshot is
read-only. Look-through measurement is outside this module.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date
from typing import Any, Literal

import pandas as pd

from quantplex.risk.schema.errors import IdentifierError, SchemaError
from quantplex.risk.schema.ids import Identifier, IdentifierKind, validate_identifier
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

CONSTITUENTS_SPEC = TableSpec(
    name="constituents",
    columns=(
        ColumnSpec("identifier_kind", "string", False, Unit.LABEL),
        ColumnSpec("weight", "float64", False, Unit.WEIGHT),
        ColumnSpec("shares", "float64", True, Unit.SHARES),
        ColumnSpec("market_value", "float64", True, Unit.CURRENCY_AMOUNT),
        ColumnSpec("currency", "string", True, Unit.CURRENCY_CODE),
    ),
    index_unique=True,
    index_timezone=None,
    index_name="identifier",
)


@dataclass(frozen=True, eq=False)
class Constituents:
    """Immutable ETF constituents snapshot.

    Construct with :meth:`from_table`. The stored frame is a frozen copy.
    :attr:`table` returns a fresh copy.
    """

    _etf: Identifier
    _as_of: date | pd.Timestamp
    _table: pd.DataFrame
    _run: RunRecord
    _on_missing: Literal["raise", "propagate"]

    @classmethod
    def from_table(
        cls,
        table: pd.DataFrame,
        *,
        etf: str,
        etf_kind: IdentifierKind | str,
        as_of: object,
        timestamp: object,
        parameters: Mapping[str, Any],
        input_hashes: Mapping[str, str] | None = None,
        on_missing: str = "raise",
    ) -> Constituents:
        """Validate ``table`` and return a frozen constituents contract.

        Parameters
        ----------
        table :
            Constituents table indexed by identifier.
        etf :
            Fund identifier label.
        etf_kind :
            Scheme of ``etf``.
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
        fund = validate_identifier(etf, etf_kind)
        canonical = _canonical_constituent_table(table)
        frozen = CONSTITUENTS_SPEC.validate(canonical, on_missing=policy)
        _validate_constituent_identifiers(frozen)
        record = RunRecord.build(
            frozen,
            timestamp=timestamp,
            parameters=parameters,
            input_hashes=input_hashes,
            as_of=snapshot_as_of(as_of_value),
            contract="constituents",
            on_missing=policy,
            etf=fund.value,
        )
        attached = attach_run_record(frozen, record)
        return cls(
            _etf=fund,
            _as_of=as_of_value,
            _table=attached,
            _run=record,
            _on_missing=policy,
        )

    @property
    def etf(self) -> Identifier:
        """Fund identifier."""
        return self._etf

    @property
    def as_of(self) -> date | pd.Timestamp:
        """Snapshot date or timezone-aware timestamp."""
        return self._as_of

    @property
    def table(self) -> pd.DataFrame:
        """Defensive copy of the constituents table, including the run record."""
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

    def weight_sum(self, *, on_missing: str | None = None) -> float:
        """Sum weights as decimal fractions. Missing values follow ``on_missing``."""
        policy = self._on_missing if on_missing is None else check_on_missing(on_missing)
        return column_sum(self._table["weight"], on_missing=policy, column="weight")

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Constituents):
            return NotImplemented
        return (
            self._etf == other._etf
            and self._as_of == other._as_of
            and self._on_missing == other._on_missing
            and hash_table(self._table) == hash_table(other._table)
            and self._run == other._run
        )


def _canonical_constituent_table(table: pd.DataFrame) -> pd.DataFrame:
    copied = copy_frame(table)
    if "identifier_kind" not in copied.columns:
        raise SchemaError("column 'identifier_kind': required column is missing")
    labels: list[str] = []
    for identifier, kind in zip(copied.index, copied["identifier_kind"], strict=True):
        if not isinstance(identifier, str):
            raise IdentifierError("constituents index labels must be identifier strings")
        try:
            scheme = IdentifierKind(str(kind))
        except ValueError as exc:
            raise IdentifierError(f"unknown identifier kind {kind!r}") from exc
        labels.append(validate_identifier(identifier, scheme).value)
    copied.index = pd.Index(labels, name=copied.index.name)
    return copied


def _validate_constituent_identifiers(table: pd.DataFrame) -> None:
    for identifier, kind in zip(table.index, table["identifier_kind"], strict=True):
        if not isinstance(identifier, str):
            raise IdentifierError("constituents index labels must be identifier strings")
        try:
            scheme = IdentifierKind(str(kind))
        except ValueError as exc:
            raise IdentifierError(f"unknown identifier kind {kind!r}") from exc
        canonical = validate_identifier(identifier, scheme).value
        if canonical != identifier:
            raise IdentifierError("constituents index labels must be stored canonically")
    currencies = table["currency"]
    for currency in currencies:
        if pd.isna(currency):
            continue
        check_currency_code(currency)
