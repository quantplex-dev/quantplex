"""Option-contract table contract.

The table is indexed by identifier. ``exercise_style`` is required.
Phase 1 accepts ``european`` only.
"""

from __future__ import annotations

import pandas as pd

from quantplex.risk.derivatives._common import canonical_identifier, require_european
from quantplex.risk.schema.errors import DuplicateIndexError, IdentifierError, SchemaError
from quantplex.risk.schema.tables import ColumnSpec, TableSpec, Unit, copy_frame

OPTION_CONTRACTS_SPEC = TableSpec(
    name="option_contracts",
    columns=(
        ColumnSpec("identifier_kind", "string", False, Unit.LABEL),
        ColumnSpec("option_type", "string", False, Unit.LABEL),
        ColumnSpec("exercise_style", "string", False, Unit.LABEL),
        ColumnSpec("spot", "float64", False, Unit.UNDERLYING_PRICE),
        ColumnSpec("strike", "float64", False, Unit.STRIKE),
        ColumnSpec("volatility", "float64", False, Unit.VOLATILITY),
        ColumnSpec("expiry", "string", False, Unit.LABEL),
        ColumnSpec("contract_multiplier", "float64", False, Unit.CONTRACT_MULTIPLIER),
    ),
    index_unique=True,
    index_name="identifier",
)

OPTION_IV_SPEC = TableSpec(
    name="option_contracts_iv",
    columns=(
        ColumnSpec("identifier_kind", "string", False, Unit.LABEL),
        ColumnSpec("option_type", "string", False, Unit.LABEL),
        ColumnSpec("exercise_style", "string", False, Unit.LABEL),
        ColumnSpec("spot", "float64", False, Unit.UNDERLYING_PRICE),
        ColumnSpec("strike", "float64", False, Unit.STRIKE),
        ColumnSpec("market_price", "float64", False, Unit.CURRENCY_AMOUNT),
        ColumnSpec("expiry", "string", False, Unit.LABEL),
        ColumnSpec("contract_multiplier", "float64", False, Unit.CONTRACT_MULTIPLIER),
    ),
    index_unique=True,
    index_name="identifier",
)


def canonicalize_contracts(table: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with canonical identifier labels."""
    copied = copy_frame(table)
    if "identifier_kind" not in copied.columns:
        raise SchemaError("column 'identifier_kind': required column is missing")
    labels: list[str] = []
    for identifier, kind in zip(copied.index, copied["identifier_kind"], strict=True):
        if not isinstance(identifier, str):
            raise IdentifierError("option contract index labels must be identifier strings")
        labels.append(canonical_identifier(identifier, kind))
    copied.index = pd.Index(labels, name=copied.index.name)
    if not bool(copied.index.is_unique):
        raise DuplicateIndexError()
    if "exercise_style" in copied.columns:
        for style in copied["exercise_style"].tolist():
            require_european(style)
    return copied
