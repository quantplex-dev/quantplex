"""Shared helpers for read-only tracking measurement."""

from __future__ import annotations

import math
import numbers
from collections.abc import Mapping, Sequence
from datetime import date
from typing import Any, Literal, cast

import pandas as pd

from quantplex.risk.schema.errors import (
    IdentifierError,
    MissingDataError,
    SchemaError,
)
from quantplex.risk.schema.ids import IdentifierKind, validate_identifier
from quantplex.risk.schema.provenance import (
    RunRecord,
    attach_run_record,
    hash_table,
    snapshot_as_of,
)
from quantplex.risk.schema.tables import (
    UNIT_ATTR,
    check_currency_code,
    check_on_missing,
    copy_frame,
    mark_read_only,
    normalize_as_of,
)
from quantplex.risk.tracking.errors import (
    AlignmentError,
    AnnualisationError,
    CurrencyError,
    DuplicateColumnError,
    MissingFxRateError,
    ReturnUnitError,
    TrackingError,
)

_MIN_ANNUALISATION = 1e-6
_MAX_ANNUALISATION = 1e6
_RETURN_UNITS = frozenset({"decimal", "percent"})
_CURRENCY_BASES = frozenset({"local", "base"})
_PERCENT_PER_DECIMAL = 100.0


def require_finite_number(value: object, *, label: str) -> float:
    """Return ``value`` as a finite float.

    Booleans and string numbers are rejected. ``int``, ``float``,
    ``numpy.int64``, and other ``numbers.Integral`` / ``numbers.Real``
    values are accepted.
    """
    if isinstance(value, bool) or isinstance(value, str):
        raise TypeError(f"{label} must be a real number")
    if isinstance(value, numbers.Integral):
        number = float(int(value))
    elif isinstance(value, numbers.Real):
        number = float(value)
    else:
        raise TypeError(f"{label} must be a real number")
    if not math.isfinite(number):
        raise TrackingError(f"{label} must be finite")
    return number


def require_positive_number(value: object, *, label: str) -> float:
    """Return ``value`` as a finite number strictly greater than zero."""
    number = require_finite_number(value, label=label)
    if number <= 0.0:
        raise TrackingError(f"{label} must be positive")
    return number


def require_non_negative_number(value: object, *, label: str) -> float:
    """Return ``value`` as a finite number greater than or equal to zero."""
    number = require_finite_number(value, label=label)
    if number < 0.0:
        raise TrackingError(f"{label} must be non-negative")
    return number


def require_tolerance(value: object, *, label: str = "tolerance") -> float:
    """Return a non-negative finite reconciliation tolerance."""
    return require_non_negative_number(value, label=label)


def require_currency_code(value: object, *, label: str) -> str:
    """Return ``value`` as a three-letter uppercase currency code."""
    try:
        return check_currency_code(value, column=label)
    except SchemaError as exc:
        raise CurrencyError(str(exc)) from exc


def parse_return_unit(value: object) -> Literal["decimal", "percent"]:
    """Return ``value`` as ``decimal`` or ``percent``."""
    if not isinstance(value, str) or not value:
        raise ReturnUnitError("return_unit must be 'decimal' or 'percent'")
    unit = value.strip().lower()
    if unit not in _RETURN_UNITS:
        raise ReturnUnitError(f"return_unit must be 'decimal' or 'percent', got {value!r}")
    if unit == "percent":
        return "percent"
    return "decimal"


def parse_currency_basis(value: object) -> Literal["local", "base"]:
    """Return ``value`` as ``local`` or ``base``."""
    if not isinstance(value, str) or not value:
        raise CurrencyError("currency_basis must be 'local' or 'base'")
    basis = value.strip().lower()
    if basis not in _CURRENCY_BASES:
        raise CurrencyError(f"currency_basis must be 'local' or 'base', got {value!r}")
    if basis == "local":
        return "local"
    return "base"


def parse_annualisation_factor(value: object) -> float:
    """Return ``value`` as a positive finite annualisation factor.

    ``numbers.Integral`` values, including ``numpy.int64``, are accepted.
    Absurd magnitudes such as ``1e-300`` and ``1e308`` are rejected.
    """
    if isinstance(value, bool) or isinstance(value, str) or not isinstance(value, numbers.Real):
        raise AnnualisationError("annualisation_factor must be a positive finite number")
    factor = float(value)
    if not math.isfinite(factor) or factor < _MIN_ANNUALISATION or factor > _MAX_ANNUALISATION:
        raise AnnualisationError("annualisation_factor must be a positive finite number")
    return factor


def parse_ddof(value: object) -> int:
    """Return ``value`` as ``0`` or ``1``."""
    if isinstance(value, bool) or isinstance(value, str) or not isinstance(value, numbers.Integral):
        raise TypeError("ddof must be 0 or 1")
    ddof = int(value)
    if ddof not in {0, 1}:
        raise ValueError("ddof must be 0 or 1")
    return ddof


def parse_window(value: object) -> int | None:
    """Return a positive window length, or ``None`` for the full aligned sample."""
    if value is None:
        return None
    if isinstance(value, bool) or isinstance(value, str) or not isinstance(value, numbers.Integral):
        raise TypeError("window must be a positive integer or None")
    window = int(value)
    if window <= 0:
        raise ValueError("window must be a positive integer or None")
    return window


def decimal_return(value: float, *, return_unit: Literal["decimal", "percent"]) -> float:
    """Convert a declared return into a decimal return."""
    if return_unit == "percent":
        return value / _PERCENT_PER_DECIMAL
    return value


def reported_return(value: float, *, return_unit: Literal["decimal", "percent"]) -> float:
    """Convert a decimal return into the declared reporting unit."""
    if return_unit == "percent":
        return value * _PERCENT_PER_DECIMAL
    return value


def is_missing(value: object) -> bool:
    """Return whether ``value`` is a framework gap."""
    if value is None:
        return True
    if isinstance(value, float) and math.isnan(value):
        return True
    try:
        result = pd.isna(value)
    except (TypeError, ValueError):
        return False
    return bool(result) if isinstance(result, (bool, int)) else False


def require_numeric_cell(
    value: object,
    *,
    label: str,
    on_missing: Literal["raise", "propagate"],
) -> float:
    """Return a finite numeric cell, honouring ``on_missing``."""
    if is_missing(value):
        if on_missing == "raise":
            raise MissingDataError(label)
        return float("nan")
    return require_finite_number(value, label=label)


def canonical_identifier(value: object, kind: object) -> str:
    """Return a canonical identifier label."""
    if not isinstance(value, str):
        raise IdentifierError("identifier labels must be strings")
    try:
        scheme = IdentifierKind(str(kind))
    except ValueError as exc:
        raise IdentifierError(f"unknown identifier kind {kind!r}") from exc
    return validate_identifier(value, scheme).value


def require_utc_index(index: pd.Index, *, label: str) -> pd.DatetimeIndex:
    """Return ``index`` as a unique timezone-aware UTC datetime index."""
    if not isinstance(index, pd.DatetimeIndex):
        raise AlignmentError(f"{label} index must be a UTC datetime index")
    if index.tz is None:
        raise AlignmentError(f"{label} index must be timezone-aware UTC")
    utc = index.tz_convert("UTC")
    if hasattr(utc, "as_unit"):
        utc = utc.as_unit("ns")
    if not bool(utc.is_unique):
        raise AlignmentError(f"{label} index labels must be unique")
    return utc


def align_by_identifier(frame: pd.DataFrame, identifiers: Sequence[str]) -> pd.DataFrame:
    """Reindex ``frame`` by identifier labels. Row position is never used."""
    missing = [label for label in identifiers if label not in frame.index]
    if missing:
        joined = ", ".join(missing)
        raise AlignmentError(f"missing identifier labels: {joined}")
    return frame.loc[list(identifiers)]


def stamp_units(frame: pd.DataFrame, units: Mapping[str, str]) -> pd.DataFrame:
    """Declare column units on ``frame.attrs``."""
    frame.attrs[UNIT_ATTR] = dict(units)
    return frame


def hash_mapping(values: Mapping[str, object]) -> str:
    """Return a stable hash of a mapping by hashing a one-column table."""
    normalised = {str(key): _canonical_hash_value(values[key]) for key in values}
    keys = sorted(normalised)
    frame = pd.DataFrame(
        {"value": [normalised[key] for key in keys]},
        index=pd.Index(keys, name="key"),
    )
    return hash_table(frame)


def _canonical_hash_value(value: object) -> str:
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, numbers.Integral):
        return repr(float(int(value)))
    if isinstance(value, numbers.Real):
        number = float(value)
        if math.isnan(number):
            return "nan"
        return repr(0.0 if number == 0.0 else number)
    return str(value)


def require_unique_columns(frame: pd.DataFrame, *, table: str) -> None:
    """Reject duplicate column labels."""
    if not bool(frame.columns.is_unique):
        raise DuplicateColumnError(table)


def reject_float32(frame: pd.DataFrame, *, table: str) -> None:
    """Reject float32 columns. Tracking tables use float64."""
    for name, dtype in zip(frame.columns, frame.dtypes, strict=True):
        if str(dtype) == "float32":
            raise TrackingError(
                f"table {table!r} column {name!r}: dtype must be float64, got float32"
            )


def require_fx_present(
    value: object,
    *,
    currency: str,
    base_currency: str,
    label: str,
    on_missing: Literal["raise", "propagate"],
) -> float:
    """Return an FX rate, raising :class:`MissingFxRateError` when a local rate is absent."""
    if is_missing(value):
        if on_missing == "raise":
            if currency != base_currency:
                raise MissingFxRateError(currency, base_currency=base_currency)
            raise MissingDataError(label)
        return float("nan")
    return require_positive_number(value, label=label)


def attach_output(
    table: pd.DataFrame,
    *,
    timestamp: object,
    parameters: Mapping[str, Any],
    input_hashes: Mapping[str, str],
    as_of: object,
    on_missing: str,
) -> tuple[pd.DataFrame, RunRecord]:
    """Hash ``table`` and attach a caller-timestamped run record.

    The returned frame is re-frozen after the record is attached.
    """
    policy = check_on_missing(on_missing)
    record = RunRecord.build(
        table,
        timestamp=timestamp,
        parameters=parameters,
        input_hashes=input_hashes,
        as_of=snapshot_as_of(normalize_as_of(as_of)),
        contract="table",
        on_missing=policy,
    )
    attached = attach_run_record(table, record)
    mark_read_only(attached)
    return attached, record


def freeze_copy(frame: pd.DataFrame) -> pd.DataFrame:
    """Return a defensive copy of ``frame``."""
    return copy_frame(frame)


def require_parameters(parameters: object, *, conventions: str) -> dict[str, Any]:
    """Return run-record parameters with required ``conventions`` and ``seed``."""
    payload: dict[str, Any] = {"conventions": conventions, "seed": 0}
    if parameters is None:
        return payload
    if not isinstance(parameters, Mapping):
        raise TrackingError("parameters must be a mapping")
    items = list(cast(Mapping[object, object], parameters).items())
    for key, value in items:
        if not isinstance(key, str):
            raise TrackingError("parameters keys must be strings")
        if key == "conventions":
            continue
        payload[key] = value
    payload["conventions"] = conventions
    if "seed" not in payload or payload["seed"] is None:
        payload["seed"] = 0
    return payload


def snapshot_label(as_of: object) -> str:
    """Return canonical ``as_of`` text."""
    return snapshot_as_of(normalize_as_of(as_of))


def as_of_value(as_of: object) -> date | pd.Timestamp:
    """Return a normalised ``as_of`` value."""
    return normalize_as_of(as_of)
