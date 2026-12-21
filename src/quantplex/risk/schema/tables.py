"""Tabular contracts with explicit column units.

A :class:`TableSpec` declares, for every column, the name, dtype,
nullability, and unit. Validation also checks index uniqueness and
timezone. Frozen contracts copy the caller's frame, mark the stored copy
read-only, and return a fresh copy on access.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from enum import StrEnum
from typing import Literal, cast

import pandas as pd

from quantplex.risk.schema.errors import (
    AsOfError,
    DtypeError,
    DuplicateIndexError,
    IndexTimezoneError,
    MissingColumnError,
    MissingDataError,
    MixedTimezoneError,
    NaiveTimestampError,
    NullabilityError,
    SchemaError,
    TimezoneError,
    UnexpectedColumnError,
    UnitError,
)

_ON_MISSING = frozenset({"raise", "propagate"})
_UNIT_ATTR = "quantplex_units"


class Unit(StrEnum):
    """Unit declared for one table column.

    ``WEIGHT`` is a decimal fraction, not a percent. ``DECIMAL_RETURN`` is a
    decimal return, not a percent return. ``CURRENCY_AMOUNT`` is an amount in
    the row's currency. ``SHARES`` is a share quantity.
    """

    CURRENCY_AMOUNT = "currency_amount"
    DECIMAL_RETURN = "decimal_return"
    SHARES = "shares"
    WEIGHT = "weight"
    CURRENCY_CODE = "currency_code"
    IDENTIFIER = "identifier"
    LABEL = "label"


@dataclass(frozen=True)
class ColumnSpec:
    """Contract for one column.

    Parameters
    ----------
    name :
        Column name.
    dtype :
        Declared dtype: ``float64``, ``int64``, ``string``, or ``bool``.
    nullable :
        Whether missing values are allowed.
    unit :
        Explicit unit. Required.
    """

    name: str
    dtype: str
    nullable: bool
    unit: Unit | str

    def __post_init__(self) -> None:
        if not self.name:
            raise SchemaError("column name must be non-empty")
        if self.dtype not in {"float64", "int64", "string", "bool"}:
            raise SchemaError(f"column {self.name!r}: unsupported dtype {self.dtype!r}")
        object.__setattr__(self, "unit", _unit(self.unit, column=self.name))


@dataclass(frozen=True)
class TableSpec:
    """Contract for one table.

    Parameters
    ----------
    name :
        Contract name.
    columns :
        Column contracts, in the required order only when ``ordered`` is true.
    index_unique :
        Whether index labels must be unique.
    index_timezone :
        Required timezone of a datetime index. ``None`` means a datetime
        index must be timezone-naive. A non-datetime index ignores this.
    index_name :
        Required index name, or ``None`` to leave the name unchecked.
    allow_extra_columns :
        Whether columns outside ``columns`` are kept.
    """

    name: str
    columns: tuple[ColumnSpec, ...]
    index_unique: bool = True
    index_timezone: str | None = None
    index_name: str | None = None
    allow_extra_columns: bool = False

    def __post_init__(self) -> None:
        if not self.name:
            raise SchemaError("table name must be non-empty")
        names = [column.name for column in self.columns]
        if len(names) != len(set(names)):
            raise SchemaError(f"table {self.name!r}: duplicate column names")
        object.__setattr__(self, "columns", tuple(self.columns))

    def column(self, name: str) -> ColumnSpec:
        """Return the contract for ``name``."""
        for column in self.columns:
            if column.name == name:
                return column
        raise MissingColumnError(name)

    def validate(self, frame: object, *, on_missing: str = "raise") -> pd.DataFrame:
        """Validate ``frame`` and return a frozen copy.

        Parameters
        ----------
        frame :
            Candidate table. The caller keeps ownership of this object.
        on_missing :
            ``raise`` or ``propagate``. Recorded for later aggregations.
            Non-nullable columns still reject missing values.

        Returns
        -------
        pandas.DataFrame
            Deep copy of ``frame`` with stored blocks marked read-only.
        """
        check_on_missing(on_missing)
        if not isinstance(frame, pd.DataFrame):
            raise SchemaError(f"table {self.name!r} must be a pandas DataFrame")
        _check_columns(self, frame)
        _check_index(self, frame)
        _check_units(self, frame)
        for column in self.columns:
            series = frame[column.name]
            _check_dtype(column, series)
            if not column.nullable and bool(series.isna().any()):
                raise NullabilityError(column.name)
        return freeze_frame(frame)


def check_on_missing(policy: object) -> Literal["raise", "propagate"]:
    """Return ``policy`` when it is a framework missing-data policy.

    Parameters
    ----------
    policy :
        ``raise`` or ``propagate``. Skipping missing values is not a policy.

    Raises
    ------
    TypeError
        ``policy`` is not a string.
    ValueError
        ``policy`` is not ``raise`` or ``propagate``.
    """
    if not isinstance(policy, str):
        raise TypeError("on_missing must be a string")
    if policy not in _ON_MISSING:
        raise ValueError("on_missing must be 'raise' or 'propagate'")
    if policy == "raise":
        return "raise"
    return "propagate"


def column_sum(series: pd.Series, *, on_missing: str, column: str) -> float:
    """Sum ``series`` without silently skipping missing values.

    Parameters
    ----------
    series :
        Values to add.
    on_missing :
        ``raise`` rejects any missing value. ``propagate`` returns NaN when
        any value is missing.
    column :
        Column name used in the error.

    Returns
    -------
    float
        The sum, or NaN when ``on_missing`` is ``propagate`` and a value is
        missing.
    """
    policy = check_on_missing(on_missing)
    if bool(series.isna().any()):
        if policy == "raise":
            raise MissingDataError(column)
        return float("nan")
    total = series.sum(skipna=False)
    return float(total)


def copy_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """Return a deep copy of ``frame``, including ``attrs``."""
    copied = frame.copy(deep=True)
    copied.attrs = dict(frame.attrs)
    return copied


def freeze_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """Copy ``frame`` and mark the stored blocks read-only where possible."""
    frozen = copy_frame(frame)
    _mark_read_only(frozen)
    return frozen


def normalize_as_of(value: object) -> date | pd.Timestamp:
    """Return a strict ``as_of`` value.

    A :class:`datetime.date` is accepted. A :class:`datetime.datetime` or
    :class:`pandas.Timestamp` is accepted only when it is timezone-aware.
    A timezone-naive datetime or timestamp is rejected.

    Parameters
    ----------
    value :
        Candidate ``as_of``.

    Returns
    -------
    datetime.date or pandas.Timestamp
        The date, or the aware timestamp.

    Raises
    ------
    NaiveTimestampError
        ``value`` is a timezone-naive datetime or timestamp.
    AsOfError
        ``value`` is not a date or timestamp.
    """
    if isinstance(value, pd.Timestamp):
        if value.tz is None:
            raise NaiveTimestampError("as_of timestamp must be timezone-aware")
        return value
    if isinstance(value, datetime):
        if value.tzinfo is None or value.tzinfo.utcoffset(value) is None:
            raise NaiveTimestampError("as_of datetime must be timezone-aware")
        return pd.Timestamp(value)
    if isinstance(value, date):
        return value
    raise AsOfError("as_of must be a datetime.date or a timezone-aware timestamp")


def require_compatible_as_of(
    left: object, right: object
) -> tuple[date | pd.Timestamp, date | pd.Timestamp]:
    """Normalise two ``as_of`` values and reject naive/aware mixing.

    A calendar date and a timezone-aware timestamp are different kinds.
    Comparing them raises :class:`MixedTimezoneError` instead of silently
    treating them as unequal.
    """
    first = normalize_as_of(left)
    second = normalize_as_of(right)
    first_aware = isinstance(first, pd.Timestamp)
    second_aware = isinstance(second, pd.Timestamp)
    if first_aware != second_aware:
        raise MixedTimezoneError("cannot mix a calendar date with a timezone-aware as_of timestamp")
    return first, second


def require_utc_timestamp(value: object, *, label: str = "timestamp") -> datetime:
    """Return ``value`` as a timezone-aware UTC datetime.

    The caller must supply the timestamp. This function does not read the
    clock.
    """
    if isinstance(value, pd.Timestamp):
        if value.tz is None:
            raise NaiveTimestampError(f"{label} must be timezone-aware")
        instant = value.to_pydatetime()
    elif isinstance(value, datetime):
        instant = value
    else:
        raise TimezoneError(f"{label} must be a timezone-aware UTC timestamp")
    if instant.tzinfo is None or instant.utcoffset() is None:
        raise NaiveTimestampError(f"{label} must be timezone-aware")
    if instant.utcoffset() != timedelta(0):
        raise TimezoneError(f"{label} must be UTC")
    return instant


def _unit(value: object, *, column: str) -> Unit:
    if isinstance(value, Unit):
        return value
    if not isinstance(value, str) or not value:
        raise UnitError(column, "unit must be declared")
    try:
        return Unit(value)
    except ValueError as exc:
        raise UnitError(column, f"unknown unit {value!r}") from exc


def _check_columns(spec: TableSpec, frame: pd.DataFrame) -> None:
    present = [str(name) for name in frame.columns]
    required = [column.name for column in spec.columns]
    for name in required:
        if name not in present:
            raise MissingColumnError(name)
    if spec.allow_extra_columns:
        return
    for name in present:
        if name not in required:
            raise UnexpectedColumnError(name)


def _check_index(spec: TableSpec, frame: pd.DataFrame) -> None:
    if spec.index_name is not None and frame.index.name != spec.index_name:
        raise SchemaError(
            f"table {spec.name!r}: index name must be {spec.index_name!r}, got {frame.index.name!r}"
        )
    if spec.index_unique and not bool(frame.index.is_unique):
        raise DuplicateIndexError()
    index = frame.index
    if isinstance(index, pd.DatetimeIndex):
        timezone = None if index.tz is None else str(index.tz)
        if spec.index_timezone is None:
            if timezone is not None:
                raise IndexTimezoneError(f"datetime index must be timezone-naive, got {timezone}")
        elif timezone != spec.index_timezone:
            raise IndexTimezoneError(
                f"datetime index timezone must be {spec.index_timezone}, got {timezone}"
            )
        return
    if spec.index_timezone is not None:
        raise IndexTimezoneError(f"index timezone {spec.index_timezone} requires a datetime index")


def _check_units(spec: TableSpec, frame: pd.DataFrame) -> None:
    declared = frame.attrs.get(_UNIT_ATTR)
    if declared is None:
        return
    if not isinstance(declared, Mapping):
        raise SchemaError(f"table {spec.name!r}: attrs[{_UNIT_ATTR!r}] must be a mapping")
    for column in spec.columns:
        if column.name not in declared:
            continue
        actual = cast(object, declared[column.name])
        unit = column.unit
        expected = unit.value if isinstance(unit, Unit) else str(unit)
        if actual != expected:
            raise UnitError(
                column.name,
                f"unit must be {expected}, got {actual!r}",
            )


def _check_dtype(column: ColumnSpec, series: pd.Series) -> None:
    actual = str(series.dtype)
    if column.dtype == "float64":
        if pd.api.types.is_float_dtype(series) and not pd.api.types.is_bool_dtype(series):
            return
        raise DtypeError(column.name, column.dtype, actual)
    if column.dtype == "int64":
        if pd.api.types.is_integer_dtype(series) and not pd.api.types.is_bool_dtype(series):
            return
        raise DtypeError(column.name, column.dtype, actual)
    if column.dtype == "bool":
        if pd.api.types.is_bool_dtype(series):
            return
        raise DtypeError(column.name, column.dtype, actual)
    if pd.api.types.is_bool_dtype(series) or pd.api.types.is_numeric_dtype(series):
        raise DtypeError(column.name, column.dtype, actual)
    if pd.api.types.is_string_dtype(series) or series.dtype == object:
        return
    raise DtypeError(column.name, column.dtype, actual)


def _mark_read_only(frame: pd.DataFrame) -> None:
    manager = getattr(frame, "_mgr", None)
    blocks: Sequence[object]
    if manager is None:
        blocks = ()
    else:
        blocks = tuple(getattr(manager, "blocks", ()))
    for block in blocks:
        values = getattr(block, "values", None)
        _freeze_array(values)
    _freeze_array(getattr(frame.index, "_values", None))
    for name in frame.columns:
        try:
            array = frame[name].to_numpy(copy=False)
        except (TypeError, ValueError):
            continue
        _freeze_array(array)


def _freeze_array(values: object) -> None:
    flags = getattr(values, "flags", None)
    if flags is None or not getattr(flags, "writeable", False):
        return
    try:
        flags.writeable = False
    except (ValueError, AttributeError):
        return
