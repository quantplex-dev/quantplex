"""Tabular contracts with explicit column units.

A :class:`TableSpec` declares, for every column, the name, dtype,
nullability, and unit. Validation also checks index uniqueness and
timezone. Frozen contracts copy the caller's frame, mark the stored copy
read-only, and return a fresh copy on access.
"""

from __future__ import annotations

import copy
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta, tzinfo
from enum import StrEnum
from typing import Literal, cast
from zoneinfo import ZoneInfo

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

UNIT_ATTR = "quantplex_units"
_ON_MISSING = frozenset({"raise", "propagate"})
_CURRENCY = re.compile(r"^[A-Z]{3}$")
_WEIGHT_ABS_LIMIT = 5.0
_UTC_NAMES = frozenset({"UTC", "utc", "Etc/UTC"})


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
    UNDERLYING_PRICE = "underlying_price"
    STRIKE = "strike"
    VOLATILITY = "volatility"
    YEAR_FRACTION = "year_fraction"
    CONTRACT_MULTIPLIER = "contract_multiplier"
    CONTINUOUS_RATE = "continuous_rate"
    DELTA = "delta_per_underlying"
    GAMMA = "gamma_per_underlying"
    VEGA_PER_1 = "vega_per_1"
    VEGA_PER_0_01 = "vega_per_0_01"
    RHO_PER_1 = "rho_per_1"
    RHO_PER_0_01 = "rho_per_0_01"
    THETA_PER_YEAR = "theta_per_year"
    THETA_PER_CALENDAR_DAY = "theta_per_calendar_day"
    THETA_PER_TRADING_DAY = "theta_per_trading_day"
    IMPLIED_VOLATILITY = "implied_volatility"
    STATUS = "status"
    SPOT_SHOCK = "spot_shock"
    VOL_SHOCK = "vol_shock"
    LOG_MONEYNESS = "log_moneyness"
    TOTAL_VARIANCE = "total_variance"
    SVI_A = "svi_a"
    SVI_B = "svi_b"
    SVI_RHO = "svi_rho"
    SVI_M = "svi_m"
    SVI_SIGMA = "svi_sigma"
    DURRLEMAN_G = "durrleman_g"
    TOTAL_VARIANCE_CHANGE = "total_variance_change"
    RESIDUAL = "residual"
    FLAG = "flag"
    COUNT = "count"
    NOTIONAL = "notional"
    PIN_DISTANCE = "pin_distance"
    SHARE_GAMMA = "share_gamma"
    DOLLAR_GAMMA = "dollar_gamma"
    LOCAL_CONVEXITY = "local_convexity"
    ZERO_RATE = "zero_rate"
    DISCOUNT_FACTOR = "discount_factor"
    DV01 = "dv01_pnl_per_plus_1bp"
    FX_DELTA = "fx_delta_base_pnl_per_move_pct"
    BASIS_POINT = "basis_point"
    PERCENT_MOVE = "percent_move"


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
        Column contracts. Extra columns are rejected unless
        ``allow_extra_columns`` is true.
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
            _check_finite(column, series)
            _check_weight(column, series)
            _check_currency(column, series)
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
    if bool((~series.map(_is_finite_number)).any()):
        raise SchemaError(f"column {column!r}: values must be finite")
    total = series.sum(skipna=False)
    return float(total)


def copy_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """Return a deep copy of ``frame``, including a deep copy of ``attrs``."""
    copied = frame.copy(deep=True)
    copied.attrs = copy.deepcopy(dict(frame.attrs))
    return copied


def freeze_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """Copy ``frame`` and mark the stored blocks read-only where possible."""
    frozen = copy_frame(frame)
    mark_read_only(frozen)
    return frozen


def mark_read_only(frame: pd.DataFrame) -> None:
    """Mark underlying buffers of ``frame`` read-only where possible."""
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


def series_from_list(
    values: Sequence[object],
    *,
    index: Sequence[object] | None = None,
    name: str | None = None,
) -> pd.Series:
    """Build a framework series from a book-core list.

    ``None`` becomes NaN. Other values are kept.
    """
    converted = [float("nan") if value is None else value for value in values]
    series = pd.Series(converted, index=None if index is None else list(index), name=name)
    return series


def list_from_series(series: pd.Series) -> list[object]:
    """Return a book-core list from a framework series.

    NaN, pandas ``NA``, and ``NaT`` become ``None``.
    """
    converted: list[object] = []
    for value in series.tolist():
        if _is_missing(value):
            converted.append(None)
        else:
            converted.append(value)
    return converted


def normalize_as_of(value: object) -> date | pd.Timestamp:
    """Return a strict ``as_of`` value.

    A :class:`datetime.date` is accepted. A :class:`datetime.datetime` or
    :class:`pandas.Timestamp` is accepted only when it is timezone-aware.
    Aware timestamps are converted to UTC. A timezone-naive datetime or
    timestamp is rejected.

    Parameters
    ----------
    value :
        Candidate ``as_of``.

    Returns
    -------
    datetime.date or pandas.Timestamp
        The date, or the UTC timestamp.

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
        _reject_nanoseconds(value, label="as_of")
        return value.tz_convert("UTC")
    if isinstance(value, datetime):
        if value.tzinfo is None or value.tzinfo.utcoffset(value) is None:
            raise NaiveTimestampError("as_of datetime must be timezone-aware")
        return pd.Timestamp(value).tz_convert("UTC")
    if isinstance(value, date):
        return value
    raise AsOfError("as_of must be a datetime.date or a timezone-aware timestamp")


def canonical_as_of(value: date | pd.Timestamp) -> str:
    """Return the canonical ISO form of a normalised ``as_of`` value."""
    if isinstance(value, pd.Timestamp):
        utc = value.tz_convert("UTC")
        return utc.isoformat().replace("+00:00", "Z")
    return value.isoformat()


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
    """Return ``value`` as an explicit UTC datetime.

    The caller must supply the timestamp. This function does not read the
    clock. The timezone must be UTC itself, not merely a zero offset such as
    ``Europe/London`` in winter. Non-zero nanoseconds are rejected.
    """
    tz: tzinfo | None
    if isinstance(value, pd.Timestamp):
        if value.tz is None:
            raise NaiveTimestampError(f"{label} must be timezone-aware")
        _reject_nanoseconds(value, label=label)
        if not _is_explicit_utc(value.tz):
            raise TimezoneError(f"{label} must be UTC")
        instant = value.tz_convert("UTC").to_pydatetime()
        tz = instant.tzinfo
    elif isinstance(value, datetime):
        instant = value
        tz = value.tzinfo
    else:
        raise TimezoneError(f"{label} must be a timezone-aware UTC timestamp")
    if tz is None or instant.utcoffset() is None:
        raise NaiveTimestampError(f"{label} must be timezone-aware")
    if not _is_explicit_utc(tz):
        raise TimezoneError(f"{label} must be UTC")
    if instant.utcoffset() != timedelta(0):
        raise TimezoneError(f"{label} must be UTC")
    return instant.astimezone(UTC)


def check_currency_code(value: object, *, column: str = "currency") -> str:
    """Return ``value`` when it is a three-letter uppercase ASCII currency code."""
    if not isinstance(value, str) or _CURRENCY.fullmatch(value) is None:
        raise SchemaError(f"column {column!r}: currency code must be three uppercase ASCII letters")
    return value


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
    if not bool(frame.columns.is_unique):
        raise SchemaError(f"table {spec.name!r}: duplicate column names")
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
        timezone_name = None if index.tz is None else str(index.tz)
        if spec.index_timezone is None:
            if timezone_name is not None:
                raise IndexTimezoneError(
                    f"datetime index must be timezone-naive, got {timezone_name}"
                )
        elif timezone_name != spec.index_timezone:
            raise IndexTimezoneError(
                f"datetime index timezone must be {spec.index_timezone}, got {timezone_name}"
            )
        return
    if spec.index_timezone is not None:
        raise IndexTimezoneError(f"index timezone {spec.index_timezone} requires a datetime index")


def _check_units(spec: TableSpec, frame: pd.DataFrame) -> None:
    declared = frame.attrs.get(UNIT_ATTR)
    if declared is None:
        return
    if not isinstance(declared, Mapping):
        raise SchemaError(f"table {spec.name!r}: attrs[{UNIT_ATTR!r}] must be a mapping")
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
        if actual in {"float64", "Float64"}:
            return
        raise DtypeError(column.name, column.dtype, actual)
    if column.dtype == "int64":
        if actual in {"int64", "Int64"}:
            return
        raise DtypeError(column.name, column.dtype, actual)
    if column.dtype == "bool":
        if actual in {"bool", "boolean"}:
            return
        raise DtypeError(column.name, column.dtype, actual)
    if series.dtype == object:
        for value in series.tolist():
            if _is_missing(value):
                continue
            if not isinstance(value, str):
                raise DtypeError(column.name, column.dtype, actual)
        return
    if _is_string_dtype(series):
        return
    raise DtypeError(column.name, column.dtype, actual)


def _check_finite(column: ColumnSpec, series: pd.Series) -> None:
    if column.dtype != "float64":
        return
    for value in series.tolist():
        if _is_missing(value):
            continue
        if not _is_finite_number(value):
            raise SchemaError(f"column {column.name!r}: values must be finite")


def _check_weight(column: ColumnSpec, series: pd.Series) -> None:
    unit = column.unit
    if unit != Unit.WEIGHT:
        return
    for value in series.tolist():
        if _is_missing(value):
            continue
        number = float(value)
        if abs(number) > _WEIGHT_ABS_LIMIT:
            raise UnitError(
                column.name,
                "weight must be a decimal fraction, not a percent-scale value",
            )


def _check_currency(column: ColumnSpec, series: pd.Series) -> None:
    if column.unit != Unit.CURRENCY_CODE:
        return
    for value in series.tolist():
        if _is_missing(value):
            continue
        check_currency_code(value, column=column.name)


def _is_string_dtype(series: pd.Series) -> bool:
    dtype = str(series.dtype)
    return dtype in {"string", "str", "string[python]", "string[pyarrow]"} or dtype.startswith(
        "string["
    )


def _is_missing(value: object) -> bool:
    if value is None:
        return True
    try:
        result = pd.isna(value)
    except (TypeError, ValueError):
        return False
    return bool(result) if isinstance(result, (bool, int)) else False


def _is_finite_number(value: object) -> bool:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    return math.isfinite(float(value))


def _reject_nanoseconds(value: pd.Timestamp, *, label: str) -> None:
    if int(value.nanosecond) != 0:
        raise TimezoneError(f"{label} must not carry non-zero nanoseconds")


def _is_explicit_utc(tz: object) -> bool:
    if tz is UTC:
        return True
    if isinstance(tz, ZoneInfo) and tz.key in _UTC_NAMES:
        return True
    zone = getattr(tz, "zone", None)
    if isinstance(zone, str) and zone in _UTC_NAMES:
        return True
    key = getattr(tz, "key", None)
    if isinstance(key, str) and key in _UTC_NAMES:
        return True
    return str(tz) in _UTC_NAMES and tz is not None and str(tz) != "Europe/London"


def _freeze_array(values: object) -> None:
    flags = getattr(values, "flags", None)
    if flags is None or not getattr(flags, "writeable", False):
        return
    try:
        flags.writeable = False
    except (ValueError, AttributeError):
        return
