"""Shared validation and Black-Scholes-Merton helpers."""

from __future__ import annotations

import math
import numbers
from collections.abc import Mapping, Sequence
from datetime import date, datetime
from typing import Any, Literal, cast

import pandas as pd

from quantplex.dates import year_fraction
from quantplex.risk.derivatives.errors import (
    DerivativesError,
    ExerciseStyleError,
    TimeInputError,
)
from quantplex.risk.schema.errors import (
    DuplicateIndexError,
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
    check_on_missing,
    copy_frame,
    mark_read_only,
    normalize_as_of,
)

_SQRT2 = math.sqrt(2.0)
_INV_SQRT_2PI = 1.0 / math.sqrt(2.0 * math.pi)
_OPTION_TYPES = frozenset({"call", "put"})
_VEGA_SCALES = frozenset({"1.00", "0.01"})
_RHO_SCALES = frozenset({"1.00", "0.01"})
_THETA_PERIODS = frozenset({"year", "calendar_day", "trading_day"})
_CALENDAR_DAYS = 365.0
_TRADING_DAYS = 252.0
_MAX_TOTAL_VOL = 100.0
_MAX_RATE_TIME = 700.0
CONVENTIONS = "quantplex.risk.derivatives.v1"
UNSET = object()
RESERVED_INPUT_HASH_KEYS = frozenset({"contracts", "market", "parameters"})
EXPIRY_RESERVED_INPUT_HASH_KEYS = RESERVED_INPUT_HASH_KEYS | frozenset({"spot_levels"})
RATES_FX_RESERVED_INPUT_HASH_KEYS = RESERVED_INPUT_HASH_KEYS | frozenset(
    {"cashflows", "positions", "curve", "fx_rates", "key_tenors", "option"}
)
_CALENDAR_DAY_DIVISORS = {
    "ACT/360": 360.0,
    "30/360": 360.0,
    "ACT/365": 365.0,
    "ACT/365F": 365.0,
    "ACT/365.25": 365.25,
    "ACT/ACT": 365.25,
}


def norm_cdf(value: float) -> float:
    """Return the standard normal cumulative distribution at ``value``."""
    return 0.5 * math.erfc(-value / _SQRT2)


def norm_pdf(value: float) -> float:
    """Return the standard normal density at ``value``."""
    return _INV_SQRT_2PI * math.exp(-0.5 * value * value)


def require_finite_number(value: object, *, label: str) -> float:
    """Return ``value`` as a finite float. Booleans and strings are rejected."""
    if isinstance(value, bool) or isinstance(value, str):
        raise TypeError(f"{label} must be a real number")
    if isinstance(value, numbers.Integral):
        number = float(int(value))
    elif isinstance(value, numbers.Real):
        number = float(value)
    else:
        raise TypeError(f"{label} must be a real number")
    if not math.isfinite(number):
        raise ValueError(f"{label} must be finite")
    return number


def require_positive_number(value: object, *, label: str) -> float:
    """Return ``value`` as a finite number strictly greater than zero."""
    number = require_finite_number(value, label=label)
    if number <= 0.0:
        raise ValueError(f"{label} must be positive")
    return number


def require_non_negative_number(value: object, *, label: str) -> float:
    """Return ``value`` as a finite number greater than or equal to zero."""
    number = require_finite_number(value, label=label)
    if number < 0.0:
        raise ValueError(f"{label} must be non-negative")
    return number


def parse_option_type(value: object) -> Literal["call", "put"]:
    """Return ``call`` or ``put``."""
    if not isinstance(value, str) or not value:
        raise TypeError("option_type must be 'call' or 'put'")
    option_type = value.strip().lower()
    if option_type not in _OPTION_TYPES:
        raise DerivativesError(f"option_type must be 'call' or 'put', got {value!r}")
    if option_type == "put":
        return "put"
    return "call"


def require_european(exercise_style: object) -> Literal["european"]:
    """Return ``european`` or raise for any other exercise style."""
    if not isinstance(exercise_style, str) or not exercise_style:
        raise TypeError("exercise_style must be a non-empty string")
    style = exercise_style.strip().lower()
    if style != "european":
        raise ExerciseStyleError(exercise_style)
    return "european"


def parse_vega_scale(value: object) -> Literal["1.00", "0.01"]:
    """Return the required vega scale. There is no default."""
    if not isinstance(value, str) or not value:
        raise TypeError("vega_scale must be '1.00' or '0.01'")
    if value not in _VEGA_SCALES:
        raise DerivativesError("vega_scale must be '1.00' or '0.01'")
    if value == "0.01":
        return "0.01"
    return "1.00"


def parse_rho_scale(value: object) -> Literal["1.00", "0.01"]:
    """Return the required rho scale. There is no default."""
    if not isinstance(value, str) or not value:
        raise TypeError("rho_scale must be '1.00' or '0.01'")
    if value not in _RHO_SCALES:
        raise DerivativesError("rho_scale must be '1.00' or '0.01'")
    if value == "0.01":
        return "0.01"
    return "1.00"


def parse_theta_period(value: object) -> Literal["year", "calendar_day", "trading_day"]:
    """Return the required theta period. There is no default."""
    if not isinstance(value, str) or not value:
        raise TypeError("theta_period must be 'year', 'calendar_day', or 'trading_day'")
    if value not in _THETA_PERIODS:
        raise DerivativesError("theta_period must be 'year', 'calendar_day', or 'trading_day'")
    if value == "calendar_day":
        return "calendar_day"
    if value == "trading_day":
        return "trading_day"
    return "year"


def scale_vega(vega_absolute: float, *, vega_scale: Literal["1.00", "0.01"]) -> float:
    """Scale analytic vega from per 1.00 volatility to the selected unit."""
    if vega_scale == "0.01":
        return vega_absolute * 0.01
    if vega_scale == "1.00":
        return vega_absolute
    raise DerivativesError("vega_scale must be '1.00' or '0.01'")


def scale_rho(rho_absolute: float, *, rho_scale: Literal["1.00", "0.01"]) -> float:
    """Scale analytic rho from per 1.00 rate to the selected unit."""
    if rho_scale == "0.01":
        return rho_absolute * 0.01
    if rho_scale == "1.00":
        return rho_absolute
    raise DerivativesError("rho_scale must be '1.00' or '0.01'")


def theta_day_divisor(
    *,
    theta_period: Literal["year", "calendar_day", "trading_day"],
    day_count: str | None,
) -> float:
    """Return the divisor that converts annual theta to ``theta_period``.

    When ``day_count`` is supplied, a calendar-day theta uses that basis:
    ``360`` for ``ACT/360`` and ``30/360``, ``365`` for ``ACT/365`` and
    ``ACT/365F``, ``365.25`` for ``ACT/365.25`` and ``ACT/ACT``. ``BUS/252``
    is incompatible with ``calendar_day``. A trading-day theta always uses
    ``252``. With no day count, calendar-day theta uses ``365``.
    """
    if theta_period == "year":
        return 1.0
    if theta_period == "trading_day":
        return _TRADING_DAYS
    if theta_period != "calendar_day":
        raise DerivativesError("theta_period must be 'year', 'calendar_day', or 'trading_day'")
    if day_count is None:
        return _CALENDAR_DAYS
    if day_count == "BUS/252":
        raise DerivativesError(
            "day_count 'BUS/252' is incompatible with theta_period 'calendar_day'"
        )
    try:
        return _CALENDAR_DAY_DIVISORS[day_count]
    except KeyError as exc:
        raise DerivativesError(
            f"no calendar-day theta divisor for day_count {day_count!r}"
        ) from exc


def scale_theta(
    theta_year: float,
    *,
    theta_period: Literal["year", "calendar_day", "trading_day"],
    day_count: str | None = None,
) -> float:
    """Scale annual theta to the selected period."""
    return theta_year / theta_day_divisor(theta_period=theta_period, day_count=day_count)


def vega_unit(vega_scale: Literal["1.00", "0.01"]) -> str:
    """Return the TableSpec unit for the selected vega scale."""
    if vega_scale == "0.01":
        return "vega_per_0_01"
    if vega_scale == "1.00":
        return "vega_per_1"
    raise DerivativesError("vega_scale must be '1.00' or '0.01'")


def rho_unit(rho_scale: Literal["1.00", "0.01"]) -> str:
    """Return the TableSpec unit for the selected rho scale."""
    if rho_scale == "0.01":
        return "rho_per_0_01"
    if rho_scale == "1.00":
        return "rho_per_1"
    raise DerivativesError("rho_scale must be '1.00' or '0.01'")


def theta_unit(theta_period: Literal["year", "calendar_day", "trading_day"]) -> str:
    """Return the TableSpec unit for the selected theta period."""
    if theta_period == "calendar_day":
        return "theta_per_calendar_day"
    if theta_period == "trading_day":
        return "theta_per_trading_day"
    if theta_period == "year":
        return "theta_per_year"
    raise DerivativesError("theta_period must be 'year', 'calendar_day', or 'trading_day'")


def cost_of_carry(*, risk_free_rate: float, dividend_yield: float, borrow_cost: float) -> float:
    """Return ``b = r - q - borrow_cost``."""
    return risk_free_rate - dividend_yield - borrow_cost


def require_model_domain(
    *,
    volatility: float,
    risk_free_rate: float,
    dividend_yield: float,
    borrow_cost: float,
    time_to_expiry: float,
) -> None:
    """Reject magnitudes that overflow ``exp`` or ``sigma**2``."""
    if time_to_expiry < 0.0:
        raise DerivativesError("time_to_expiry must be non-negative")
    if time_to_expiry == 0.0:
        return
    total_vol = volatility * math.sqrt(time_to_expiry)
    if total_vol > _MAX_TOTAL_VOL:
        raise DerivativesError("sigma * sqrt(T) must be at most 100")
    carry = cost_of_carry(
        risk_free_rate=risk_free_rate,
        dividend_yield=dividend_yield,
        borrow_cost=borrow_cost,
    )
    if abs(risk_free_rate * time_to_expiry) > _MAX_RATE_TIME:
        raise DerivativesError("|r * T| must be at most 700")
    if abs(carry * time_to_expiry) > _MAX_RATE_TIME:
        raise DerivativesError("|b * T| must be at most 700")
    if abs((carry - risk_free_rate) * time_to_expiry) > _MAX_RATE_TIME:
        raise DerivativesError("|(b - r) * T| must be at most 700")


def require_derivatives_on_missing(policy: object) -> Literal["raise"]:
    """Return ``raise``. Derivatives tables reject ``propagate``."""
    checked = check_on_missing(policy)
    if checked != "raise":
        raise DerivativesError("derivatives tables require on_missing='raise'")
    return "raise"


def iso_date(value: object, *, label: str) -> str:
    """Return ``value`` as an ISO calendar date."""
    return _as_date(value, label=label).isoformat()


def require_as_of_on_or_after_valuation(*, as_of: object, valuation_date: object) -> None:
    """Reject an ``as_of`` calendar date before ``valuation_date``."""
    as_of_value = normalize_as_of(as_of)
    as_of_date = as_of_value.date() if isinstance(as_of_value, pd.Timestamp) else as_of_value
    valuation = _as_date(valuation_date, label="valuation_date")
    if as_of_date < valuation:
        raise DerivativesError("as_of must not be before valuation_date")


def protect_caller_input_hashes(
    caller: Mapping[str, str] | None,
    *,
    reserved: frozenset[str] = RESERVED_INPUT_HASH_KEYS,
) -> dict[str, str]:
    """Return caller hashes after rejecting reserved library-owned keys."""
    hashes = dict(caller or {})
    blocked = sorted(key for key in hashes if key in reserved)
    if blocked:
        joined = ", ".join(blocked)
        raise DerivativesError(f"input_hashes must not override reserved keys: {joined}")
    return hashes


def library_input_hashes(
    caller: Mapping[str, str] | None,
    *,
    contracts_hash: str,
    market_hash: str | None = None,
) -> dict[str, str]:
    """Return input hashes with library-owned keys protected."""
    hashes = protect_caller_input_hashes(caller)
    hashes["contracts"] = contracts_hash
    if market_hash is not None:
        hashes["market"] = market_hash
    return hashes


def resolve_time_to_expiry(
    *,
    valuation_date: object | None,
    expiry: object | None,
    day_count: object | None,
    calendar: object | None,
    time_to_expiry: object | None,
    expiry_supplied: bool,
    calendar_supplied: bool,
) -> tuple[float, dict[str, object]]:
    """Return time to expiry and the recorded time inputs.

    Either ``time_to_expiry`` is supplied, or ``valuation_date``, ``expiry``,
    and ``day_count`` are supplied. Mixing the two forms raises.
    """
    date_form = valuation_date is not None or expiry is not None or day_count is not None
    time_form = time_to_expiry is not None
    if date_form and time_form:
        raise TimeInputError("pass either time_to_expiry or valuation_date, expiry, and day_count")
    if time_form:
        tenor = require_non_negative_number(time_to_expiry, label="time_to_expiry")
        recorded: dict[str, object] = {
            "time_input": "time_to_expiry",
            "time_to_expiry": tenor,
            "valuation_date": None,
            "expiry": None,
            "day_count": None,
            "calendar": None,
        }
        return tenor, recorded
    if valuation_date is None or not expiry_supplied or day_count is None:
        raise TimeInputError(
            "valuation_date, expiry, and day_count are required when time_to_expiry is omitted"
        )
    if not calendar_supplied:
        raise TimeInputError(
            "calendar is required with valuation_date; pass calendar=None if unused"
        )
    start = _as_date(valuation_date, label="valuation_date")
    end = _as_date(expiry, label="expiry")
    if not isinstance(day_count, str):
        raise TypeError("day_count must be a string")
    calendar_name: str | None
    if calendar is None:
        calendar_name = None
    elif isinstance(calendar, str):
        calendar_name = calendar
    else:
        raise TypeError("calendar must be a string or None")
    tenor = year_fraction(start, end, day_count=day_count, calendar=calendar_name)
    if tenor < 0.0:
        raise TimeInputError("expiry must not be before valuation_date")
    recorded = {
        "time_input": "dates",
        "time_to_expiry": tenor,
        "valuation_date": start.isoformat(),
        "expiry": end.isoformat(),
        "day_count": day_count,
        "calendar": calendar_name,
    }
    return tenor, recorded


def _as_date(value: object, *, label: str) -> date:
    if isinstance(value, datetime):
        if value.tzinfo is not None:
            return value.date()
        return value.date()
    if isinstance(value, date):
        return value
    if isinstance(value, str):
        try:
            return date.fromisoformat(value)
        except ValueError as exc:
            raise TimeInputError(f"{label} must be an ISO date") from exc
    if isinstance(value, pd.Timestamp):
        return value.date()
    raise TypeError(f"{label} must be a date, datetime, or ISO date string")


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


def align_market_table(
    market: pd.DataFrame,
    identifiers: list[str],
    *,
    on_missing: str,
) -> pd.DataFrame:
    """Return ``market`` aligned to ``identifiers``. Row position is never used."""
    copied = copy_frame(market)
    if copied.index.name != "identifier":
        raise ValueError("market index name must be 'identifier'")
    labels: list[str] = []
    if "identifier_kind" not in copied.columns:
        raise ValueError("market requires identifier_kind")
    for identifier, kind in zip(copied.index, copied["identifier_kind"], strict=True):
        labels.append(canonical_identifier(identifier, kind))
    copied.index = pd.Index(labels, name="identifier")
    if not bool(copied.index.is_unique):
        raise DuplicateIndexError()
    aligned = align_by_identifier(copied, identifiers)
    policy = check_on_missing(on_missing)
    for column in ("spot", "volatility"):
        if column not in aligned.columns:
            raise ValueError(f"market requires column {column!r}")
        for value in aligned[column].tolist():
            require_numeric_cell(value, label=column, on_missing=policy)
    return aligned


def align_by_identifier(frame: pd.DataFrame, identifiers: Sequence[str]) -> pd.DataFrame:
    """Reindex ``frame`` by identifier labels. Row position is never used."""
    missing = [label for label in identifiers if label not in frame.index]
    if missing:
        joined = ", ".join(missing)
        raise SchemaError(f"missing identifier labels: {joined}")
    extra = [str(label) for label in frame.index if str(label) not in set(identifiers)]
    if extra:
        joined = ", ".join(extra)
        raise SchemaError(f"unexpected identifier labels: {joined}")
    return frame.loc[list(identifiers)]


def stamp_units(frame: pd.DataFrame, units: Mapping[str, str]) -> pd.DataFrame:
    """Declare column units on ``frame.attrs``."""
    frame.attrs[UNIT_ATTR] = dict(units)
    return frame


def hash_mapping(values: Mapping[str, object]) -> str:
    """Return a stable hash of a mapping by hashing a one-column table."""
    rows = {str(key): values[key] for key in values}
    frame = pd.DataFrame({"value": [rows[key] for key in sorted(rows)]}, index=sorted(rows))
    return hash_table(frame)


def attach_output_record(
    table: pd.DataFrame,
    *,
    timestamp: object,
    parameters: Mapping[str, Any],
    input_hashes: Mapping[str, str] | None,
    as_of: object,
    on_missing: str,
) -> pd.DataFrame:
    """Validate parameters, attach a run record, and re-freeze the table."""
    record = RunRecord.build(
        table,
        timestamp=timestamp,
        parameters=parameters,
        input_hashes=input_hashes,
        as_of=snapshot_as_of(normalize_as_of(as_of)),
        contract="table",
        on_missing=check_on_missing(on_missing),
    )
    attached = attach_run_record(table, record, freeze=True)
    mark_read_only(attached)
    return attached


def require_parameters(parameters: object, *, extra: Mapping[str, Any]) -> dict[str, Any]:
    """Return caller parameters with required conventions, seed, and units."""
    if not isinstance(parameters, Mapping):
        raise TypeError("parameters must be a mapping")
    payload = dict(cast(Mapping[str, Any], parameters))
    if "conventions" not in payload or "seed" not in payload:
        raise DerivativesError("parameters must include conventions and seed")
    payload.update(dict(extra))
    return payload


def copy_output(frame: pd.DataFrame) -> pd.DataFrame:
    """Return a deep copy of an output table."""
    return copy_frame(frame)
