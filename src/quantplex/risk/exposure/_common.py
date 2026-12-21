"""Shared helpers for read-only exposure measurement."""

from __future__ import annotations

import math
import numbers
import warnings
from collections.abc import Collection, Mapping
from datetime import date, timedelta
from typing import Any, Literal, cast

import pandas as pd

from quantplex.risk.exposure.errors import (
    ExposureError,
    FutureHoldingsError,
    MissingFxRateError,
    ReconciliationError,
    StaleHoldingsError,
)
from quantplex.risk.schema.errors import IdentifierError, MissingDataError, SchemaError
from quantplex.risk.schema.positions import POSITIONS_SPEC, Positions
from quantplex.risk.schema.provenance import (
    RunRecord,
    attach_run_record,
    hash_table,
    snapshot_as_of,
)
from quantplex.risk.schema.tables import (
    copy_frame,
    mark_read_only,
    require_compatible_as_of,
)

_ON_MISSING = frozenset({"raise", "residual"})
_ON_STALE = frozenset({"raise", "warn"})
_UNIT_ATTR = "quantplex_units"
# Absolute NAV reconciliation uses a scale-relative floor so 6-dp files pass.
NAV_ATOL_FACTOR = 1e-9
DEFAULT_WEIGHT_SUM_TOLERANCE = 1e-6


def check_on_missing(policy: object) -> Literal["raise", "residual"]:
    """Return ``policy`` when it is an exposure missing-data policy.

    ``raise`` is the strict default. ``residual`` reports gaps as explicit
    residual or unmapped rows. Skipping a gap is not a policy.
    """
    if not isinstance(policy, str):
        raise TypeError("on_missing must be a string")
    if policy not in _ON_MISSING:
        raise ValueError("on_missing must be 'raise' or 'residual'")
    if policy == "raise":
        return "raise"
    return "residual"


def check_on_stale(policy: object) -> Literal["raise", "warn"]:
    """Return ``policy`` when it is a stale-holdings policy."""
    if not isinstance(policy, str):
        raise TypeError("on_stale must be a string")
    if policy not in _ON_STALE:
        raise ValueError("on_stale must be 'raise' or 'warn'")
    if policy == "raise":
        return "raise"
    return "warn"


def canonical_label(value: object, *, label: str = "identifier") -> str:
    """Return an uppercase ASCII identifier label.

    This is the same canonical form used by the schema identifier checker:
    strip surrounding space and store the label in uppercase.
    """
    if not isinstance(value, str):
        raise IdentifierError(f"{label} must be a string")
    if not value.isascii():
        raise IdentifierError(f"{label} must be ASCII")
    cleaned = value.strip().upper()
    if not cleaned:
        raise IdentifierError(f"{label} must be non-empty")
    return cleaned


def canonical_labels(values: Collection[str] | None, *, label: str) -> set[str]:
    """Return a set of canonical identifier labels."""
    if values is None:
        return set()
    cleaned: set[str] = set()
    for item in values:
        canon = canonical_label(item, label=label)
        if canon in cleaned:
            raise ExposureError(f"duplicate {label} {canon!r}")
        cleaned.add(canon)
    return cleaned


def require_currency_code(value: object, *, label: str) -> str:
    """Return ``value`` as an uppercase 3-letter ASCII currency code."""
    if not isinstance(value, str) or not value.isascii() or len(value) != 3 or not value.isalpha():
        raise ExposureError(f"{label} must be a 3-letter currency code")
    return value.upper()


def require_finite_number(value: object, *, label: str) -> float:
    """Return ``value`` as a finite float. Booleans are rejected."""
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise TypeError(f"{label} must be a real number")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{label} must be finite")
    return number


def require_positive_number(value: object, *, label: str) -> float:
    """Return ``value`` as a finite number strictly greater than zero."""
    number = require_finite_number(value, label=label)
    if number <= 0.0:
        raise ValueError(f"{label} must be positive")
    return number


def require_tolerance(value: object, *, label: str = "residual_tolerance") -> float:
    """Return a non-negative finite tolerance."""
    number = require_finite_number(value, label=label)
    if number < 0.0:
        raise ValueError(f"{label} must be non-negative")
    return number


def require_timedelta(value: object, *, label: str = "stale_tolerance") -> timedelta:
    """Return ``value`` as a non-negative :class:`~datetime.timedelta`."""
    if not isinstance(value, timedelta):
        raise TypeError(f"{label} must be a datetime.timedelta")
    if value < timedelta(0):
        raise ValueError(f"{label} must be non-negative")
    return value


def nav_atol(nav: float) -> float:
    """Return the documented scale-relative absolute NAV tolerance."""
    return NAV_ATOL_FACTOR * max(1.0, abs(nav))


def normalise_fx_rates(fx_rates: object, *, base_currency: str) -> dict[str, float]:
    """Return uppercase FX rates as base-currency units per one local unit.

    The base currency, when present, must be ``1.0``. Other rates must be
    finite and strictly positive. Different currencies are never mixed 1:1.
    """
    if not isinstance(fx_rates, Mapping):
        raise TypeError("fx_rates must be a mapping of currency code to rate")
    cleaned: dict[str, float] = {}
    items = list(cast(Mapping[object, object], fx_rates).items())
    for key, value in items:
        code = require_currency_code(key, label="fx_rates key")
        rate = require_positive_number(value, label=f"fx_rates[{code}]")
        if code in cleaned:
            raise ExposureError(f"duplicate FX rate for {code}")
        cleaned[code] = rate
    if base_currency in cleaned and cleaned[base_currency] != 1.0:
        raise ExposureError(
            f"fx_rates[{base_currency}] must be 1.0 when the base currency is listed"
        )
    return cleaned


def fx_rate(
    currency: str,
    *,
    base_currency: str,
    fx_rates: Mapping[str, float],
) -> float:
    """Return the explicit local-to-base rate.

    The same currency translates at ``1.0``. A different currency requires a
    caller-supplied rate. Missing rates raise :class:`MissingFxRateError`.
    """
    local = require_currency_code(currency, label="currency")
    if local == base_currency:
        return 1.0
    if local not in fx_rates:
        raise MissingFxRateError(local, base_currency=base_currency)
    return float(fx_rates[local])


def positions_frame(positions: object) -> tuple[pd.DataFrame, date | pd.Timestamp | None, str]:
    """Return a validated positions table, optional ``as_of``, and a table hash."""
    if isinstance(positions, Positions):
        positions.verify()
        return copy_frame(positions.table), positions.as_of, hash_table(positions.table)
    if not isinstance(positions, pd.DataFrame):
        raise SchemaError("positions must be a Positions contract or a pandas DataFrame")
    frozen = POSITIONS_SPEC.validate(positions, on_missing="raise")
    return frozen, None, hash_table(frozen)


def require_as_of_pair(
    left: object,
    right: object,
) -> tuple[date | pd.Timestamp, date | pd.Timestamp]:
    """Normalise two ``as_of`` values and reject naive/aware mixing."""
    return require_compatible_as_of(left, right)


def as_of_delta(positions_as_of: object, constituents_as_of: object) -> timedelta:
    """Return signed ``positions_as_of - constituents_as_of``.

    A negative delta means the constituent snapshot is in the future relative
    to the positions snapshot.
    """
    first, second = require_as_of_pair(positions_as_of, constituents_as_of)
    first_is_timestamp = isinstance(first, pd.Timestamp)
    second_is_timestamp = isinstance(second, pd.Timestamp)
    if first_is_timestamp != second_is_timestamp:
        raise ExposureError("as_of values are not comparable")
    if isinstance(first, pd.Timestamp) and isinstance(second, pd.Timestamp):
        return (first - second).to_pytimedelta()
    if type(first) is date and type(second) is date:
        return timedelta(days=(first - second).days)
    raise ExposureError("as_of values are not comparable")


def check_stale(
    *,
    etf: str,
    positions_as_of: object,
    constituents_as_of: object,
    stale_tolerance: timedelta,
    on_stale: Literal["raise", "warn"],
) -> timedelta:
    """Reject lookahead snapshots and warn or raise when holdings are stale."""
    delta = as_of_delta(positions_as_of, constituents_as_of)
    if delta < timedelta(0):
        raise FutureHoldingsError(
            etf,
            f"ETF holdings for {etf!r} are dated after positions as_of; "
            "lookahead snapshots are rejected",
        )
    if delta <= stale_tolerance:
        return delta
    message = (
        f"ETF holdings for {etf!r} are stale by {delta} "
        f"relative to positions as_of; tolerance is {stale_tolerance}"
    )
    if on_stale == "raise":
        raise StaleHoldingsError(etf, message)
    warnings.warn(message, UserWarning, stacklevel=3)
    return delta


def resolve_nav(
    nav: object,
    *,
    computed_nav: float,
    nav_required: bool = False,
) -> tuple[float, str]:
    """Return a strictly positive NAV and its source.

    ``nav`` must be greater than zero when supplied. When omitted, the
    computed net market value is used only when it is strictly positive.
    Untranslated rows require an explicit caller NAV.
    """
    if nav_required and nav is None:
        raise ExposureError("untranslated rows require an explicit positive nav")
    if nav is None:
        if not math.isfinite(computed_nav) or computed_nav <= 0.0:
            raise ExposureError("computed NAV is not positive; supply a positive nav explicitly")
        return computed_nav, "computed"
    value = require_finite_number(nav, label="nav")
    if value <= 0.0:
        raise ExposureError("nav must be greater than zero")
    return value, "caller"


def fraction(amount: float, nav: float) -> float:
    """Return ``amount / nav``."""
    return amount / nav


def stamp_units(frame: pd.DataFrame, units: Mapping[str, str]) -> pd.DataFrame:
    """Declare column units on ``frame.attrs``."""
    frame.attrs[_UNIT_ATTR] = dict(units)
    return frame


def merge_parameters(
    parameters: Mapping[str, Any],
    extra: Mapping[str, Any],
) -> dict[str, Any]:
    """Return caller parameters plus measurement settings."""
    merged = dict(parameters)
    merged.update(dict(extra))
    return merged


def protect_input_hashes(
    computed: Mapping[str, str],
    caller: Mapping[str, str] | None,
) -> dict[str, str]:
    """Merge caller hashes and reject collisions with computed keys."""
    hashes = dict(computed)
    if not caller:
        return hashes
    overlap = sorted(set(caller) & set(computed))
    if overlap:
        joined = ", ".join(overlap)
        raise ExposureError(f"input_hashes collides with computed keys: {joined}")
    hashes.update(dict(caller))
    return hashes


def attach_output(
    table: pd.DataFrame,
    *,
    timestamp: object,
    parameters: Mapping[str, Any],
    input_hashes: Mapping[str, str],
    as_of: object | None = None,
    on_missing: str = "raise",
) -> tuple[pd.DataFrame, RunRecord]:
    """Hash ``table`` and attach a caller-timestamped run record."""
    record_policy = "raise" if on_missing == "residual" else on_missing
    record = RunRecord.build(
        table,
        timestamp=timestamp,
        parameters=parameters,
        input_hashes=input_hashes,
        as_of="" if as_of is None else snapshot_as_of(as_of),
        contract="table",
        on_missing=record_policy,
    )
    attached = attach_run_record(table, record, freeze=True)
    mark_read_only(attached)
    return attached, record


def hash_mapping(values: Mapping[str, object]) -> str:
    """Return a stable hash of a mapping by hashing a one-column table."""
    normalised = {str(key): values[key] for key in values}
    keys = sorted(normalised)
    frame = pd.DataFrame(
        {"value": [str(normalised[key]) for key in keys]},
        index=pd.Index(keys, name="key"),
    )
    return hash_table(frame)


def within_tolerance(gap: float, *, nav: float, tolerance: float) -> bool:
    """Return whether ``gap`` is within ``tolerance`` as a fraction of NAV."""
    return abs(gap) <= tolerance * max(abs(nav), 1.0) + nav_atol(nav)


def enforce_reconciliation(gap: float, *, nav: float, tolerance: float) -> None:
    """Raise :class:`ReconciliationError` when ``gap`` exceeds ``tolerance``."""
    if not within_tolerance(gap, nav=nav, tolerance=tolerance):
        raise ReconciliationError(
            "exposure does not reconcile to NAV within the declared tolerance"
        )


def require_market_value(value: object, *, identifier: str) -> float:
    """Return a finite market value. Missing values raise."""
    if missing_scalar(value):
        raise MissingDataError("market_value")
    return require_finite_number(value, label=f"market_value[{identifier}]")


def missing_scalar(value: object) -> bool:
    """Return whether ``value`` is a missing scalar."""
    if value is None:
        return True
    if isinstance(value, float) and math.isnan(value):
        return True
    try:
        result = pd.isna(value)
    except (TypeError, ValueError):
        return False
    return result is True


def iter_table_rows(table: pd.DataFrame) -> list[tuple[object, dict[str, object]]]:
    """Return ``(index label, row mapping)`` pairs without ``iterrows``."""
    records = table.to_dict(orient="records")
    rows: list[tuple[object, dict[str, object]]] = []
    for identifier, record in zip(table.index, records, strict=True):
        rows.append((identifier, {str(key): value for key, value in record.items()}))
    return rows


def record_as_of(positions: object, fallback: object | None) -> object | None:
    """Return the positions ``as_of`` when available."""
    if isinstance(positions, Positions):
        return positions.as_of
    return fallback
