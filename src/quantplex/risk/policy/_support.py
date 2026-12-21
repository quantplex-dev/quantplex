"""Shared validation, unit conversion, and provenance for policy monitoring.

The helpers never read the clock. ``as_of`` and the run-record timestamp
are always caller-supplied.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from datetime import date, datetime
from typing import Any, cast

import pandas as pd

from quantplex.risk.policy.errors import PolicyMonitorError
from quantplex.risk.schema.errors import (
    MixedTimezoneError,
    NaiveTimestampError,
    ProvenanceError,
)
from quantplex.risk.schema.policy import Policy, PolicyLimit
from quantplex.risk.schema.provenance import (
    RunRecord,
    attach_run_record,
    hash_table,
    snapshot_as_of,
)
from quantplex.risk.schema.tables import (
    UNIT_ATTR,
    Unit,
    copy_frame,
    normalize_as_of,
    require_compatible_as_of,
    require_utc_timestamp,
)

RESERVED_INPUT_HASHES = frozenset({"history", "policy", "holdings", "position_history"})
RATIO_UNITS = frozenset({"decimal", "percent", "bps"})
DRAWDOWN_METRICS = frozenset({"drawdown"})
STOP_METRICS = frozenset(
    {
        "stop_loss",
        "trailing_stop",
        "position_stop_loss",
        "position_trailing_stop",
    }
)
CONCENTRATION_METRICS = frozenset(
    {
        "single_name_weight",
        "issuer_weight",
        "counterparty_weight",
        "counterparty_exposure",
    }
)
REENTRY_METRICS = frozenset({"reentry_cooldown", "reentry_recovery"})
KNOWN_METRICS = DRAWDOWN_METRICS | STOP_METRICS | CONCENTRATION_METRICS | REENTRY_METRICS


def require_policy(policy: object) -> Policy:
    """Return ``policy`` after verifying it is a validated :class:`Policy`."""
    if not isinstance(policy, Policy):
        raise PolicyMonitorError("policy must be a validated Policy")
    policy.verify()
    require_known_metrics(policy)
    return policy


def require_known_metrics(policy: Policy) -> None:
    """Reject unknown or misspelled monitoring metric names."""
    unknown = sorted({limit.metric for limit in policy.limits if limit.metric not in KNOWN_METRICS})
    if unknown:
        joined = ", ".join(repr(name) for name in unknown)
        raise PolicyMonitorError(f"unknown policy metric {joined}")


def positive_ratio(limit: PolicyLimit, *, kind: str) -> float:
    """Return a positive decimal ratio for ``limit``."""
    threshold = ratio_limit(limit)
    if threshold <= 0.0:
        raise PolicyMonitorError(f"limit {limit.name!r}: {kind} limit must be positive")
    return threshold


def require_finite_positive(value: object, *, label: str) -> float:
    """Return ``value`` when it is a finite number strictly greater than zero."""
    number = _require_finite(value, label=label)
    if number <= 0.0:
        raise PolicyMonitorError(f"{label} must be a positive finite number")
    return number


def require_finite(value: object, *, label: str) -> float:
    """Return ``value`` when it is a finite number."""
    return _require_finite(value, label=label)


def ratio_limit(limit: PolicyLimit) -> float:
    """Convert a ratio limit to a decimal fraction.

    ``decimal`` is unchanged. ``percent`` is divided by 100. ``bps`` is
    divided by 10,000. Other units are rejected for ratio metrics.
    """
    if limit.unit not in RATIO_UNITS:
        raise PolicyMonitorError(f"limit {limit.name!r}: unit {limit.unit!r} is not a ratio unit")
    if limit.unit == "decimal":
        return float(limit.value)
    if limit.unit == "percent":
        return float(limit.value) / 100.0
    return float(limit.value) / 10_000.0


def days_limit(limit: PolicyLimit) -> int:
    """Return a whole-day limit. The value must be a non-negative integer."""
    if limit.unit != "days":
        raise PolicyMonitorError(f"limit {limit.name!r}: unit must be 'days'")
    value = float(limit.value)
    if value < 0.0 or not value.is_integer():
        raise PolicyMonitorError(f"limit {limit.name!r}: days must be a non-negative integer")
    return int(value)


def limits_for(policy: Policy, metrics: frozenset[str] | set[str]) -> tuple[PolicyLimit, ...]:
    """Return policy limits whose metric is in ``metrics``, in policy order."""
    return tuple(limit for limit in policy.limits if limit.metric in metrics)


def canonical_nav_history(history: object, *, as_of: object) -> pd.DataFrame:
    """Validate a NAV history and return rows with date ``<= as_of``.

    The history must be a non-empty DataFrame with a ``nav`` column, a
    unique strictly increasing date index, and positive finite NAVs.
    ``as_of`` is required and must not precede the first history date.
    """
    as_of_value = _require_as_of(as_of)
    frame = _require_frame(history, label="history")
    if frame.shape[0] == 0:
        raise PolicyMonitorError("history must contain at least one row")
    if "nav" not in frame.columns:
        raise PolicyMonitorError("history must include a 'nav' column")
    index_kind, labels = _canonical_history_index(frame.index)
    _require_compatible_history_as_of(index_kind, as_of_value)
    if len(labels) != len(set(labels)):
        raise PolicyMonitorError("history dates must be unique")
    if not _strictly_increasing(labels, index_kind):
        raise PolicyMonitorError("history dates must be strictly increasing")
    navs = [_require_nav(value, label="history nav") for value in frame["nav"].tolist()]
    canonical = pd.DataFrame(
        {"nav": navs},
        index=pd.Index(labels, name="date"),
    )
    sliced = _slice_history(canonical, as_of_value)
    if sliced.shape[0] == 0:
        raise PolicyMonitorError("as_of is before the history start")
    return sliced


def canonical_position_history(
    history: object, *, as_of: object, allow_before_start: bool = False
) -> pd.DataFrame | None:
    """Validate a wide position-value history and slice it to ``as_of``.

    When ``allow_before_start`` is true and ``as_of`` precedes the first
    position date, return ``None`` so a NAV replay can continue.
    """
    as_of_value = _require_as_of(as_of)
    frame = _require_frame(history, label="position_history")
    if frame.shape[0] == 0:
        raise PolicyMonitorError("position_history must contain at least one row")
    if frame.shape[1] == 0:
        raise PolicyMonitorError("position_history must include at least one identifier")
    if not bool(frame.columns.is_unique):
        raise PolicyMonitorError("position_history identifiers must be unique")
    index_kind, labels = _canonical_history_index(frame.index)
    _require_compatible_history_as_of(index_kind, as_of_value)
    if len(labels) != len(set(labels)):
        raise PolicyMonitorError("position_history dates must be unique")
    if not _strictly_increasing(labels, index_kind):
        raise PolicyMonitorError("position_history dates must be strictly increasing")
    identifiers = [_require_identifier(name) for name in frame.columns]
    data: dict[str, list[float]] = {}
    for identifier, column in zip(identifiers, frame.columns, strict=True):
        data[identifier] = [
            _require_nav(value, label=f"position_history[{identifier!r}]")
            for value in frame[column].tolist()
        ]
    canonical = pd.DataFrame(data, index=pd.Index(labels, name="date"))
    sliced = _slice_history(canonical, as_of_value)
    if sliced.shape[0] == 0:
        if allow_before_start:
            return None
        raise PolicyMonitorError("as_of is before the position_history start")
    return sliced


def canonical_holdings(holdings: object) -> pd.DataFrame:
    """Return a holdings table with decimal ``weight`` and grouping labels."""
    from quantplex.risk.schema.positions import Positions

    if isinstance(holdings, Positions):
        table = holdings.table
    else:
        table = _require_frame(holdings, label="holdings")
    if table.shape[0] == 0:
        raise PolicyMonitorError("holdings must contain at least one row")
    if table.index.name != "identifier":
        table = copy_frame(table)
        table.index = pd.Index(list(table.index), name="identifier")
    identifiers = [_require_identifier(label) for label in table.index]
    if len(identifiers) != len(set(identifiers)):
        raise PolicyMonitorError("holdings identifiers must be unique")
    weights = _holding_weights(table)
    payload: dict[str, object] = {"weight": weights}
    if "issuer" in table.columns:
        payload["issuer"] = _optional_labels(table, "issuer", identifiers)
    if "counterparty" in table.columns:
        payload["counterparty"] = _optional_labels(table, "counterparty", identifiers)
    canonical = pd.DataFrame(payload, index=pd.Index(identifiers, name="identifier"))
    return canonical.sort_index()


def history_dates(history: pd.DataFrame) -> list[date]:
    """Return calendar dates for a canonical history index."""
    dates: list[date] = []
    for label in history.index:
        dates.append(_as_calendar_date(label))
    return dates


def as_of_date(as_of: object) -> date:
    """Return the calendar date of a normalised ``as_of`` value."""
    return _as_calendar_date(_require_as_of(as_of))


def merge_input_hashes(
    computed: Mapping[str, str],
    supplied: object,
) -> dict[str, str]:
    """Merge caller hashes and reject collisions with reserved keys."""
    merged = dict(computed)
    if supplied is None:
        return merged
    if not isinstance(supplied, Mapping):
        raise ProvenanceError("input_hashes must be a mapping")
    items = cast(Mapping[object, object], supplied)
    for key, value in items.items():
        if not isinstance(key, str) or not isinstance(value, str):
            raise ProvenanceError("input_hashes keys and values must be strings")
        if key in RESERVED_INPUT_HASHES or key in merged:
            raise PolicyMonitorError(
                f"input hash {key!r} is reserved for a policy evaluation input"
            )
        merged[key] = value
    return merged


def attach_monitor_record(
    table: pd.DataFrame,
    *,
    units: Mapping[str, str],
    timestamp: object,
    parameters: Mapping[str, Any],
    input_hashes: Mapping[str, str],
    as_of: object,
    policy: Policy,
    initial_hwm: float | None = None,
    reference_nav: float | None = None,
) -> tuple[pd.DataFrame, RunRecord]:
    """Attach units and a run record that stores the policy checksum."""
    prepared = copy_frame(table)
    prepared.attrs[UNIT_ATTR] = dict(units)
    record = RunRecord.build(
        prepared,
        timestamp=require_utc_timestamp(timestamp),
        parameters=_record_parameters(
            parameters,
            policy,
            initial_hwm=initial_hwm,
            reference_nav=reference_nav,
        ),
        input_hashes=input_hashes,
        as_of=snapshot_as_of(normalize_as_of(as_of)),
        contract="table",
        on_missing="raise",
        policy_checksum=policy.checksum,
    )
    return attach_run_record(prepared, record), record


def hash_monitor_table(table: pd.DataFrame) -> str:
    """Hash a monitoring input table."""
    return hash_table(table)


def empty_table(columns: Sequence[str], dtypes: Mapping[str, str]) -> pd.DataFrame:
    """Return a 0-row table with stable dtypes."""
    data = {name: pd.Series(dtype=dtypes[name]) for name in columns}
    table = pd.DataFrame(data)
    return table


def _record_parameters(
    parameters: Mapping[str, Any],
    policy: Policy,
    *,
    initial_hwm: float | None,
    reference_nav: float | None,
) -> dict[str, Any]:
    merged = dict(parameters)
    merged["policy_version"] = policy.policy_version
    merged["policy_checksum"] = policy.checksum
    merged["drawdown_convention"] = "(nav - hwm) / hwm"
    merged["drawdown_unit"] = Unit.DECIMAL_RETURN.value
    merged["initial_hwm"] = initial_hwm
    merged["reference_nav"] = reference_nav
    return merged


def _require_as_of(as_of: object) -> date | pd.Timestamp:
    if as_of is None:
        raise PolicyMonitorError("as_of is required")
    try:
        return normalize_as_of(as_of)
    except (NaiveTimestampError, MixedTimezoneError):
        raise
    except Exception as exc:
        raise PolicyMonitorError(
            "as_of must be a datetime.date or a timezone-aware timestamp"
        ) from exc


def _require_frame(value: object, *, label: str) -> pd.DataFrame:
    if not isinstance(value, pd.DataFrame):
        raise PolicyMonitorError(f"{label} must be a pandas DataFrame")
    return copy_frame(value)


def _strictly_increasing(labels: list[object], kind: str) -> bool:
    if kind == "date":
        dates = [cast(date, label) for label in labels]
        return dates == sorted(dates) and len(dates) == len(set(dates))
    stamps = [cast(pd.Timestamp, label) for label in labels]
    return stamps == sorted(stamps) and len(stamps) == len(set(stamps))


def _canonical_history_index(index: pd.Index) -> tuple[str, list[object]]:
    labels: list[object] = []
    kind: str | None = None
    for raw in index.tolist():
        item_kind, label = _canonical_history_label(raw)
        if kind is None:
            kind = item_kind
        elif kind != item_kind:
            raise MixedTimezoneError("history dates must not mix calendar dates and timestamps")
        labels.append(label)
    if kind is None:
        raise PolicyMonitorError("history must contain at least one row")
    return kind, labels


def _canonical_history_label(value: object) -> tuple[str, object]:
    if isinstance(value, pd.Timestamp):
        if value.tz is None:
            raise NaiveTimestampError("history timestamp must be timezone-aware")
        utc = value.tz_convert("UTC")
        if int(utc.nanosecond) != 0:
            raise PolicyMonitorError("history timestamp must not carry non-zero nanoseconds")
        return "timestamp", utc
    if isinstance(value, datetime):
        if value.tzinfo is None or value.tzinfo.utcoffset(value) is None:
            raise NaiveTimestampError("history timestamp must be timezone-aware")
        return "timestamp", pd.Timestamp(value).tz_convert("UTC")
    if isinstance(value, date):
        return "date", value
    raise PolicyMonitorError("history index must contain dates or timestamps")


def _require_compatible_history_as_of(index_kind: str, as_of: date | pd.Timestamp) -> None:
    as_of_kind = "timestamp" if isinstance(as_of, pd.Timestamp) else "date"
    if index_kind != as_of_kind:
        raise MixedTimezoneError("cannot mix a calendar date with a timezone-aware as_of timestamp")
    if as_of_kind == "timestamp":
        require_compatible_as_of(as_of, as_of)


def _slice_history(history: pd.DataFrame, as_of: date | pd.Timestamp) -> pd.DataFrame:
    keep: list[bool] = []
    for label in history.index:
        keep.append(_label_leq_as_of(label, as_of))
    return history.loc[keep].copy()


def _label_leq_as_of(label: object, as_of: date | pd.Timestamp) -> bool:
    if isinstance(as_of, pd.Timestamp):
        stamp = label if isinstance(label, pd.Timestamp) else pd.Timestamp(cast(datetime, label))
        if stamp.tz is None:
            raise MixedTimezoneError(
                "cannot mix a calendar date with a timezone-aware as_of timestamp"
            )
        return bool(stamp.tz_convert("UTC") <= as_of)
    return _as_calendar_date(label) <= as_of


def _as_calendar_date(value: object) -> date:
    if isinstance(value, pd.Timestamp):
        stamp = value.tz_convert("UTC") if value.tz is not None else value
        return stamp.date()
    if isinstance(value, datetime):
        instant = value if value.tzinfo is None else value.astimezone(value.tzinfo)
        if value.tzinfo is not None:
            from datetime import UTC

            instant = value.astimezone(UTC)
        return instant.date()
    if isinstance(value, date):
        return value
    raise PolicyMonitorError("history index must contain dates or timestamps")


def _require_nav(value: object, *, label: str) -> float:
    number = _require_finite(value, label=label)
    if number <= 0.0:
        raise PolicyMonitorError(f"{label} must be a positive finite number")
    return number


def _require_finite(value: object, *, label: str) -> float:
    if isinstance(value, bool) or value is None:
        raise PolicyMonitorError(f"{label} must be a finite number")
    try:
        missing = pd.isna(value)
    except (TypeError, ValueError):
        missing = False
    if isinstance(missing, (bool, int)) and bool(missing):
        raise PolicyMonitorError(f"{label} must be a finite number")
    try:
        number = float(cast(float, value))
    except (TypeError, ValueError) as exc:
        raise PolicyMonitorError(f"{label} must be a finite number") from exc
    if not math.isfinite(number):
        raise PolicyMonitorError(f"{label} must be a finite number")
    return 0.0 if number == 0.0 else number


def _require_identifier(value: object) -> str:
    if not isinstance(value, str) or not value.strip():
        raise PolicyMonitorError("identifier labels must be non-blank strings")
    return value


def _holding_weights(table: pd.DataFrame) -> list[float]:
    if "weight" in table.columns:
        weights = [
            _require_finite(value, label="holdings weight") for value in table["weight"].tolist()
        ]
        return weights
    if "market_value" not in table.columns:
        raise PolicyMonitorError("holdings must include a 'weight' or 'market_value' column")
    values = [
        _require_finite(value, label="holdings market_value")
        for value in table["market_value"].tolist()
    ]
    gross = sum(abs(value) for value in values)
    if gross == 0.0:
        raise PolicyMonitorError("holdings market_value must not have zero gross exposure")
    return [value / gross for value in values]


def _optional_labels(
    table: pd.DataFrame, column: str, identifiers: Sequence[str]
) -> list[str | None]:
    if column not in table.columns:
        return [None] * len(identifiers)
    labels: list[str | None] = []
    for value in table[column].tolist():
        if _is_missing_label(value):
            raise PolicyMonitorError(f"holdings {column} labels must be non-blank strings")
        if not isinstance(value, str) or not value.strip():
            raise PolicyMonitorError(f"holdings {column} labels must be non-blank strings")
        labels.append(value)
    return labels


def _is_missing_label(value: object) -> bool:
    if value is None:
        return True
    try:
        missing = pd.isna(value)
    except (TypeError, ValueError):
        return False
    return bool(missing) if isinstance(missing, (bool, int)) else False
