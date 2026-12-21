"""Declarative policy contract validated against the packaged JSON Schema.

``policy.schema.json`` is the source of truth. Validation uses the
``jsonschema`` library. The canonical checksum is independent of YAML
whitespace, comments, and key ordering. Python also enforces unique limit
names, finite numbers, calendar validity, NFC labels, and UTC timestamps.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import unicodedata
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime
from importlib.resources import files
from typing import Any, cast

from quantplex.risk.schema.errors import AsOfError, NaiveTimestampError, SchemaError, TimezoneError
from quantplex.risk.schema.tables import canonical_as_of, normalize_as_of

POLICY_SCHEMA_RESOURCE = "policy.schema.json"
_UNITS = frozenset({"decimal", "percent", "bps", "currency", "days"})
_DIRECTIONS = frozenset({"upper", "lower", "abs"})
_HEX = re.compile(r"^[0-9a-f]{64}$")
_DATE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_RFC3339 = re.compile(
    r"^\d{4}-\d{2}-\d{2}[Tt]\d{2}:\d{2}:\d{2}(?:\.\d{1,6})?(?:[Zz]|[+-]\d{2}:\d{2})$"
)
_FRACTION = re.compile(r"\.(\d+)")


class PolicyError(SchemaError):
    """A policy file failed loading, typing, or schema validation.

    Parameters
    ----------
    message :
        What failed.
    line :
        1-based line number in the YAML source, when known.
    column :
        1-based column number in the YAML source, when known.
    path :
        Field path such as ``limits[0].value``. Empty for a document-level
        error.
    """

    def __init__(
        self,
        message: str,
        *,
        line: int | None = None,
        column: int | None = None,
        path: str = "",
    ) -> None:
        self.message = message
        self.line = line
        self.column = column
        self.path = path
        super().__init__(_format_error(message, line=line, column=column, path=path))


def _require_label(value: object, *, field: str) -> str:
    if not isinstance(value, str):
        raise PolicyError(f"{field} must be a string", path=field)
    normalised = unicodedata.normalize("NFC", value)
    if normalised != value:
        raise PolicyError(f"{field} must be NFC-normalised", path=field)
    if not normalised.strip():
        raise PolicyError(f"{field} must be a non-blank string", path=field)
    for char in normalised:
        if unicodedata.category(char) in {"Cc", "Cf"}:
            raise PolicyError(
                f"{field} must not contain control or format characters",
                path=field,
            )
    return normalised


def _require_finite_number(value: object, *, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise PolicyError(f"{field} must be a plain number", path=field)
    try:
        number = float(value)
    except OverflowError as exc:
        raise PolicyError(f"{field} overflows a finite float", path=field) from exc
    if not math.isfinite(number):
        raise PolicyError(f"{field} must be a finite number", path=field)
    return number


@dataclass(frozen=True)
class PolicyLimit:
    """One named monitoring limit.

    Parameters
    ----------
    name :
        Limit name, unique within the policy.
    metric :
        Measured quantity, such as ``drawdown`` or ``single_name_weight``.
    value :
        Plain finite number. The unit is declared separately.
    unit :
        ``decimal``, ``percent``, ``bps``, ``currency``, or ``days``.
    tier :
        Optional tier index for a tiered limit.
    direction :
        Optional ``upper``, ``lower``, or ``abs`` bound.
    """

    name: str
    metric: str
    value: float
    unit: str
    tier: int | None = None
    direction: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "name", _require_label(self.name, field="name"))
        object.__setattr__(self, "metric", _require_label(self.metric, field="metric"))
        object.__setattr__(self, "value", _require_finite_number(self.value, field="value"))
        if self.unit not in _UNITS:
            raise PolicyError(f"unknown unit {self.unit!r}", path="unit")
        tier = cast(object, self.tier)
        if tier is not None and (isinstance(tier, bool) or not isinstance(tier, int) or tier < 1):
            raise PolicyError("tier must be an integer >= 1", path="tier")
        if self.direction is not None and self.direction not in _DIRECTIONS:
            raise PolicyError(
                "direction must be 'upper', 'lower', or 'abs'",
                path="direction",
            )


@dataclass(frozen=True)
class Policy:
    """A validated, versioned risk policy.

    Parameters
    ----------
    schema_version :
        Policy schema version. Must be the integer ``1``.
    policy_version :
        Caller-assigned version label.
    effective_date :
        Calendar date or timezone-aware UTC timestamp.
    limits :
        Named monitoring limits.
    checksum :
        Canonical SHA-256 of the policy mapping. Empty means compute it.
    models :
        Optional calibration settings. Kept out of ``limits``.
    """

    schema_version: int
    policy_version: str
    effective_date: date | datetime
    limits: tuple[PolicyLimit, ...] | Sequence[PolicyLimit]
    checksum: str = ""
    models: Mapping[str, Any] | None = None

    def __post_init__(self) -> None:
        schema_version = cast(object, self.schema_version)
        if isinstance(schema_version, bool) or not isinstance(schema_version, int):
            raise PolicyError("schema_version must be an integer", path="schema_version")
        if self.schema_version != 1:
            raise PolicyError("schema_version must be 1", path="schema_version")
        object.__setattr__(
            self,
            "policy_version",
            _require_label(self.policy_version, field="policy_version"),
        )
        object.__setattr__(self, "effective_date", _canonical_effective_value(self.effective_date))
        limits = tuple(self.limits)
        if not limits:
            raise PolicyError("limits must be a non-empty list", path="limits")
        names: set[str] = set()
        cleaned: list[PolicyLimit] = []
        for item in limits:
            limit = item if type(item) is PolicyLimit else _limit_from_mapping(item)
            if limit.name in names:
                raise PolicyError(f"duplicate limit name {limit.name!r}", path="limits")
            names.add(limit.name)
            cleaned.append(limit)
        object.__setattr__(self, "limits", tuple(cleaned))
        models = None if self.models is None else _freeze_models(self.models)
        object.__setattr__(self, "models", models)
        digest = _checksum_mapping(canonical_policy_mapping(self, include_checksum=False))
        supplied = self.checksum
        if supplied:
            if _HEX.fullmatch(supplied) is None:
                raise PolicyError("checksum must be a SHA-256 hex digest", path="checksum")
            if supplied != digest:
                raise PolicyError("checksum does not match the policy mapping", path="checksum")
        object.__setattr__(self, "checksum", digest)

    def to_mapping(self) -> dict[str, Any]:
        """Return the canonical mapping used for checksums and diffs."""
        return canonical_policy_mapping(self)

    def verify(self) -> None:
        """Recompute the canonical checksum and reject a stale digest."""
        digest = _checksum_mapping(canonical_policy_mapping(self, include_checksum=False))
        if digest != self.checksum:
            raise PolicyError("checksum does not match the policy mapping", path="checksum")


def load_policy_schema() -> dict[str, Any]:
    """Return the packaged JSON Schema document."""
    resource = files("quantplex.risk.resources").joinpath(POLICY_SCHEMA_RESOURCE)
    payload = json.loads(resource.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise PolicyError("policy schema must be a JSON object")
    return cast(dict[str, Any], payload)


_validator: Any = None


def policy_schema_validator() -> Any:
    """Return a cached Draft 2020-12 validator for the packaged schema."""
    global _validator
    if _validator is None:
        validator_cls, schema_error = _jsonschema()
        schema = load_policy_schema()
        try:
            validator_cls.check_schema(schema)
        except schema_error as exc:
            raise PolicyError(f"packaged policy schema is invalid: {exc.message}") from exc
        _validator = validator_cls(schema)
    return _validator


def _jsonschema() -> tuple[Any, Any]:
    from jsonschema import Draft202012Validator  # type: ignore[import-untyped]
    from jsonschema.exceptions import SchemaError as JsonSchemaError  # type: ignore[import-untyped]

    return Draft202012Validator, JsonSchemaError


def parse_policy(data: object, *, loaded: object | None = None) -> Policy:
    """Validate ``data`` against the JSON Schema and return a :class:`Policy`."""
    if not isinstance(data, Mapping):
        line, column = _location(loaded, ())
        raise PolicyError("policy must be a mapping", line=line, column=column)
    mapping = dict(cast(Mapping[str, object], data))
    if "effective_date" in mapping:
        mapping["effective_date"] = _canonical_effective_text(
            _effective_date(mapping["effective_date"], loaded=loaded)
        )
    _reject_nonfinite_tree(mapping, loaded=loaded)
    json_data: object = _json_ready(mapping)
    validator: Any = policy_schema_validator()
    errors = sorted(
        validator.iter_errors(json_data),
        key=lambda item: list(item.absolute_path),
    )
    if errors:
        raise _schema_error(errors[0], loaded=loaded, instance=json_data)
    schema_version = mapping["schema_version"]
    if isinstance(schema_version, bool) or not isinstance(schema_version, int):
        line, column = _location(loaded, ("schema_version",))
        raise PolicyError(
            "schema_version must be an integer",
            line=line,
            column=column,
            path="schema_version",
        )
    effective = _effective_date(mapping["effective_date"], loaded=loaded)
    limits = _limits(mapping["limits"], loaded=loaded)
    models = mapping.get("models")
    if models is not None and not isinstance(models, Mapping):
        line, column = _location(loaded, ("models",))
        raise PolicyError("models must be a mapping", line=line, column=column, path="models")
    return Policy(
        schema_version=schema_version,
        policy_version=str(mapping["policy_version"]),
        effective_date=effective,
        limits=limits,
        models=None if models is None else cast(Mapping[str, Any], models),
    )


def canonical_policy_mapping(
    policy: Policy | Mapping[str, Any], *, include_checksum: bool = False
) -> dict[str, Any]:
    """Return a JSON-ready mapping with stable field order inside each object."""
    if isinstance(policy, Policy):
        limits: list[dict[str, Any]] = []
        for limit in policy.limits:
            item: dict[str, Any] = {
                "name": limit.name,
                "metric": limit.metric,
                "value": _canonical_number(limit.value),
                "unit": limit.unit,
            }
            if limit.tier is not None:
                item["tier"] = limit.tier
            if limit.direction is not None:
                item["direction"] = limit.direction
            limits.append(item)
        payload: dict[str, Any] = {
            "schema_version": policy.schema_version,
            "policy_version": policy.policy_version,
            "effective_date": _canonical_effective_text(policy.effective_date),
            "limits": limits,
        }
        if policy.models is not None:
            payload["models"] = _json_ready(policy.models)
        if include_checksum:
            payload["checksum"] = policy.checksum
        return payload
    parsed = parse_policy(policy)
    return canonical_policy_mapping(parsed, include_checksum=include_checksum)


def policy_checksum(policy: Policy | Mapping[str, Any]) -> str:
    """Return the canonical SHA-256 hex digest of ``policy``.

    The digest ignores YAML whitespace, comments, and key ordering. It
    covers the canonical policy mapping, not the raw YAML text.
    """
    if isinstance(policy, Policy):
        mapping = canonical_policy_mapping(policy, include_checksum=False)
    else:
        mapping = canonical_policy_mapping(parse_policy(policy), include_checksum=False)
    return _checksum_mapping(mapping)


def _checksum_mapping(mapping: Mapping[str, Any]) -> str:
    payload = json.dumps(
        mapping,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _limits(raw_limits: object, *, loaded: object | None) -> tuple[PolicyLimit, ...]:
    if not isinstance(raw_limits, Sequence) or isinstance(raw_limits, (str, bytes)):
        line, column = _location(loaded, ("limits",))
        raise PolicyError("limits must be a list", line=line, column=column, path="limits")
    limits: list[PolicyLimit] = []
    names: set[str] = set()
    items = cast(Sequence[object], raw_limits)
    for index, item in enumerate(items):
        path = ("limits", index)
        line, column = _location(loaded, path)
        if not isinstance(item, Mapping):
            raise PolicyError(
                "limit must be a mapping",
                line=line,
                column=column,
                path=_path_text(path),
            )
        mapping_item = cast(Mapping[str, object], item)
        try:
            limit = _limit_from_mapping(mapping_item)
        except PolicyError as exc:
            field = exc.path or "limits"
            raise PolicyError(
                exc.message,
                line=_location(loaded, (*path, field))[0] if field != "limits" else line,
                column=_location(loaded, (*path, field))[1] if field != "limits" else column,
                path=_path_text((*path, field)) if field != "limits" else _path_text(path),
            ) from exc
        if limit.name in names:
            raise PolicyError(
                f"duplicate limit name {limit.name!r}",
                line=line,
                column=column,
                path=_path_text((*path, "name")),
            )
        names.add(limit.name)
        limits.append(limit)
    return tuple(limits)


def _limit_from_mapping(item: object) -> PolicyLimit:
    if isinstance(item, PolicyLimit):
        return item
    if not isinstance(item, Mapping):
        raise PolicyError("limit must be a mapping", path="limits")
    mapping_item = cast(Mapping[str, object], item)
    value = _require_finite_number(mapping_item.get("value"), field="value")
    tier_raw = mapping_item.get("tier")
    direction_raw = mapping_item.get("direction")
    return PolicyLimit(
        name=str(mapping_item.get("name", "")),
        metric=str(mapping_item.get("metric", "")),
        value=value,
        unit=str(mapping_item.get("unit", "")),
        tier=None if tier_raw is None else cast(int, tier_raw),
        direction=None if direction_raw is None else str(direction_raw),
    )


def _effective_date(value: object, *, loaded: object | None) -> date | datetime:
    line, column = _location(loaded, ("effective_date",))
    if isinstance(value, str):
        return _parse_effective_date_text(value, line=line, column=column)
    try:
        if isinstance(value, datetime):
            _reject_datetime_nanoseconds(value)
        normalised = normalize_as_of(value)
    except (NaiveTimestampError, TimezoneError) as exc:
        raise PolicyError(str(exc), line=line, column=column, path="effective_date") from exc
    except AsOfError as exc:
        raise PolicyError(
            "effective_date must be a calendar date or a timezone-aware timestamp",
            line=line,
            column=column,
            path="effective_date",
        ) from exc
    return _canonical_effective_value(normalised)


def _parse_effective_date_text(
    value: str, *, line: int | None, column: int | None
) -> date | datetime:
    if _DATE.fullmatch(value):
        try:
            return date.fromisoformat(value)
        except ValueError as exc:
            raise PolicyError(
                "effective_date must be a valid calendar date",
                line=line,
                column=column,
                path="effective_date",
            ) from exc
    if _RFC3339.fullmatch(value) is None:
        raise PolicyError(
            "effective_date must be a calendar date or an RFC 3339 timestamp",
            line=line,
            column=column,
            path="effective_date",
        )
    fraction = _FRACTION.search(value)
    if fraction is not None and len(fraction.group(1)) > 6:
        raise PolicyError(
            "effective_date must not carry non-zero nanoseconds",
            line=line,
            column=column,
            path="effective_date",
        )
    text = value.replace("t", "T")
    if text.endswith(("Z", "z")):
        text = text[:-1] + "+00:00"
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError as exc:
        raise PolicyError(
            "effective_date must be a calendar date or an RFC 3339 timestamp",
            line=line,
            column=column,
            path="effective_date",
        ) from exc
    if parsed.tzinfo is None or parsed.tzinfo.utcoffset(parsed) is None:
        raise PolicyError(
            "effective_date timestamp must be timezone-aware",
            line=line,
            column=column,
            path="effective_date",
        )
    return parsed.astimezone(UTC)


def _canonical_effective_value(value: object) -> date | datetime:
    if isinstance(value, datetime):
        if value.tzinfo is None or value.tzinfo.utcoffset(value) is None:
            raise PolicyError(
                "effective_date timestamp must be timezone-aware",
                path="effective_date",
            )
        _reject_datetime_nanoseconds(value)
        return value.astimezone(UTC)
    if isinstance(value, date):
        return value
    return _parse_effective_date_text(
        canonical_as_of(normalize_as_of(value)),
        line=None,
        column=None,
    )


def _canonical_effective_text(value: date | datetime) -> str:
    if isinstance(value, datetime):
        utc = value.astimezone(UTC)
        return utc.isoformat().replace("+00:00", "Z")
    return value.isoformat()


def _reject_datetime_nanoseconds(value: datetime) -> None:
    nanosecond = getattr(value, "nanosecond", 0)
    if int(nanosecond) != 0:
        raise PolicyError(
            "effective_date must not carry non-zero nanoseconds",
            path="effective_date",
        )


def _schema_error(error: Any, *, loaded: object | None, instance: object) -> PolicyError:
    path = tuple(error.absolute_path)
    if error.validator == "additionalProperties":
        extra = _additional_property(error, instance)
        if extra is not None:
            path = (*path, extra)
    line, column = _location(loaded, path)
    field = _path_text(path)
    message = error.message
    if error.validator == "required":
        message = f"required field is missing ({error.message})"
    return PolicyError(message, line=line, column=column, path=field)


def _additional_property(error: Any, instance: object) -> str | None:
    current: object = instance
    for item in error.absolute_path:
        if isinstance(current, Mapping):
            current = cast(Mapping[object, object], current).get(item)
        elif isinstance(current, Sequence) and isinstance(item, int):
            current = cast(Sequence[object], current)[item]
        else:
            return None
    if not isinstance(current, Mapping):
        return None
    mapping = cast(Mapping[object, object], current)
    allowed = set(error.schema.get("properties", {}))
    extras = [str(key) for key in mapping if str(key) not in allowed]
    return extras[0] if extras else None


def _json_ready(value: object) -> Any:
    if isinstance(value, Mapping):
        mapping = cast(Mapping[object, object], value)
        return {str(key): _json_ready(item) for key, item in mapping.items()}
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        sequence = cast(Sequence[object], value)
        return [_json_ready(item) for item in sequence]
    if isinstance(value, datetime):
        return _canonical_effective_text(value)
    if isinstance(value, date):
        return value.isoformat()
    return value


def _canonical_number(value: float) -> int | float:
    if value.is_integer():
        return int(value)
    return value


def _freeze_models(models: Mapping[str, Any]) -> dict[str, Any]:
    ready = _json_ready(models)
    if not isinstance(ready, dict):
        raise PolicyError("models must be a mapping", path="models")
    frozen = cast(dict[str, Any], ready)
    _reject_nonfinite_tree(frozen, loaded=None)
    return frozen


def _reject_nonfinite_tree(
    value: object, *, loaded: object | None, path: tuple[object, ...] = ()
) -> None:
    if isinstance(value, float) and not math.isfinite(value):
        line, column = _location(loaded, path)
        raise PolicyError(
            "non-finite numbers are not allowed",
            line=line,
            column=column,
            path=_path_text(path),
        )
    if isinstance(value, Mapping):
        mapping = cast(Mapping[object, object], value)
        for key, item in mapping.items():
            _reject_nonfinite_tree(item, loaded=loaded, path=(*path, key))
        return
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        sequence = cast(Sequence[object], value)
        for index, item in enumerate(sequence):
            _reject_nonfinite_tree(item, loaded=loaded, path=(*path, index))


def _location(loaded: object | None, path: tuple[object, ...]) -> tuple[int | None, int | None]:
    if loaded is None:
        return None, None
    line_for = getattr(loaded, "line_for", None)
    column_for = getattr(loaded, "column_for", None)
    line = None if line_for is None else line_for(path)
    column = None if column_for is None else column_for(path)
    return (None if line is None else int(line), None if column is None else int(column))


def _format_error(message: str, *, line: int | None, column: int | None, path: str) -> str:
    location: list[str] = []
    if line is not None:
        location.append(f"line {line}")
    if column is not None:
        location.append(f"column {column}")
    if path:
        location.append(path)
    if not location:
        return message
    return f"{': '.join(location)}: {message}"


def _path_text(path: tuple[object, ...]) -> str:
    parts: list[str] = []
    for item in path:
        if isinstance(item, int):
            if not parts:
                parts.append(f"[{item}]")
            else:
                parts[-1] = f"{parts[-1]}[{item}]"
        else:
            parts.append(str(item))
    return ".".join(parts)
