"""Declarative policy contract validated against the packaged JSON Schema.

``policy.schema.json`` is the source of truth. Validation uses the
``jsonschema`` library. The canonical checksum is independent of YAML
whitespace, comments, and key ordering.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime
from importlib.resources import files
from typing import Any, cast

from quantplex.risk.schema.errors import AsOfError, NaiveTimestampError, SchemaError
from quantplex.risk.schema.tables import normalize_as_of

POLICY_SCHEMA_RESOURCE = "policy.schema.json"
_UNITS = frozenset({"decimal", "percent", "bps", "currency"})


class PolicyError(SchemaError):
    """A policy file failed loading, typing, or schema validation.

    Parameters
    ----------
    message :
        What failed.
    line :
        1-based line number in the YAML source, when known.
    path :
        Field path such as ``limits[0].value``. Empty for a document-level
        error.
    """

    def __init__(self, message: str, *, line: int | None = None, path: str = "") -> None:
        self.message = message
        self.line = line
        self.path = path
        super().__init__(_format_error(message, line=line, path=path))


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
        Plain number. The unit is declared separately.
    unit :
        ``decimal``, ``percent``, ``bps``, or ``currency``.
    tier :
        Optional tier index for a tiered limit.
    """

    name: str
    metric: str
    value: float
    unit: str
    tier: int | None = None


@dataclass(frozen=True)
class Policy:
    """A validated, versioned risk policy.

    Parameters
    ----------
    schema_version :
        Policy schema version.
    policy_version :
        Caller-assigned version label.
    effective_date :
        Calendar date or timezone-aware timestamp.
    limits :
        Named monitoring limits.
    checksum :
        Canonical SHA-256 of the policy mapping.
    """

    schema_version: int
    policy_version: str
    effective_date: date | datetime
    limits: tuple[PolicyLimit, ...]
    checksum: str

    def to_mapping(self) -> dict[str, Any]:
        """Return the canonical mapping used for checksums and diffs."""
        return canonical_policy_mapping(self)


def load_policy_schema() -> dict[str, Any]:
    """Return the packaged JSON Schema document."""
    resource = files("quantplex.risk.resources").joinpath(POLICY_SCHEMA_RESOURCE)
    payload = json.loads(resource.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise PolicyError("policy schema must be a JSON object")
    return cast(dict[str, Any], payload)


def policy_schema_validator() -> Any:
    """Return a Draft 2020-12 validator for the packaged schema."""
    validator_cls, schema_error = _jsonschema()
    schema = load_policy_schema()
    try:
        validator_cls.check_schema(schema)
    except schema_error as exc:
        raise PolicyError(f"packaged policy schema is invalid: {exc.message}") from exc
    return validator_cls(schema)


def _jsonschema() -> tuple[Any, Any]:
    from jsonschema import Draft202012Validator  # type: ignore[import-untyped]
    from jsonschema.exceptions import SchemaError as JsonSchemaError  # type: ignore[import-untyped]

    return Draft202012Validator, JsonSchemaError


def parse_policy(data: object, *, loaded: object | None = None) -> Policy:
    """Validate ``data`` against the JSON Schema and return a :class:`Policy`."""
    if not isinstance(data, Mapping):
        line = None if loaded is None else _line_for(loaded, ())
        raise PolicyError("policy must be a mapping", line=line)
    json_data: object = _json_ready(cast(object, data))
    validator: Any = policy_schema_validator()
    errors = sorted(
        validator.iter_errors(json_data),
        key=lambda item: list(item.absolute_path),
    )
    if errors:
        raise _schema_error(errors[0], loaded=loaded)
    mapping = cast(Mapping[str, Any], data)
    effective = _effective_date(mapping["effective_date"], loaded=loaded)
    limits = _limits(mapping["limits"], loaded=loaded)
    policy = Policy(
        schema_version=int(mapping["schema_version"]),
        policy_version=str(mapping["policy_version"]),
        effective_date=effective,
        limits=limits,
        checksum="",
    )
    checksum = policy_checksum(policy)
    return Policy(
        schema_version=policy.schema_version,
        policy_version=policy.policy_version,
        effective_date=policy.effective_date,
        limits=policy.limits,
        checksum=checksum,
    )


def canonical_policy_mapping(policy: Policy | Mapping[str, Any]) -> dict[str, Any]:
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
            limits.append(item)
        return {
            "schema_version": policy.schema_version,
            "policy_version": policy.policy_version,
            "effective_date": _canonical_effective_date(policy.effective_date),
            "limits": limits,
        }
    parsed = parse_policy(policy)
    return canonical_policy_mapping(parsed)


def policy_checksum(policy: Policy | Mapping[str, Any]) -> str:
    """Return the canonical SHA-256 hex digest of ``policy``.

    The digest ignores YAML whitespace, comments, and key ordering. It
    covers schema version, policy version, effective date, and limits.
    """
    mapping = canonical_policy_mapping(policy)
    payload = json.dumps(mapping, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _limits(raw_limits: object, *, loaded: object | None) -> tuple[PolicyLimit, ...]:
    if not isinstance(raw_limits, Sequence) or isinstance(raw_limits, (str, bytes)):
        line = None if loaded is None else _line_for(loaded, ("limits",))
        raise PolicyError("limits must be a list", line=line, path="limits")
    limits: list[PolicyLimit] = []
    names: set[str] = set()
    items = cast(Sequence[object], raw_limits)
    for index, item in enumerate(items):
        path = ("limits", index)
        line = None if loaded is None else _line_for(loaded, path)
        if not isinstance(item, Mapping):
            raise PolicyError("limit must be a mapping", line=line, path=_path_text(path))
        mapping_item = cast(Mapping[str, object], item)
        name = str(mapping_item["name"])
        if name in names:
            raise PolicyError(
                f"duplicate limit name {name!r}",
                line=line,
                path=_path_text((*path, "name")),
            )
        names.add(name)
        unit = str(mapping_item["unit"])
        if unit not in _UNITS:
            raise PolicyError(
                f"unknown unit {unit!r}",
                line=None if loaded is None else _line_for(loaded, (*path, "unit")),
                path=_path_text((*path, "unit")),
            )
        value = mapping_item["value"]
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise PolicyError(
                "limit value must be a plain number",
                line=None if loaded is None else _line_for(loaded, (*path, "value")),
                path=_path_text((*path, "value")),
            )
        tier_raw = mapping_item.get("tier")
        if tier_raw is None:
            tier = None
        elif isinstance(tier_raw, bool) or not isinstance(tier_raw, int):
            raise PolicyError(
                "tier must be an integer",
                line=None if loaded is None else _line_for(loaded, (*path, "tier")),
                path=_path_text((*path, "tier")),
            )
        else:
            tier = tier_raw
        limits.append(
            PolicyLimit(
                name=name,
                metric=str(mapping_item["metric"]),
                value=float(value),
                unit=unit,
                tier=tier,
            )
        )
    return tuple(limits)


def _effective_date(value: object, *, loaded: object | None) -> date | datetime:
    line = None if loaded is None else _line_for(loaded, ("effective_date",))
    if isinstance(value, str):
        return _parse_effective_date_text(value, line=line)
    try:
        normalised = normalize_as_of(value)
    except NaiveTimestampError as exc:
        raise PolicyError(str(exc), line=line, path="effective_date") from exc
    except AsOfError as exc:
        raise PolicyError(
            "effective_date must be a calendar date or a timezone-aware timestamp",
            line=line,
            path="effective_date",
        ) from exc
    if isinstance(normalised, datetime):
        return normalised
    return normalised


def _parse_effective_date_text(value: str, *, line: int | None) -> date | datetime:
    try:
        if "T" in value or " " in value:
            text = value.replace("Z", "+00:00")
            parsed = datetime.fromisoformat(text)
            if parsed.tzinfo is None or parsed.tzinfo.utcoffset(parsed) is None:
                raise NaiveTimestampError("effective_date timestamp must be timezone-aware")
            return parsed
        return date.fromisoformat(value)
    except NaiveTimestampError as exc:
        raise PolicyError(str(exc), line=line, path="effective_date") from exc
    except ValueError as exc:
        raise PolicyError(
            "effective_date must be a calendar date or a timezone-aware timestamp",
            line=line,
            path="effective_date",
        ) from exc


def _schema_error(error: Any, *, loaded: object | None) -> PolicyError:
    path = tuple(error.absolute_path)
    line = None if loaded is None else _line_for(loaded, path)
    field = _path_text(path)
    message = error.message
    if error.validator == "required":
        message = f"required field is missing ({error.message})"
    return PolicyError(message, line=line, path=field)


def _json_ready(value: object) -> Any:
    if isinstance(value, Mapping):
        mapping = cast(Mapping[object, object], value)
        return {str(key): _json_ready(item) for key, item in mapping.items()}
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        sequence = cast(Sequence[object], value)
        return [_json_ready(item) for item in sequence]
    if isinstance(value, datetime):
        return _canonical_effective_date(value)
    if isinstance(value, date):
        return value.isoformat()
    return value


def _canonical_effective_date(value: date | datetime) -> str:
    if isinstance(value, datetime):
        return value.isoformat()
    return value.isoformat()


def _canonical_number(value: float) -> int | float:
    if value.is_integer():
        return int(value)
    return value


def _line_for(loaded: object, path: tuple[object, ...]) -> int | None:
    finder = getattr(loaded, "line_for", None)
    if finder is None:
        return None
    line = finder(path)
    if line is None:
        return None
    return int(line)


def _format_error(message: str, *, line: int | None, path: str) -> str:
    location: list[str] = []
    if line is not None:
        location.append(f"line {line}")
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
