"""Load, dump, checksum, and diff declarative YAML policies.

``load_policy`` reads a filesystem path. ``load_policy_yaml`` reads YAML
text. Dumping writes a canonical YAML document that quotes strict-loader
footgun tokens. Diffs match limits by unique name.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, TypeGuard, cast

from quantplex.risk.policy.yaml_strict import load_strict_yaml
from quantplex.risk.schema.policy import Policy, PolicyError, canonical_policy_mapping, parse_policy
from quantplex.risk.schema.policy import policy_checksum as policy_checksum

_FOOTGUN_STRINGS = frozenset(
    {
        "yes",
        "Yes",
        "YES",
        "no",
        "No",
        "NO",
        "on",
        "On",
        "ON",
        "off",
        "Off",
        "OFF",
        "y",
        "Y",
        "n",
        "N",
        "True",
        "TRUE",
        "False",
        "FALSE",
        "true",
        "false",
        "null",
        "Null",
        "NULL",
        "~",
        "<<",
        ".nan",
        ".inf",
        "+.inf",
        "-.inf",
    }
)


@dataclass(frozen=True)
class PolicyChange:
    """One deterministic difference between two policies."""

    path: str
    kind: Literal["added", "removed", "changed"]
    before: object
    after: object


def load_policy(path: str | os.PathLike[str]) -> Policy:
    """Load a policy from a filesystem path.

    YAML text belongs in :func:`load_policy_yaml`. Path errors are wrapped
    in :class:`~quantplex.risk.schema.policy.PolicyError`.
    """
    origin = os.fspath(path)
    try:
        text = Path(origin).read_text(encoding="utf-8")
    except FileNotFoundError as exc:
        raise PolicyError(f"policy file not found: {origin}") from exc
    except UnicodeDecodeError as exc:
        raise PolicyError(f"policy file is not valid UTF-8: {origin}") from exc
    except OSError as exc:
        raise PolicyError(f"cannot read policy file {origin}: {exc}") from exc
    loaded = load_strict_yaml(text)
    try:
        return parse_policy(loaded.data, loaded=loaded)
    except PolicyError:
        raise
    except Exception as exc:
        raise PolicyError(f"failed to load policy from {origin}: {exc}") from exc


def load_policy_yaml(text: str) -> Policy:
    """Load a policy from YAML text."""
    loaded = load_strict_yaml(text)
    return parse_policy(loaded.data, loaded=loaded)


def dump_policy(policy: Policy) -> str:
    """Return canonical YAML for ``policy``.

    Strings that the strict loader would treat as YAML 1.1 footguns are
    quoted so reloading the dump yields the same canonical checksum.
    """
    mapping = canonical_policy_mapping(policy)
    yaml = _yaml()
    dumped = yaml.dump(
        mapping,
        Dumper=_policy_dumper(),
        sort_keys=True,
        default_flow_style=False,
        allow_unicode=False,
    )
    if not isinstance(dumped, str):
        raise PolicyError("policy dump did not produce text")
    return dumped


def diff_policies(left: Policy, right: Policy) -> tuple[PolicyChange, ...]:
    """Return a deterministic diff of two policies.

    Limits are matched by unique name. An order-only change is reported as
    ``limits.order``. ``before`` and ``after`` payloads are immutable.
    """
    changes: list[PolicyChange] = []
    left_map = canonical_policy_mapping(left)
    right_map = canonical_policy_mapping(right)
    _diff_policies(left_map, right_map, changes)
    changes.sort(key=lambda item: (item.path, item.kind))
    return tuple(changes)


def _diff_policies(
    left: Mapping[str, Any], right: Mapping[str, Any], changes: list[PolicyChange]
) -> None:
    keys = sorted((set(left) | set(right)) - {"limits"}, key=str)
    for key in keys:
        if key not in left:
            changes.append(PolicyChange(str(key), "added", None, _freeze(right[key])))
        elif key not in right:
            changes.append(PolicyChange(str(key), "removed", _freeze(left[key]), None))
        else:
            _diff_value(left[key], right[key], path=str(key), changes=changes)
    _diff_limits(left.get("limits", []), right.get("limits", []), changes)


def _diff_limits(left: object, right: object, changes: list[PolicyChange]) -> None:
    left_limits = _named_limits(left)
    right_limits = _named_limits(right)
    left_order = tuple(left_limits)
    right_order = tuple(right_limits)
    if left_order != right_order and set(left_order) == set(right_order):
        changes.append(PolicyChange("limits.order", "changed", left_order, right_order))
    for name in sorted(set(left_limits) | set(right_limits)):
        path = f"limits[{name}]"
        if name not in left_limits:
            changes.append(PolicyChange(path, "added", None, _freeze(right_limits[name])))
        elif name not in right_limits:
            changes.append(PolicyChange(path, "removed", _freeze(left_limits[name]), None))
        else:
            _diff_value(left_limits[name], right_limits[name], path=path, changes=changes)


def _named_limits(value: object) -> dict[str, dict[str, object]]:
    if not isinstance(value, list):
        return {}
    named: dict[str, dict[str, object]] = {}
    items = cast(list[object], value)
    for item in items:
        mapping = _as_dict(item)
        if mapping is None:
            continue
        named[str(mapping.get("name", ""))] = mapping
    return named


def _diff_value(
    left: object,
    right: object,
    *,
    path: str,
    changes: list[PolicyChange],
) -> None:
    if left == right:
        return
    left_map = _as_dict(left)
    right_map = _as_dict(right)
    if left_map is not None and right_map is not None:
        keys = sorted(set(left_map) | set(right_map), key=str)
        for key in keys:
            child = str(key) if not path else f"{path}.{key}"
            if key not in left_map:
                changes.append(PolicyChange(child, "added", None, _freeze(right_map[key])))
            elif key not in right_map:
                changes.append(PolicyChange(child, "removed", _freeze(left_map[key]), None))
            else:
                _diff_value(left_map[key], right_map[key], path=child, changes=changes)
        return
    if _is_list(left) and _is_list(right):
        left_list = list(left)
        right_list = list(right)
        length = max(len(left_list), len(right_list))
        for index in range(length):
            child = f"{path}[{index}]" if path else f"[{index}]"
            if index >= len(left_list):
                changes.append(PolicyChange(child, "added", None, _freeze(right_list[index])))
            elif index >= len(right_list):
                changes.append(PolicyChange(child, "removed", _freeze(left_list[index]), None))
            else:
                _diff_value(left_list[index], right_list[index], path=child, changes=changes)
        return
    changes.append(PolicyChange(path, "changed", _freeze(left), _freeze(right)))


def _freeze(value: object) -> object:
    mapping = _as_dict(value)
    if mapping is not None:
        return tuple((key, _freeze(item)) for key, item in sorted(mapping.items()))
    if _is_list(value):
        return tuple(_freeze(item) for item in value)
    return value


def _as_dict(value: object) -> dict[str, object] | None:
    if type(value) is dict:
        return cast(dict[str, object], value)
    return None


def _is_list(value: object) -> TypeGuard[list[object]]:
    return isinstance(value, list)


def _yaml() -> Any:
    import yaml

    return yaml


def _policy_dumper() -> Any:
    yaml = _yaml()

    def represent_str(dumper: Any, data: str) -> Any:
        style = "'" if _must_quote(data) else None
        return dumper.represent_scalar("tag:yaml.org,2002:str", data, style=style)

    dumper: Any = type("PolicyDumper", (yaml.SafeDumper,), {})
    dumper.add_representer(str, represent_str)
    return dumper


def _must_quote(text: str) -> bool:
    if text in _FOOTGUN_STRINGS:
        return True
    if text[:1] in {"&", "*", "!"}:
        return True
    import re

    if re.fullmatch(r"^[+-]?(?:\d+)[eE][+-]?\d+$", text):
        return True
    if re.fullmatch(
        r"^[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?\s*(?:%|bps?|percent|pct)$",
        text,
        flags=re.IGNORECASE,
    ):
        return True
    if re.fullmatch(r"^[-+]?[0-9][0-9_]*(?::[0-5]?[0-9])+$", text):
        return True
    return False
