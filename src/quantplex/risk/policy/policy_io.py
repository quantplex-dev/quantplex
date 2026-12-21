"""Load, dump, checksum, and diff declarative YAML policies.

Loading uses the strict YAML dialect and the packaged JSON Schema. Dumping
writes a canonical YAML document. Diffs are deterministic and keyed by
field path.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal, TypeGuard, cast

from quantplex.risk.policy.yaml_strict import load_strict_yaml
from quantplex.risk.schema.policy import Policy, PolicyError, canonical_policy_mapping, parse_policy
from quantplex.risk.schema.policy import policy_checksum as policy_checksum


@dataclass(frozen=True)
class PolicyChange:
    """One deterministic difference between two policies."""

    path: str
    kind: Literal["added", "removed", "changed"]
    before: object
    after: object


def load_policy(source: str | Path) -> Policy:
    """Load a policy from a filesystem path or from YAML text.

    A :class:`~pathlib.Path` is read as UTF-8. A string that names an
    existing file is also read as a path. Any other string is treated as
    YAML text.
    """
    text, origin = _read_source(source)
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

    The dump uses block style, sorted keys, and no comments. Reloading it
    yields the same canonical checksum.
    """
    mapping = canonical_policy_mapping(policy)
    import yaml

    dumped = yaml.safe_dump(
        mapping,
        sort_keys=True,
        default_flow_style=False,
        allow_unicode=False,
    )
    return dumped


def diff_policies(left: Policy, right: Policy) -> tuple[PolicyChange, ...]:
    """Return a deterministic diff of two policies.

    Paths are sorted. Limit entries are compared by list index after each
    policy has been canonicalised.
    """
    changes: list[PolicyChange] = []
    _diff_value(
        canonical_policy_mapping(left),
        canonical_policy_mapping(right),
        path="",
        changes=changes,
    )
    changes.sort(key=lambda item: (item.path, item.kind))
    return tuple(changes)


def _read_source(source: object) -> tuple[str, str]:
    if isinstance(source, Path):
        return source.read_text(encoding="utf-8"), str(source)
    if not isinstance(source, str):
        raise PolicyError("policy source must be a path or YAML text")
    candidate = Path(source)
    if candidate.is_file():
        return candidate.read_text(encoding="utf-8"), str(candidate)
    return source, "<string>"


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
                changes.append(PolicyChange(child, "added", None, right_map[key]))
            elif key not in right_map:
                changes.append(PolicyChange(child, "removed", left_map[key], None))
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
                changes.append(PolicyChange(child, "added", None, right_list[index]))
            elif index >= len(right_list):
                changes.append(PolicyChange(child, "removed", left_list[index], None))
            else:
                _diff_value(left_list[index], right_list[index], path=child, changes=changes)
        return
    changes.append(PolicyChange(path, "changed", left, right))


def _as_dict(value: object) -> dict[str, object] | None:
    if type(value) is dict:
        return cast(dict[str, object], value)
    return None


def _is_list(value: object) -> TypeGuard[list[object]]:
    return isinstance(value, list)
