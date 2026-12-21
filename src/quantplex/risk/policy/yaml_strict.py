"""Strict YAML loader that blocks YAML 1.1 footguns.

PyYAML implements YAML 1.1. That dialect reads ``1e-2`` as a string, ``NO``
as false, and ``1:30`` as the integer 90. Duplicate keys overwrite in
silence. This loader inspects the composed node tree, reports a 1-based
line number, and rejects those forms. Only unquoted ``true`` and ``false``
are booleans. Numeric limits must be plain numbers.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from datetime import date, datetime
from typing import Any

from quantplex.risk.schema.policy import PolicyError

# YAML 1.1 boolean words other than the strict true/false pair.
_YAML11_BOOLS = frozenset(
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
    }
)
_SCI_WITHOUT_DOT = re.compile(r"^[+-]?(?:\d+)[eE][+-]?\d+$")
_UNIT_SUFFIX = re.compile(
    r"^[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?\s*(?:%|bps?|percent|pct)$",
    re.IGNORECASE,
)
_SEXAGESIMAL = re.compile(r"^[-+]?[0-9][0-9_]*(?::[0-5]?[0-9])+$")
_INT = re.compile(r"^[-+]?(?:0|[1-9][0-9]*)$")
_FLOAT = re.compile(r"^[-+]?(?:(?:\d+\.\d*|\.\d+)(?:[eE][+-]?\d+)?|\d+(?:[eE][+-]?\d+))$")
_DATE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_TIMESTAMP = re.compile(
    r"^\d{4}-\d{2}-\d{2}[Tt ]\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:?\d{2})?$"
)
_NULLS = frozenset({"", "~", "null", "Null", "NULL"})


class LoadedYaml:
    """Parsed YAML document plus a path-to-line map."""

    def __init__(self, data: object, lines: Mapping[tuple[object, ...], int]) -> None:
        self.data = data
        self.lines = dict(lines)

    def line_for(self, path: tuple[object, ...]) -> int | None:
        """Return the line of ``path``, or of the nearest recorded parent."""
        current = path
        while True:
            if current in self.lines:
                return self.lines[current]
            if not current:
                return self.lines.get(())
            current = current[:-1]


def load_strict_yaml(text: object) -> LoadedYaml:
    """Parse ``text`` with the strict policy dialect.

    Raises
    ------
    PolicyError
        The document is empty, malformed, or uses a blocked YAML 1.1 form.
    """
    if not isinstance(text, str):
        raise PolicyError("policy YAML must be a string")
    source = text
    yaml = _yaml()
    loader = yaml.SafeLoader(source)
    try:
        try:
            node = loader.get_single_node()
        except yaml.YAMLError as exc:
            mark = getattr(exc, "problem_mark", None)
            line = None if mark is None else int(mark.line) + 1
            raise PolicyError(f"invalid YAML: {exc}", line=line) from exc
        if node is None:
            raise PolicyError("policy YAML is empty", line=1)
        lines: dict[tuple[object, ...], int] = {}
        data = _construct(node, path=(), lines=lines)
    finally:
        loader.dispose()
    return LoadedYaml(data, lines)


def _construct(
    node: Any,
    *,
    path: tuple[object, ...],
    lines: dict[tuple[object, ...], int],
) -> Any:
    mapping_node, scalar_node, sequence_node = _node_types()
    line = int(node.start_mark.line) + 1
    lines[path] = line
    if isinstance(node, mapping_node):
        return _construct_mapping(node, path=path, lines=lines, line=line)
    if isinstance(node, sequence_node):
        items: list[Any] = []
        for index, child in enumerate(node.value):
            items.append(_construct(child, path=(*path, index), lines=lines))
        return items
    if isinstance(node, scalar_node):
        return _construct_scalar(node, path=path, line=line)
    raise PolicyError("unsupported YAML node", line=line, path=_format_path(path))


def _construct_mapping(
    node: Any,
    *,
    path: tuple[object, ...],
    lines: dict[tuple[object, ...], int],
    line: int,
) -> dict[str, Any]:
    mapping: dict[str, Any] = {}
    seen: dict[str, int] = {}
    for key_node, value_node in node.value:
        key_line = int(key_node.start_mark.line) + 1
        key = _construct_key(key_node, path=path, key_line=key_line)
        if key in seen:
            raise PolicyError(
                f"duplicate key {key!r} (first defined on line {seen[key]})",
                line=key_line,
                path=_format_path((*path, key)),
            )
        seen[key] = key_line
        mapping[key] = _construct(value_node, path=(*path, key), lines=lines)
        lines.setdefault((*path, key), key_line)
    return mapping


def _construct_key(node: Any, *, path: tuple[object, ...], key_line: int) -> str:
    _, scalar_node, _ = _node_types()
    if not isinstance(node, scalar_node):
        raise PolicyError(
            "mapping keys must be strings",
            line=key_line,
            path=_format_path(path),
        )
    raw = node.value
    if _is_plain(node):
        _reject_footguns(raw, line=key_line, path=_format_path(path), key=True)
        if raw in _YAML11_BOOLS or raw in {"true", "false"}:
            raise PolicyError(
                f"mapping key {raw!r} is not a string; quote the key if a label is intended",
                line=key_line,
                path=_format_path(path),
            )
    if not isinstance(raw, str) or raw == "":
        raise PolicyError(
            "mapping keys must be non-empty strings",
            line=key_line,
            path=_format_path(path),
        )
    return raw


def _construct_scalar(node: Any, *, path: tuple[object, ...], line: int) -> Any:
    raw = node.value
    field = _format_path(path)
    if (
        node.tag
        and node.tag.startswith("!")
        and node.tag
        not in {
            "!",
            "tag:yaml.org,2002:str",
            "tag:yaml.org,2002:int",
            "tag:yaml.org,2002:float",
            "tag:yaml.org,2002:bool",
            "tag:yaml.org,2002:null",
            "tag:yaml.org,2002:timestamp",
        }
    ):
        raise PolicyError(f"unsupported YAML tag {node.tag}", line=line, path=field)
    if not _is_plain(node):
        return raw
    _reject_footguns(raw, line=line, path=field, key=False)
    if raw in _NULLS:
        return None
    if raw == "true":
        return True
    if raw == "false":
        return False
    if _DATE.fullmatch(raw):
        try:
            return date.fromisoformat(raw)
        except ValueError as exc:
            raise PolicyError(f"invalid date {raw!r}", line=line, path=field) from exc
    if _TIMESTAMP.fullmatch(raw):
        return _parse_timestamp(raw, line=line, path=field)
    if _INT.fullmatch(raw):
        return int(raw)
    if _FLOAT.fullmatch(raw) and "." in raw:
        value = float(raw)
        if value != value or value in {float("inf"), float("-inf")}:
            raise PolicyError("non-finite numbers are not allowed", line=line, path=field)
        return value
    return raw


def _reject_footguns(raw: str, *, line: int, path: str, key: bool) -> None:
    role = "key" if key else "value"
    if raw in _YAML11_BOOLS:
        raise PolicyError(
            f"YAML 1.1 boolean {role} {raw!r} is not allowed; use unquoted true or false",
            line=line,
            path=path,
        )
    if _SCI_WITHOUT_DOT.fullmatch(raw):
        raise PolicyError(
            f"scientific notation {raw!r} is read as a string by YAML 1.1; "
            "write a plain number with a decimal point, such as 1.0e-2 or 0.01",
            line=line,
            path=path,
        )
    if _UNIT_SUFFIX.fullmatch(raw):
        raise PolicyError(
            f"unit-suffixed {role} {raw!r} is not allowed; write a plain number "
            "and set unit to decimal, percent, bps, or currency",
            line=line,
            path=path,
        )
    if _SEXAGESIMAL.fullmatch(raw):
        raise PolicyError(
            f"sexagesimal {role} {raw!r} is not allowed; YAML 1.1 would read it as an integer",
            line=line,
            path=path,
        )


def _parse_timestamp(raw: str, *, line: int, path: str) -> datetime:
    text = raw.replace("t", "T").replace(" ", "T")
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError as exc:
        raise PolicyError(f"invalid timestamp {raw!r}", line=line, path=path) from exc
    if parsed.tzinfo is None or parsed.tzinfo.utcoffset(parsed) is None:
        raise PolicyError(
            "timestamp must be timezone-aware",
            line=line,
            path=path,
        )
    return parsed


def _is_plain(node: Any) -> bool:
    return node.style in {None, ""}


def _yaml() -> Any:
    import yaml

    return yaml


def _node_types() -> tuple[Any, Any, Any]:
    from yaml.nodes import MappingNode, ScalarNode, SequenceNode

    return MappingNode, ScalarNode, SequenceNode


def _format_path(path: tuple[object, ...]) -> str:
    if not path:
        return ""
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
