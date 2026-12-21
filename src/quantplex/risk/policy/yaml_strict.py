"""Strict YAML loader that blocks YAML 1.1 footguns.

PyYAML implements YAML 1.1. That dialect reads ``1e-2`` as a string, ``NO``
as false, and ``1:30`` as the integer 90. Duplicate keys overwrite in
silence. This loader inspects parser events before any alias expansion,
reports a 1-based line and column, and rejects those forms. Anchors,
aliases, merge keys, and explicit tags are rejected up front. Only
unquoted ``true`` and ``false`` are booleans. Numeric limits must be plain
finite numbers.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping
from datetime import date
from typing import Any

from quantplex.risk.schema.policy import PolicyError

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
    r"^\d{4}-\d{2}-\d{2}[Tt]\d{2}:\d{2}:\d{2}(?:\.\d{1,6})?(?:[Zz]|[+-]\d{2}:\d{2})$"
)
_NULLS = frozenset({"", "~", "null", "Null", "NULL"})
_NONFINITE = frozenset(
    {
        ".nan",
        ".NaN",
        ".NAN",
        ".inf",
        ".Inf",
        ".INF",
        "+.inf",
        "+.Inf",
        "+.INF",
        "-.inf",
        "-.Inf",
        "-.INF",
    }
)
_MAX_DEPTH = 32
_MAX_NODES = 10_000


class LoadedYaml:
    """Parsed YAML document plus path-to-line and path-to-column maps."""

    def __init__(
        self,
        data: object,
        lines: Mapping[tuple[object, ...], int],
        columns: Mapping[tuple[object, ...], int] | None = None,
    ) -> None:
        self.data = data
        self.lines = dict(lines)
        self.columns = dict(columns or {})

    def line_for(self, path: tuple[object, ...]) -> int | None:
        """Return the line of ``path``, or of the nearest recorded parent."""
        return _nearest(self.lines, path)

    def column_for(self, path: tuple[object, ...]) -> int | None:
        """Return the column of ``path``, or of the nearest recorded parent."""
        return _nearest(self.columns, path)


def load_strict_yaml(text: object) -> LoadedYaml:
    """Parse ``text`` with the strict policy dialect.

    Raises
    ------
    PolicyError
        The document is empty, malformed, or uses a blocked YAML form.
    """
    if not isinstance(text, str):
        raise PolicyError("policy YAML must be a string")
    yaml = _yaml()
    try:
        _reject_unsafe_events(text)
        loader = yaml.SafeLoader(text)
        try:
            node = loader.get_single_node()
            if node is None:
                raise PolicyError("policy YAML is empty", line=1, column=1)
            _reject_unsafe_nodes(node)
            lines: dict[tuple[object, ...], int] = {}
            columns: dict[tuple[object, ...], int] = {}
            data = _construct(node, path=(), lines=lines, columns=columns, depth=0, count=[0])
        finally:
            loader.dispose()
    except PolicyError:
        raise
    except RecursionError as exc:
        raise PolicyError("YAML nesting is too deep", line=1, column=1) from exc
    except yaml.YAMLError as exc:
        mark = getattr(exc, "problem_mark", None)
        line = None if mark is None else int(mark.line) + 1
        column = None if mark is None else int(mark.column) + 1
        raise PolicyError(f"invalid YAML: {exc}", line=line, column=column) from exc
    return LoadedYaml(data, lines, columns)


def _reject_unsafe_events(text: str) -> None:
    yaml = _yaml()
    depth = 0
    nodes = 0
    try:
        for event in yaml.parse(text):
            name = type(event).__name__
            mark = getattr(event, "start_mark", None)
            line = None if mark is None else int(mark.line) + 1
            column = None if mark is None else int(mark.column) + 1
            if name == "AliasEvent":
                raise PolicyError("YAML aliases are not allowed", line=line, column=column)
            anchor = getattr(event, "anchor", None)
            if anchor:
                raise PolicyError("YAML anchors are not allowed", line=line, column=column)
            tag = getattr(event, "tag", None)
            if tag:
                raise PolicyError(
                    f"explicit YAML tag {tag} is not allowed",
                    line=line,
                    column=column,
                )
            if name in {"MappingStartEvent", "SequenceStartEvent"}:
                depth += 1
                nodes += 1
                if depth > _MAX_DEPTH:
                    raise PolicyError("YAML nesting is too deep", line=line, column=column)
            elif name in {"MappingEndEvent", "SequenceEndEvent"}:
                depth = max(depth - 1, 0)
            elif name == "ScalarEvent":
                nodes += 1
                if event.value == "<<":
                    raise PolicyError("YAML merge keys are not allowed", line=line, column=column)
            if nodes > _MAX_NODES:
                raise PolicyError("YAML document has too many nodes", line=line, column=column)
    except PolicyError:
        raise
    except RecursionError as exc:
        raise PolicyError("YAML nesting is too deep", line=1, column=1) from exc
    except yaml.YAMLError as exc:
        mark = getattr(exc, "problem_mark", None)
        line = None if mark is None else int(mark.line) + 1
        column = None if mark is None else int(mark.column) + 1
        raise PolicyError(f"invalid YAML: {exc}", line=line, column=column) from exc


def _reject_unsafe_nodes(node: Any, *, depth: int = 0, count: list[int] | None = None) -> None:
    mapping_node, scalar_node, sequence_node = _node_types()
    seen = [0] if count is None else count
    seen[0] += 1
    line = int(node.start_mark.line) + 1
    column = int(node.start_mark.column) + 1
    if seen[0] > _MAX_NODES:
        raise PolicyError("YAML document has too many nodes", line=line, column=column)
    if depth > _MAX_DEPTH:
        raise PolicyError("YAML nesting is too deep", line=line, column=column)
    if getattr(node, "anchor", None):
        raise PolicyError("YAML anchors are not allowed", line=line, column=column)
    if isinstance(node, mapping_node):
        for key_node, value_node in node.value:
            if isinstance(key_node, scalar_node) and key_node.value == "<<":
                raise PolicyError(
                    "YAML merge keys are not allowed",
                    line=int(key_node.start_mark.line) + 1,
                    column=int(key_node.start_mark.column) + 1,
                )
            _reject_unsafe_nodes(key_node, depth=depth + 1, count=seen)
            _reject_unsafe_nodes(value_node, depth=depth + 1, count=seen)
        return
    if isinstance(node, sequence_node):
        for child in node.value:
            _reject_unsafe_nodes(child, depth=depth + 1, count=seen)


def _construct(
    node: Any,
    *,
    path: tuple[object, ...],
    lines: dict[tuple[object, ...], int],
    columns: dict[tuple[object, ...], int],
    depth: int,
    count: list[int],
) -> Any:
    mapping_node, scalar_node, sequence_node = _node_types()
    line = int(node.start_mark.line) + 1
    column = int(node.start_mark.column) + 1
    lines[path] = line
    columns[path] = column
    count[0] += 1
    if count[0] > _MAX_NODES:
        raise PolicyError("YAML document has too many nodes", line=line, column=column)
    if depth > _MAX_DEPTH:
        raise PolicyError("YAML nesting is too deep", line=line, column=column)
    if isinstance(node, mapping_node):
        return _construct_mapping(
            node, path=path, lines=lines, columns=columns, depth=depth, count=count
        )
    if isinstance(node, sequence_node):
        items: list[Any] = []
        for index, child in enumerate(node.value):
            items.append(
                _construct(
                    child,
                    path=(*path, index),
                    lines=lines,
                    columns=columns,
                    depth=depth + 1,
                    count=count,
                )
            )
        return items
    if isinstance(node, scalar_node):
        return _construct_scalar(node, path=path, line=line, column=column)
    raise PolicyError("unsupported YAML node", line=line, column=column, path=_format_path(path))


def _construct_mapping(
    node: Any,
    *,
    path: tuple[object, ...],
    lines: dict[tuple[object, ...], int],
    columns: dict[tuple[object, ...], int],
    depth: int,
    count: list[int],
) -> dict[str, Any]:
    mapping: dict[str, Any] = {}
    seen: dict[str, int] = {}
    for key_node, value_node in node.value:
        key_line = int(key_node.start_mark.line) + 1
        key_column = int(key_node.start_mark.column) + 1
        key = _construct_key(key_node, path=path, key_line=key_line, key_column=key_column)
        if key == "<<":
            raise PolicyError(
                "YAML merge keys are not allowed",
                line=key_line,
                column=key_column,
                path=_format_path((*path, key)),
            )
        if key in seen:
            raise PolicyError(
                f"duplicate key {key!r} (first defined on line {seen[key]})",
                line=key_line,
                column=key_column,
                path=_format_path((*path, key)),
            )
        seen[key] = key_line
        mapping[key] = _construct(
            value_node,
            path=(*path, key),
            lines=lines,
            columns=columns,
            depth=depth + 1,
            count=count,
        )
        lines.setdefault((*path, key), key_line)
        columns.setdefault((*path, key), key_column)
    return mapping


def _construct_key(node: Any, *, path: tuple[object, ...], key_line: int, key_column: int) -> str:
    _, scalar_node, _ = _node_types()
    if not isinstance(node, scalar_node):
        raise PolicyError(
            "mapping keys must be strings",
            line=key_line,
            column=key_column,
            path=_format_path(path),
        )
    raw = node.value
    if _is_plain(node):
        _reject_footguns(raw, line=key_line, column=key_column, path=_format_path(path), key=True)
        if raw in _YAML11_BOOLS or raw in {"true", "false"}:
            raise PolicyError(
                f"mapping key {raw!r} is not a string; quote the key if a label is intended",
                line=key_line,
                column=key_column,
                path=_format_path(path),
            )
    if not isinstance(raw, str) or raw == "":
        raise PolicyError(
            "mapping keys must be non-empty strings",
            line=key_line,
            column=key_column,
            path=_format_path(path),
        )
    return raw


def _construct_scalar(node: Any, *, path: tuple[object, ...], line: int, column: int) -> Any:
    raw = node.value
    field = _format_path(path)
    if not _is_plain(node):
        return raw
    _reject_footguns(raw, line=line, column=column, path=field, key=False)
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
            raise PolicyError(
                f"invalid date {raw!r}", line=line, column=column, path=field
            ) from exc
    if _TIMESTAMP.fullmatch(raw):
        return raw
    if _INT.fullmatch(raw):
        try:
            return int(raw)
        except ValueError as exc:
            raise PolicyError(
                f"invalid integer {raw!r}", line=line, column=column, path=field
            ) from exc
    if _FLOAT.fullmatch(raw) and "." in raw:
        try:
            value = float(raw)
        except OverflowError as exc:
            raise PolicyError(
                "non-finite numbers are not allowed",
                line=line,
                column=column,
                path=field,
            ) from exc
        if not math.isfinite(value):
            raise PolicyError(
                "non-finite numbers are not allowed",
                line=line,
                column=column,
                path=field,
            )
        return value
    return raw


def _reject_footguns(raw: str, *, line: int, column: int, path: str, key: bool) -> None:
    role = "key" if key else "value"
    if raw in _NONFINITE:
        raise PolicyError(
            f"non-finite YAML {role} {raw!r} is not allowed",
            line=line,
            column=column,
            path=path,
        )
    if raw in _YAML11_BOOLS:
        raise PolicyError(
            f"YAML 1.1 boolean {role} {raw!r} is not allowed; use unquoted true or false",
            line=line,
            column=column,
            path=path,
        )
    if _SCI_WITHOUT_DOT.fullmatch(raw):
        raise PolicyError(
            f"scientific notation {raw!r} is read as a string by YAML 1.1; "
            "write a plain number with a decimal point, such as 1.0e-2 or 0.01",
            line=line,
            column=column,
            path=path,
        )
    if _UNIT_SUFFIX.fullmatch(raw):
        raise PolicyError(
            f"unit-suffixed {role} {raw!r} is not allowed; write a plain number "
            "and set unit to decimal, percent, bps, currency, or days",
            line=line,
            column=column,
            path=path,
        )
    if _SEXAGESIMAL.fullmatch(raw):
        raise PolicyError(
            f"sexagesimal {role} {raw!r} is not allowed; YAML 1.1 would read it as an integer",
            line=line,
            column=column,
            path=path,
        )


def _is_plain(node: Any) -> bool:
    return node.style in {None, ""}


def _yaml() -> Any:
    import yaml

    return yaml


def _node_types() -> tuple[Any, Any, Any]:
    from yaml.nodes import MappingNode, ScalarNode, SequenceNode

    return MappingNode, ScalarNode, SequenceNode


def _nearest(values: Mapping[tuple[object, ...], int], path: tuple[object, ...]) -> int | None:
    current = path
    while True:
        if current in values:
            return values[current]
        if not current:
            return values.get(())
        current = current[:-1]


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
