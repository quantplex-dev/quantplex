"""Lightweight provenance for output tables.

A :class:`RunRecord` stores the hash of the exact table it describes, the
hashes of its inputs, library and dependency versions, parameters
(including conventions and seed), and a caller-supplied timezone-aware UTC
timestamp. Identical inputs produce identical records. The library never
fills the timestamp from the clock.

pandas ``attrs`` can carry a record onto a derived table. Verification
recomputes the table hash and rejects that record as stale.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime
from importlib import metadata
from typing import Any, cast

import pandas as pd

from quantplex.risk.schema.errors import ProvenanceError, StaleRunRecordError
from quantplex.risk.schema.tables import copy_frame, require_utc_timestamp

RUN_RECORD_ATTR = "quantplex_run_record"

_DEPENDENCIES = (
    "numpy",
    "pandas",
    "scipy",
    "PyYAML",
    "arch",
    "statsmodels",
)


@dataclass(frozen=True)
class RunRecord:
    """Provenance for one output table.

    Parameters
    ----------
    table_hash :
        SHA-256 of the exact table this record describes.
    input_hashes :
        Checksums of the inputs, keyed by input name.
    inputs_hash :
        SHA-256 of the canonical ``input_hashes`` mapping.
    library_version :
        Installed ``quantplex`` version.
    dependency_versions :
        Versions of the risk extra's direct dependencies.
    parameters :
        Caller parameters. Must include ``conventions`` and ``seed``.
    timestamp :
        Caller-supplied timezone-aware UTC timestamp.
    """

    table_hash: str
    input_hashes: Mapping[str, str]
    inputs_hash: str
    library_version: str
    dependency_versions: Mapping[str, str]
    parameters: Mapping[str, Any]
    timestamp: datetime

    def __post_init__(self) -> None:
        # pandas copies ``attrs`` with deepcopy. A mappingproxy cannot be copied,
        # so the record stores ordinary dicts.
        object.__setattr__(self, "input_hashes", dict(self.input_hashes))
        object.__setattr__(self, "dependency_versions", dict(self.dependency_versions))
        object.__setattr__(self, "parameters", dict(self.parameters))
        object.__setattr__(self, "timestamp", require_utc_timestamp(self.timestamp))

    @classmethod
    def build(
        cls,
        table: pd.DataFrame,
        *,
        timestamp: object,
        parameters: Mapping[str, Any],
        input_hashes: Mapping[str, str] | None = None,
    ) -> RunRecord:
        """Build a record for ``table``.

        Parameters
        ----------
        table :
            Output table. The hash covers values, index, columns, and dtypes,
            not ``attrs``.
        timestamp :
            Caller-supplied timezone-aware UTC timestamp.
        parameters :
            Must include ``conventions`` and ``seed``.
        input_hashes :
            Optional input checksums.
        """
        params = _require_parameters(parameters)
        hashes = _require_input_hashes(input_hashes)
        return cls(
            table_hash=hash_table(table),
            input_hashes=hashes,
            inputs_hash=_hash_mapping(hashes),
            library_version=_library_version(),
            dependency_versions=_dependency_versions(),
            parameters=params,
            timestamp=require_utc_timestamp(timestamp),
        )

    def verify(self, table: pd.DataFrame) -> None:
        """Raise if ``table`` is not the table this record describes."""
        verify_run_record(table, self)


def hash_table(table: object) -> str:
    """Return a deterministic SHA-256 hex digest of ``table``.

    The digest covers column names, dtypes, index, and values. It ignores
    ``attrs``, so attaching a record does not change the hash.
    """
    if not isinstance(table, pd.DataFrame):
        raise ProvenanceError("hash_table requires a pandas DataFrame")
    hasher = hashlib.sha256()
    hasher.update(_canonical_json(list(map(str, table.columns))).encode("utf-8"))
    hasher.update(_canonical_json([str(dtype) for dtype in table.dtypes]).encode("utf-8"))
    hasher.update(str(table.index.name).encode("utf-8"))
    hasher.update(str(table.index.dtype).encode("utf-8"))
    timezone = getattr(table.index, "tz", None)
    hasher.update(str(timezone).encode("utf-8"))
    hashed = pd.util.hash_pandas_object(table, index=True)
    hasher.update(hashed.to_numpy().tobytes())
    return hasher.hexdigest()


def hash_bytes(payload: bytes) -> str:
    """Return the SHA-256 hex digest of ``payload``."""
    return hashlib.sha256(payload).hexdigest()


def attach_run_record(table: pd.DataFrame, record: RunRecord) -> pd.DataFrame:
    """Return a copy of ``table`` with ``record`` stored on ``attrs``."""
    attached = copy_frame(table)
    attached.attrs[RUN_RECORD_ATTR] = record
    return attached


def run_record_from_table(table: pd.DataFrame) -> RunRecord:
    """Return the :class:`RunRecord` stored on ``table.attrs``."""
    record = table.attrs.get(RUN_RECORD_ATTR)
    if not isinstance(record, RunRecord):
        raise ProvenanceError("table attrs do not carry a RunRecord")
    return record


def verify_run_record(table: pd.DataFrame, record: object | None = None) -> RunRecord:
    """Check that ``record`` still describes ``table``.

    If ``record`` is omitted, the record is read from ``table.attrs``. A
    record that pandas copied onto a derived or modified table fails because
    the stored table hash no longer matches.
    """
    current = record if record is not None else run_record_from_table(table)
    if not isinstance(current, RunRecord):
        raise ProvenanceError("record must be a RunRecord")
    actual = hash_table(table)
    if actual != current.table_hash:
        raise StaleRunRecordError(
            "RunRecord table hash does not match the table; the record is stale"
        )
    return current


def _require_parameters(parameters: object) -> dict[str, Any]:
    if not isinstance(parameters, Mapping):
        raise ProvenanceError("parameters must be a mapping")
    missing = [key for key in ("conventions", "seed") if key not in parameters]
    if missing:
        joined = ", ".join(missing)
        raise ProvenanceError(f"parameters must include {joined}")
    cleaned: dict[str, Any] = {}
    items = list(cast(Mapping[object, object], parameters).items())
    for key, value in items:
        if not isinstance(key, str):
            raise ProvenanceError("parameters keys must be strings")
        cleaned[key] = value
    return cleaned


def _require_input_hashes(input_hashes: object) -> dict[str, str]:
    if input_hashes is None:
        return {}
    if not isinstance(input_hashes, Mapping):
        raise ProvenanceError("input_hashes must be a mapping")
    cleaned: dict[str, str] = {}
    items = list(cast(Mapping[object, object], input_hashes).items())
    for key, value in items:
        if not isinstance(key, str) or not isinstance(value, str):
            raise ProvenanceError("input_hashes keys and values must be strings")
        cleaned[key] = value
    return cleaned


def _hash_mapping(values: Mapping[str, str]) -> str:
    return hash_bytes(_canonical_json(dict(values)).encode("utf-8"))


def _canonical_json(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)


def _library_version() -> str:
    try:
        return metadata.version("quantplex")
    except metadata.PackageNotFoundError:
        from quantplex import __version__

        return __version__


def _dependency_versions() -> dict[str, str]:
    versions: dict[str, str] = {}
    for name in _DEPENDENCIES:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError as exc:
            raise ProvenanceError(f"dependency {name} is not installed") from exc
    return versions
