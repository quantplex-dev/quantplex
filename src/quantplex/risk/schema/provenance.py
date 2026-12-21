"""Lightweight provenance for output tables.

A :class:`RunRecord` stores the hash of the exact table it describes, the
hashes of its inputs, library and dependency versions, parameters
(including conventions and seed), snapshot metadata, and a caller-supplied
timezone-aware UTC timestamp. Identical inputs produce identical records.
The library never fills the timestamp from the clock.

pandas ``attrs`` can carry a record onto a derived table. Verification
recomputes the table hash and the record hash and rejects a stale or
tampered record.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import re
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from importlib import metadata
from typing import Any, cast

import pandas as pd

from quantplex.risk.schema.errors import ProvenanceError, StaleRunRecordError
from quantplex.risk.schema.tables import (
    UNIT_ATTR,
    canonical_as_of,
    copy_frame,
    mark_read_only,
    require_utc_timestamp,
)

RUN_RECORD_ATTR = "quantplex_run_record"
HASH_SCHEME = "quantplex.risk.schema.hash.v1"
_HEX = re.compile(r"^[0-9a-f]{64}$")

_DEPENDENCIES = (
    "numpy",
    "pandas",
    "scipy",
    "PyYAML",
    "jsonschema",
    "arch",
    "statsmodels",
)


class FrozenMap(Mapping[str, Any]):
    """Immutable mapping that survives ``copy.deepcopy``."""

    def __init__(self, values: Mapping[str, Any]) -> None:
        self._data = {str(key): _freeze_value(value) for key, value in values.items()}

    def __getitem__(self, key: str) -> Any:
        return self._data[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self._data)

    def __len__(self) -> int:
        return len(self._data)

    def __hash__(self) -> int:
        return hash(_canonical_json(_thaw_value(self)))

    def __eq__(self, other: object) -> bool:
        if isinstance(other, Mapping):
            return bool(_thaw_value(self) == _thaw_value(cast(object, other)))
        return NotImplemented

    def __repr__(self) -> str:
        return f"FrozenMap({_thaw_value(self)!r})"

    def __copy__(self) -> FrozenMap:
        return FrozenMap({key: _thaw_value(value) for key, value in self._data.items()})

    def __deepcopy__(self, memo: dict[int, object]) -> FrozenMap:
        copied = FrozenMap(
            {key: copy.deepcopy(_thaw_value(value), memo) for key, value in self.items()}
        )
        memo[id(self)] = copied
        return copied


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
    hash_scheme :
        Version tag of the hashing scheme.
    record_hash :
        SHA-256 of the canonical record payload.
    as_of :
        Canonical ISO date or UTC timestamp of the snapshot.
    contract :
        Contract kind, ``positions`` or ``constituents``.
    on_missing :
        Missing-data policy recorded with the snapshot.
    etf :
        Fund identifier for a constituents snapshot, otherwise ``None``.
    policy_checksum :
        Canonical checksum of the policy in force, or ``None`` when no
        policy was supplied.
    """

    table_hash: str
    input_hashes: Mapping[str, str]
    inputs_hash: str
    library_version: str
    dependency_versions: Mapping[str, str]
    parameters: Mapping[str, Any]
    timestamp: datetime
    hash_scheme: str
    record_hash: str
    as_of: str
    contract: str
    on_missing: str
    etf: str | None = None
    policy_checksum: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "table_hash", _require_hex(self.table_hash, label="table_hash"))
        object.__setattr__(self, "inputs_hash", _require_hex(self.inputs_hash, label="inputs_hash"))
        object.__setattr__(
            self, "input_hashes", FrozenMap(_require_input_hashes(self.input_hashes))
        )
        object.__setattr__(
            self,
            "dependency_versions",
            FrozenMap(
                _require_string_mapping(self.dependency_versions, label="dependency_versions")
            ),
        )
        object.__setattr__(self, "parameters", FrozenMap(_require_parameters(self.parameters)))
        object.__setattr__(self, "timestamp", require_utc_timestamp(self.timestamp))
        if self.hash_scheme != HASH_SCHEME:
            raise ProvenanceError(f"hash_scheme must be {HASH_SCHEME!r}")
        if self.contract not in {"positions", "constituents", "table"}:
            raise ProvenanceError("contract must be 'positions', 'constituents', or 'table'")
        if self.on_missing not in {"raise", "propagate"}:
            raise ProvenanceError("on_missing must be 'raise' or 'propagate'")
        etf_value = cast(object, self.etf)
        if etf_value is not None and not isinstance(etf_value, str):
            raise ProvenanceError("etf must be a string or None")
        checksum = _require_policy_checksum(self.policy_checksum)
        object.__setattr__(self, "policy_checksum", checksum)
        stored_policy = self.input_hashes.get("policy")
        if checksum is None and stored_policy is not None:
            raise ProvenanceError("input_hashes['policy'] requires policy_checksum")
        if checksum is not None and stored_policy is not None and stored_policy != checksum:
            raise ProvenanceError("input_hashes['policy'] conflicts with policy_checksum")
        expected = _record_hash(self)
        if self.record_hash:
            if self.record_hash != expected:
                raise ProvenanceError("record_hash does not match the record fields")
        object.__setattr__(self, "record_hash", expected)

    def __hash__(self) -> int:
        return hash(self.record_hash)

    @classmethod
    def build(
        cls,
        table: pd.DataFrame,
        *,
        timestamp: object,
        parameters: Mapping[str, Any],
        input_hashes: Mapping[str, str] | None = None,
        as_of: str = "",
        contract: str = "table",
        on_missing: str = "raise",
        etf: str | None = None,
        policy_checksum: str | None = None,
    ) -> RunRecord:
        """Build a record for ``table``.

        Parameters
        ----------
        table :
            Output table. The hash covers values, index, columns, dtypes, and
            declared units metadata.
        timestamp :
            Caller-supplied timezone-aware UTC timestamp.
        parameters :
            Must include ``conventions`` and ``seed``.
        input_hashes :
            Optional input checksums.
        as_of :
            Canonical snapshot date or UTC timestamp.
        contract :
            Contract kind.
        on_missing :
            Missing-data policy.
        etf :
            Fund identifier for constituents.
        policy_checksum :
            Optional canonical policy checksum. When given, it is stored on
            the record and also entered in ``input_hashes`` under ``policy``.
        """
        params = _require_parameters(parameters)
        hashes = _require_input_hashes(input_hashes)
        checksum = _require_policy_checksum(policy_checksum)
        existing = hashes.get("policy")
        if checksum is not None and existing is not None and existing != checksum:
            raise ProvenanceError("input_hashes['policy'] conflicts with policy_checksum")
        if checksum is None and existing is not None:
            checksum = existing
        if checksum is not None:
            hashes = dict(hashes)
            hashes["policy"] = checksum
        return cls(
            table_hash=hash_table(table),
            input_hashes=hashes,
            inputs_hash=_hash_mapping(hashes),
            library_version=_library_version(),
            dependency_versions=_dependency_versions(),
            parameters=params,
            timestamp=require_utc_timestamp(timestamp),
            hash_scheme=HASH_SCHEME,
            record_hash="",
            as_of=as_of,
            contract=contract,
            on_missing=on_missing,
            etf=etf,
            policy_checksum=checksum,
        )

    def to_dict(self) -> dict[str, Any]:
        """Return a plain dictionary of this record."""
        return {
            "table_hash": self.table_hash,
            "input_hashes": _thaw_value(self.input_hashes),
            "inputs_hash": self.inputs_hash,
            "library_version": self.library_version,
            "dependency_versions": _thaw_value(self.dependency_versions),
            "parameters": _thaw_value(self.parameters),
            "timestamp": _canonical_timestamp(self.timestamp),
            "hash_scheme": self.hash_scheme,
            "record_hash": self.record_hash,
            "as_of": self.as_of,
            "contract": self.contract,
            "on_missing": self.on_missing,
            "etf": self.etf,
            "policy_checksum": self.policy_checksum,
        }

    def to_json(self) -> str:
        """Return canonical JSON for this record."""
        return _canonical_json(self.to_dict())

    def verify(self, table: pd.DataFrame) -> None:
        """Raise if ``table`` is not the table this record describes."""
        verify_run_record(table, self)


def hash_table(table: object) -> str:
    """Return a deterministic SHA-256 hex digest of ``table``.

    The digest covers column names, canonical dtypes, index metadata, typed
    values, and declared units. ``-0.0`` hashes as ``0.0``. All NaN payloads
    share one marker. String dtypes share one ``string`` tag.
    """
    if not isinstance(table, pd.DataFrame):
        raise ProvenanceError("hash_table requires a pandas DataFrame")
    payload = {
        "columns": [str(name) for name in table.columns],
        "dtypes": [_canonical_dtype(dtype) for dtype in table.dtypes],
        "index": _canonical_index(table.index),
        "data": {
            str(name): [_canonical_value(value) for value in table[name].tolist()]
            for name in table.columns
        },
        "units": _canonical_units(table),
        "hash_scheme": HASH_SCHEME,
    }
    return hash_bytes(_canonical_json(payload).encode("utf-8"))


def hash_bytes(payload: bytes) -> str:
    """Return the SHA-256 hex digest of ``payload``."""
    return hashlib.sha256(payload).hexdigest()


def attach_run_record(
    table: pd.DataFrame, record: RunRecord, *, freeze: bool = True
) -> pd.DataFrame:
    """Return a copy of ``table`` with an independent ``record`` on ``attrs``."""
    attached = copy_frame(table)
    attached.attrs[RUN_RECORD_ATTR] = RunRecord(**_record_kwargs(record.to_dict()))
    if freeze:
        mark_read_only(attached)
    return attached


def run_record_from_table(table: pd.DataFrame) -> RunRecord:
    """Return the :class:`RunRecord` stored on ``table.attrs``."""
    record = table.attrs.get(RUN_RECORD_ATTR)
    if not isinstance(record, RunRecord):
        raise ProvenanceError("table attrs do not carry a RunRecord")
    return record


def verify_policy_checksum(record: object, policy_or_checksum: object) -> None:
    """Raise if ``record`` does not carry the policy checksum.

    A :class:`~quantplex.risk.schema.policy.Policy` is rehashed from its
    content. The stored ``checksum`` attribute is not trusted. The record
    hash, ``policy_checksum``, and ``input_hashes['policy']`` must agree.
    """
    if not isinstance(record, RunRecord):
        raise ProvenanceError("record must be a RunRecord")
    expected_record = _record_hash(record)
    if record.record_hash != expected_record:
        raise ProvenanceError("record_hash does not match the record fields")
    expected = _policy_digest(policy_or_checksum)
    if record.policy_checksum != expected:
        raise ProvenanceError("RunRecord policy checksum does not match the policy")
    stored = record.input_hashes.get("policy")
    if stored != expected:
        raise ProvenanceError("RunRecord input hash for policy does not match the policy")


def verify_run_record(table: pd.DataFrame, record: object | None = None) -> RunRecord:
    """Check that ``record`` still describes ``table``.

    If ``record`` is omitted, the record is read from ``table.attrs``. A
    record that pandas copied onto a derived or modified table fails because
    the stored table hash no longer matches. Tampered provenance fields fail
    the record-hash check.
    """
    current = record if record is not None else run_record_from_table(table)
    if not isinstance(current, RunRecord):
        raise ProvenanceError("record must be a RunRecord")
    expected_record = _record_hash(current)
    if current.record_hash != expected_record:
        raise StaleRunRecordError("RunRecord provenance hash does not match; the record is stale")
    actual = hash_table(table)
    if actual != current.table_hash:
        raise StaleRunRecordError(
            "RunRecord table hash does not match the table; the record is stale"
        )
    return current


def snapshot_as_of(value: object) -> str:
    """Return canonical ``as_of`` text for a run record."""
    from quantplex.risk.schema.tables import normalize_as_of

    return canonical_as_of(normalize_as_of(value))


def _record_kwargs(payload: Mapping[str, Any]) -> dict[str, Any]:
    timestamp = payload["timestamp"]
    if isinstance(timestamp, str):
        parsed = datetime.fromisoformat(timestamp.replace("Z", "+00:00"))
    else:
        parsed = require_utc_timestamp(timestamp)
    return {
        "table_hash": payload["table_hash"],
        "input_hashes": payload["input_hashes"],
        "inputs_hash": payload["inputs_hash"],
        "library_version": payload["library_version"],
        "dependency_versions": payload["dependency_versions"],
        "parameters": payload["parameters"],
        "timestamp": parsed,
        "hash_scheme": payload["hash_scheme"],
        "record_hash": payload["record_hash"],
        "as_of": payload["as_of"],
        "contract": payload["contract"],
        "on_missing": payload["on_missing"],
        "etf": payload["etf"],
        "policy_checksum": payload.get("policy_checksum"),
    }


def _record_hash(record: RunRecord) -> str:
    payload = {
        "table_hash": record.table_hash,
        "inputs_hash": record.inputs_hash,
        "input_hashes": _thaw_value(record.input_hashes),
        "library_version": record.library_version,
        "dependency_versions": _thaw_value(record.dependency_versions),
        "parameters": _thaw_value(record.parameters),
        "timestamp": _canonical_timestamp(record.timestamp),
        "hash_scheme": record.hash_scheme,
        "as_of": record.as_of,
        "contract": record.contract,
        "on_missing": record.on_missing,
        "etf": record.etf,
        "policy_checksum": record.policy_checksum,
    }
    return hash_bytes(_canonical_json(payload).encode("utf-8"))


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
        cleaned[key] = _require_json_value(value, label=f"parameters[{key!r}]")
    if cleaned["conventions"] is None or cleaned["seed"] is None:
        raise ProvenanceError("parameters conventions and seed must not be None")
    return cleaned


def _require_policy_checksum(policy_checksum: object) -> str | None:
    if policy_checksum is None:
        return None
    return _require_hex(policy_checksum, label="policy_checksum")


def _policy_digest(policy_or_checksum: object) -> str:
    if isinstance(policy_or_checksum, str):
        return _require_hex(policy_or_checksum, label="policy_checksum")
    verifier = getattr(policy_or_checksum, "verify", None)
    mapper = getattr(policy_or_checksum, "to_mapping", None)
    if callable(verifier) and callable(mapper):
        verifier()
        from quantplex.risk.schema.policy import policy_checksum

        return policy_checksum(cast(Any, mapper()))
    raise ProvenanceError("policy_or_checksum must be a Policy or a SHA-256 hex digest")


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
        cleaned[key] = _require_hex(value, label=f"input_hashes[{key!r}]")
    return cleaned


def _require_string_mapping(values: object, *, label: str) -> dict[str, str]:
    if not isinstance(values, Mapping):
        raise ProvenanceError(f"{label} must be a mapping")
    cleaned: dict[str, str] = {}
    items = list(cast(Mapping[object, object], values).items())
    for key, value in items:
        if not isinstance(key, str) or not isinstance(value, str):
            raise ProvenanceError(f"{label} keys and values must be strings")
        cleaned[key] = value
    return cleaned


def _require_hex(value: object, *, label: str) -> str:
    if not isinstance(value, str) or _HEX.fullmatch(value) is None:
        raise ProvenanceError(f"{label} must be a SHA-256 hex digest")
    return value


def _require_json_value(value: object, *, label: str) -> Any:
    if value is None or isinstance(value, (str, bool)):
        return value
    if isinstance(value, int) and not isinstance(value, bool):
        return int(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ProvenanceError(f"{label} must be a finite JSON number")
        return float(value)
    if isinstance(value, Mapping):
        nested: dict[str, Any] = {}
        items = list(cast(Mapping[object, object], value).items())
        for key, item in items:
            if not isinstance(key, str):
                raise ProvenanceError(f"{label} keys must be strings")
            nested[key] = _require_json_value(item, label=f"{label}.{key}")
        return nested
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        sequence = list(cast(Sequence[object], value))
        return [_require_json_value(item, label=label) for item in sequence]
    raise ProvenanceError(f"{label} must be JSON-serializable")


def _freeze_value(value: object) -> Any:
    if isinstance(value, Mapping):
        frozen: dict[str, Any] = {}
        items = list(cast(Mapping[object, object], value).items())
        for key, item in items:
            frozen[str(key)] = _freeze_value(item)
        return FrozenMap(frozen)
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        sequence = list(cast(Sequence[object], value))
        return tuple(_freeze_value(item) for item in sequence)
    return value


def _thaw_value(value: object) -> Any:
    if isinstance(value, FrozenMap):
        return {key: _thaw_value(item) for key, item in value.items()}
    if isinstance(value, Mapping):
        thawed: dict[str, Any] = {}
        items = list(cast(Mapping[object, object], value).items())
        for key, item in items:
            thawed[str(key)] = _thaw_value(item)
        return thawed
    if isinstance(value, tuple):
        sequence = list(cast(Sequence[object], value))
        return [_thaw_value(item) for item in sequence]
    return value


def _hash_mapping(values: Mapping[str, str]) -> str:
    return hash_bytes(_canonical_json(dict(values)).encode("utf-8"))


def _canonical_json(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def _canonical_timestamp(value: datetime) -> str:
    utc = require_utc_timestamp(value)
    return utc.isoformat().replace("+00:00", "Z")


def _canonical_dtype(dtype: object) -> str:
    text = str(dtype)
    if text in {"object", "string", "str", "string[python]", "string[pyarrow]"} or text.startswith(
        "string["
    ):
        return "string"
    if text in {"float64", "Float64"}:
        return "float64"
    if text in {"int64", "Int64"}:
        return "int64"
    if text in {"bool", "boolean"}:
        return "bool"
    return text


def _canonical_index(index: pd.Index) -> dict[str, object]:
    timezone_name = getattr(index, "tz", None)
    return {
        "names": list(index.names),
        "dtype": _canonical_dtype(index.dtype),
        "timezone": None if timezone_name is None else str(timezone_name),
        "values": [_canonical_value(value) for value in index.tolist()],
    }


def _canonical_units(table: pd.DataFrame) -> object:
    declared = table.attrs.get(UNIT_ATTR)
    if declared is None:
        return None
    if not isinstance(declared, Mapping):
        raise ProvenanceError(f"attrs[{UNIT_ATTR!r}] must be a mapping")
    units: dict[str, object] = {}
    items = list(cast(Mapping[object, object], declared).items())
    for key, item in items:
        units[str(key)] = item
    return units


def _canonical_value(value: object) -> dict[str, object]:
    if value is None:
        return {"t": "missing"}
    try:
        missing = pd.isna(value)
    except (TypeError, ValueError):
        missing = False
    if isinstance(missing, (bool, int)) and bool(missing):
        return {"t": "missing"}
    if isinstance(value, bool):
        return {"t": "bool", "v": value}
    if isinstance(value, int) and not isinstance(value, bool):
        return {"t": "int", "v": int(value)}
    if isinstance(value, float):
        if math.isnan(value):
            return {"t": "missing"}
        number = 0.0 if value == 0.0 else float(value)
        return {"t": "float", "v": number}
    if isinstance(value, str):
        return {"t": "str", "v": value}
    if isinstance(value, pd.Timestamp):
        return {"t": "timestamp", "v": value.isoformat()}
    return {"t": type(value).__name__, "v": str(value)}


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
