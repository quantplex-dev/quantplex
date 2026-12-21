"""Vendor-neutral flat-file adapter.

Loads positions and factor-model bundles from CSV files in one directory.
The layout is this package's own design:

* ``positions.csv``
* ``exposures.csv``
* ``factor_returns.csv``
* ``factor_covariance.csv``
* ``specific_risk.csv``
* ``factor_model.json`` with ``return_unit`` and ``annualisation_factor``

Identifier, kind, currency, and factor labels are read as strings, so an
all-digit CUSIP, the ticker ``NA``, and numeric factor names keep their
text. Factor-return dates must be ISO-8601 calendar dates.

The adapter does not read a vendor file format and does not claim
compatibility with a commercial risk system. If a later note names
Axioma by SimCorp, that name identifies the product only. QuantPlex is
not affiliated with SimCorp. Public class, module, and schema names stay
vendor-neutral. Field names in this adapter come from this package's
table contracts, not from vendor documentation.
"""

from __future__ import annotations

import io
import json
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any, cast

import pandas as pd

from quantplex.risk.schema.errors import SchemaError
from quantplex.risk.schema.factors import (
    FactorModelBundle,
    parse_annualisation_factor,
    parse_return_unit,
)
from quantplex.risk.schema.positions import Positions
from quantplex.risk.schema.provenance import hash_bytes

_POSITIONS_FILE = "positions.csv"
_EXPOSURES_FILE = "exposures.csv"
_FACTOR_RETURNS_FILE = "factor_returns.csv"
_FACTOR_COVARIANCE_FILE = "factor_covariance.csv"
_SPECIFIC_RISK_FILE = "specific_risk.csv"
_FACTOR_MODEL_FILE = "factor_model.json"
_ISO_DATE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_METADATA_KEYS = frozenset({"return_unit", "annualisation_factor"})
_STRING_COLUMNS = frozenset({"identifier", "identifier_kind", "currency", "factor", "date"})


class FlatFileAdapter:
    """Load schema contracts from CSV files in ``directory``."""

    def __init__(self, directory: str | Path) -> None:
        self._directory = Path(directory)

    @property
    def directory(self) -> Path:
        """Directory that holds the flat files."""
        return self._directory

    def load_positions(
        self,
        *,
        as_of: object,
        timestamp: object,
        parameters: Mapping[str, Any],
        input_hashes: Mapping[str, str] | None = None,
        on_missing: str = "raise",
    ) -> Positions:
        """Read ``positions.csv`` and return a frozen positions contract."""
        payload, digest = self._read_file(_POSITIONS_FILE)
        frame = _read_identifier_csv(payload, name=_POSITIONS_FILE)
        hashes = _merge_hashes(input_hashes, {_POSITIONS_FILE: digest})
        return Positions.from_table(
            frame,
            as_of=as_of,
            timestamp=timestamp,
            parameters=parameters,
            input_hashes=hashes,
            on_missing=on_missing,
        )

    def load_factor_model(
        self,
        *,
        as_of: object,
        timestamp: object,
        parameters: Mapping[str, Any],
        input_hashes: Mapping[str, str] | None = None,
        on_missing: str = "raise",
    ) -> FactorModelBundle:
        """Read the factor-model files and return a frozen bundle."""
        exposures_payload, exposures_digest = self._read_file(_EXPOSURES_FILE)
        returns_payload, returns_digest = self._read_file(_FACTOR_RETURNS_FILE)
        covariance_payload, covariance_digest = self._read_file(_FACTOR_COVARIANCE_FILE)
        specific_payload, specific_digest = self._read_file(_SPECIFIC_RISK_FILE)
        meta_payload, meta_digest = self._read_file(_FACTOR_MODEL_FILE)
        metadata = _read_factor_metadata(meta_payload, name=_FACTOR_MODEL_FILE)
        hashes = _merge_hashes(
            input_hashes,
            {
                _EXPOSURES_FILE: exposures_digest,
                _FACTOR_RETURNS_FILE: returns_digest,
                _FACTOR_COVARIANCE_FILE: covariance_digest,
                _SPECIFIC_RISK_FILE: specific_digest,
                _FACTOR_MODEL_FILE: meta_digest,
            },
        )
        return FactorModelBundle.from_tables(
            exposures=_read_identifier_csv(exposures_payload, name=_EXPOSURES_FILE),
            factor_returns=_read_factor_returns_csv(returns_payload, name=_FACTOR_RETURNS_FILE),
            factor_covariance=_read_factor_csv(covariance_payload, name=_FACTOR_COVARIANCE_FILE),
            specific_risk=_read_identifier_csv(specific_payload, name=_SPECIFIC_RISK_FILE),
            as_of=as_of,
            return_unit=metadata["return_unit"],
            annualisation_factor=metadata["annualisation_factor"],
            timestamp=timestamp,
            parameters=parameters,
            input_hashes=hashes,
            on_missing=on_missing,
        )

    def _require_directory(self) -> Path:
        if not self._directory.exists():
            raise SchemaError(f"flat-file adapter directory does not exist: {self._directory}")
        if not self._directory.is_dir():
            raise SchemaError(f"flat-file adapter path is not a directory: {self._directory}")
        return self._directory.resolve()

    def _read_file(self, name: str) -> tuple[bytes, str]:
        root = self._require_directory()
        path = self._directory / name
        if not path.exists():
            raise SchemaError(f"flat-file adapter is missing {name}")
        resolved = path.resolve()
        try:
            resolved.relative_to(root)
        except ValueError as exc:
            raise SchemaError(
                f"flat-file adapter path escapes the adapter directory: {name}"
            ) from exc
        if not resolved.is_file():
            raise SchemaError(f"flat-file adapter is missing {name}")
        try:
            payload = resolved.read_bytes()
        except OSError as exc:
            raise SchemaError(f"flat-file adapter could not read {name}") from exc
        return payload, hash_bytes(payload)


def _read_csv(payload: bytes, *, name: str) -> pd.DataFrame:
    try:
        text = payload.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise SchemaError(f"{name}: file must be UTF-8") from exc
    try:
        header = pd.read_csv(io.StringIO(text), nrows=0, keep_default_na=False)
        dtype = {column: "string" for column in header.columns if str(column) in _STRING_COLUMNS}
        frame = pd.read_csv(
            io.StringIO(text),
            dtype=dtype,
            keep_default_na=False,
        )
    except (pd.errors.EmptyDataError, pd.errors.ParserError, ValueError, KeyError) as exc:
        raise SchemaError(f"{name}: CSV could not be parsed") from exc
    return frame


def _read_identifier_csv(payload: bytes, *, name: str) -> pd.DataFrame:
    frame = _read_csv(payload, name=name)
    if "identifier" not in frame.columns:
        raise SchemaError(f"{name}: required column 'identifier' is missing")
    frame = frame.set_index("identifier")
    frame.index = pd.Index([str(label) for label in frame.index], name="identifier")
    return _coerce_numeric(frame, name=name)


def _read_factor_csv(payload: bytes, *, name: str) -> pd.DataFrame:
    frame = _read_csv(payload, name=name)
    if "factor" not in frame.columns:
        raise SchemaError(f"{name}: required column 'factor' is missing")
    frame = frame.set_index("factor")
    frame.index = pd.Index([str(label) for label in frame.index], name="factor")
    frame.columns = pd.Index([str(column) for column in frame.columns])
    return _coerce_numeric(frame, name=name)


def _read_factor_returns_csv(payload: bytes, *, name: str) -> pd.DataFrame:
    frame = _read_csv(payload, name=name)
    if "date" not in frame.columns:
        raise SchemaError(f"{name}: required column 'date' is missing")
    labels = [str(value) for value in frame["date"].tolist()]
    if not labels:
        raise SchemaError(f"{name}: factor returns must be non-empty")
    for label in labels:
        if _ISO_DATE.fullmatch(label) is None:
            raise SchemaError(f"{name}: factor return dates must be ISO-8601 calendar dates")
    try:
        dates = pd.to_datetime(labels, format="%Y-%m-%d", utc=False)
    except (ValueError, TypeError) as exc:
        raise SchemaError(f"{name}: factor return dates must be ISO-8601 calendar dates") from exc
    frame = frame.drop(columns=["date"])
    frame.columns = pd.Index([str(column) for column in frame.columns])
    index = pd.DatetimeIndex(dates, name="date")
    if index.tz is not None:
        raise SchemaError(f"{name}: factor return dates must be timezone-naive")
    frame.index = index
    return _coerce_numeric(frame, name=name)


def _coerce_numeric(frame: pd.DataFrame, *, name: str) -> pd.DataFrame:
    converted = frame.copy()
    for column in converted.columns:
        if str(column) in {"identifier_kind", "currency"}:
            converted[column] = converted[column].astype("string")
            continue
        values: list[float] = []
        for raw in converted[column].tolist():
            if raw is None or raw == "" or (isinstance(raw, float) and pd.isna(raw)):
                values.append(float("nan"))
                continue
            values.append(_parse_strict_float(raw, name=name, column=str(column)))
        converted[column] = pd.Series(values, index=converted.index, dtype="float64")
    return converted


def _parse_strict_float(raw: object, *, name: str, column: str) -> float:
    text = str(raw).strip()
    if "_" in text:
        raise SchemaError(f"{name}: column {column!r} must be numeric")
    try:
        number = float(text)
    except (TypeError, ValueError) as exc:
        raise SchemaError(f"{name}: column {column!r} must be numeric") from exc
    return number


def _unique_json_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    payload: dict[str, object] = {}
    for key, value in pairs:
        if key in payload:
            raise SchemaError(f"factor_model.json: duplicate metadata key {key!r}")
        payload[key] = value
    return payload


def _read_factor_metadata(payload: bytes, *, name: str) -> dict[str, Any]:
    try:
        text = payload.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise SchemaError(f"{name}: metadata must be UTF-8") from exc
    try:
        parsed = json.loads(text, object_pairs_hook=_unique_json_object)
    except json.JSONDecodeError as exc:
        raise SchemaError(f"{name}: metadata must be JSON") from exc
    if not isinstance(parsed, dict):
        raise SchemaError(f"{name}: metadata must be a JSON object")
    metadata = cast(dict[str, object], parsed)
    unknown = sorted(set(metadata) - _METADATA_KEYS)
    if unknown:
        joined = ", ".join(unknown)
        raise SchemaError(f"{name}: unknown metadata keys: {joined}")
    if "return_unit" not in metadata or "annualisation_factor" not in metadata:
        raise SchemaError(f"{name}: metadata must include return_unit and annualisation_factor")
    return {
        "return_unit": parse_return_unit(metadata["return_unit"]),
        "annualisation_factor": parse_annualisation_factor(metadata["annualisation_factor"]),
    }


def _merge_hashes(
    given: Mapping[str, str] | None,
    files: Mapping[str, str],
) -> dict[str, str]:
    merged = dict(files)
    if given is None:
        return merged
    for key, value in given.items():
        if key in merged:
            raise SchemaError(f"input hash {key!r} is reserved for a flat file")
        merged[key] = value
    return merged
