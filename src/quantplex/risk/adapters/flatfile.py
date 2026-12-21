"""Vendor-neutral flat-file adapter.

Loads positions and factor-model bundles from CSV files in one directory.
The layout is this package's own design:

* ``positions.csv``
* ``exposures.csv``
* ``factor_returns.csv``
* ``factor_covariance.csv``
* ``specific_risk.csv``
* ``factor_model.json`` with ``return_unit`` and ``annualisation_factor``

The adapter does not read a vendor file format and does not claim
compatibility with a commercial risk system. If a later note names
Axioma by SimCorp, that name identifies the product only. QuantPlex is
not affiliated with SimCorp. Public class, module, and schema names stay
vendor-neutral. Field names in this adapter come from this package's
table contracts, not from vendor documentation.
"""

from __future__ import annotations

import json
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
        path = self._require_file(_POSITIONS_FILE)
        frame = _read_identifier_csv(path)
        hashes = _merge_hashes(input_hashes, {_POSITIONS_FILE: _file_hash(path)})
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
        exposures_path = self._require_file(_EXPOSURES_FILE)
        returns_path = self._require_file(_FACTOR_RETURNS_FILE)
        covariance_path = self._require_file(_FACTOR_COVARIANCE_FILE)
        specific_path = self._require_file(_SPECIFIC_RISK_FILE)
        meta_path = self._require_file(_FACTOR_MODEL_FILE)
        metadata = _read_factor_metadata(meta_path)
        hashes = _merge_hashes(
            input_hashes,
            {
                _EXPOSURES_FILE: _file_hash(exposures_path),
                _FACTOR_RETURNS_FILE: _file_hash(returns_path),
                _FACTOR_COVARIANCE_FILE: _file_hash(covariance_path),
                _SPECIFIC_RISK_FILE: _file_hash(specific_path),
                _FACTOR_MODEL_FILE: _file_hash(meta_path),
            },
        )
        return FactorModelBundle.from_tables(
            exposures=_read_identifier_csv(exposures_path),
            factor_returns=_read_factor_returns_csv(returns_path),
            factor_covariance=_read_factor_csv(covariance_path),
            specific_risk=_read_identifier_csv(specific_path),
            as_of=as_of,
            return_unit=metadata["return_unit"],
            annualisation_factor=metadata["annualisation_factor"],
            timestamp=timestamp,
            parameters=parameters,
            input_hashes=hashes,
            on_missing=on_missing,
        )

    def _require_file(self, name: str) -> Path:
        path = self._directory / name
        if not path.is_file():
            raise SchemaError(f"flat-file adapter is missing {name}")
        return path


def _read_identifier_csv(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    if "identifier" not in frame.columns:
        raise SchemaError(f"{path.name}: required column 'identifier' is missing")
    frame = frame.set_index("identifier")
    frame.index.name = "identifier"
    return _stringify_labels(frame)


def _read_factor_csv(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    if "factor" not in frame.columns:
        raise SchemaError(f"{path.name}: required column 'factor' is missing")
    frame = frame.set_index("factor")
    frame.index.name = "factor"
    return frame


def _read_factor_returns_csv(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    if "date" not in frame.columns:
        raise SchemaError(f"{path.name}: required column 'date' is missing")
    dates = pd.to_datetime(frame["date"], utc=False)
    frame = frame.drop(columns=["date"])
    index = pd.DatetimeIndex(dates, name="date")
    if index.tz is not None:
        raise SchemaError(f"{path.name}: factor return dates must be timezone-naive")
    frame.index = index
    return frame


def _stringify_labels(frame: pd.DataFrame) -> pd.DataFrame:
    converted = frame.copy()
    for column in ("identifier_kind", "currency"):
        if column in converted.columns:
            converted[column] = converted[column].astype("string")
    return converted


def _read_factor_metadata(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise SchemaError(f"{path.name}: metadata must be JSON") from exc
    if not isinstance(payload, dict):
        raise SchemaError(f"{path.name}: metadata must be a JSON object")
    metadata = cast(dict[str, object], payload)
    if "return_unit" not in metadata or "annualisation_factor" not in metadata:
        raise SchemaError(
            f"{path.name}: metadata must include return_unit and annualisation_factor"
        )
    return {
        "return_unit": parse_return_unit(metadata["return_unit"]),
        "annualisation_factor": parse_annualisation_factor(metadata["annualisation_factor"]),
    }


def _file_hash(path: Path) -> str:
    return hash_bytes(path.read_bytes())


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
