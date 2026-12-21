"""Toy flat-file adapter round-trip with synthetic identifiers."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from quantplex.risk._optional import risk_extra_installed
from schema_fixtures import (
    AS_OF,
    PARAMETERS,
    SYNTHETIC_ISIN,
    SYNTHETIC_ISIN_B,
    TIMESTAMP,
    exposures_frame,
    factor_covariance_frame,
    factor_returns_frame,
    holdings_weights_frame,
    positions_frame,
    specific_risk_frame,
)

pytestmark = pytest.mark.skipif(
    not risk_extra_installed(),
    reason="quantplex[risk] is not installed",
)


def _write_flat_files(directory: Path) -> None:
    positions = positions_frame().reset_index()
    positions.to_csv(directory / "positions.csv", index=False)
    exposures_frame().reset_index().to_csv(directory / "exposures.csv", index=False)
    returns = factor_returns_frame().reset_index()
    returns.to_csv(directory / "factor_returns.csv", index=False)
    factor_covariance_frame().reset_index().to_csv(directory / "factor_covariance.csv", index=False)
    specific_risk_frame().reset_index().to_csv(directory / "specific_risk.csv", index=False)
    (directory / "factor_model.json").write_text(
        json.dumps({"return_unit": "decimal", "annualisation_factor": 1.0}),
        encoding="utf-8",
    )


def test_flat_file_adapter_round_trip(tmp_path: Path) -> None:
    import quantplex.risk.adapters as adapters
    import quantplex.risk.schema as schema

    _write_flat_files(tmp_path)
    adapter = adapters.FlatFileAdapter(tmp_path)
    assert isinstance(adapter, adapters.PositionsAdapter)
    assert isinstance(adapter, adapters.FactorModelAdapter)

    positions = adapter.load_positions(
        as_of=AS_OF,
        timestamp=TIMESTAMP,
        parameters=PARAMETERS,
    )
    assert list(positions.table.index) == [SYNTHETIC_ISIN, SYNTHETIC_ISIN_B]
    assert positions.total_market_value() == 1400.0
    positions.verify()

    bundle = adapter.load_factor_model(
        as_of=AS_OF,
        timestamp=TIMESTAMP,
        parameters=PARAMETERS,
    )
    bundle.validate()
    report = bundle.decompose(
        holdings_weights_frame(),
        return_unit="decimal",
        annualisation_factor=1.0,
        timestamp=TIMESTAMP,
        parameters=PARAMETERS,
    )
    assert report.systematic_variance + report.specific_variance == pytest.approx(
        report.total_variance
    )
    assert report.total_variance == pytest.approx(0.0561)
    schema.verify_run_record(report.summary)
    assert "positions.csv" in positions.run.input_hashes
    assert "factor_model.json" in bundle.run.input_hashes


def test_flat_file_adapter_rejects_missing_file(tmp_path: Path) -> None:
    import quantplex.risk.adapters as adapters
    import quantplex.risk.schema as schema

    adapter = adapters.FlatFileAdapter(tmp_path)
    with pytest.raises(schema.SchemaError, match="positions.csv"):
        adapter.load_positions(
            as_of=AS_OF,
            timestamp=TIMESTAMP,
            parameters=PARAMETERS,
        )


def test_adapter_docs_are_vendor_neutral() -> None:
    from quantplex.risk.adapters import flatfile, protocols

    text = (flatfile.__doc__ or "") + (protocols.__doc__ or "")
    assert "vendor-neutral" in text
    assert "Axioma by SimCorp" in text
    assert "not affiliated with SimCorp" in text
    assert "own design" in text
    public = adapters_public_names()
    for name in public:
        lowered = name.lower()
        assert "axioma" not in lowered
        assert "simcorp" not in lowered
        assert "barra" not in lowered


def adapters_public_names() -> list[str]:
    import quantplex.risk.adapters as adapters

    return list(adapters.__all__)


def test_adapter_public_names_stay_read_only() -> None:
    import quantplex.risk.adapters as adapters

    blocked = ("optimize", "rebalance", "allocate", "build_portfolio", "target_weight")
    for name in adapters.__all__:
        lowered = name.lower()
        assert not any(token in lowered for token in blocked), name
