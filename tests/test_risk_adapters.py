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


def test_flat_file_adapter_aligns_permuted_specific_risk(tmp_path: Path) -> None:
    import quantplex.risk.adapters as adapters

    _write_flat_files(tmp_path)
    specific_risk_frame().iloc[::-1].reset_index().to_csv(
        tmp_path / "specific_risk.csv", index=False
    )
    bundle = adapters.FlatFileAdapter(tmp_path).load_factor_model(
        as_of=AS_OF,
        timestamp=TIMESTAMP,
        parameters=PARAMETERS,
    )
    report = bundle.total_risk(
        holdings_weights_frame(),
        return_unit="decimal",
        annualisation_factor=1.0,
        timestamp=TIMESTAMP,
        parameters=PARAMETERS,
    )
    assert report.total_variance == pytest.approx(0.0561)


def test_flat_file_preserves_digit_cusip_na_ticker_and_numeric_factors(tmp_path: Path) -> None:
    import quantplex.risk.adapters as adapters
    from schema_fixtures import SYNTHETIC_CUSIP_DIGITS, SYNTHETIC_TICKER_NA

    (tmp_path / "positions.csv").write_text(
        "identifier,identifier_kind,quantity,market_value,weight,currency\n"
        f"{SYNTHETIC_CUSIP_DIGITS},CUSIP,1,10,0.5,USD\n"
        f"{SYNTHETIC_TICKER_NA},TICKER,1,10,0.5,USD\n",
        encoding="utf-8",
    )
    positions = adapters.FlatFileAdapter(tmp_path).load_positions(
        as_of=AS_OF,
        timestamp=TIMESTAMP,
        parameters=PARAMETERS,
    )
    assert list(positions.table.index) == [SYNTHETIC_CUSIP_DIGITS, SYNTHETIC_TICKER_NA]

    (tmp_path / "exposures.csv").write_text(
        "identifier,identifier_kind,1,2\n"
        f"{SYNTHETIC_ISIN},ISIN,1.0,0.5\n"
        f"{SYNTHETIC_ISIN_B},ISIN,1.0,-0.5\n",
        encoding="utf-8",
    )
    (tmp_path / "factor_returns.csv").write_text(
        "date,1,2\n2026-12-17,0.01,0.00\n2026-12-18,-0.02,0.01\n",
        encoding="utf-8",
    )
    (tmp_path / "factor_covariance.csv").write_text(
        "factor,1,2\n1,0.04,0.00\n2,0.00,0.01\n",
        encoding="utf-8",
    )
    specific_risk_frame().reset_index().to_csv(tmp_path / "specific_risk.csv", index=False)
    (tmp_path / "factor_model.json").write_text(
        json.dumps({"return_unit": "decimal", "annualisation_factor": 1.0}),
        encoding="utf-8",
    )
    bundle = adapters.FlatFileAdapter(tmp_path).load_factor_model(
        as_of=AS_OF,
        timestamp=TIMESTAMP,
        parameters=PARAMETERS,
    )
    assert bundle.factors == ("1", "2")


def test_flat_file_rejects_missing_directory_symlink_unknown_keys_and_bad_csv(
    tmp_path: Path,
) -> None:
    import quantplex.risk.adapters as adapters
    import quantplex.risk.schema as schema

    missing = adapters.FlatFileAdapter(tmp_path / "absent")
    with pytest.raises(schema.SchemaError, match="does not exist"):
        missing.load_positions(as_of=AS_OF, timestamp=TIMESTAMP, parameters=PARAMETERS)

    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "positions.csv").write_text("identifier\nX\n", encoding="utf-8")
    root = tmp_path / "root"
    root.mkdir()
    (root / "positions.csv").symlink_to(outside / "positions.csv")
    with pytest.raises(schema.SchemaError, match="escapes"):
        adapters.FlatFileAdapter(root).load_positions(
            as_of=AS_OF, timestamp=TIMESTAMP, parameters=PARAMETERS
        )

    _write_flat_files(tmp_path)
    (tmp_path / "factor_model.json").write_text(
        json.dumps({"return_unit": "decimal", "annualisation_factor": 1.0, "vendor": "nope"}),
        encoding="utf-8",
    )
    with pytest.raises(schema.SchemaError, match="unknown metadata"):
        adapters.FlatFileAdapter(tmp_path).load_factor_model(
            as_of=AS_OF, timestamp=TIMESTAMP, parameters=PARAMETERS
        )

    (tmp_path / "positions.csv").write_text("", encoding="utf-8")
    with pytest.raises(schema.SchemaError, match="CSV|parsed|missing"):
        adapters.FlatFileAdapter(tmp_path).load_positions(
            as_of=AS_OF, timestamp=TIMESTAMP, parameters=PARAMETERS
        )

    _write_flat_files(tmp_path)
    (tmp_path / "factor_returns.csv").write_text(
        "date,MKT,SIZE\n01/02/2026,0.01,0.00\n2026-12-18,-0.02,0.01\n",
        encoding="utf-8",
    )
    with pytest.raises(schema.SchemaError, match="ISO-8601"):
        adapters.FlatFileAdapter(tmp_path).load_factor_model(
            as_of=AS_OF, timestamp=TIMESTAMP, parameters=PARAMETERS
        )

    _write_flat_files(tmp_path)
    (tmp_path / "exposures.csv").write_text(
        "identifier,identifier_kind,MKT,SIZE\n"
        f"{SYNTHETIC_ISIN},ISIN,0_2,0.5\n"
        f"{SYNTHETIC_ISIN_B},ISIN,1.0,-0.5\n",
        encoding="utf-8",
    )
    with pytest.raises(schema.SchemaError, match="numeric"):
        adapters.FlatFileAdapter(tmp_path).load_factor_model(
            as_of=AS_OF, timestamp=TIMESTAMP, parameters=PARAMETERS
        )

    _write_flat_files(tmp_path)
    (tmp_path / "factor_model.json").write_text(
        '{"return_unit": "decimal", "return_unit": "percent", "annualisation_factor": 1.0}',
        encoding="utf-8",
    )
    with pytest.raises(schema.SchemaError, match="duplicate"):
        adapters.FlatFileAdapter(tmp_path).load_factor_model(
            as_of=AS_OF, timestamp=TIMESTAMP, parameters=PARAMETERS
        )
