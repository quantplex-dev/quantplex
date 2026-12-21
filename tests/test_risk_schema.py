"""Round-trip and negative tests for quantplex.risk.schema contracts."""

from __future__ import annotations

import ast
from datetime import UTC, date, datetime, timedelta, timezone
from pathlib import Path

import pytest

from quantplex.risk._optional import risk_extra_installed
from schema_fixtures import (
    AS_OF,
    PARAMETERS,
    SYNTHETIC_CUSIP,
    SYNTHETIC_FIGI,
    SYNTHETIC_FIGI_ETF,
    SYNTHETIC_ISIN,
    SYNTHETIC_SEDOL,
    SYNTHETIC_TICKER,
    TIMESTAMP,
    constituents_frame,
    positions_frame,
)

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src" / "quantplex"

pytestmark = pytest.mark.skipif(
    not risk_extra_installed(),
    reason="quantplex[risk] is not installed",
)


def _schema():
    import quantplex.risk.schema as schema

    return schema


def test_identifier_labels_accept_synthetic_check_digits() -> None:
    schema = _schema()
    assert schema.validate_identifier(SYNTHETIC_ISIN, "ISIN").value == SYNTHETIC_ISIN
    assert schema.validate_identifier(SYNTHETIC_CUSIP, schema.IdentifierKind.CUSIP).value == (
        SYNTHETIC_CUSIP
    )
    assert schema.validate_identifier(SYNTHETIC_SEDOL, "SEDOL").value == SYNTHETIC_SEDOL
    assert schema.validate_identifier(SYNTHETIC_FIGI, "FIGI").value == SYNTHETIC_FIGI
    assert schema.validate_identifier(SYNTHETIC_TICKER, "TICKER").value == SYNTHETIC_TICKER
    assert schema.validate_identifier("qsqplx000013", "isin").value == SYNTHETIC_ISIN


def test_identifier_labels_reject_bad_format_and_check_digit() -> None:
    schema = _schema()
    with pytest.raises(schema.CheckDigitError, match="ISIN check digit"):
        schema.validate_identifier("QSQPLX000010", "ISIN")
    with pytest.raises(schema.IdentifierError, match="ISIN must be 12"):
        schema.validate_identifier("QSQPLX", "ISIN")
    with pytest.raises(schema.CheckDigitError, match="CUSIP check digit"):
        schema.validate_identifier("QPLX00011", "CUSIP")
    with pytest.raises(schema.CheckDigitError, match="SEDOL check digit"):
        schema.validate_identifier("BQPLX12", "SEDOL")
    with pytest.raises(schema.CheckDigitError, match="FIGI check digit"):
        schema.validate_identifier("QSGQPLX00010", "FIGI")
    with pytest.raises(schema.IdentifierError, match="TICKER"):
        schema.validate_identifier("bad ticker", "TICKER")
    with pytest.raises(schema.IdentifierError, match="unknown identifier kind"):
        schema.validate_identifier(SYNTHETIC_TICKER, "RIC")
    with pytest.raises(schema.IdentifierError, match="must be a string"):
        schema.validate_identifier(1, "TICKER")


def test_identifier_docs_state_licensing_responsibility() -> None:
    from quantplex.risk.schema import ids

    text = ids.__doc__ or ""
    assert "licensing responsibility" in text
    assert "does not ship identifier master data" in text


def test_table_spec_declares_units_and_round_trips() -> None:
    schema = _schema()
    spec = schema.POSITIONS_SPEC
    units = {column.name: column.unit for column in spec.columns}
    assert units["quantity"] == schema.Unit.SHARES
    assert units["market_value"] == schema.Unit.CURRENCY_AMOUNT
    assert units["weight"] == schema.Unit.WEIGHT
    frozen = spec.validate(positions_frame())
    assert list(frozen.columns) == [column.name for column in spec.columns]
    assert frozen.index.is_unique
    pd = pytest.importorskip("pandas")
    pd.testing.assert_frame_equal(frozen, positions_frame())


def test_table_spec_rejects_dtype_nulls_units_duplicates_and_timezone() -> None:
    schema = _schema()
    pd = pytest.importorskip("pandas")
    frame = positions_frame()

    missing = frame.drop(columns=["quantity"])
    with pytest.raises(schema.MissingColumnError, match="quantity"):
        schema.POSITIONS_SPEC.validate(missing)

    extra = frame.copy()
    extra["note"] = "x"
    with pytest.raises(schema.UnexpectedColumnError, match="note"):
        schema.POSITIONS_SPEC.validate(extra)

    bad_dtype = frame.copy()
    bad_dtype["quantity"] = ["10", "4"]
    with pytest.raises(schema.DtypeError, match="quantity"):
        schema.POSITIONS_SPEC.validate(bad_dtype)

    nulls = frame.copy()
    nulls.loc[SYNTHETIC_ISIN, "quantity"] = pd.NA
    with pytest.raises(schema.NullabilityError, match="quantity"):
        schema.POSITIONS_SPEC.validate(nulls)

    units = frame.copy()
    units.attrs["quantplex_units"] = {"weight": "percent"}
    with pytest.raises(schema.UnitError, match="weight"):
        schema.POSITIONS_SPEC.validate(units)

    duplicated = pd.concat([frame, frame.iloc[[0]]])
    with pytest.raises(schema.DuplicateIndexError, match="uniqueness"):
        schema.POSITIONS_SPEC.validate(duplicated)

    timed = schema.TableSpec(
        name="timed",
        columns=(schema.ColumnSpec("value", "float64", False, schema.Unit.DECIMAL_RETURN),),
        index_timezone="UTC",
    )
    naive_index = pd.DataFrame(
        {"value": [0.01]},
        index=pd.DatetimeIndex(["2026-12-18"]),
    )
    with pytest.raises(schema.IndexTimezoneError, match="timezone"):
        timed.validate(naive_index)
    aware_index = pd.DataFrame(
        {"value": [0.01]},
        index=pd.DatetimeIndex(["2026-12-18"], tz="UTC"),
    )
    timed.validate(aware_index)


def test_as_of_accepts_date_and_aware_timestamp_and_rejects_naive() -> None:
    schema = _schema()
    pd = pytest.importorskip("pandas")
    assert schema.normalize_as_of(AS_OF) == AS_OF
    aware = datetime(2026, 12, 18, 21, 0, tzinfo=UTC)
    normalised = schema.normalize_as_of(aware)
    assert isinstance(normalised, pd.Timestamp)
    assert normalised.tz is not None
    assert schema.normalize_as_of(pd.Timestamp("2026-12-18", tz="UTC")).tz is not None

    with pytest.raises(schema.NaiveTimestampError, match="timezone-aware"):
        schema.normalize_as_of(datetime(2026, 12, 18, 21, 0))
    with pytest.raises(schema.NaiveTimestampError, match="timezone-aware"):
        schema.normalize_as_of(pd.Timestamp("2026-12-18 21:00:00"))
    with pytest.raises(schema.AsOfError, match="as_of"):
        schema.normalize_as_of("2026-12-18")


def test_as_of_mixing_date_and_aware_timestamp_raises() -> None:
    schema = _schema()
    aware = datetime(2026, 12, 18, 21, 0, tzinfo=UTC)
    with pytest.raises(schema.MixedTimezoneError, match="cannot mix"):
        schema.require_compatible_as_of(AS_OF, aware)
    left, right = schema.require_compatible_as_of(AS_OF, date(2026, 12, 19))
    assert left == AS_OF
    assert right == date(2026, 12, 19)


def test_on_missing_never_silently_skips() -> None:
    schema = _schema()
    pd = pytest.importorskip("pandas")
    series = pd.Series([1.0, pd.NA, 3.0], dtype="Float64")
    with pytest.raises(schema.MissingDataError, match="weight"):
        schema.column_sum(series, on_missing="raise", column="weight")
    propagated = schema.column_sum(series, on_missing="propagate", column="weight")
    assert pd.isna(propagated)
    assert schema.column_sum(pd.Series([1.0, 3.0]), on_missing="raise", column="weight") == 4.0
    with pytest.raises(ValueError, match="raise"):
        schema.check_on_missing("skip")
    with pytest.raises(TypeError, match="string"):
        schema.check_on_missing(None)


def test_positions_round_trip_and_aggregations() -> None:
    schema = _schema()
    source = positions_frame()
    positions = schema.Positions.from_table(
        source,
        as_of=AS_OF,
        timestamp=TIMESTAMP,
        parameters=PARAMETERS,
        input_hashes={"positions": "abc"},
    )
    pd = pytest.importorskip("pandas")
    pd.testing.assert_frame_equal(positions.table, source)
    assert positions.as_of == AS_OF
    assert positions.total_market_value() == 1400.0
    assert positions.total_quantity() == 14.0
    assert positions.weight_sum() == 1.0
    positions.verify()
    record = positions.run
    assert record.table_hash == schema.hash_table(positions.table)
    assert record.inputs_hash
    assert record.library_version
    assert "pandas" in record.dependency_versions
    assert record.parameters["conventions"] == PARAMETERS["conventions"]
    assert record.parameters["seed"] == 7
    assert record.timestamp == TIMESTAMP


def test_positions_reject_bad_as_of_and_identifiers() -> None:
    schema = _schema()
    with pytest.raises(schema.NaiveTimestampError):
        schema.Positions.from_table(
            positions_frame(),
            as_of=datetime(2026, 12, 18, 21, 0),
            timestamp=TIMESTAMP,
            parameters=PARAMETERS,
        )
    bad = positions_frame()
    bad.index = bad.index.where(bad.index != SYNTHETIC_ISIN, "QSQPLX000010")
    bad.index.name = "identifier"
    with pytest.raises(schema.CheckDigitError, match="ISIN"):
        schema.Positions.from_table(
            bad,
            as_of=AS_OF,
            timestamp=TIMESTAMP,
            parameters=PARAMETERS,
        )


def test_constituents_round_trip() -> None:
    schema = _schema()
    source = constituents_frame()
    constituents = schema.Constituents.from_table(
        source,
        etf=SYNTHETIC_FIGI_ETF,
        etf_kind="FIGI",
        as_of=AS_OF,
        timestamp=TIMESTAMP,
        parameters=PARAMETERS,
    )
    pd = pytest.importorskip("pandas")
    pd.testing.assert_frame_equal(constituents.table, source)
    assert constituents.etf.value == SYNTHETIC_FIGI_ETF
    assert constituents.weight_sum() == 1.0
    constituents.verify()


def test_frozen_contract_ignores_source_and_returned_mutations() -> None:
    schema = _schema()
    source = positions_frame()
    positions = schema.Positions.from_table(
        source,
        as_of=AS_OF,
        timestamp=TIMESTAMP,
        parameters=PARAMETERS,
    )
    source.loc[SYNTHETIC_ISIN, "quantity"] = 99.0
    assert positions.table.loc[SYNTHETIC_ISIN, "quantity"] == 10.0

    returned = positions.table
    returned.loc[SYNTHETIC_ISIN, "quantity"] = 77.0
    assert positions.table.loc[SYNTHETIC_ISIN, "quantity"] == 10.0

    constituents_source = constituents_frame()
    constituents = schema.Constituents.from_table(
        constituents_source,
        etf=SYNTHETIC_FIGI_ETF,
        etf_kind="FIGI",
        as_of=AS_OF,
        timestamp=TIMESTAMP,
        parameters=PARAMETERS,
    )
    constituents_source.loc[SYNTHETIC_ISIN, "weight"] = 0.1
    assert constituents.table.loc[SYNTHETIC_ISIN, "weight"] == 0.6
    copied = constituents.table
    copied.loc[SYNTHETIC_ISIN, "weight"] = 0.2
    assert constituents.table.loc[SYNTHETIC_ISIN, "weight"] == 0.6


def test_run_record_is_deterministic_and_requires_caller_timestamp() -> None:
    schema = _schema()
    first = schema.Positions.from_table(
        positions_frame(),
        as_of=AS_OF,
        timestamp=TIMESTAMP,
        parameters=PARAMETERS,
        input_hashes={"book": "one"},
    )
    second = schema.Positions.from_table(
        positions_frame(),
        as_of=AS_OF,
        timestamp=TIMESTAMP,
        parameters=PARAMETERS,
        input_hashes={"book": "one"},
    )
    assert first.run == second.run
    assert first.run.table_hash == second.run.table_hash
    with pytest.raises(schema.NaiveTimestampError):
        schema.RunRecord.build(
            positions_frame(),
            timestamp=datetime(2026, 12, 18, 21, 0),
            parameters=PARAMETERS,
        )
    with pytest.raises(schema.TimezoneError, match="UTC"):
        schema.RunRecord.build(
            positions_frame(),
            timestamp=datetime(2026, 12, 18, 21, 0, tzinfo=timezone(timedelta(hours=1))),
            parameters=PARAMETERS,
        )
    with pytest.raises(schema.ProvenanceError, match="conventions"):
        schema.RunRecord.build(
            positions_frame(),
            timestamp=TIMESTAMP,
            parameters={"seed": 1},
        )


def test_stale_run_record_carried_by_attrs_is_rejected() -> None:
    schema = _schema()
    positions = schema.Positions.from_table(
        positions_frame(),
        as_of=AS_OF,
        timestamp=TIMESTAMP,
        parameters=PARAMETERS,
    )
    original = positions.table
    schema.verify_run_record(original)
    derived = original.copy(deep=True)
    derived.attrs = dict(original.attrs)
    derived.loc[SYNTHETIC_ISIN, "market_value"] = 1.0
    with pytest.raises(schema.StaleRunRecordError, match="stale"):
        schema.verify_run_record(derived)
    with pytest.raises(schema.StaleRunRecordError, match="stale"):
        positions.run.verify(derived)


def test_weight_sum_honours_on_missing_propagate() -> None:
    schema = _schema()
    pd = pytest.importorskip("pandas")
    frame = positions_frame()
    frame.loc[SYNTHETIC_ISIN, "weight"] = pd.NA
    positions = schema.Positions.from_table(
        frame,
        as_of=AS_OF,
        timestamp=TIMESTAMP,
        parameters=PARAMETERS,
        on_missing="propagate",
    )
    with pytest.raises(schema.MissingDataError, match="weight"):
        positions.weight_sum(on_missing="raise")
    assert pd.isna(positions.weight_sum())


def test_no_source_path_reads_the_clock() -> None:
    forbidden = {
        "datetime.now",
        "datetime.utcnow",
        "datetime.today",
        "date.today",
        "time.time",
        "Timestamp.now",
        "Timestamp.utcnow",
    }
    offenders: list[str] = []
    for path in SRC.rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            dotted = _dotted(node)
            if dotted in forbidden:
                offenders.append(f"{path.relative_to(ROOT)}: {dotted}")
            if isinstance(node, ast.Attribute) and node.attr in {"now", "utcnow", "today"}:
                base = _dotted(node.value)
                if base in {
                    "datetime",
                    "datetime.datetime",
                    "date",
                    "datetime.date",
                    "pd.Timestamp",
                    "pandas.Timestamp",
                }:
                    offenders.append(f"{path.relative_to(ROOT)}: {base}.{node.attr}")
    assert offenders == []


def _dotted(node: ast.AST) -> str | None:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        base = _dotted(node.value)
        if base is None:
            return None
        return f"{base}.{node.attr}"
    return None


def test_schema_public_names_stay_read_only() -> None:
    schema = _schema()
    blocked = ("optimize", "rebalance", "allocate", "build_portfolio", "target_weight")
    for name in schema.__all__:
        lowered = name.lower()
        assert not any(token in lowered for token in blocked), name
        assert lowered not in {"order", "orders"}
