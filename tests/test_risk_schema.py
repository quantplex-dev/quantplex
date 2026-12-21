"""Round-trip and negative tests for quantplex.risk.schema contracts."""

from __future__ import annotations

import ast
from datetime import UTC, date, datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest

pytest.importorskip("pandas")

from quantplex.risk._optional import risk_extra_installed
from schema_fixtures import (
    AS_OF,
    INPUT_HASH,
    PARAMETERS,
    SYNTHETIC_CUSIP,
    SYNTHETIC_FIGI,
    SYNTHETIC_FIGI_ETF,
    SYNTHETIC_ISIN,
    SYNTHETIC_ISIN_B,
    SYNTHETIC_SEDOL,
    SYNTHETIC_TICKER,
    TIMESTAMP,
    constituents_frame,
    positions_frame,
    ticker_positions_frame,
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


def _positions(**overrides):
    schema = _schema()
    payload = {
        "as_of": AS_OF,
        "timestamp": TIMESTAMP,
        "parameters": PARAMETERS,
    }
    payload.update(overrides)
    return schema.Positions.from_table(positions_frame(), **payload)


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
    with pytest.raises(schema.IdentifierError, match="CUSIP must be 9"):
        schema.validate_identifier("QPLX", "CUSIP")
    with pytest.raises(schema.CheckDigitError, match="SEDOL check digit"):
        schema.validate_identifier("BQPLX12", "SEDOL")
    with pytest.raises(schema.IdentifierError, match="SEDOL must be 7"):
        schema.validate_identifier("BQPLX", "SEDOL")
    with pytest.raises(schema.CheckDigitError, match="FIGI check digit"):
        schema.validate_identifier("QSGQPLX00010", "FIGI")
    with pytest.raises(schema.IdentifierError, match="FIGI must be 12"):
        schema.validate_identifier("QSGQPLX", "FIGI")
    with pytest.raises(schema.IdentifierError, match="reserved"):
        schema.validate_identifier("BSGSYNTH0013", "FIGI")
    with pytest.raises(schema.IdentifierError, match="TICKER"):
        schema.validate_identifier("bad ticker", "TICKER")
    with pytest.raises(schema.IdentifierError, match="ASCII"):
        schema.validate_identifier("ß", "TICKER")
    with pytest.raises(schema.IdentifierError, match="unknown identifier kind"):
        schema.validate_identifier(SYNTHETIC_TICKER, "RIC")
    with pytest.raises(schema.IdentifierError, match="must be a string"):
        schema.validate_identifier(1, "TICKER")
    with pytest.raises(schema.IdentifierError, match="kind must be a string"):
        schema.validate_identifier(SYNTHETIC_TICKER, 1)
    with pytest.raises(schema.IdentifierError, match="non-empty"):
        schema.validate_identifier("   ", "TICKER")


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

    float32 = frame.copy()
    float32["quantity"] = float32["quantity"].astype("float32")
    with pytest.raises(schema.DtypeError, match="quantity"):
        schema.POSITIONS_SPEC.validate(float32)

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

    duplicate_columns = frame.copy()
    duplicate_columns.columns = ["identifier_kind", "quantity", "quantity", "weight", "currency"]
    with pytest.raises(schema.SchemaError, match="duplicate column names"):
        schema.POSITIONS_SPEC.validate(duplicate_columns)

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


def test_non_finite_and_percent_weights_are_rejected() -> None:
    schema = _schema()
    inf_value = positions_frame()
    inf_value.loc[SYNTHETIC_ISIN, "market_value"] = float("inf")
    with pytest.raises(schema.SchemaError, match="finite"):
        schema.POSITIONS_SPEC.validate(inf_value)

    neg_inf = positions_frame()
    neg_inf.loc[SYNTHETIC_ISIN, "quantity"] = float("-inf")
    with pytest.raises(schema.SchemaError, match="finite"):
        schema.POSITIONS_SPEC.validate(neg_inf)

    percent = positions_frame()
    percent["weight"] = [70.0, 30.0]
    with pytest.raises(schema.UnitError, match="decimal fraction"):
        schema.POSITIONS_SPEC.validate(percent)

    constituents = constituents_frame()
    constituents["weight"] = [60.0, 40.0]
    with pytest.raises(schema.UnitError, match="decimal fraction"):
        schema.CONSTITUENTS_SPEC.validate(constituents)


def test_object_string_column_rejects_non_strings() -> None:
    schema = _schema()
    frame = positions_frame()
    frame["currency"] = frame["currency"].astype(object)
    frame.loc[SYNTHETIC_ISIN, "currency"] = 1
    with pytest.raises(schema.DtypeError, match="currency"):
        schema.POSITIONS_SPEC.validate(frame)


def test_currency_codes_must_be_uppercase_ascii() -> None:
    schema = _schema()
    lower = positions_frame()
    lower["currency"] = ["usd", "usd"]
    with pytest.raises(schema.SchemaError, match="currency"):
        schema.Positions.from_table(
            lower,
            as_of=AS_OF,
            timestamp=TIMESTAMP,
            parameters=PARAMETERS,
        )
    weird = positions_frame()
    weird["currency"] = ["ÄÖÜ", "USD"]
    with pytest.raises(schema.SchemaError, match="currency"):
        schema.Positions.from_table(
            weird,
            as_of=AS_OF,
            timestamp=TIMESTAMP,
            parameters=PARAMETERS,
        )


def test_as_of_accepts_date_and_aware_timestamp_and_rejects_naive() -> None:
    schema = _schema()
    pd = pytest.importorskip("pandas")
    assert schema.normalize_as_of(AS_OF) == AS_OF
    aware = datetime(2026, 12, 18, 21, 0, tzinfo=UTC)
    normalised = schema.normalize_as_of(aware)
    assert isinstance(normalised, pd.Timestamp)
    assert str(normalised.tz) == "UTC"
    rome = datetime(2026, 12, 18, 22, 0, tzinfo=ZoneInfo("Europe/Rome"))
    utc_rome = schema.normalize_as_of(rome)
    assert isinstance(utc_rome, pd.Timestamp)
    assert str(utc_rome.tz) == "UTC"
    assert utc_rome.hour == 21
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


def test_utc_timestamp_rejects_london_winter_and_nanoseconds() -> None:
    schema = _schema()
    pd = pytest.importorskip("pandas")
    london = datetime(2026, 1, 15, 12, 0, tzinfo=ZoneInfo("Europe/London"))
    with pytest.raises(schema.TimezoneError, match="UTC"):
        schema.require_utc_timestamp(london)
    nanos = pd.Timestamp("2026-12-18 21:00:00.000000001", tz="UTC")
    with pytest.raises(schema.TimezoneError, match="nanoseconds"):
        schema.require_utc_timestamp(nanos)
    assert schema.require_utc_timestamp(TIMESTAMP).tzinfo is not None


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
        input_hashes={"positions": INPUT_HASH},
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
    assert record.as_of == "2026-12-18"
    assert record.contract == "positions"
    assert record.on_missing == "raise"
    assert record.hash_scheme
    assert record.record_hash
    assert "2026-12-18T21:00:00Z" in record.to_json()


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


def test_canonical_identifiers_and_duplicate_normalised_labels() -> None:
    schema = _schema()
    lower = positions_frame()
    lower.index = lower.index.str.lower()
    lower.index.name = "identifier"
    positions = schema.Positions.from_table(
        lower,
        as_of=AS_OF,
        timestamp=TIMESTAMP,
        parameters=PARAMETERS,
    )
    assert list(positions.table.index) == [SYNTHETIC_ISIN, SYNTHETIC_ISIN_B]

    with pytest.raises(schema.DuplicateIndexError, match="uniqueness"):
        schema.Positions.from_table(
            ticker_positions_frame(["QPXA", "qpxa", " QPXA "]),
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
    assert constituents.run.etf == SYNTHETIC_FIGI_ETF
    assert constituents.run.contract == "constituents"
    assert constituents.weight_sum() == 1.0
    constituents.verify()


def test_frozen_contract_ignores_source_and_returned_mutations() -> None:
    schema = _schema()
    source = positions_frame()
    source.attrs["quantplex_units"] = {"weight": "weight"}
    positions = schema.Positions.from_table(
        source,
        as_of=AS_OF,
        timestamp=TIMESTAMP,
        parameters=PARAMETERS,
    )
    source.loc[SYNTHETIC_ISIN, "quantity"] = 99.0
    source.attrs["quantplex_units"]["weight"] = "percent"
    assert positions.table.loc[SYNTHETIC_ISIN, "quantity"] == 10.0
    assert positions.table.attrs["quantplex_units"]["weight"] == "weight"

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


def test_stored_numeric_buffers_are_read_only() -> None:
    positions = _positions()
    stored = positions._table
    array = stored["quantity"].to_numpy(copy=False)
    assert array.flags.writeable is False


def test_run_record_is_deterministic_and_requires_caller_timestamp() -> None:
    schema = _schema()
    first = schema.Positions.from_table(
        positions_frame(),
        as_of=AS_OF,
        timestamp=TIMESTAMP,
        parameters=PARAMETERS,
        input_hashes={"book": INPUT_HASH},
    )
    second = schema.Positions.from_table(
        positions_frame(),
        as_of=AS_OF,
        timestamp=TIMESTAMP,
        parameters=PARAMETERS,
        input_hashes={"book": INPUT_HASH},
    )
    later = schema.Positions.from_table(
        positions_frame(),
        as_of=date(2026, 12, 19),
        timestamp=TIMESTAMP,
        parameters=PARAMETERS,
        input_hashes={"book": INPUT_HASH},
    )
    assert first.run == second.run
    assert first.run.table_hash == second.run.table_hash
    assert first.run.record_hash != later.run.record_hash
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


def test_run_record_is_deeply_immutable_and_hashable() -> None:
    schema = _schema()
    nested = {"conventions": "quantplex.risk.schema.v1", "seed": 7, "tags": ["a"]}
    positions = schema.Positions.from_table(
        positions_frame(),
        as_of=AS_OF,
        timestamp=TIMESTAMP,
        parameters=nested,
    )
    nested["seed"] = 99
    nested["tags"].append("b")
    assert positions.run.parameters["seed"] == 7
    assert list(positions.run.parameters["tags"]) == ["a"]
    with pytest.raises(TypeError):
        positions.run.parameters["seed"] = 3  # type: ignore[index]
    attached = positions.table.attrs[schema.RUN_RECORD_ATTR]
    assert attached is not positions.run
    with pytest.raises(TypeError):
        attached.dependency_versions["pandas"] = "0"  # type: ignore[index]
    assert hash(positions.run) == hash(positions.run.record_hash)
    positions.verify()

    with pytest.raises(schema.ProvenanceError, match="JSON"):
        schema.RunRecord.build(
            positions_frame(),
            timestamp=TIMESTAMP,
            parameters={"conventions": "x", "seed": {1, 2}},
        )
    numpy = pytest.importorskip("numpy")
    with pytest.raises(schema.ProvenanceError, match="JSON"):
        schema.RunRecord.build(
            positions_frame(),
            timestamp=TIMESTAMP,
            parameters={"conventions": "x", "seed": numpy.int64(7)},
        )
    with pytest.raises(schema.ProvenanceError, match="None"):
        schema.RunRecord.build(
            positions_frame(),
            timestamp=TIMESTAMP,
            parameters={"conventions": None, "seed": 1},
        )
    with pytest.raises(schema.ProvenanceError, match="hex"):
        schema.RunRecord.build(
            positions_frame(),
            timestamp=TIMESTAMP,
            parameters=PARAMETERS,
            input_hashes={"book": "abc"},
        )


def test_tampered_provenance_fields_are_rejected() -> None:
    schema = _schema()
    positions = _positions()
    payload = positions.run.to_dict()
    payload["library_version"] = "tampered"
    with pytest.raises(schema.ProvenanceError, match="record_hash"):
        schema.RunRecord(
            table_hash=payload["table_hash"],
            input_hashes=payload["input_hashes"],
            inputs_hash=payload["inputs_hash"],
            library_version=payload["library_version"],
            dependency_versions=payload["dependency_versions"],
            parameters=payload["parameters"],
            timestamp=TIMESTAMP,
            hash_scheme=payload["hash_scheme"],
            record_hash=payload["record_hash"],
            as_of=payload["as_of"],
            contract=payload["contract"],
            on_missing=payload["on_missing"],
            etf=payload["etf"],
        )


def test_stale_run_record_carried_by_attrs_is_rejected() -> None:
    schema = _schema()
    positions = _positions()
    original = positions.table
    schema.verify_run_record(original)
    derived = original.assign(market_value=original["market_value"] * 2.0)
    assert schema.RUN_RECORD_ATTR in derived.attrs
    with pytest.raises(schema.StaleRunRecordError, match="stale"):
        schema.verify_run_record(derived)
    with pytest.raises(schema.StaleRunRecordError, match="stale"):
        positions.run.verify(derived)

    units = original.copy(deep=True)
    units.attrs["quantplex_units"] = {"weight": "percent"}
    with pytest.raises(schema.StaleRunRecordError, match="stale"):
        schema.verify_run_record(units)


def test_hash_table_is_canonical() -> None:
    schema = _schema()
    pd = pytest.importorskip("pandas")
    left = pd.DataFrame({"value": [1]}, index=pd.Index(["a"], name=None))
    right = pd.DataFrame({"value": ["1"]}, index=pd.Index(["a"], name=None))
    assert schema.hash_table(left) != schema.hash_table(right)

    unnamed = pd.DataFrame({"value": [1.0]}, index=pd.Index(["a"], name=None))
    named = pd.DataFrame({"value": [1.0]}, index=pd.Index(["a"], name="None"))
    assert schema.hash_table(unnamed) != schema.hash_table(named)

    multi_a = pd.DataFrame(
        {"value": [1.0]},
        index=pd.MultiIndex.from_tuples([("a", "b")], names=["left", "right"]),
    )
    multi_b = pd.DataFrame(
        {"value": [1.0]},
        index=pd.MultiIndex.from_tuples([("a", "b")], names=["left", None]),
    )
    assert schema.hash_table(multi_a) != schema.hash_table(multi_b)

    zeros = pd.DataFrame({"value": [0.0, -0.0]})
    plus = pd.DataFrame({"value": [0.0, 0.0]})
    assert schema.hash_table(zeros) == schema.hash_table(plus)

    digest = schema.hash_table(positions_frame())
    assert len(digest) == 64
    print(f"HASH_TABLE_POSITIONS={digest}")


def test_layer_conversion_helpers() -> None:
    schema = _schema()
    pd = pytest.importorskip("pandas")
    series = schema.series_from_list([1.0, None, 3.0], name="weight")
    assert pd.isna(series.iloc[1])
    assert schema.list_from_series(series) == [1.0, None, 3.0]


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
    assert "series_from_list" in schema.__all__
    assert "list_from_series" in schema.__all__
