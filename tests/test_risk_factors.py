"""Factor-model bundle validation, risk reporting, units, and provenance."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta, timezone

import pytest

from quantplex.risk._optional import risk_extra_installed
from schema_fixtures import (
    ANNUALISATION,
    AS_OF,
    PARAMETERS,
    SYNTHETIC_ISIN,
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

# Hand-computed fixture:
# weights 0.6, 0.4
# x_MKT = 1.0, x_SIZE = 0.1
# F = diag(0.04, 0.01)
# systematic = 0.0401
# specific = (0.6*0.20)^2 + (0.4*0.10)^2 = 0.0160
# total = 0.0561
SYSTEMATIC = 0.0401
SPECIFIC = 0.0160
TOTAL = 0.0561


def _schema():
    import quantplex.risk.schema as schema

    return schema


def _bundle(**overrides: object):
    schema = _schema()
    payload = {
        "exposures": exposures_frame(),
        "factor_returns": factor_returns_frame(),
        "factor_covariance": factor_covariance_frame(),
        "specific_risk": specific_risk_frame(),
        "as_of": AS_OF,
        "return_unit": "decimal",
        "annualisation_factor": ANNUALISATION,
        "timestamp": TIMESTAMP,
        "parameters": PARAMETERS,
    }
    payload.update(overrides)
    return schema.FactorModelBundle.from_tables(**payload)


def test_factor_bundle_round_trip_and_validate() -> None:
    schema = _schema()
    bundle = _bundle()
    bundle.validate()
    bundle.verify()
    pd = pytest.importorskip("pandas")
    pd.testing.assert_frame_equal(bundle.exposures, exposures_frame())
    pd.testing.assert_frame_equal(bundle.factor_covariance, factor_covariance_frame())
    assert bundle.factors == ("MKT", "SIZE")
    assert bundle.return_unit == schema.ReturnUnit.DECIMAL
    assert bundle.annualisation_factor == 1.0
    assert bundle.run.timestamp == TIMESTAMP
    assert bundle.exposures.attrs[schema.RUN_RECORD_ATTR].table_hash == schema.hash_table(
        bundle.exposures
    )


def test_covariance_rejects_asymmetric_and_non_psd() -> None:
    schema = _schema()
    asymmetric = factor_covariance_frame()
    asymmetric.loc["MKT", "SIZE"] = 0.02
    with pytest.raises(schema.CovarianceError, match="symmetric"):
        _bundle(factor_covariance=asymmetric)

    non_psd = factor_covariance_frame()
    non_psd.loc["MKT", "MKT"] = -0.04
    with pytest.raises(schema.CovarianceError, match="positive semi-definite"):
        _bundle(factor_covariance=non_psd)


def test_alignment_rejects_mismatched_identifiers_and_factors() -> None:
    schema = _schema()
    specific = specific_risk_frame().iloc[[0]]
    with pytest.raises(schema.AlignmentError, match="identifiers"):
        _bundle(specific_risk=specific)

    returns = factor_returns_frame().rename(columns={"SIZE": "VALUE"})
    with pytest.raises((schema.AlignmentError, schema.MissingColumnError), match="SIZE|factor"):
        _bundle(factor_returns=returns)

    exposures = exposures_frame().rename(columns={"SIZE": "VALUE"})
    with pytest.raises((schema.AlignmentError, schema.MissingColumnError), match="SIZE|factor"):
        _bundle(exposures=exposures)


def test_total_risk_and_decompose_reconcile_on_hand_fixture() -> None:
    schema = _schema()
    bundle = _bundle()
    holdings = holdings_weights_frame()
    total = bundle.total_risk(
        holdings,
        return_unit="decimal",
        annualisation_factor=1.0,
        timestamp=TIMESTAMP,
        parameters=PARAMETERS,
    )
    decomposed = bundle.decompose(
        holdings,
        return_unit="decimal",
        annualisation_factor=1.0,
        timestamp=TIMESTAMP,
        parameters=PARAMETERS,
    )
    assert total.systematic_variance == pytest.approx(SYSTEMATIC)
    assert total.specific_variance == pytest.approx(SPECIFIC)
    assert total.total_variance == pytest.approx(TOTAL)
    assert total.systematic_variance + total.specific_variance == pytest.approx(
        total.total_variance
    )
    assert decomposed.total_variance == pytest.approx(total.total_variance)
    assert decomposed.systematic_variance + decomposed.specific_variance == pytest.approx(
        decomposed.total_variance
    )
    contributions = decomposed.contributions
    assert contributions is not None
    assert float(contributions["variance_contribution"].sum()) == pytest.approx(SYSTEMATIC)
    assert contributions.loc["MKT", "variance_contribution"] == pytest.approx(0.04)
    assert contributions.loc["SIZE", "variance_contribution"] == pytest.approx(0.0001)
    total.verify()
    decomposed.verify()
    assert total.run.timestamp == TIMESTAMP
    schema.verify_run_record(total.summary)
    schema.verify_run_record(decomposed.contributions)


def test_total_risk_accepts_positions_weights() -> None:
    schema = _schema()
    positions = schema.Positions.from_table(
        positions_frame(),
        as_of=AS_OF,
        timestamp=TIMESTAMP,
        parameters=PARAMETERS,
    )
    report = _bundle().total_risk(
        positions,
        return_unit="decimal",
        annualisation_factor=1.0,
        timestamp=TIMESTAMP,
        parameters=PARAMETERS,
    )
    # weights 0.7, 0.3 -> x = (1.0, 0.2); systematic 0.0404; specific 0.0205
    assert report.systematic_variance == pytest.approx(0.0404)
    assert report.specific_variance == pytest.approx(0.0205)
    assert report.total_variance == pytest.approx(0.0609)


def test_unit_and_annualisation_mismatches_raise() -> None:
    schema = _schema()
    bundle = _bundle()
    holdings = holdings_weights_frame()
    with pytest.raises(schema.ReturnUnitError, match="return unit"):
        bundle.total_risk(
            holdings,
            return_unit="percent",
            annualisation_factor=1.0,
            timestamp=TIMESTAMP,
            parameters=PARAMETERS,
        )
    with pytest.raises(schema.AnnualisationError, match="annualisation"):
        bundle.total_risk(
            holdings,
            return_unit="decimal",
            annualisation_factor=252.0,
            timestamp=TIMESTAMP,
            parameters=PARAMETERS,
        )
    percent_returns = factor_returns_frame()
    percent_returns.attrs["quantplex_units"] = {"MKT": "percent_return", "SIZE": "percent_return"}
    with pytest.raises(schema.UnitError, match="MKT"):
        _bundle(factor_returns=percent_returns)


def test_explicit_unit_and_annualisation_conversion() -> None:
    bundle = _bundle()
    percent = bundle.convert_return_unit(
        "percent",
        timestamp=TIMESTAMP,
        parameters=PARAMETERS,
    )
    assert percent.return_unit.value == "percent"
    assert percent.factor_covariance.loc["MKT", "MKT"] == pytest.approx(400.0)
    assert percent.specific_risk.loc[SYNTHETIC_ISIN, "specific_risk"] == pytest.approx(20.0)
    report = percent.total_risk(
        holdings_weights_frame(),
        return_unit="percent",
        annualisation_factor=1.0,
        timestamp=TIMESTAMP,
        parameters=PARAMETERS,
    )
    assert report.total_variance == pytest.approx(TOTAL * 10_000)
    assert report.total_volatility == pytest.approx((TOTAL * 10_000) ** 0.5)

    daily = bundle.convert_annualisation(
        252.0,
        timestamp=TIMESTAMP,
        parameters=PARAMETERS,
    )
    assert daily.annualisation_factor == 252.0
    assert daily.factor_covariance.loc["MKT", "MKT"] == pytest.approx(0.04 / 252.0)
    restored = daily.convert_annualisation(
        1.0,
        timestamp=TIMESTAMP,
        parameters=PARAMETERS,
    )
    assert restored.factor_covariance.loc["MKT", "MKT"] == pytest.approx(0.04)


def test_bundle_is_immutable_and_requires_caller_timestamp() -> None:
    schema = _schema()
    source = exposures_frame()
    bundle = _bundle(exposures=source)
    source.loc[SYNTHETIC_ISIN, "MKT"] = 9.0
    assert bundle.exposures.loc[SYNTHETIC_ISIN, "MKT"] == 1.0
    copied = bundle.exposures
    copied.loc[SYNTHETIC_ISIN, "MKT"] = 8.0
    assert bundle.exposures.loc[SYNTHETIC_ISIN, "MKT"] == 1.0

    with pytest.raises(schema.NaiveTimestampError):
        _bundle(timestamp=datetime(2026, 12, 18, 21, 0))
    with pytest.raises(schema.TimezoneError, match="UTC"):
        _bundle(timestamp=datetime(2026, 12, 18, 21, 0, tzinfo=timezone(timedelta(hours=1))))
    with pytest.raises(schema.NaiveTimestampError):
        _bundle(as_of=datetime(2026, 12, 18, 21, 0))


def test_output_tables_carry_run_record_and_reject_stale_attrs() -> None:
    schema = _schema()
    report = _bundle().decompose(
        holdings_weights_frame(),
        return_unit="decimal",
        annualisation_factor=1.0,
        timestamp=TIMESTAMP,
        parameters=PARAMETERS,
    )
    summary = report.summary
    schema.verify_run_record(summary)
    derived = summary.copy(deep=True)
    derived.attrs = dict(summary.attrs)
    derived.loc["portfolio", "total_variance"] = 1.0
    with pytest.raises(schema.StaleRunRecordError, match="stale"):
        schema.verify_run_record(derived)
    assert report.run.parameters["seed"] == 7
    assert report.run.timestamp.tzinfo is UTC or str(report.run.timestamp.tzinfo) == "UTC"


def test_factor_public_names_stay_read_only() -> None:
    schema = _schema()
    blocked = ("optimize", "rebalance", "allocate", "build_portfolio", "target_weight")
    for name in schema.__all__:
        lowered = name.lower()
        assert not any(token in lowered for token in blocked), name
        assert lowered not in {"order", "orders"}
    bundle = _bundle()
    for name in ("optimize", "target_weights", "rebalance"):
        assert not hasattr(bundle, name)


def test_permuted_specific_risk_aligns_by_identifier() -> None:
    bundle = _bundle(specific_risk=specific_risk_frame().iloc[::-1])
    holdings = holdings_weights_frame()
    total = bundle.total_risk(
        holdings,
        return_unit="decimal",
        annualisation_factor=1.0,
        timestamp=TIMESTAMP,
        parameters=PARAMETERS,
    )
    decomposed = bundle.decompose(
        holdings,
        return_unit="decimal",
        annualisation_factor=1.0,
        timestamp=TIMESTAMP,
        parameters=PARAMETERS,
    )
    assert total.specific_variance == pytest.approx(SPECIFIC)
    assert decomposed.total_variance == pytest.approx(TOTAL)
    subset = holdings.iloc[[1]]
    subset_report = bundle.total_risk(
        subset,
        return_unit="decimal",
        annualisation_factor=1.0,
        timestamp=TIMESTAMP,
        parameters=PARAMETERS,
    )
    # weight 0.4 on ISIN_B: exposure (0.4, -0.2); specific (0.4*0.10)^2
    assert subset_report.systematic_variance == pytest.approx(0.4**2 * 0.04 + (-0.2) ** 2 * 0.01)
    assert subset_report.specific_variance == pytest.approx((0.4 * 0.10) ** 2)


def test_declared_units_are_enforced_and_magnitudes_are_not_guessed() -> None:
    schema = _schema()
    covariance = factor_covariance_frame()
    covariance.attrs["quantplex_units"] = {"MKT": "percent_variance", "SIZE": "percent_variance"}
    with pytest.raises(schema.UnitError, match="MKT"):
        _bundle(factor_covariance=covariance)
    specific = specific_risk_frame()
    specific["specific_risk"] = [20.0, 10.0]
    bundle = _bundle(specific_risk=specific)
    assert bundle.return_unit.value == "decimal"
    report = bundle.total_risk(
        holdings_weights_frame(),
        return_unit="decimal",
        annualisation_factor=1.0,
        timestamp=TIMESTAMP,
        parameters=PARAMETERS,
    )
    assert report.specific_variance == pytest.approx((0.6 * 20.0) ** 2 + (0.4 * 10.0) ** 2)


def test_percent_bundle_uses_percent_moment_units() -> None:
    schema = _schema()
    percent = _bundle().convert_return_unit("percent", timestamp=TIMESTAMP, parameters=PARAMETERS)
    assert percent.factor_covariance.attrs["quantplex_units"]["MKT"] == "percent_variance"
    assert percent.specific_risk.attrs["quantplex_units"]["specific_risk"] == "percent_volatility"
    report = percent.decompose(
        holdings_weights_frame(),
        return_unit="percent",
        annualisation_factor=1.0,
        timestamp=TIMESTAMP,
        parameters=PARAMETERS,
    )
    assert report.summary.attrs["quantplex_units"]["total_variance"] == "percent_variance"
    assert report.contributions is not None
    assert report.contributions.attrs["quantplex_units"]["variance_contribution"] == (
        "percent_variance"
    )
    assert report.run.parameters["return_unit"] == "percent"
    assert report.run.parameters["annualisation_factor"] == 1.0
    assert report.run.as_of == "2026-12-18"
    schema.verify_run_record(report.summary)


def test_scale_invariant_covariance_and_conversion_stability() -> None:
    schema = _schema()
    tiny = factor_covariance_frame()
    tiny.loc[:, :] = [[1e-11, 1.5e-11], [1.5e-11, 1e-11]]
    with pytest.raises(schema.CovarianceError, match="positive semi-definite"):
        _bundle(factor_covariance=tiny)

    zero = factor_covariance_frame()
    zero.loc[:, :] = 0.0
    _bundle(factor_covariance=zero).validate()

    rank_deficient = factor_covariance_frame()
    rank_deficient.loc[:, :] = [[0.04, 0.04], [0.04, 0.04]]
    bundle = _bundle(factor_covariance=rank_deficient)
    bundle.validate()
    report = bundle.total_risk(
        holdings_weights_frame(),
        return_unit="decimal",
        annualisation_factor=1.0,
        timestamp=TIMESTAMP,
        parameters=PARAMETERS,
    )
    assert report.total_variance >= 0.0
    assert report.total_volatility == pytest.approx(report.total_variance**0.5)

    converted = _bundle().convert_return_unit("percent", timestamp=TIMESTAMP, parameters=PARAMETERS)
    converted.validate()
    restored = converted.convert_return_unit("decimal", timestamp=TIMESTAMP, parameters=PARAMETERS)
    restored.validate()
    assert restored.factor_covariance.loc["MKT", "MKT"] == pytest.approx(0.04)


def test_plain_holdings_reject_bad_weights_and_on_missing_is_explicit() -> None:
    schema = _schema()
    pd = pytest.importorskip("pandas")
    bundle = _bundle()
    bad_inf = holdings_weights_frame()
    bad_inf.loc[SYNTHETIC_ISIN, "weight"] = float("inf")
    with pytest.raises(schema.SchemaError, match="finite"):
        bundle.total_risk(
            bad_inf,
            return_unit="decimal",
            annualisation_factor=1.0,
            timestamp=TIMESTAMP,
            parameters=PARAMETERS,
        )
    bad_str = holdings_weights_frame()
    bad_str["weight"] = ["0.6", "0.4"]
    with pytest.raises(schema.SchemaError, match="float64|decimal"):
        bundle.total_risk(
            bad_str,
            return_unit="decimal",
            annualisation_factor=1.0,
            timestamp=TIMESTAMP,
            parameters=PARAMETERS,
        )
    bad_bool = pd.DataFrame(
        {"weight": [True, False]},
        index=holdings_weights_frame().index,
    )
    with pytest.raises(schema.SchemaError, match="float64|decimal"):
        bundle.total_risk(
            bad_bool,
            return_unit="decimal",
            annualisation_factor=1.0,
            timestamp=TIMESTAMP,
            parameters=PARAMETERS,
        )
    bad_pct = holdings_weights_frame()
    bad_pct.loc[SYNTHETIC_ISIN, "weight"] = 60.0
    with pytest.raises(schema.SchemaError, match="percent-scale"):
        bundle.total_risk(
            bad_pct,
            return_unit="decimal",
            annualisation_factor=1.0,
            timestamp=TIMESTAMP,
            parameters=PARAMETERS,
        )

    missing = holdings_weights_frame()
    missing.loc[SYNTHETIC_ISIN, "weight"] = pd.NA
    with pytest.raises(schema.MissingDataError, match="weight"):
        bundle.total_risk(
            missing,
            return_unit="decimal",
            annualisation_factor=1.0,
            timestamp=TIMESTAMP,
            parameters=PARAMETERS,
        )
    propagated = _bundle(on_missing="propagate").total_risk(
        missing,
        return_unit="decimal",
        annualisation_factor=1.0,
        timestamp=TIMESTAMP,
        parameters=PARAMETERS,
        on_missing="propagate",
    )
    assert pd.isna(propagated.total_variance)


def test_positions_as_of_must_match_bundle() -> None:
    schema = _schema()
    from datetime import date

    positions = schema.Positions.from_table(
        positions_frame(),
        as_of=date(2026, 12, 17),
        timestamp=TIMESTAMP,
        parameters=PARAMETERS,
    )
    with pytest.raises(schema.AlignmentError, match="as_of"):
        _bundle().total_risk(
            positions,
            return_unit="decimal",
            annualisation_factor=1.0,
            timestamp=TIMESTAMP,
            parameters=PARAMETERS,
        )


def test_annualisation_accepts_integral_and_rejects_extremes() -> None:
    schema = _schema()
    np = pytest.importorskip("numpy")
    assert schema.parse_annualisation_factor(np.int64(252)) == 252.0
    with pytest.raises(schema.AnnualisationError):
        schema.parse_annualisation_factor(1e-300)
    with pytest.raises(schema.AnnualisationError):
        schema.parse_annualisation_factor(1e308)


def test_plain_holdings_reject_canonical_duplicate_identifiers() -> None:
    schema = _schema()
    pd = pytest.importorskip("pandas")
    holdings = pd.DataFrame(
        {"weight": [0.3, 0.3]},
        index=pd.Index([SYNTHETIC_ISIN, f" {SYNTHETIC_ISIN.lower()} "], name="identifier"),
    )
    with pytest.raises(schema.AlignmentError, match="unique"):
        _bundle().total_risk(
            holdings,
            return_unit="decimal",
            annualisation_factor=1.0,
            timestamp=TIMESTAMP,
            parameters=PARAMETERS,
        )


def test_factor_return_hashes_ignore_datetime_resolution() -> None:
    schema = _schema()
    pd = pytest.importorskip("pandas")
    bundles = []
    for unit in ("ns", "us", "s"):
        returns = factor_returns_frame()
        returns.index = pd.DatetimeIndex(returns.index).astype(f"datetime64[{unit}]")
        returns.index.name = "date"
        bundles.append(_bundle(factor_returns=returns))
    first = bundles[0]
    for other in bundles[1:]:
        assert schema.hash_table(first.factor_returns) == schema.hash_table(other.factor_returns)
        assert first == other
        assert hash(first) == hash(other)


def test_large_universe_measurement_is_linear() -> None:
    pd = pytest.importorskip("pandas")
    count = 2000
    identifiers = [f"QPX{index:04d}" for index in range(count)]
    exposures = pd.DataFrame(
        {
            "identifier_kind": ["TICKER"] * count,
            "MKT": [1.0] * count,
            "SIZE": [0.0] * count,
        },
        index=pd.Index(identifiers, name="identifier"),
    )
    specific = pd.DataFrame(
        {"identifier_kind": ["TICKER"] * count, "specific_risk": [0.10] * count},
        index=pd.Index(identifiers, name="identifier"),
    )
    holdings = pd.DataFrame(
        {"weight": [1.0 / count] * count},
        index=pd.Index(identifiers, name="identifier"),
    )
    bundle = _bundle(exposures=exposures, specific_risk=specific)
    started = __import__("time").perf_counter()
    report = bundle.total_risk(
        holdings,
        return_unit="decimal",
        annualisation_factor=1.0,
        timestamp=TIMESTAMP,
        parameters=PARAMETERS,
    )
    elapsed = __import__("time").perf_counter() - started
    assert report.total_variance > 0.0
    assert elapsed < 1.0


def test_near_psd_levered_hedge_clamps_tiny_negative_variance() -> None:
    pd = pytest.importorskip("pandas")
    covariance = factor_covariance_frame()
    covariance.loc[:, :] = [[1.0, 1.0], [1.0, 1.0 - 1e-11]]
    exposures = exposures_frame()
    exposures["MKT"] = [5.0, 0.0]
    exposures["SIZE"] = [-5.0, 0.0]
    bundle = _bundle(factor_covariance=covariance, exposures=exposures)
    holdings = pd.DataFrame(
        {"weight": [1.0, 0.0]},
        index=exposures.index,
    )
    report = bundle.total_risk(
        holdings,
        return_unit="decimal",
        annualisation_factor=1.0,
        timestamp=TIMESTAMP,
        parameters=PARAMETERS,
    )
    assert report.systematic_variance == 0.0


def test_float64_na_propagates_and_intraday_factor_returns_are_rejected() -> None:
    schema = _schema()
    pd = pytest.importorskip("pandas")
    holdings = holdings_weights_frame().astype({"weight": "Float64"})
    holdings.loc[SYNTHETIC_ISIN, "weight"] = pd.NA
    propagated = _bundle(on_missing="propagate").total_risk(
        holdings,
        return_unit="decimal",
        annualisation_factor=1.0,
        timestamp=TIMESTAMP,
        parameters=PARAMETERS,
        on_missing="propagate",
    )
    assert pd.isna(propagated.total_variance)

    returns = factor_returns_frame()
    returns.index = pd.DatetimeIndex(
        ["2026-12-17 00:00:00", "2026-12-18 23:59:00"],
        name="date",
    )
    with pytest.raises(schema.SchemaError, match="midnight"):
        _bundle(
            factor_returns=returns,
            as_of=pd.Timestamp("2026-12-18 09:00:00", tz="UTC"),
        )


def test_mismatched_identifier_kind_is_rejected() -> None:
    schema = _schema()
    specific = specific_risk_frame()
    specific.loc[SYNTHETIC_ISIN, "identifier_kind"] = "TICKER"
    with pytest.raises(schema.AlignmentError, match="identifier_kind"):
        _bundle(specific_risk=specific)


def test_factor_returns_reject_lookahead_and_unsorted_dates() -> None:
    schema = _schema()
    pd = pytest.importorskip("pandas")
    future = factor_returns_frame()
    future.index = pd.DatetimeIndex(["2026-12-18", "2026-12-19"], name="date")
    with pytest.raises(schema.SchemaError, match="after as_of"):
        _bundle(factor_returns=future)
    unsorted = factor_returns_frame().iloc[::-1]
    with pytest.raises(schema.SchemaError, match="monotonic"):
        _bundle(factor_returns=unsorted)
