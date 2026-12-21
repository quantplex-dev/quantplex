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
