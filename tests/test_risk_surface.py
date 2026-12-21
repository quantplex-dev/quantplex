"""SVI validate-only diagnostics and seeded multi-start calibration."""

from __future__ import annotations

import math

import pytest

from derivatives_fixtures import PARAMETERS
from quantplex.risk._optional import risk_extra_installed
from schema_fixtures import AS_OF, SYNTHETIC_TICKER, SYNTHETIC_TICKER_B, TIMESTAMP

pytest.importorskip("pandas")

pytestmark = pytest.mark.skipif(
    not risk_extra_installed(),
    reason="quantplex[risk] is not installed",
)

K_GRID = tuple(i / 10 for i in range(-10, 11))
GOOD_SLICE = {
    "a": 0.04,
    "b": 0.10,
    "rho": -0.30,
    "m": 0.0,
    "sigma": 0.20,
}
BUTTERFLY_SLICE = {
    "a": 0.02,
    "b": 0.50,
    "rho": -0.70,
    "m": 0.0,
    "sigma": 0.10,
}
CALENDAR_SHORT = {
    "a": 0.02,
    "b": 0.05,
    "rho": -0.30,
    "m": 0.0,
    "sigma": 0.20,
}
CALENDAR_LONG = {
    "a": 0.01,
    "b": 0.05,
    "rho": -0.30,
    "m": 0.0,
    "sigma": 0.20,
}


def _deriv():
    import quantplex.risk.derivatives as derivatives

    return derivatives


def _schema():
    import quantplex.risk.schema as schema

    return schema


def _slice_kwargs(**overrides):
    payload = {
        "identifier": SYNTHETIC_TICKER,
        "identifier_kind": "TICKER",
        "time_to_expiry": 1.0,
        **GOOD_SLICE,
        "k_grid": K_GRID,
        "timestamp": TIMESTAMP,
        "parameters": PARAMETERS,
        "as_of": AS_OF,
    }
    payload.update(overrides)
    return payload


def test_raw_bounds_are_necessary_not_sufficient() -> None:
    derivatives = _deriv()
    bounds = derivatives.raw_svi_bounds(**BUTTERFLY_SLICE)
    assert bounds["raw_bounds_pass"] is True
    assert bounds["raw_bounds_sufficient"] is False
    result = derivatives.validate_svi_slice(**_slice_kwargs(**BUTTERFLY_SLICE))
    row = result.summary.loc[SYNTHETIC_TICKER]
    assert bool(row["raw_bounds_pass"]) is True
    assert bool(row["butterfly_pass"]) is False
    assert float(row["min_g"]) < 0.0
    schema = _schema()
    schema.verify_run_record(result.summary)
    schema.verify_run_record(result.grid)


def test_good_slice_passes_butterfly() -> None:
    derivatives = _deriv()
    result = derivatives.validate_svi_slice(**_slice_kwargs())
    row = result.summary.loc[SYNTHETIC_TICKER]
    assert bool(row["raw_bounds_pass"]) is True
    assert bool(row["butterfly_pass"]) is True
    assert float(row["min_g"]) >= 0.0
    k = 0.0
    analytic = derivatives.svi_durrleman_g(k, **GOOD_SLICE)
    grid_row = result.grid.loc[f"{SYNTHETIC_TICKER}|k={k:.16g}"]
    assert float(grid_row["g"]) == pytest.approx(analytic, abs=1e-15)


def test_calendar_arbitrage_flags_surface_that_passes_slice_checks() -> None:
    derivatives = _deriv()
    pd = pytest.importorskip("pandas")
    short = derivatives.validate_svi_slice(**_slice_kwargs(time_to_expiry=0.25, **CALENDAR_SHORT))
    long = derivatives.validate_svi_slice(
        **_slice_kwargs(
            identifier=SYNTHETIC_TICKER_B,
            time_to_expiry=1.0,
            **CALENDAR_LONG,
        )
    )
    assert bool(short.summary.iloc[0]["raw_bounds_pass"]) is True
    assert bool(short.summary.iloc[0]["butterfly_pass"]) is True
    assert bool(long.summary.iloc[0]["raw_bounds_pass"]) is True
    assert bool(long.summary.iloc[0]["butterfly_pass"]) is True
    slices = pd.DataFrame(
        {
            "identifier_kind": ["TICKER", "TICKER"],
            "time_to_expiry": [1.0, 0.25],
            "a": [CALENDAR_LONG["a"], CALENDAR_SHORT["a"]],
            "b": [CALENDAR_LONG["b"], CALENDAR_SHORT["b"]],
            "rho": [CALENDAR_LONG["rho"], CALENDAR_SHORT["rho"]],
            "m": [CALENDAR_LONG["m"], CALENDAR_SHORT["m"]],
            "sigma": [CALENDAR_LONG["sigma"], CALENDAR_SHORT["sigma"]],
        },
        index=pd.Index([SYNTHETIC_TICKER_B, SYNTHETIC_TICKER], name="identifier"),
    )
    surface = derivatives.validate_svi_surface(
        slices,
        k_grid=K_GRID,
        timestamp=TIMESTAMP,
        parameters=PARAMETERS,
        as_of=AS_OF,
    )
    summary = surface.summary.loc["surface"]
    assert bool(summary["raw_bounds_pass"]) is True
    assert bool(summary["butterfly_pass"]) is True
    assert bool(summary["calendar_pass"]) is False
    assert float(summary["min_dw"]) < 0.0
    assert float(summary["t_short"]) == pytest.approx(0.25)
    assert float(summary["t_long"]) == pytest.approx(1.0)
    _schema().verify_run_record(surface.summary)
    _schema().verify_run_record(surface.calendar_grid)


def test_k_grid_is_required() -> None:
    derivatives = _deriv()
    payload = _slice_kwargs()
    del payload["k_grid"]
    with pytest.raises(TypeError, match="k_grid"):
        derivatives.validate_svi_slice(**payload)


def test_rejects_bool_inf_and_non_positive_maturity() -> None:
    derivatives = _deriv()
    with pytest.raises(TypeError, match="a"):
        derivatives.validate_svi_slice(**_slice_kwargs(a=True))
    with pytest.raises(ValueError, match="b"):
        derivatives.validate_svi_slice(**_slice_kwargs(b=float("inf")))
    with pytest.raises(ValueError, match="time_to_expiry"):
        derivatives.validate_svi_slice(**_slice_kwargs(time_to_expiry=0.0))
    with pytest.raises(ValueError, match="k_grid"):
        derivatives.validate_svi_slice(**_slice_kwargs(k_grid=(0.0, float("nan"))))


def _quote_frame():
    pd = pytest.importorskip("pandas")
    derivatives = _deriv()
    rows = []
    identifiers = []
    strikes_k = (-0.3, -0.2, -0.1, 0.0, 0.1, 0.2, 0.3)
    for tenor, scale in ((0.25, 0.25), (1.0, 1.0)):
        params = {
            "a": GOOD_SLICE["a"] * scale,
            "b": GOOD_SLICE["b"] * scale,
            "rho": GOOD_SLICE["rho"],
            "m": GOOD_SLICE["m"],
            "sigma": GOOD_SLICE["sigma"],
        }
        for index, k_value in enumerate(strikes_k):
            total = derivatives.svi_total_variance(k_value, **params)
            implied = math.sqrt(total / tenor)
            identifier = f"Q{int(tenor * 100):03d}{index:02d}"
            identifiers.append(identifier)
            rows.append(
                {
                    "identifier_kind": "TICKER",
                    "log_moneyness": k_value,
                    "time_to_expiry": tenor,
                    "implied_volatility": implied,
                }
            )
    return pd.DataFrame(rows, index=pd.Index(identifiers, name="identifier"))


def test_calibration_is_reproducible_and_reports_starts() -> None:
    derivatives = _deriv()
    quotes = _quote_frame()
    first = derivatives.calibrate_svi(
        quotes,
        k_grid=K_GRID,
        seed=7,
        n_starts=4,
        timestamp=TIMESTAMP,
        parameters=PARAMETERS,
        as_of=AS_OF,
    )
    second = derivatives.calibrate_svi(
        quotes,
        k_grid=K_GRID,
        seed=7,
        n_starts=4,
        timestamp=TIMESTAMP,
        parameters=PARAMETERS,
        as_of=AS_OF,
    )
    assert first.fitted["a"].tolist() == second.fitted["a"].tolist()
    assert first.fitted["b"].tolist() == second.fitted["b"].tolist()
    assert first.fitted["rho"].tolist() == second.fitted["rho"].tolist()
    assert first.fitted["m"].tolist() == second.fitted["m"].tolist()
    assert first.fitted["sigma"].tolist() == second.fitted["sigma"].tolist()
    assert list(first.fitted["n_starts"]) == [4, 4]
    assert len(first.starts) == 8
    assert set(first.starts["start_index"]) == {0, 1, 2, 3}
    assert bool(first.fitted["converged"].all())
    assert float(first.fitted["rmse"].max()) < 1e-8
    record = _schema().verify_run_record(first.fitted)
    assert record.parameters["seed"] == 7
    assert record.parameters["n_starts"] == 4
    _schema().verify_run_record(first.starts)
    _schema().verify_run_record(first.residuals)
    _schema().verify_run_record(first.diagnostics.summary)
    assert bool(first.diagnostics.summary.loc["surface", "butterfly_pass"]) is True
    values = first.fitted["a"].to_numpy(copy=False)
    assert values.flags.writeable is False


def test_calibration_requires_seed_and_n_starts() -> None:
    derivatives = _deriv()
    quotes = _quote_frame()
    with pytest.raises(TypeError, match="seed"):
        derivatives.calibrate_svi(
            quotes,
            k_grid=K_GRID,
            n_starts=3,
            timestamp=TIMESTAMP,
            parameters=PARAMETERS,
            as_of=AS_OF,
        )
    with pytest.raises(TypeError, match="n_starts"):
        derivatives.calibrate_svi(
            quotes,
            k_grid=K_GRID,
            seed=7,
            timestamp=TIMESTAMP,
            parameters=PARAMETERS,
            as_of=AS_OF,
        )
    with pytest.raises(TypeError, match="seed"):
        derivatives.calibrate_svi(
            quotes,
            k_grid=K_GRID,
            seed=True,
            n_starts=3,
            timestamp=TIMESTAMP,
            parameters=PARAMETERS,
            as_of=AS_OF,
        )


def test_validate_does_not_calibrate() -> None:
    derivatives = _deriv()
    source = derivatives.validate_svi_surface.__code__.co_names
    assert "least_squares" not in source
    assert "calibrate_svi" not in source


def test_surface_aligns_slices_by_identifier() -> None:
    derivatives = _deriv()
    pd = pytest.importorskip("pandas")
    ordered = pd.DataFrame(
        {
            "identifier_kind": ["TICKER", "TICKER"],
            "time_to_expiry": [0.25, 1.0],
            "a": [0.02, 0.04],
            "b": [0.05, 0.10],
            "rho": [-0.3, -0.3],
            "m": [0.0, 0.0],
            "sigma": [0.2, 0.2],
        },
        index=pd.Index([SYNTHETIC_TICKER, SYNTHETIC_TICKER_B], name="identifier"),
    )
    reversed_rows = ordered.iloc[::-1]
    first = derivatives.validate_svi_surface(
        ordered,
        k_grid=K_GRID,
        timestamp=TIMESTAMP,
        parameters=PARAMETERS,
        as_of=AS_OF,
    )
    second = derivatives.validate_svi_surface(
        reversed_rows,
        k_grid=K_GRID,
        timestamp=TIMESTAMP,
        parameters=PARAMETERS,
        as_of=AS_OF,
    )
    assert list(first.slices.index) == [SYNTHETIC_TICKER, SYNTHETIC_TICKER_B]
    assert list(second.slices.index) == [SYNTHETIC_TICKER_B, SYNTHETIC_TICKER]
    assert bool(first.summary.loc["surface", "calendar_pass"]) is True
    assert bool(second.summary.loc["surface", "calendar_pass"]) is True
    assert float(first.summary.loc["surface", "min_dw"]) == pytest.approx(
        float(second.summary.loc["surface", "min_dw"])
    )
