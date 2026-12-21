"""SVI volatility-surface diagnostics.

The default API is validate-only: raw SVI parameters go in and structured
diagnostic flags come out. Calibration to observed quotes is a separate
diagnostic function. Raw parameter bounds are necessary and not
sufficient. Butterfly checks evaluate Durrleman's condition on an
explicit log-moneyness grid. Calendar checks evaluate total variance
across sorted maturity slices on that same grid.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, cast

import pandas as pd

from quantplex.risk.derivatives._common import (
    CONVENTIONS,
    attach_output_record,
    canonical_identifier,
    hash_mapping,
    require_derivatives_on_missing,
    require_finite_number,
    require_numeric_cell,
    require_parameters,
    require_positive_number,
    stamp_units,
)
from quantplex.risk.derivatives.errors import DerivativesError
from quantplex.risk.schema.errors import IdentifierError, MissingDataError, SchemaError
from quantplex.risk.schema.provenance import hash_table
from quantplex.risk.schema.tables import ColumnSpec, TableSpec, Unit, copy_frame

_RHO_LIMIT = 1.0 - 1e-12
_SIGMA_FLOOR = 1e-8
_BUTTERFLY_TOL = 0.0
_CALENDAR_TOL = 0.0

SVI_SLICES_SPEC = TableSpec(
    name="svi_slices",
    columns=(
        ColumnSpec("identifier_kind", "string", False, Unit.LABEL),
        ColumnSpec("time_to_expiry", "float64", False, Unit.YEAR_FRACTION),
        ColumnSpec("a", "float64", False, Unit.SVI_A),
        ColumnSpec("b", "float64", False, Unit.SVI_B),
        ColumnSpec("rho", "float64", False, Unit.SVI_RHO),
        ColumnSpec("m", "float64", False, Unit.SVI_M),
        ColumnSpec("sigma", "float64", False, Unit.SVI_SIGMA),
    ),
    index_unique=True,
    index_name="identifier",
)

SVI_QUOTES_SPEC = TableSpec(
    name="svi_quotes",
    columns=(
        ColumnSpec("identifier_kind", "string", False, Unit.LABEL),
        ColumnSpec("log_moneyness", "float64", False, Unit.LOG_MONEYNESS),
        ColumnSpec("time_to_expiry", "float64", False, Unit.YEAR_FRACTION),
        ColumnSpec("implied_volatility", "float64", False, Unit.IMPLIED_VOLATILITY),
    ),
    index_unique=True,
    index_name="identifier",
)

SVI_SLICE_SUMMARY_SPEC = TableSpec(
    name="svi_slice_summary",
    columns=(
        ColumnSpec("time_to_expiry", "float64", False, Unit.YEAR_FRACTION),
        ColumnSpec("a", "float64", False, Unit.SVI_A),
        ColumnSpec("b", "float64", False, Unit.SVI_B),
        ColumnSpec("rho", "float64", False, Unit.SVI_RHO),
        ColumnSpec("m", "float64", False, Unit.SVI_M),
        ColumnSpec("sigma", "float64", False, Unit.SVI_SIGMA),
        ColumnSpec("bound_b", "bool", False, Unit.FLAG),
        ColumnSpec("bound_rho", "bool", False, Unit.FLAG),
        ColumnSpec("bound_sigma", "bool", False, Unit.FLAG),
        ColumnSpec("bound_min_variance", "bool", False, Unit.FLAG),
        ColumnSpec("raw_bounds_pass", "bool", False, Unit.FLAG),
        ColumnSpec("raw_bounds_sufficient", "bool", False, Unit.FLAG),
        ColumnSpec("min_g", "float64", True, Unit.DURRLEMAN_G),
        ColumnSpec("offending_k", "float64", True, Unit.LOG_MONEYNESS),
        ColumnSpec("butterfly_pass", "bool", False, Unit.FLAG),
    ),
    index_unique=True,
    index_name="identifier",
)

SVI_BUTTERFLY_GRID_SPEC = TableSpec(
    name="svi_butterfly_grid",
    columns=(
        ColumnSpec("slice_identifier", "string", False, Unit.IDENTIFIER),
        ColumnSpec("time_to_expiry", "float64", False, Unit.YEAR_FRACTION),
        ColumnSpec("k", "float64", False, Unit.LOG_MONEYNESS),
        ColumnSpec("total_variance", "float64", False, Unit.TOTAL_VARIANCE),
        ColumnSpec("w_prime", "float64", True, Unit.TOTAL_VARIANCE),
        ColumnSpec("w_second", "float64", True, Unit.TOTAL_VARIANCE),
        ColumnSpec("g", "float64", True, Unit.DURRLEMAN_G),
        ColumnSpec("butterfly_ok", "bool", False, Unit.FLAG),
    ),
    index_unique=True,
    index_name="identifier",
)

SVI_CALENDAR_GRID_SPEC = TableSpec(
    name="svi_calendar_grid",
    columns=(
        ColumnSpec("k", "float64", False, Unit.LOG_MONEYNESS),
        ColumnSpec("t_short", "float64", False, Unit.YEAR_FRACTION),
        ColumnSpec("t_long", "float64", False, Unit.YEAR_FRACTION),
        ColumnSpec("w_short", "float64", False, Unit.TOTAL_VARIANCE),
        ColumnSpec("w_long", "float64", False, Unit.TOTAL_VARIANCE),
        ColumnSpec("dw", "float64", False, Unit.TOTAL_VARIANCE_CHANGE),
        ColumnSpec("calendar_ok", "bool", False, Unit.FLAG),
    ),
    index_unique=True,
    index_name="identifier",
)

SVI_SURFACE_SUMMARY_SPEC = TableSpec(
    name="svi_surface_summary",
    columns=(
        ColumnSpec("n_slices", "int64", False, Unit.COUNT),
        ColumnSpec("raw_bounds_pass", "bool", False, Unit.FLAG),
        ColumnSpec("butterfly_pass", "bool", False, Unit.FLAG),
        ColumnSpec("calendar_pass", "bool", False, Unit.FLAG),
        ColumnSpec("min_g", "float64", True, Unit.DURRLEMAN_G),
        ColumnSpec("min_dw", "float64", True, Unit.TOTAL_VARIANCE_CHANGE),
        ColumnSpec("offending_k_butterfly", "float64", True, Unit.LOG_MONEYNESS),
        ColumnSpec("offending_k_calendar", "float64", True, Unit.LOG_MONEYNESS),
        ColumnSpec("t_short", "float64", True, Unit.YEAR_FRACTION),
        ColumnSpec("t_long", "float64", True, Unit.YEAR_FRACTION),
    ),
    index_unique=True,
    index_name="identifier",
)

SVI_FIT_SPEC = TableSpec(
    name="svi_fitted_slices",
    columns=(
        ColumnSpec("time_to_expiry", "float64", False, Unit.YEAR_FRACTION),
        ColumnSpec("a", "float64", False, Unit.SVI_A),
        ColumnSpec("b", "float64", False, Unit.SVI_B),
        ColumnSpec("rho", "float64", False, Unit.SVI_RHO),
        ColumnSpec("m", "float64", False, Unit.SVI_M),
        ColumnSpec("sigma", "float64", False, Unit.SVI_SIGMA),
        ColumnSpec("rmse", "float64", False, Unit.RESIDUAL),
        ColumnSpec("converged", "bool", False, Unit.FLAG),
        ColumnSpec("best_start", "int64", False, Unit.COUNT),
        ColumnSpec("n_starts", "int64", False, Unit.COUNT),
        ColumnSpec("n_quotes", "int64", False, Unit.COUNT),
    ),
    index_unique=True,
    index_name="identifier",
)

SVI_STARTS_SPEC = TableSpec(
    name="svi_calibration_starts",
    columns=(
        ColumnSpec("slice_identifier", "string", False, Unit.IDENTIFIER),
        ColumnSpec("start_index", "int64", False, Unit.COUNT),
        ColumnSpec("success", "bool", False, Unit.FLAG),
        ColumnSpec("cost", "float64", False, Unit.RESIDUAL),
        ColumnSpec("nfev", "int64", False, Unit.COUNT),
        ColumnSpec("a", "float64", False, Unit.SVI_A),
        ColumnSpec("b", "float64", False, Unit.SVI_B),
        ColumnSpec("rho", "float64", False, Unit.SVI_RHO),
        ColumnSpec("m", "float64", False, Unit.SVI_M),
        ColumnSpec("sigma", "float64", False, Unit.SVI_SIGMA),
        ColumnSpec("message", "string", False, Unit.STATUS),
    ),
    index_unique=True,
    index_name="identifier",
)

SVI_RESIDUAL_SPEC = TableSpec(
    name="svi_calibration_residuals",
    columns=(
        ColumnSpec("slice_identifier", "string", False, Unit.IDENTIFIER),
        ColumnSpec("log_moneyness", "float64", False, Unit.LOG_MONEYNESS),
        ColumnSpec("time_to_expiry", "float64", False, Unit.YEAR_FRACTION),
        ColumnSpec("market_total_variance", "float64", False, Unit.TOTAL_VARIANCE),
        ColumnSpec("fitted_total_variance", "float64", False, Unit.TOTAL_VARIANCE),
        ColumnSpec("residual", "float64", False, Unit.RESIDUAL),
    ),
    index_unique=True,
    index_name="identifier",
)


@dataclass(frozen=True)
class SviSliceDiagnostics:
    """Validate-only diagnostics for one SVI slice."""

    summary: pd.DataFrame
    grid: pd.DataFrame


@dataclass(frozen=True)
class SviSurfaceDiagnostics:
    """Validate-only diagnostics for an SVI surface."""

    summary: pd.DataFrame
    slices: pd.DataFrame
    butterfly_grid: pd.DataFrame
    calendar_grid: pd.DataFrame


@dataclass(frozen=True)
class SviCalibrationResult:
    """Diagnostic SVI fit, multi-start report, and no-arbitrage checks."""

    fitted: pd.DataFrame
    starts: pd.DataFrame
    residuals: pd.DataFrame
    diagnostics: SviSurfaceDiagnostics


def svi_total_variance(
    k: float,
    *,
    a: float,
    b: float,
    rho: float,
    m: float,
    sigma: float,
) -> float:
    """Return raw SVI total variance ``w(k)``."""
    k_value = require_finite_number(k, label="k")
    params = _require_svi_parameters(a=a, b=b, rho=rho, m=m, sigma=sigma, strict_domain=False)
    return _w(k_value, **params)


def svi_derivatives(
    k: float,
    *,
    a: float,
    b: float,
    rho: float,
    m: float,
    sigma: float,
) -> tuple[float, float, float]:
    """Return ``(w, w', w'')`` for raw SVI at log-moneyness ``k``."""
    k_value = require_finite_number(k, label="k")
    params = _require_svi_parameters(a=a, b=b, rho=rho, m=m, sigma=sigma, strict_domain=False)
    derivatives = _derivatives(k_value, **params)
    if derivatives is None:
        raise ValueError("SVI derivatives are undefined when sigma is 0 and k equals m")
    return derivatives


def svi_durrleman_g(
    k: float,
    *,
    a: float,
    b: float,
    rho: float,
    m: float,
    sigma: float,
) -> float:
    """Return Durrleman's ``g(k)`` from the analytical SVI derivatives."""
    k_value = require_finite_number(k, label="k")
    params = _require_svi_parameters(a=a, b=b, rho=rho, m=m, sigma=sigma, strict_domain=False)
    derivatives = _derivatives(k_value, **params)
    if derivatives is None:
        raise ValueError("Durrleman's g(k) is undefined when sigma is 0 and k equals m")
    w, w_prime, w_second = derivatives
    value = _g(k_value, w, w_prime, w_second)
    if value is None:
        raise ValueError("Durrleman's g(k) requires positive total variance")
    return value


def raw_svi_bounds(
    *,
    a: float,
    b: float,
    rho: float,
    m: float,
    sigma: float,
) -> dict[str, bool]:
    """Return raw SVI parameter-bound flags.

    These bounds are necessary and not sufficient for a butterfly-free or
    calendar-free slice.
    """
    params = _require_svi_parameters(a=a, b=b, rho=rho, m=m, sigma=sigma, strict_domain=False)
    bound_b = params["b"] >= 0.0
    bound_rho = abs(params["rho"]) < 1.0
    bound_sigma = params["sigma"] > 0.0
    if params["b"] < 0.0 or abs(params["rho"]) > 1.0:
        bound_min_variance = False
    else:
        min_variance = params["a"] + params["b"] * abs(params["sigma"]) * math.sqrt(
            max(0.0, 1.0 - params["rho"] * params["rho"])
        )
        bound_min_variance = min_variance >= 0.0
    return {
        "bound_b": bound_b,
        "bound_rho": bound_rho,
        "bound_sigma": bound_sigma,
        "bound_min_variance": bound_min_variance,
        "raw_bounds_pass": bound_b and bound_rho and bound_sigma and bound_min_variance,
        "raw_bounds_sufficient": False,
    }


def validate_svi_slice(
    *,
    identifier: str,
    identifier_kind: str,
    time_to_expiry: float,
    a: float,
    b: float,
    rho: float,
    m: float,
    sigma: float,
    k_grid: Sequence[float],
    timestamp: object,
    parameters: Mapping[str, Any],
    as_of: object,
    on_missing: str = "raise",
) -> SviSliceDiagnostics:
    """Validate one SVI slice. This function does not calibrate."""
    policy = require_derivatives_on_missing(on_missing)
    slice_id = _require_label(identifier, identifier_kind)
    tenor = require_positive_number(time_to_expiry, label="time_to_expiry")
    params = _require_svi_parameters(a=a, b=b, rho=rho, m=m, sigma=sigma, strict_domain=False)
    grid = require_k_grid(k_grid)
    bounds = raw_svi_bounds(**params)
    grid_rows, grid_labels, min_g, offending_k, butterfly_pass = _butterfly_rows(
        slice_identifier=slice_id,
        time_to_expiry=tenor,
        params=params,
        k_grid=grid,
    )
    summary_row = {
        "time_to_expiry": tenor,
        **params,
        **bounds,
        "min_g": float("nan") if min_g is None else min_g,
        "offending_k": (float("nan") if butterfly_pass or offending_k is None else offending_k),
        "butterfly_pass": butterfly_pass,
    }
    recorded = _surface_parameters(
        parameters,
        extra={
            "k_grid": list(grid),
            "check": "validate_svi_slice",
            "raw_bounds_sufficient": False,
            "butterfly": "durrleman_g",
        },
    )
    hashes = {
        "slice": hash_mapping({"identifier": slice_id, "time_to_expiry": tenor, **params}),
        "k_grid": _hash_sequence("k_grid", grid),
        "parameters": hash_mapping({key: recorded[key] for key in sorted(recorded)}),
    }
    summary = _attach_table(
        pd.DataFrame([summary_row], index=pd.Index([slice_id], name="identifier")),
        SVI_SLICE_SUMMARY_SPEC,
        timestamp=timestamp,
        parameters=recorded,
        input_hashes=hashes,
        as_of=as_of,
        on_missing=policy,
    )
    grid_table = _attach_table(
        pd.DataFrame(grid_rows, index=pd.Index(grid_labels, name="identifier")),
        SVI_BUTTERFLY_GRID_SPEC,
        timestamp=timestamp,
        parameters=recorded,
        input_hashes=hashes,
        as_of=as_of,
        on_missing=policy,
    )
    return SviSliceDiagnostics(summary=summary, grid=grid_table)


def validate_svi_surface(
    slices: pd.DataFrame,
    *,
    k_grid: Sequence[float],
    timestamp: object,
    parameters: Mapping[str, Any],
    as_of: object,
    input_hashes: Mapping[str, str] | None = None,
    on_missing: str = "raise",
) -> SviSurfaceDiagnostics:
    """Validate an SVI surface. This function does not calibrate.

    Slices align by identifier and are ordered by ``time_to_expiry`` for the
    calendar check. ``k_grid`` is required.
    """
    policy = require_derivatives_on_missing(on_missing)
    if slices.empty:
        raise DerivativesError("slices must be non-empty")
    grid = require_k_grid(k_grid)
    frozen = _canonicalize_slices(slices, on_missing=policy)
    hashes = dict(input_hashes or {})
    hashes.setdefault("slices", hash_table(frozen))
    hashes["k_grid"] = _hash_sequence("k_grid", grid)
    recorded = _surface_parameters(
        parameters,
        extra={
            "k_grid": list(grid),
            "check": "validate_svi_surface",
            "raw_bounds_sufficient": False,
            "butterfly": "durrleman_g",
            "calendar": "total_variance_nondecreasing_in_maturity",
        },
    )
    hashes["parameters"] = hash_mapping({key: recorded[key] for key in sorted(recorded)})
    diagnostics = _diagnose_surface(
        frozen,
        k_grid=grid,
        timestamp=timestamp,
        parameters=recorded,
        input_hashes=hashes,
        as_of=as_of,
        on_missing=policy,
    )
    return diagnostics


def calibrate_svi(
    quotes: pd.DataFrame,
    *,
    k_grid: Sequence[float],
    seed: int,
    n_starts: int,
    timestamp: object,
    parameters: Mapping[str, Any],
    as_of: object,
    input_hashes: Mapping[str, str] | None = None,
    on_missing: str = "raise",
) -> SviCalibrationResult:
    """Fit raw SVI slices as a diagnostic and run the validate-only checks.

    ``seed`` and ``n_starts`` are required. The fit is multi-start and uses
    no unseeded randomness. Fitted parameters are then passed through the
    same raw-bound, butterfly, and calendar checks as ``validate_svi_surface``.
    """
    policy = require_derivatives_on_missing(on_missing)
    if quotes.empty:
        raise DerivativesError("quotes must be non-empty")
    grid = require_k_grid(k_grid)
    seed_value = _require_seed(seed)
    starts_count = _require_n_starts(n_starts)
    frozen = _canonicalize_quotes(quotes, on_missing=policy)
    if "seed" in parameters:
        recorded_seed = parameters["seed"]
        if isinstance(recorded_seed, bool) or recorded_seed != seed_value:
            raise DerivativesError("parameters['seed'] must match the explicit seed")
    hashes = dict(input_hashes or {})
    hashes.setdefault("quotes", hash_table(frozen))
    hashes["k_grid"] = _hash_sequence("k_grid", grid)
    recorded = _surface_parameters(
        parameters,
        extra={
            "k_grid": list(grid),
            "seed": seed_value,
            "n_starts": starts_count,
            "check": "calibrate_svi",
            "calibration": "diagnostic_svi_least_squares",
            "raw_bounds_sufficient": False,
            "butterfly": "durrleman_g",
            "calendar": "total_variance_nondecreasing_in_maturity",
        },
    )
    hashes["parameters"] = hash_mapping({key: recorded[key] for key in sorted(recorded)})
    grouped = _group_quotes(frozen)
    import numpy as np

    rng = np.random.default_rng(seed_value)
    fit_rows: list[dict[str, object]] = []
    fit_labels: list[str] = []
    start_rows: list[dict[str, object]] = []
    start_labels: list[str] = []
    residual_rows: list[dict[str, object]] = []
    residual_labels: list[str] = []
    slice_rows: list[dict[str, object]] = []
    slice_labels: list[str] = []
    for slice_number, tenor in enumerate(sorted(grouped), start=1):
        quotes_for_slice = sorted(grouped[tenor], key=lambda item: (item[0], item[2]))
        if len({item[0] for item in quotes_for_slice}) < 5:
            raise DerivativesError(
                "SVI calibration needs at least 5 distinct log_moneyness values "
                f"at time_to_expiry {tenor}"
            )
        slice_id = f"SVI{slice_number}"
        k_values = [item[0] for item in quotes_for_slice]
        w_values = [item[1] * item[1] * tenor for item in quotes_for_slice]
        fitted, start_report = _fit_slice(
            k_values,
            w_values,
            n_starts=starts_count,
            rng=rng,
        )
        fit_labels.append(slice_id)
        fit_rows.append(
            {
                "time_to_expiry": tenor,
                "a": fitted["a"],
                "b": fitted["b"],
                "rho": fitted["rho"],
                "m": fitted["m"],
                "sigma": fitted["sigma"],
                "rmse": fitted["rmse"],
                "converged": fitted["converged"],
                "best_start": fitted["best_start"],
                "n_starts": starts_count,
                "n_quotes": len(quotes_for_slice),
            }
        )
        slice_labels.append(slice_id)
        slice_rows.append(
            {
                "identifier_kind": "TICKER",
                "time_to_expiry": tenor,
                "a": fitted["a"],
                "b": fitted["b"],
                "rho": fitted["rho"],
                "m": fitted["m"],
                "sigma": fitted["sigma"],
            }
        )
        for report in start_report:
            start_id = f"{slice_id}|start={report['start_index']}"
            start_labels.append(start_id)
            start_rows.append({"slice_identifier": slice_id, **report})
        params = {
            "a": float(fitted["a"]),
            "b": float(fitted["b"]),
            "rho": float(fitted["rho"]),
            "m": float(fitted["m"]),
            "sigma": float(fitted["sigma"]),
        }
        for k_value, implied, quote_id in quotes_for_slice:
            market_w = implied * implied * tenor
            fitted_w = _w(k_value, **params)
            residual_id = f"{quote_id}|residual"
            residual_labels.append(residual_id)
            residual_rows.append(
                {
                    "slice_identifier": slice_id,
                    "log_moneyness": k_value,
                    "time_to_expiry": tenor,
                    "market_total_variance": market_w,
                    "fitted_total_variance": fitted_w,
                    "residual": fitted_w - market_w,
                }
            )
    slices = pd.DataFrame(
        slice_rows,
        index=pd.Index(slice_labels, name="identifier"),
    )
    diagnostics = _diagnose_surface(
        _canonicalize_slices(slices, on_missing=policy),
        k_grid=grid,
        timestamp=timestamp,
        parameters=recorded,
        input_hashes=hashes,
        as_of=as_of,
        on_missing=policy,
    )
    fitted_table = _attach_table(
        pd.DataFrame(fit_rows, index=pd.Index(fit_labels, name="identifier")),
        SVI_FIT_SPEC,
        timestamp=timestamp,
        parameters=recorded,
        input_hashes=hashes,
        as_of=as_of,
        on_missing=policy,
    )
    starts_table = _attach_table(
        pd.DataFrame(start_rows, index=pd.Index(start_labels, name="identifier")),
        SVI_STARTS_SPEC,
        timestamp=timestamp,
        parameters=recorded,
        input_hashes=hashes,
        as_of=as_of,
        on_missing=policy,
    )
    residuals_table = _attach_table(
        pd.DataFrame(residual_rows, index=pd.Index(residual_labels, name="identifier")),
        SVI_RESIDUAL_SPEC,
        timestamp=timestamp,
        parameters=recorded,
        input_hashes=hashes,
        as_of=as_of,
        on_missing=policy,
    )
    return SviCalibrationResult(
        fitted=fitted_table,
        starts=starts_table,
        residuals=residuals_table,
        diagnostics=diagnostics,
    )


def require_k_grid(values: object) -> tuple[float, ...]:
    """Return a non-empty explicit log-moneyness grid."""
    if isinstance(values, (str, bytes)) or not isinstance(values, Sequence):
        raise TypeError("k_grid must be a sequence of real numbers")
    sequence = cast(Sequence[object], values)
    if len(sequence) == 0:
        raise ValueError("k_grid must be non-empty")
    parsed: list[float] = []
    seen: set[float] = set()
    for item in sequence:
        number = require_finite_number(item, label="k_grid")
        if number in seen:
            raise ValueError("k_grid values must be unique")
        seen.add(number)
        parsed.append(number)
    return tuple(parsed)


def _diagnose_surface(
    frozen: pd.DataFrame,
    *,
    k_grid: tuple[float, ...],
    timestamp: object,
    parameters: Mapping[str, Any],
    input_hashes: Mapping[str, str],
    as_of: object,
    on_missing: str,
) -> SviSurfaceDiagnostics:
    identifiers = [str(label) for label in frozen.index]
    slice_rows: list[dict[str, object]] = []
    butterfly_rows: list[dict[str, object]] = []
    butterfly_labels: list[str] = []
    ordered: list[tuple[float, str, dict[str, float]]] = []
    surface_min_g: float | None = None
    surface_offending_k: float | None = None
    raw_pass = True
    butterfly_pass = True
    undefined_butterfly = False
    for identifier in identifiers:
        tenor = require_positive_number(
            frozen.at[identifier, "time_to_expiry"], label="time_to_expiry"
        )
        params = _require_svi_parameters(
            a=frozen.at[identifier, "a"],
            b=frozen.at[identifier, "b"],
            rho=frozen.at[identifier, "rho"],
            m=frozen.at[identifier, "m"],
            sigma=frozen.at[identifier, "sigma"],
            strict_domain=False,
        )
        bounds = raw_svi_bounds(**params)
        raw_pass = raw_pass and bounds["raw_bounds_pass"]
        grid_rows, grid_labels, min_g, offending_k, slice_butterfly = _butterfly_rows(
            slice_identifier=identifier,
            time_to_expiry=tenor,
            params=params,
            k_grid=k_grid,
        )
        butterfly_rows.extend(grid_rows)
        butterfly_labels.extend(grid_labels)
        if min_g is None:
            if not undefined_butterfly:
                surface_offending_k = offending_k
            undefined_butterfly = True
        elif not undefined_butterfly and (surface_min_g is None or min_g < surface_min_g):
            surface_min_g = min_g
            surface_offending_k = offending_k
        butterfly_pass = butterfly_pass and slice_butterfly
        slice_rows.append(
            {
                "time_to_expiry": tenor,
                **params,
                **bounds,
                "min_g": float("nan") if min_g is None else min_g,
                "offending_k": (
                    float("nan") if slice_butterfly or offending_k is None else offending_k
                ),
                "butterfly_pass": slice_butterfly,
            }
        )
        ordered.append((tenor, identifier, params))
    tenors = [item[0] for item in ordered]
    if len(tenors) != len(set(tenors)):
        raise DerivativesError("SVI slices must have distinct time_to_expiry values")
    ordered.sort(key=lambda item: item[0])
    calendar_rows: list[dict[str, object]] = []
    calendar_labels: list[str] = []
    min_dw: float | None = None
    offending_k_calendar: float | None = None
    t_short_off: float | None = None
    t_long_off: float | None = None
    calendar_pass = True
    if len(ordered) < 2:
        calendar_pass = True
    for left, right in zip(ordered, ordered[1:], strict=False):
        t_short, _id_short, params_short = left
        t_long, _id_long, params_long = right
        for k_value in k_grid:
            w_short = _w(k_value, **params_short)
            w_long = _w(k_value, **params_long)
            dw = w_long - w_short
            ok = dw >= -_CALENDAR_TOL
            if not ok:
                calendar_pass = False
            if min_dw is None or dw < min_dw:
                min_dw = dw
                offending_k_calendar = k_value
                t_short_off = t_short
                t_long_off = t_long
            label = f"k={k_value!r}|T={t_short!r}|T={t_long!r}"
            calendar_labels.append(label)
            calendar_rows.append(
                {
                    "k": k_value,
                    "t_short": t_short,
                    "t_long": t_long,
                    "w_short": w_short,
                    "w_long": w_long,
                    "dw": dw,
                    "calendar_ok": ok,
                }
            )
    if not calendar_rows:
        calendar_rows.append(
            {
                "k": k_grid[0],
                "t_short": ordered[0][0],
                "t_long": ordered[0][0],
                "w_short": _w(k_grid[0], **ordered[0][2]),
                "w_long": _w(k_grid[0], **ordered[0][2]),
                "dw": 0.0,
                "calendar_ok": True,
            }
        )
        calendar_labels.append("single_slice")
        min_dw = 0.0
    summary_row = {
        "n_slices": len(ordered),
        "raw_bounds_pass": raw_pass,
        "butterfly_pass": butterfly_pass,
        "calendar_pass": calendar_pass,
        "min_g": float("nan") if undefined_butterfly or surface_min_g is None else surface_min_g,
        "min_dw": float("nan") if min_dw is None else min_dw,
        "offending_k_butterfly": (
            float("nan") if butterfly_pass or surface_offending_k is None else surface_offending_k
        ),
        "offending_k_calendar": (
            float("nan") if calendar_pass or offending_k_calendar is None else offending_k_calendar
        ),
        "t_short": float("nan") if calendar_pass or t_short_off is None else t_short_off,
        "t_long": float("nan") if calendar_pass or t_long_off is None else t_long_off,
    }
    slices_table = _attach_table(
        pd.DataFrame(slice_rows, index=pd.Index(identifiers, name="identifier")),
        SVI_SLICE_SUMMARY_SPEC,
        timestamp=timestamp,
        parameters=parameters,
        input_hashes=input_hashes,
        as_of=as_of,
        on_missing=on_missing,
    )
    butterfly_table = _attach_table(
        pd.DataFrame(butterfly_rows, index=pd.Index(butterfly_labels, name="identifier")),
        SVI_BUTTERFLY_GRID_SPEC,
        timestamp=timestamp,
        parameters=parameters,
        input_hashes=input_hashes,
        as_of=as_of,
        on_missing=on_missing,
    )
    calendar_table = _attach_table(
        pd.DataFrame(calendar_rows, index=pd.Index(calendar_labels, name="identifier")),
        SVI_CALENDAR_GRID_SPEC,
        timestamp=timestamp,
        parameters=parameters,
        input_hashes=input_hashes,
        as_of=as_of,
        on_missing=on_missing,
    )
    summary = _attach_table(
        pd.DataFrame([summary_row], index=pd.Index(["surface"], name="identifier")),
        SVI_SURFACE_SUMMARY_SPEC,
        timestamp=timestamp,
        parameters=parameters,
        input_hashes=input_hashes,
        as_of=as_of,
        on_missing=on_missing,
    )
    return SviSurfaceDiagnostics(
        summary=summary,
        slices=slices_table,
        butterfly_grid=butterfly_table,
        calendar_grid=calendar_table,
    )


def _butterfly_rows(
    *,
    slice_identifier: str,
    time_to_expiry: float,
    params: Mapping[str, float],
    k_grid: tuple[float, ...],
) -> tuple[list[dict[str, object]], list[str], float | None, float | None, bool]:
    rows: list[dict[str, object]] = []
    labels: list[str] = []
    min_g: float | None = None
    offending_k: float | None = None
    undefined_k: float | None = None
    butterfly_pass = True
    payload = {
        "a": params["a"],
        "b": params["b"],
        "rho": params["rho"],
        "m": params["m"],
        "sigma": params["sigma"],
    }
    for k_value in k_grid:
        derivatives = _derivatives(k_value, **payload)
        if derivatives is None:
            w = _w(k_value, **payload)
            w_prime = float("nan")
            w_second = float("nan")
            g_value = None
        else:
            w, w_prime, w_second = derivatives
            g_value = _g(k_value, w, w_prime, w_second)
        ok = g_value is not None and g_value >= -_BUTTERFLY_TOL
        if not ok:
            butterfly_pass = False
        if g_value is None:
            if undefined_k is None:
                undefined_k = k_value
        elif min_g is None or g_value < min_g:
            min_g = g_value
            offending_k = k_value
        label = f"{slice_identifier}|k={k_value!r}"
        labels.append(label)
        rows.append(
            {
                "slice_identifier": slice_identifier,
                "time_to_expiry": time_to_expiry,
                "k": k_value,
                "total_variance": w,
                "w_prime": w_prime,
                "w_second": w_second,
                "g": float("nan") if g_value is None else g_value,
                "butterfly_ok": ok,
            }
        )
    if undefined_k is not None:
        return rows, labels, None, undefined_k, False
    if butterfly_pass:
        return rows, labels, min_g, None, True
    return rows, labels, min_g, offending_k, butterfly_pass


def _fit_slice(
    k_values: Sequence[float],
    w_values: Sequence[float],
    *,
    n_starts: int,
    rng: Any,
) -> tuple[dict[str, float | int | bool], list[dict[str, object]]]:
    import numpy as np
    from scipy.optimize import least_squares  # type: ignore[import-untyped]

    k_array = np.asarray(k_values, dtype=float)
    w_array = np.asarray(w_values, dtype=float)

    def residuals(vector: Any) -> Any:
        a, b, rho, m, sigma = (float(item) for item in vector)
        model = np.array([_w(float(k), a=a, b=b, rho=rho, m=m, sigma=sigma) for k in k_array])
        return model - w_array

    guesses = _initial_guesses(w_array, n_starts=n_starts, rng=rng)
    reports: list[dict[str, object]] = []
    best: dict[str, float | int | bool] | None = None
    lower = np.array([-np.inf, 0.0, -_RHO_LIMIT, -np.inf, _SIGMA_FLOOR], dtype=float)
    upper = np.array([np.inf, np.inf, _RHO_LIMIT, np.inf, np.inf], dtype=float)
    for start_index, guess in enumerate(guesses):
        solver = cast(Callable[..., Any], least_squares)
        result = solver(
            residuals,
            x0=np.asarray(guess, dtype=float),
            bounds=(lower, upper),
            method="trf",
        )
        fitted_x = cast(Sequence[object], result.x)
        a, b, rho, m, sigma = (require_finite_number(item, label="svi") for item in fitted_x)
        cost = require_finite_number(result.cost, label="cost")
        report: dict[str, object] = {
            "start_index": start_index,
            "success": bool(result.success),
            "cost": cost,
            "nfev": int(result.nfev),
            "a": a,
            "b": b,
            "rho": rho,
            "m": m,
            "sigma": sigma,
            "message": str(result.message),
        }
        reports.append(report)
        candidate: dict[str, float | int | bool] = {
            "a": a,
            "b": b,
            "rho": rho,
            "m": m,
            "sigma": sigma,
            "rmse": math.sqrt(max(cost * 2.0 / len(k_array), 0.0)),
            "converged": bool(result.success),
            "best_start": start_index,
            "cost": cost,
        }
        if best is None or _better_fit(candidate, best):
            best = candidate
    if best is None:
        raise DerivativesError("SVI calibration produced no starts")
    return best, reports


def _better_fit(
    candidate: Mapping[str, float | int | bool],
    incumbent: Mapping[str, float | int | bool],
) -> bool:
    candidate_ok = bool(candidate["converged"])
    incumbent_ok = bool(incumbent["converged"])
    if candidate_ok != incumbent_ok:
        return candidate_ok
    return float(candidate["cost"]) < float(incumbent["cost"])


def _initial_guesses(
    w_values: Any,
    *,
    n_starts: int,
    rng: Any,
) -> list[list[float]]:
    w_min = float(min(float(item) for item in w_values))
    guesses = [[max(w_min * 0.5, 1e-6), 0.1, -0.3, 0.0, 0.1]]
    while len(guesses) < n_starts:
        guesses.append(
            [
                float(rng.uniform(0.0, max(w_min, 1e-4))),
                float(rng.uniform(0.01, 0.6)),
                float(rng.uniform(-0.9, 0.9)),
                float(rng.uniform(-0.25, 0.25)),
                float(rng.uniform(0.05, 0.45)),
            ]
        )
    return guesses


def _w(k: float, *, a: float, b: float, rho: float, m: float, sigma: float) -> float:
    x = k - m
    depth = math.sqrt(x * x + sigma * sigma)
    return a + b * (rho * x + depth)


def _derivatives(
    k: float, *, a: float, b: float, rho: float, m: float, sigma: float
) -> tuple[float, float, float] | None:
    x = k - m
    depth = math.sqrt(x * x + sigma * sigma)
    if depth == 0.0:
        return None
    w = a + b * (rho * x + depth)
    w_prime = b * (rho + x / depth)
    w_second = b * sigma * sigma / (depth**3)
    return w, w_prime, w_second


def _g(k: float, w: float, w_prime: float, w_second: float) -> float | None:
    if w <= 0.0:
        return None
    return (
        (1.0 - k * w_prime / (2.0 * w)) ** 2
        - (w_prime * w_prime) / 4.0 * (1.0 / w + 0.25)
        + w_second / 2.0
    )


def _require_svi_parameters(
    *,
    a: object,
    b: object,
    rho: object,
    m: object,
    sigma: object,
    strict_domain: bool,
) -> dict[str, float]:
    params = {
        "a": require_finite_number(a, label="a"),
        "b": require_finite_number(b, label="b"),
        "rho": require_finite_number(rho, label="rho"),
        "m": require_finite_number(m, label="m"),
        "sigma": require_finite_number(sigma, label="sigma"),
    }
    if strict_domain:
        bounds = raw_svi_bounds(**params)
        if not bounds["raw_bounds_pass"]:
            raise DerivativesError("SVI parameters fail raw bounds")
    return params


def _require_label(identifier: object, kind: object) -> str:
    if not isinstance(identifier, str):
        raise IdentifierError("identifier labels must be strings")
    return canonical_identifier(identifier, kind)


def _canonicalize_slices(table: pd.DataFrame, *, on_missing: str) -> pd.DataFrame:
    copied = copy_frame(table)
    if "identifier_kind" not in copied.columns:
        raise SchemaError("column 'identifier_kind': required column is missing")
    labels: list[str] = []
    for identifier, kind in zip(copied.index, copied["identifier_kind"], strict=True):
        labels.append(_require_label(identifier, kind))
    copied.index = pd.Index(labels, name="identifier")
    frozen = SVI_SLICES_SPEC.validate(copied, on_missing=on_missing)
    policy = require_derivatives_on_missing(on_missing)
    for identifier in frozen.index:
        for column in ("time_to_expiry", "a", "b", "rho", "m", "sigma"):
            value = require_numeric_cell(
                frozen.at[identifier, column], label=column, on_missing=policy
            )
            if math.isnan(value):
                raise MissingDataError(column)
        require_positive_number(frozen.at[identifier, "time_to_expiry"], label="time_to_expiry")
    return frozen


def _canonicalize_quotes(table: pd.DataFrame, *, on_missing: str) -> pd.DataFrame:
    copied = copy_frame(table)
    if copied.index.name != "identifier":
        raise ValueError("quotes index name must be 'identifier'")
    if "identifier_kind" not in copied.columns:
        raise SchemaError("column 'identifier_kind': required column is missing")
    labels: list[str] = []
    for identifier, kind in zip(copied.index, copied["identifier_kind"], strict=True):
        labels.append(_require_label(identifier, kind))
    copied.index = pd.Index(labels, name="identifier")
    frozen = SVI_QUOTES_SPEC.validate(copied, on_missing=on_missing)
    policy = require_derivatives_on_missing(on_missing)
    for identifier in frozen.index:
        k_value = require_numeric_cell(
            frozen.at[identifier, "log_moneyness"], label="log_moneyness", on_missing=policy
        )
        tenor = require_numeric_cell(
            frozen.at[identifier, "time_to_expiry"], label="time_to_expiry", on_missing=policy
        )
        implied = require_numeric_cell(
            frozen.at[identifier, "implied_volatility"],
            label="implied_volatility",
            on_missing=policy,
        )
        if any(math.isnan(value) for value in (k_value, tenor, implied)):
            raise MissingDataError("quotes")
        require_positive_number(tenor, label="time_to_expiry")
        require_positive_number(implied, label="implied_volatility")
    return frozen


def _group_quotes(frozen: pd.DataFrame) -> dict[float, list[tuple[float, float, str]]]:
    grouped: dict[float, list[tuple[float, float, str]]] = {}
    for identifier in frozen.index:
        tenor = require_numeric_cell(
            frozen.at[identifier, "time_to_expiry"],
            label="time_to_expiry",
            on_missing="raise",
        )
        grouped.setdefault(tenor, []).append(
            (
                require_numeric_cell(
                    frozen.at[identifier, "log_moneyness"],
                    label="log_moneyness",
                    on_missing="raise",
                ),
                require_numeric_cell(
                    frozen.at[identifier, "implied_volatility"],
                    label="implied_volatility",
                    on_missing="raise",
                ),
                str(identifier),
            )
        )
    return grouped


def _surface_parameters(
    parameters: Mapping[str, Any], *, extra: Mapping[str, Any]
) -> dict[str, Any]:
    recorded = require_parameters(
        parameters,
        extra={"conventions": parameters.get("conventions", CONVENTIONS), **dict(extra)},
    )
    return recorded


def _require_seed(value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError("seed must be an int")
    if value < 0:
        raise ValueError("seed must be non-negative")
    return int(value)


def _require_n_starts(value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError("n_starts must be an int")
    if value < 1:
        raise ValueError("n_starts must be at least 1")
    return int(value)


def _attach_table(
    frame: pd.DataFrame,
    spec: TableSpec,
    *,
    timestamp: object,
    parameters: Mapping[str, Any],
    input_hashes: Mapping[str, str],
    as_of: object,
    on_missing: str,
) -> pd.DataFrame:
    units = {column.name: str(column.unit) for column in spec.columns}
    stamp_units(frame, units)
    validated = spec.validate(frame, on_missing=on_missing)
    stamp_units(validated, units)
    return attach_output_record(
        validated,
        timestamp=timestamp,
        parameters=parameters,
        input_hashes=input_hashes,
        as_of=as_of,
        on_missing=on_missing,
    )


def _hash_sequence(name: str, values: Sequence[float]) -> str:
    frame = pd.DataFrame({name: list(values)})
    return hash_table(frame)
