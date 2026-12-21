"""Read-only beta-adjusted exposure.

Security beta exposure is base-currency market value times the
caller-supplied beta. Portfolio beta is the sum of those figures divided by
NAV. This module reports. It does not construct a hedge.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Literal, cast

import pandas as pd

from quantplex.risk.exposure._common import (
    attach_output,
    canonical_label,
    check_on_missing,
    enforce_reconciliation,
    fraction,
    fx_rate,
    hash_mapping,
    iter_table_rows,
    merge_parameters,
    missing_scalar,
    normalise_fx_rates,
    positions_frame,
    protect_input_hashes,
    record_as_of,
    require_currency_code,
    require_finite_number,
    require_market_value,
    require_tolerance,
    resolve_nav,
    stamp_units,
)
from quantplex.risk.exposure.errors import ExposureError, MissingBetaError, MissingFxRateError
from quantplex.risk.schema.provenance import RunRecord, verify_run_record
from quantplex.risk.schema.tables import Unit, copy_frame

_SECURITY_UNITS = {
    "identifier_kind": Unit.LABEL.value,
    "currency": Unit.CURRENCY_CODE.value,
    "market_value_base": Unit.CURRENCY_AMOUNT.value,
    "beta": Unit.FACTOR_EXPOSURE.value,
    "beta_exposure": Unit.CURRENCY_AMOUNT.value,
    "weight": Unit.WEIGHT.value,
}
_SUMMARY_UNITS = {
    "beta_exposure": Unit.CURRENCY_AMOUNT.value,
    "portfolio_beta": Unit.FACTOR_EXPOSURE.value,
    "beta_coverage": Unit.WEIGHT.value,
    "nav": Unit.CURRENCY_AMOUNT.value,
    "base_currency": Unit.CURRENCY_CODE.value,
}
_RESIDUAL_UNITS = {
    "reason": Unit.LABEL.value,
    "currency": Unit.CURRENCY_CODE.value,
    "market_value_local": Unit.CURRENCY_AMOUNT.value,
}


@dataclass(frozen=True, eq=False)
class BetaReport:
    """Read-only beta exposure report."""

    _securities: pd.DataFrame
    _summary: pd.DataFrame
    _residuals: pd.DataFrame
    _run: RunRecord
    _beta_exposure: float
    _portfolio_beta: float
    _beta_coverage: float
    _nav: float
    _base_currency: str
    _on_missing: Literal["raise", "residual"]

    @property
    def securities(self) -> pd.DataFrame:
        """Defensive copy of security-level beta exposure."""
        return copy_frame(self._securities)

    @property
    def summary(self) -> pd.DataFrame:
        """Defensive copy of the summary table, including the run record."""
        return copy_frame(self._summary)

    @property
    def residuals(self) -> pd.DataFrame:
        """Defensive copy of residual or unmapped rows."""
        return copy_frame(self._residuals)

    @property
    def run(self) -> RunRecord:
        """Provenance record for :attr:`summary`."""
        return self._run

    @property
    def beta_exposure(self) -> float:
        """Sum of security beta exposures in the base currency."""
        return self._beta_exposure

    @property
    def portfolio_beta(self) -> float:
        """Portfolio beta: beta exposure divided by NAV."""
        return self._portfolio_beta

    @property
    def beta_coverage(self) -> float:
        """Share of absolute translated market value that has a beta."""
        return self._beta_coverage

    @property
    def nav(self) -> float:
        """NAV used for portfolio beta."""
        return self._nav

    @property
    def base_currency(self) -> str:
        """Base currency of the reported amounts."""
        return self._base_currency

    @property
    def on_missing(self) -> Literal["raise", "residual"]:
        """Missing-data policy used for this report."""
        return self._on_missing

    def verify(self) -> RunRecord:
        """Check that every output table still matches its run record."""
        record = verify_run_record(self._summary, self._run)
        verify_run_record(self._securities)
        verify_run_record(self._residuals)
        return record


def beta_exposure(
    positions: object,
    betas: object,
    *,
    base_currency: str,
    fx_rates: Mapping[str, float],
    timestamp: object,
    parameters: Mapping[str, Any],
    nav: float | None = None,
    on_missing: str = "raise",
    residual_tolerance: float = 0.0,
    input_hashes: Mapping[str, str] | None = None,
) -> BetaReport:
    """Report security and portfolio beta exposure.

    Parameters
    ----------
    positions :
        :class:`~quantplex.risk.schema.Positions` or a positions table.
    betas :
        Mapping of identifier to beta, or a table indexed by identifier with
        a ``beta`` column. Duplicate identifiers are rejected.
    base_currency :
        Reporting currency.
    fx_rates :
        Base-currency units per one local unit.
    timestamp :
        Caller-supplied timezone-aware UTC timestamp for the run record.
    parameters :
        Must include ``conventions`` and ``seed``.
    nav :
        Optional NAV in the base currency. When omitted, NAV is the net
        base-currency market value of translated holdings.
    on_missing :
        ``raise`` (default) fails on a missing beta or FX rate. ``residual``
        reports those holdings as residual rows.
    residual_tolerance :
        NAV-relative tolerance on uncovered absolute market value.
    input_hashes :
        Optional extra input checksums. Keys must not collide with computed
        hashes.
    """
    policy = check_on_missing(on_missing)
    tolerance = require_tolerance(residual_tolerance)
    base = require_currency_code(base_currency, label="base_currency")
    rates = normalise_fx_rates(fx_rates, base_currency=base)
    beta_map = _beta_map(betas)
    table, as_of, positions_hash = positions_frame(positions)
    as_of_value = record_as_of(positions, as_of)

    rows: list[dict[str, object]] = []
    residual_rows: list[dict[str, object]] = []
    residual_index: list[str] = []
    total_beta_exposure = 0.0
    net_amount = 0.0
    covered_abs = 0.0
    total_abs = 0.0
    uncovered_abs = 0.0

    for identifier, row in iter_table_rows(table):
        label = canonical_label(identifier, label="positions identifier")
        local_mv = require_market_value(row["market_value"], identifier=label)
        currency = require_currency_code(row["currency"], label="currency")
        kind = str(row["identifier_kind"])
        try:
            rate = fx_rate(currency, base_currency=base, fx_rates=rates)
        except MissingFxRateError:
            if policy == "raise":
                raise
            residual_index.append(label)
            residual_rows.append(
                {
                    "reason": "missing_fx",
                    "currency": currency,
                    "market_value_local": local_mv,
                }
            )
            continue
        base_mv = local_mv * rate
        net_amount += base_mv
        total_abs += abs(base_mv)
        beta = beta_map.get(label)
        if beta is None:
            if policy == "raise":
                raise MissingBetaError(label)
            residual_index.append(label)
            residual_rows.append(
                {
                    "reason": "missing_beta",
                    "currency": currency,
                    "market_value_local": local_mv,
                }
            )
            uncovered_abs += abs(base_mv)
            continue
        covered_abs += abs(base_mv)
        exposure = base_mv * beta
        total_beta_exposure += exposure
        rows.append(
            {
                "identifier": label,
                "identifier_kind": kind,
                "currency": currency,
                "market_value_base": base_mv,
                "beta": beta,
                "beta_exposure": exposure,
            }
        )

    nav_value, nav_source = resolve_nav(
        nav,
        computed_nav=net_amount,
        nav_required=any(str(row["reason"]) == "missing_fx" for row in residual_rows),
    )
    coverage = 1.0 if total_abs == 0.0 else covered_abs / total_abs
    allowed = 0.0 if policy == "raise" else tolerance
    if policy == "residual":
        enforce_reconciliation(uncovered_abs, nav=nav_value, tolerance=allowed)
    securities = _securities_table(rows, nav=nav_value)
    residuals = _residual_table(residual_index, residual_rows)
    portfolio_beta = fraction(total_beta_exposure, nav_value)
    summary = _summary_table(
        beta_exposure=total_beta_exposure,
        portfolio_beta=portfolio_beta,
        beta_coverage=coverage,
        nav=nav_value,
        base_currency=base,
    )
    hashes = protect_input_hashes(
        {
            "positions": positions_hash,
            "fx_rates": hash_mapping(rates),
            "betas": hash_mapping(
                {key: value for key, value in beta_map.items() if value is not None}
            ),
        },
        input_hashes,
    )
    params = merge_parameters(
        parameters,
        {
            "on_missing": policy,
            "residual_tolerance": tolerance,
            "nav_source": nav_source,
            "base_currency": base,
        },
    )
    attached_securities, _ = attach_output(
        securities,
        timestamp=timestamp,
        parameters=params,
        input_hashes=hashes,
        as_of=as_of_value,
        on_missing=policy,
    )
    attached_residuals, _ = attach_output(
        residuals,
        timestamp=timestamp,
        parameters=params,
        input_hashes=hashes,
        as_of=as_of_value,
        on_missing=policy,
    )
    attached_summary, record = attach_output(
        summary,
        timestamp=timestamp,
        parameters=params,
        input_hashes=hashes,
        as_of=as_of_value,
        on_missing=policy,
    )
    return BetaReport(
        _securities=attached_securities,
        _summary=attached_summary,
        _residuals=attached_residuals,
        _run=record,
        _beta_exposure=total_beta_exposure,
        _portfolio_beta=portfolio_beta,
        _beta_coverage=coverage,
        _nav=nav_value,
        _base_currency=base,
        _on_missing=policy,
    )


def _beta_map(betas: object) -> dict[str, float | None]:
    mapping: dict[str, float | None] = {}
    if isinstance(betas, pd.DataFrame):
        if "beta" not in betas.columns:
            raise MissingBetaError("beta")
        if not bool(betas.index.is_unique):
            raise ExposureError("betas index labels must be unique")
        for identifier, value in list(betas["beta"].items()):
            _store_beta(mapping, identifier, value)
        return mapping
    if isinstance(betas, pd.Series):
        if not bool(betas.index.is_unique):
            raise ExposureError("betas index labels must be unique")
        series_map = cast(dict[object, object], betas.to_dict())
        for identifier, value in series_map.items():
            _store_beta(mapping, identifier, value)
        return mapping
    if not isinstance(betas, Mapping):
        raise TypeError("betas must be a mapping, Series, or DataFrame")
    items = list(cast(Mapping[object, object], betas).items())
    for key, value in items:
        _store_beta(mapping, key, value)
    return mapping


def _store_beta(mapping: dict[str, float | None], identifier: object, value: object) -> None:
    label = canonical_label(identifier, label="beta identifier")
    if label in mapping:
        raise ExposureError(f"duplicate beta identifier {label!r}")
    if missing_scalar(value):
        mapping[label] = None
        return
    mapping[label] = require_finite_number(value, label=f"beta[{label}]")


def _securities_table(rows: list[dict[str, object]], *, nav: float) -> pd.DataFrame:
    if not rows:
        frame = pd.DataFrame(
            {
                "identifier_kind": pd.Series(dtype="string"),
                "currency": pd.Series(dtype="string"),
                "market_value_base": pd.Series(dtype="float64"),
                "beta": pd.Series(dtype="float64"),
                "beta_exposure": pd.Series(dtype="float64"),
                "weight": pd.Series(dtype="float64"),
            },
            index=pd.Index([], name="identifier"),
        )
        return stamp_units(frame, _SECURITY_UNITS)
    frame = pd.DataFrame(rows).set_index("identifier")
    frame.index.name = "identifier"
    frame["weight"] = frame["market_value_base"].astype("float64") / nav
    frame = frame.astype(
        {
            "identifier_kind": "string",
            "currency": "string",
            "market_value_base": "float64",
            "beta": "float64",
            "beta_exposure": "float64",
            "weight": "float64",
        }
    )
    return stamp_units(frame, _SECURITY_UNITS)


def _residual_table(index: list[str], rows: list[dict[str, object]]) -> pd.DataFrame:
    if not rows:
        frame = pd.DataFrame(
            {
                "reason": pd.Series(dtype="string"),
                "currency": pd.Series(dtype="string"),
                "market_value_local": pd.Series(dtype="float64"),
            },
            index=pd.Index([], name="identifier"),
        )
        return stamp_units(frame, _RESIDUAL_UNITS)
    frame = pd.DataFrame(rows, index=pd.Index(index, name="identifier"))
    return stamp_units(
        frame.astype(
            {
                "reason": "string",
                "currency": "string",
                "market_value_local": "float64",
            }
        ),
        _RESIDUAL_UNITS,
    )


def _summary_table(
    *,
    beta_exposure: float,
    portfolio_beta: float,
    beta_coverage: float,
    nav: float,
    base_currency: str,
) -> pd.DataFrame:
    frame = pd.DataFrame(
        {
            "beta_exposure": [beta_exposure],
            "portfolio_beta": [portfolio_beta],
            "beta_coverage": [beta_coverage],
            "nav": [nav],
            "base_currency": [base_currency],
        },
        index=pd.Index(["portfolio"], name="book"),
    )
    frame["base_currency"] = frame["base_currency"].astype("string")
    return stamp_units(frame, _SUMMARY_UNITS)
