"""Read-only gross and net exposure.

Long, short, gross, and net figures are reported as base-currency amounts
and, when NAV is known, as NAV-relative fractions. Local amounts translate
through caller-supplied FX rates. This module does not choose holdings.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Literal

import pandas as pd

from quantplex.risk.exposure._common import (
    attach_output,
    check_on_missing,
    enforce_reconciliation,
    fraction,
    fx_rate,
    hash_mapping,
    iter_table_rows,
    merge_parameters,
    normalise_fx_rates,
    positions_frame,
    protect_input_hashes,
    record_as_of,
    require_currency_code,
    require_market_value,
    require_tolerance,
    resolve_nav,
    stamp_units,
    within_tolerance,
)
from quantplex.risk.exposure.errors import MissingFxRateError
from quantplex.risk.schema.provenance import RunRecord, verify_run_record
from quantplex.risk.schema.tables import Unit, copy_frame

_POSITION_UNITS = {
    "identifier_kind": Unit.LABEL.value,
    "currency": Unit.CURRENCY_CODE.value,
    "market_value_local": Unit.CURRENCY_AMOUNT.value,
    "fx_rate": Unit.LABEL.value,
    "market_value_base": Unit.CURRENCY_AMOUNT.value,
    "side": Unit.LABEL.value,
}
_SUMMARY_UNITS = {
    "long": Unit.CURRENCY_AMOUNT.value,
    "short": Unit.CURRENCY_AMOUNT.value,
    "gross": Unit.CURRENCY_AMOUNT.value,
    "net": Unit.CURRENCY_AMOUNT.value,
    "nav": Unit.CURRENCY_AMOUNT.value,
    "long_nav": Unit.WEIGHT.value,
    "short_nav": Unit.WEIGHT.value,
    "gross_nav": Unit.WEIGHT.value,
    "net_nav": Unit.WEIGHT.value,
    "base_currency": Unit.CURRENCY_CODE.value,
}
_RESIDUAL_UNITS = {
    "reason": Unit.LABEL.value,
    "currency": Unit.CURRENCY_CODE.value,
    "market_value_local": Unit.CURRENCY_AMOUNT.value,
}
_RECON_UNITS = {
    "nav": Unit.CURRENCY_AMOUNT.value,
    "translated_net": Unit.CURRENCY_AMOUNT.value,
    "gap": Unit.CURRENCY_AMOUNT.value,
    "tolerance": Unit.WEIGHT.value,
    "within_tolerance": Unit.LABEL.value,
}


@dataclass(frozen=True, eq=False)
class GrossNetReport:
    """Read-only gross and net exposure report.

    :attr:`positions` is the translated holdings table. :attr:`summary` holds
    long, short, gross, and net amounts and NAV-relative fractions.
    :attr:`residuals` lists untranslated rows when ``on_missing`` is
    ``residual``.
    """

    _positions: pd.DataFrame
    _summary: pd.DataFrame
    _residuals: pd.DataFrame
    _reconciliation: pd.DataFrame
    _run: RunRecord
    _long: float
    _short: float
    _gross: float
    _net: float
    _nav: float
    _base_currency: str
    _on_missing: Literal["raise", "residual"]

    @property
    def positions(self) -> pd.DataFrame:
        """Defensive copy of the translated holdings table."""
        return copy_frame(self._positions)

    @property
    def summary(self) -> pd.DataFrame:
        """Defensive copy of the summary table, including the run record."""
        return copy_frame(self._summary)

    @property
    def residuals(self) -> pd.DataFrame:
        """Defensive copy of residual or unmapped rows."""
        return copy_frame(self._residuals)

    @property
    def reconciliation(self) -> pd.DataFrame:
        """Defensive copy of the NAV reconciliation report."""
        return copy_frame(self._reconciliation)

    @property
    def run(self) -> RunRecord:
        """Provenance record for :attr:`summary`."""
        return self._run

    @property
    def long(self) -> float:
        """Sum of positive base-currency market values."""
        return self._long

    @property
    def short(self) -> float:
        """Sum of negative base-currency market values."""
        return self._short

    @property
    def gross(self) -> float:
        """Long plus the absolute value of short."""
        return self._gross

    @property
    def net(self) -> float:
        """Long plus short."""
        return self._net

    @property
    def nav(self) -> float:
        """NAV used for the NAV-relative fractions."""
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
        verify_run_record(self._positions)
        verify_run_record(self._residuals)
        verify_run_record(self._reconciliation)
        return record


def gross_net_exposure(
    positions: object,
    *,
    base_currency: str,
    fx_rates: Mapping[str, float],
    timestamp: object,
    parameters: Mapping[str, Any],
    nav: float | None = None,
    on_missing: str = "raise",
    residual_tolerance: float = 0.0,
    input_hashes: Mapping[str, str] | None = None,
) -> GrossNetReport:
    """Report long, short, gross, and net exposure.

    Parameters
    ----------
    positions :
        :class:`~quantplex.risk.schema.Positions` or a positions table.
    base_currency :
        Reporting currency. Same-currency amounts translate at ``1.0``.
    fx_rates :
        Base-currency units per one local unit. A missing rate for a
        different currency is never treated as ``1.0``.
    timestamp :
        Caller-supplied timezone-aware UTC timestamp for the run record.
    parameters :
        Must include ``conventions`` and ``seed``.
    nav :
        Optional NAV in the base currency. When omitted, NAV is the net
        base-currency market value of translated holdings. Untranslated
        rows require an explicit positive ``nav``.
    on_missing :
        ``raise`` (default) fails on a missing FX rate. ``residual`` reports
        untranslated rows explicitly.
    residual_tolerance :
        NAV-relative tolerance used when ``on_missing`` is ``residual``.
        ``residual_tolerance=0.0`` rejects any missing-FX gap.
    input_hashes :
        Optional extra input checksums. Keys must not collide with computed
        hashes.
    """
    policy = check_on_missing(on_missing)
    tolerance = require_tolerance(residual_tolerance)
    base = require_currency_code(base_currency, label="base_currency")
    rates = normalise_fx_rates(fx_rates, base_currency=base)
    table, as_of, positions_hash = positions_frame(positions)
    as_of_value = record_as_of(positions, as_of)

    rows: list[dict[str, object]] = []
    residual_rows: list[dict[str, object]] = []
    residual_index: list[str] = []
    long_amount = 0.0
    short_amount = 0.0

    for identifier, row in iter_table_rows(table):
        label = str(identifier)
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
        if base_mv > 0.0:
            side = "long"
            long_amount += base_mv
        elif base_mv < 0.0:
            side = "short"
            short_amount += base_mv
        else:
            side = "flat"
        rows.append(
            {
                "identifier": label,
                "identifier_kind": kind,
                "currency": currency,
                "market_value_local": local_mv,
                "fx_rate": rate,
                "market_value_base": base_mv,
                "side": side,
            }
        )

    positions_out = _positions_table(rows)
    residuals_out = _residual_table(residual_index, residual_rows)
    net_amount = long_amount + short_amount
    gross_amount = long_amount + abs(short_amount)
    nav_value, nav_source = resolve_nav(
        nav,
        computed_nav=net_amount,
        nav_required=bool(residual_rows),
    )
    gap = nav_value - net_amount
    allowed = 0.0 if policy == "raise" else tolerance
    if residual_rows or nav is not None:
        enforce_reconciliation(gap, nav=nav_value, tolerance=allowed)
    recon = _reconciliation_table(
        nav=nav_value,
        translated_net=net_amount,
        gap=gap,
        tolerance=allowed,
        within=within_tolerance(gap, nav=nav_value, tolerance=allowed),
    )
    summary = _summary_table(
        long_amount=long_amount,
        short_amount=short_amount,
        gross_amount=gross_amount,
        net_amount=net_amount,
        nav=nav_value,
        base_currency=base,
    )
    hashes = protect_input_hashes(
        {
            "positions": positions_hash,
            "fx_rates": hash_mapping(rates),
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
    attached_positions, _positions_run = attach_output(
        positions_out,
        timestamp=timestamp,
        parameters=params,
        input_hashes=hashes,
        as_of=as_of_value,
        on_missing=policy,
    )
    attached_residuals, _residuals_run = attach_output(
        residuals_out,
        timestamp=timestamp,
        parameters=params,
        input_hashes=hashes,
        as_of=as_of_value,
        on_missing=policy,
    )
    attached_recon, _recon_run = attach_output(
        recon,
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
    return GrossNetReport(
        _positions=attached_positions,
        _summary=attached_summary,
        _residuals=attached_residuals,
        _reconciliation=attached_recon,
        _run=record,
        _long=long_amount,
        _short=short_amount,
        _gross=gross_amount,
        _net=net_amount,
        _nav=nav_value,
        _base_currency=base,
        _on_missing=policy,
    )


def _positions_table(rows: list[dict[str, object]]) -> pd.DataFrame:
    if not rows:
        frame = pd.DataFrame(
            {
                "identifier_kind": pd.Series(dtype="string"),
                "currency": pd.Series(dtype="string"),
                "market_value_local": pd.Series(dtype="float64"),
                "fx_rate": pd.Series(dtype="float64"),
                "market_value_base": pd.Series(dtype="float64"),
                "side": pd.Series(dtype="string"),
            },
            index=pd.Index([], name="identifier"),
        )
        return stamp_units(frame, _POSITION_UNITS)
    frame = pd.DataFrame(rows).set_index("identifier")
    frame.index.name = "identifier"
    frame = frame.astype(
        {
            "identifier_kind": "string",
            "currency": "string",
            "market_value_local": "float64",
            "fx_rate": "float64",
            "market_value_base": "float64",
            "side": "string",
        }
    )
    return stamp_units(frame, _POSITION_UNITS)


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
    frame = frame.astype(
        {
            "reason": "string",
            "currency": "string",
            "market_value_local": "float64",
        }
    )
    return stamp_units(frame, _RESIDUAL_UNITS)


def _summary_table(
    *,
    long_amount: float,
    short_amount: float,
    gross_amount: float,
    net_amount: float,
    nav: float,
    base_currency: str,
) -> pd.DataFrame:
    frame = pd.DataFrame(
        {
            "long": [long_amount],
            "short": [short_amount],
            "gross": [gross_amount],
            "net": [net_amount],
            "nav": [nav],
            "long_nav": [fraction(long_amount, nav)],
            "short_nav": [fraction(short_amount, nav)],
            "gross_nav": [fraction(gross_amount, nav)],
            "net_nav": [fraction(net_amount, nav)],
            "base_currency": [base_currency],
        },
        index=pd.Index(["portfolio"], name="book"),
    )
    frame["base_currency"] = frame["base_currency"].astype("string")
    return stamp_units(frame, _SUMMARY_UNITS)


def _reconciliation_table(
    *,
    nav: float,
    translated_net: float,
    gap: float,
    tolerance: float,
    within: bool,
) -> pd.DataFrame:
    frame = pd.DataFrame(
        {
            "nav": [nav],
            "translated_net": [translated_net],
            "gap": [gap],
            "tolerance": [tolerance],
            "within_tolerance": [within],
        },
        index=pd.Index(["portfolio"], name="book"),
    )
    return stamp_units(frame, _RECON_UNITS)
