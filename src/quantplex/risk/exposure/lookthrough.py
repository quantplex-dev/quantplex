"""Read-only ETF look-through to security level.

Direct holdings and looked-through ETF constituents are combined without
double counting. NAV look-through allocates each ETF market value by
constituent weight. Economic exposure multiplies that allocation by an
explicit leverage factor. Leveraged and inverse ETFs are never treated as
1x in silence. This module reports. It does not choose holdings.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping
from dataclasses import dataclass
from datetime import timedelta
from typing import Any, Literal

import pandas as pd

from quantplex.risk.exposure._common import (
    attach_output,
    check_on_missing,
    check_on_stale,
    check_stale,
    fx_rate,
    hash_mapping,
    iter_table_rows,
    normalise_fx_rates,
    positions_frame,
    require_currency_code,
    require_finite_number,
    require_market_value,
    require_timedelta,
    require_tolerance,
    resolve_nav,
    stamp_units,
    within_tolerance,
)
from quantplex.risk.exposure.errors import (
    ExposureError,
    LeverageError,
    MissingFxRateError,
    MissingHoldingsError,
    ReconciliationError,
    UnmappedConstituentError,
)
from quantplex.risk.schema.constituents import Constituents
from quantplex.risk.schema.positions import Positions
from quantplex.risk.schema.provenance import RunRecord, hash_table, verify_run_record
from quantplex.risk.schema.tables import Unit, copy_frame, normalize_as_of

_HOLDING_UNITS = {
    "identifier_kind": Unit.LABEL.value,
    "market_value": Unit.CURRENCY_AMOUNT.value,
    "exposure": Unit.CURRENCY_AMOUNT.value,
    "weight": Unit.WEIGHT.value,
    "source": Unit.LABEL.value,
}
_RESIDUAL_UNITS = {
    "etf": Unit.IDENTIFIER.value,
    "reason": Unit.LABEL.value,
    "weight": Unit.WEIGHT.value,
    "market_value": Unit.CURRENCY_AMOUNT.value,
    "exposure": Unit.CURRENCY_AMOUNT.value,
}
_RECON_UNITS = {
    "nav": Unit.CURRENCY_AMOUNT.value,
    "looked_through_market_value": Unit.CURRENCY_AMOUNT.value,
    "residual_market_value": Unit.CURRENCY_AMOUNT.value,
    "gap": Unit.CURRENCY_AMOUNT.value,
    "tolerance": Unit.WEIGHT.value,
    "within_tolerance": Unit.LABEL.value,
}


@dataclass(frozen=True, eq=False)
class LookThroughReport:
    """Read-only look-through report.

    :attr:`holdings` combines direct names and looked-through constituents.
    :attr:`market_value` on that table is the NAV allocation. :attr:`exposure`
    applies the ETF leverage factor. Residual rows stay explicit.
    """

    _holdings: pd.DataFrame
    _residuals: pd.DataFrame
    _reconciliation: pd.DataFrame
    _run: RunRecord
    _nav: float
    _looked_through_market_value: float
    _residual_market_value: float
    _gap: float
    _on_missing: Literal["raise", "residual"]

    @property
    def holdings(self) -> pd.DataFrame:
        """Defensive copy of the security-level look-through table."""
        return copy_frame(self._holdings)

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
        """Provenance record for :attr:`reconciliation`."""
        return self._run

    @property
    def nav(self) -> float:
        """NAV used for reconciliation."""
        return self._nav

    @property
    def looked_through_market_value(self) -> float:
        """Sum of looked-through NAV allocations."""
        return self._looked_through_market_value

    @property
    def residual_market_value(self) -> float:
        """Sum of residual NAV allocations."""
        return self._residual_market_value

    @property
    def gap(self) -> float:
        """NAV minus looked-through market value minus residual market value."""
        return self._gap

    @property
    def on_missing(self) -> Literal["raise", "residual"]:
        """Missing-data policy used for this report."""
        return self._on_missing

    def verify(self) -> RunRecord:
        """Check that every output table still matches its run record."""
        record = verify_run_record(self._reconciliation, self._run)
        verify_run_record(self._holdings)
        verify_run_record(self._residuals)
        return record


def look_through(
    positions: object,
    constituents: Mapping[str, Constituents],
    *,
    etfs: Collection[str],
    base_currency: str,
    fx_rates: Mapping[str, float],
    timestamp: object,
    parameters: Mapping[str, Any],
    nav: float | None = None,
    leverage: Mapping[str, float] | None = None,
    leveraged_etfs: Collection[str] | None = None,
    residual_identifiers: Collection[str] | None = None,
    mapped_identifiers: Collection[str] | None = None,
    on_missing: str = "raise",
    residual_tolerance: float = 0.0,
    stale_tolerance: timedelta = timedelta(0),
    on_stale: str = "raise",
    input_hashes: Mapping[str, str] | None = None,
) -> LookThroughReport:
    """Look through ETF holdings to security level and reconcile to NAV.

    Parameters
    ----------
    positions :
        Frozen holdings snapshot. Must be a :class:`~quantplex.risk.schema.Positions` contract.
    constituents :
        Constituent snapshots keyed by ETF identifier.
    etfs :
        Identifiers that must be looked through. A held ETF without a
        snapshot is missing holdings.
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
        base-currency market value of the book.
    leverage :
        Explicit leverage factors, such as ``2.0``, ``-1.0``, or ``-3.0``.
    leveraged_etfs :
        ETFs that must not be treated as 1x. Each must appear in
        ``leverage``.
    residual_identifiers :
        Constituent labels treated as cash, collateral, or other residual
        buckets rather than securities.
    mapped_identifiers :
        When given, a constituent outside this set is unmapped.
    on_missing :
        ``raise`` (default) fails on unmapped constituents, missing FX,
        missing ETF holdings, or weights that do not sum to 1. ``residual``
        reports those gaps as residual rows.
    residual_tolerance :
        NAV-relative reconciliation tolerance.
    stale_tolerance :
        Maximum allowed distance between positions ``as_of`` and a
        constituent snapshot ``as_of``.
    on_stale :
        ``raise`` (default) or ``warn`` when a snapshot is stale.
    input_hashes :
        Optional extra input checksums.
    """
    if not isinstance(positions, Positions):
        raise TypeError("positions must be a Positions contract")
    policy = check_on_missing(on_missing)
    stale_policy = check_on_stale(on_stale)
    tolerance = require_tolerance(residual_tolerance)
    stale_limit = require_timedelta(stale_tolerance)
    base = require_currency_code(base_currency, label="base_currency")
    rates = normalise_fx_rates(fx_rates, base_currency=base)
    etf_set = {str(item) for item in etfs}
    flagged = {str(item) for item in (leveraged_etfs or ())}
    residual_ids = {str(item).upper() for item in (residual_identifiers or ())}
    mapped = None if mapped_identifiers is None else {str(item) for item in mapped_identifiers}
    factors = _leverage_map(leverage)
    _require_flagged_leverage(flagged, factors)

    positions.verify()
    table, positions_as_of, positions_hash = positions_frame(positions)
    if positions_as_of is None:
        positions_as_of = normalize_as_of(positions.as_of)

    holdings: dict[str, dict[str, object]] = {}
    residual_rows: list[dict[str, object]] = []
    residual_index: list[str] = []
    book_nav = 0.0
    hashes: dict[str, str] = {
        "positions": positions_hash,
        "fx_rates": hash_mapping(rates),
        "leverage": hash_mapping(factors),
    }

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
            _add_residual(
                residual_index,
                residual_rows,
                key=f"MISSING_FX:{label}",
                etf="",
                reason="missing_fx",
                weight=float("nan"),
                market_value=0.0,
                exposure=0.0,
            )
            continue
        base_mv = local_mv * rate
        book_nav += base_mv
        if label not in etf_set:
            _add_holding(
                holdings,
                identifier=label,
                kind=kind,
                market_value=base_mv,
                exposure=base_mv,
                source="direct",
            )
            continue
        snapshot = constituents.get(label)
        if snapshot is None:
            if policy == "raise":
                raise MissingHoldingsError(label)
            _add_residual(
                residual_index,
                residual_rows,
                key=f"MISSING_HOLDINGS:{label}",
                etf=label,
                reason="missing_holdings",
                weight=1.0,
                market_value=base_mv,
                exposure=base_mv,
            )
            continue
        snapshot.verify()
        hashes[f"constituents:{label}"] = hash_table(snapshot.table)
        check_stale(
            etf=label,
            positions_as_of=positions_as_of,
            constituents_as_of=snapshot.as_of,
            stale_tolerance=stale_limit,
            on_stale=stale_policy,
        )
        factor = _resolve_leverage(label, factors=factors, flagged=flagged)
        _look_through_etf(
            snapshot,
            etf=label,
            etf_market_value=base_mv,
            leverage=factor,
            holdings=holdings,
            residual_index=residual_index,
            residual_rows=residual_rows,
            residual_ids=residual_ids,
            mapped=mapped,
            policy=policy,
        )

    looked_through_mv = sum(_number(item["market_value"]) for item in holdings.values())
    residual_mv = sum(_number(item["market_value"]) for item in residual_rows)
    nav_value = resolve_nav(nav, computed_nav=book_nav)
    gap = nav_value - looked_through_mv - residual_mv
    allowed = 0.0 if policy == "raise" else tolerance
    reconciled = within_tolerance(gap, nav=nav_value, tolerance=allowed)
    if not reconciled:
        raise ReconciliationError(
            "look-through market value does not reconcile to NAV within the declared tolerance"
        )

    holdings_table = _holdings_table(holdings, nav=nav_value)
    residuals_table = _residuals_table(residual_index, residual_rows)
    recon_table = _reconciliation_table(
        nav=nav_value,
        looked_through_market_value=looked_through_mv,
        residual_market_value=residual_mv,
        gap=gap,
        tolerance=allowed,
        within=reconciled,
    )
    if input_hashes:
        hashes.update(dict(input_hashes))
    attached_holdings, _ = attach_output(
        holdings_table,
        timestamp=timestamp,
        parameters=parameters,
        input_hashes=hashes,
    )
    attached_residuals, _ = attach_output(
        residuals_table,
        timestamp=timestamp,
        parameters=parameters,
        input_hashes=hashes,
    )
    attached_recon, record = attach_output(
        recon_table,
        timestamp=timestamp,
        parameters=parameters,
        input_hashes=hashes,
    )
    return LookThroughReport(
        _holdings=attached_holdings,
        _residuals=attached_residuals,
        _reconciliation=attached_recon,
        _run=record,
        _nav=nav_value,
        _looked_through_market_value=looked_through_mv,
        _residual_market_value=residual_mv,
        _gap=gap,
        _on_missing=policy,
    )


def _number(value: object) -> float:
    return require_finite_number(value, label="exposure amount")


def _leverage_map(leverage: Mapping[str, float] | None) -> dict[str, float]:
    if leverage is None:
        return {}
    cleaned: dict[str, float] = {}
    for key, value in leverage.items():
        factor = require_finite_number(value, label=f"leverage[{key}]")
        if factor == 0.0:
            raise ExposureError(f"leverage[{key}] must be non-zero")
        cleaned[str(key)] = factor
    return cleaned


def _require_flagged_leverage(flagged: set[str], factors: Mapping[str, float]) -> None:
    for etf in sorted(flagged):
        if etf not in factors:
            raise LeverageError(etf)


def _resolve_leverage(
    etf: str,
    *,
    factors: Mapping[str, float],
    flagged: set[str],
) -> float:
    if etf in factors:
        return float(factors[etf])
    if etf in flagged:
        raise LeverageError(etf)
    return 1.0


def _look_through_etf(
    snapshot: Constituents,
    *,
    etf: str,
    etf_market_value: float,
    leverage: float,
    holdings: dict[str, dict[str, object]],
    residual_index: list[str],
    residual_rows: list[dict[str, object]],
    residual_ids: set[str],
    mapped: set[str] | None,
    policy: Literal["raise", "residual"],
) -> None:
    table = snapshot.table
    weight_sum = 0.0
    for identifier, row in iter_table_rows(table):
        label = str(identifier)
        weight = require_finite_number(row["weight"], label=f"weight[{label}]")
        weight_sum += weight
        kind = str(row["identifier_kind"])
        allocated = etf_market_value * weight
        exposure = allocated * leverage
        residual_reason = _residual_reason(label, mapped=mapped, residual_ids=residual_ids)
        if residual_reason is not None:
            if policy == "raise":
                raise UnmappedConstituentError(f"unmapped constituent {label!r} in ETF {etf!r}")
            _add_residual(
                residual_index,
                residual_rows,
                key=f"UNMAPPED:{etf}:{label}",
                etf=etf,
                reason=residual_reason,
                weight=weight,
                market_value=allocated,
                exposure=exposure,
            )
            continue
        _add_holding(
            holdings,
            identifier=label,
            kind=kind,
            market_value=allocated,
            exposure=exposure,
            source="lookthrough",
        )
    gap_weight = 1.0 - weight_sum
    if abs(gap_weight) <= 1e-12:
        return
    if policy == "raise":
        raise UnmappedConstituentError(
            f"ETF {etf!r} constituent weights sum to {weight_sum}, not 1.0"
        )
    allocated = etf_market_value * gap_weight
    _add_residual(
        residual_index,
        residual_rows,
        key=f"RESIDUAL:{etf}",
        etf=etf,
        reason="weight_gap",
        weight=gap_weight,
        market_value=allocated,
        exposure=allocated * leverage,
    )


def _residual_reason(
    identifier: str,
    *,
    mapped: set[str] | None,
    residual_ids: set[str],
) -> str | None:
    if identifier.upper() in residual_ids:
        return "residual_identifier"
    if mapped is not None and identifier not in mapped:
        return "unmapped"
    return None


def _add_holding(
    holdings: dict[str, dict[str, object]],
    *,
    identifier: str,
    kind: str,
    market_value: float,
    exposure: float,
    source: str,
) -> None:
    current = holdings.get(identifier)
    if current is None:
        holdings[identifier] = {
            "identifier_kind": kind,
            "market_value": market_value,
            "exposure": exposure,
            "source": source,
        }
        return
    current["market_value"] = _number(current["market_value"]) + market_value
    current["exposure"] = _number(current["exposure"]) + exposure
    if current["source"] != source:
        current["source"] = "combined"


def _add_residual(
    residual_index: list[str],
    residual_rows: list[dict[str, object]],
    *,
    key: str,
    etf: str,
    reason: str,
    weight: float,
    market_value: float,
    exposure: float,
) -> None:
    residual_index.append(key)
    residual_rows.append(
        {
            "etf": etf,
            "reason": reason,
            "weight": weight,
            "market_value": market_value,
            "exposure": exposure,
        }
    )


def _holdings_table(holdings: Mapping[str, Mapping[str, object]], *, nav: float) -> pd.DataFrame:
    if not holdings:
        frame = pd.DataFrame(
            {
                "identifier_kind": pd.Series(dtype="string"),
                "market_value": pd.Series(dtype="float64"),
                "exposure": pd.Series(dtype="float64"),
                "weight": pd.Series(dtype="float64"),
                "source": pd.Series(dtype="string"),
            },
            index=pd.Index([], name="identifier"),
        )
        return stamp_units(frame, _HOLDING_UNITS)
    identifiers = sorted(holdings)
    frame = pd.DataFrame(
        {
            "identifier_kind": [str(holdings[item]["identifier_kind"]) for item in identifiers],
            "market_value": [_number(holdings[item]["market_value"]) for item in identifiers],
            "exposure": [_number(holdings[item]["exposure"]) for item in identifiers],
            "source": [str(holdings[item]["source"]) for item in identifiers],
        },
        index=pd.Index(identifiers, name="identifier"),
    )
    frame["weight"] = frame["market_value"] / nav
    frame = frame.astype(
        {
            "identifier_kind": "string",
            "market_value": "float64",
            "exposure": "float64",
            "weight": "float64",
            "source": "string",
        }
    )
    return stamp_units(frame, _HOLDING_UNITS)


def _residuals_table(index: list[str], rows: list[dict[str, object]]) -> pd.DataFrame:
    if not rows:
        frame = pd.DataFrame(
            {
                "etf": pd.Series(dtype="string"),
                "reason": pd.Series(dtype="string"),
                "weight": pd.Series(dtype="float64"),
                "market_value": pd.Series(dtype="float64"),
                "exposure": pd.Series(dtype="float64"),
            },
            index=pd.Index([], name="residual"),
        )
        return stamp_units(frame, _RESIDUAL_UNITS)
    frame = pd.DataFrame(rows, index=pd.Index(index, name="residual"))
    frame = frame.astype(
        {
            "etf": "string",
            "reason": "string",
            "weight": "float64",
            "market_value": "float64",
            "exposure": "float64",
        }
    )
    return stamp_units(frame, _RESIDUAL_UNITS)


def _reconciliation_table(
    *,
    nav: float,
    looked_through_market_value: float,
    residual_market_value: float,
    gap: float,
    tolerance: float,
    within: bool,
) -> pd.DataFrame:
    frame = pd.DataFrame(
        {
            "nav": [nav],
            "looked_through_market_value": [looked_through_market_value],
            "residual_market_value": [residual_market_value],
            "gap": [gap],
            "tolerance": [tolerance],
            "within_tolerance": [within],
        },
        index=pd.Index(["portfolio"], name="book"),
    )
    return stamp_units(frame, _RECON_UNITS)
