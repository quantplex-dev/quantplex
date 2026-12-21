"""Read-only ETF look-through to security level.

Direct holdings and looked-through ETF constituents are combined without
double counting. NAV look-through allocates each ETF market value by
constituent weight. Economic exposure multiplies that allocation by an
explicit leverage factor. Flagged leveraged or inverse ETFs without a
factor are rejected. Unflagged ETFs default to 1x. Residual sleeves use
the same leverage factor as the fund. This module reports. It does not
choose holdings.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping
from dataclasses import dataclass
from datetime import timedelta
from typing import Any, Literal

import pandas as pd

from quantplex.risk.exposure._common import (
    DEFAULT_WEIGHT_SUM_TOLERANCE,
    attach_output,
    canonical_label,
    canonical_labels,
    check_on_missing,
    check_on_stale,
    check_stale,
    enforce_reconciliation,
    fx_rate,
    hash_mapping,
    iter_table_rows,
    merge_parameters,
    normalise_fx_rates,
    positions_frame,
    protect_input_hashes,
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
    UnmappedConstituentError,
)
from quantplex.risk.schema.constituents import Constituents
from quantplex.risk.schema.positions import Positions
from quantplex.risk.schema.provenance import RunRecord, hash_bytes, hash_table, verify_run_record
from quantplex.risk.schema.tables import Unit, copy_frame, normalize_as_of

_HOLDING_UNITS = {
    "identifier_kind": Unit.LABEL.value,
    "market_value": Unit.CURRENCY_AMOUNT.value,
    "exposure": Unit.CURRENCY_AMOUNT.value,
    "weight": Unit.WEIGHT.value,
    "exposure_weight": Unit.WEIGHT.value,
    "source": Unit.LABEL.value,
}
_RESIDUAL_UNITS = {
    "etf": Unit.IDENTIFIER.value,
    "reason": Unit.LABEL.value,
    "weight": Unit.WEIGHT.value,
    "market_value": Unit.CURRENCY_AMOUNT.value,
    "exposure": Unit.CURRENCY_AMOUNT.value,
    "currency": Unit.CURRENCY_CODE.value,
    "market_value_local": Unit.CURRENCY_AMOUNT.value,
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
    :attr:`market_value` on that table is the NAV allocation. :attr:`weight`
    is that allocation divided by NAV. :attr:`exposure` applies the ETF
    leverage factor, and :attr:`exposure_weight` is exposure divided by NAV.
    Residual rows stay explicit.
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
    weight_sum_tolerance: float = DEFAULT_WEIGHT_SUM_TOLERANCE,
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
        Constituent snapshots keyed by ETF identifier. Each snapshot's own
        ETF identifier must match the key.
    etfs :
        Identifiers that must be looked through. A held ETF without a
        snapshot is missing holdings. A held identifier with a supplied
        snapshot that is missing from ``etfs`` is rejected or reported.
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
        base-currency market value of the book. Untranslated rows require
        an explicit positive ``nav``.
    leverage :
        Explicit leverage factors, such as ``2.0``, ``-1.0``, or ``-3.0``.
    leveraged_etfs :
        ETFs that must not be treated as 1x. Each must appear in
        ``leverage``. Unflagged ETFs default to 1x.
    residual_identifiers :
        Constituent labels treated as expected residual buckets, such as
        cash or collateral, in both ``raise`` and ``residual`` modes.
    mapped_identifiers :
        When given, a constituent outside this set is unmapped.
    on_missing :
        ``raise`` (default) fails on unmapped constituents, missing FX,
        missing ETF holdings, nested ETFs, or weights that do not sum to 1
        within ``weight_sum_tolerance``. ``residual`` reports those gaps as
        residual rows. Cycles always raise.
    residual_tolerance :
        NAV-relative reconciliation tolerance.
    weight_sum_tolerance :
        Absolute tolerance on constituent weights summing to 1. The default
        ``1e-6`` accepts 6-dp rounded holdings files.
    stale_tolerance :
        Maximum allowed age of a constituent snapshot relative to positions
        ``as_of``. Lookahead snapshots are always rejected.
    on_stale :
        ``raise`` (default) or ``warn`` when a snapshot is stale.
    input_hashes :
        Optional extra input checksums. Keys must not collide with computed
        hashes.
    """
    if not isinstance(positions, Positions):
        raise TypeError("positions must be a Positions contract")
    policy = check_on_missing(on_missing)
    stale_policy = check_on_stale(on_stale)
    tolerance = require_tolerance(residual_tolerance)
    weight_tol = require_tolerance(weight_sum_tolerance, label="weight_sum_tolerance")
    stale_limit = require_timedelta(stale_tolerance)
    base = require_currency_code(base_currency, label="base_currency")
    rates = normalise_fx_rates(fx_rates, base_currency=base)
    etf_set = canonical_labels(etfs, label="etf")
    flagged = canonical_labels(leveraged_etfs, label="leveraged_etf")
    residual_ids = canonical_labels(residual_identifiers, label="residual_identifier")
    mapped = (
        None
        if mapped_identifiers is None
        else canonical_labels(mapped_identifiers, label="mapped_identifier")
    )
    factors = _leverage_map(leverage)
    _require_flagged_leverage(flagged, factors)
    snapshots = _canonical_constituents(constituents)
    _reject_cycles(snapshots, etf_set)

    positions.verify()
    table, positions_as_of, positions_hash = positions_frame(positions)
    if positions_as_of is None:
        positions_as_of = normalize_as_of(positions.as_of)

    holdings: dict[str, dict[str, object]] = {}
    residual_rows: list[dict[str, object]] = []
    residual_index: list[str] = []
    book_nav = 0.0
    untranslated = False
    hashes: dict[str, str] = {
        "positions": positions_hash,
        "fx_rates": hash_mapping(rates),
        "leverage": hash_mapping(factors),
    }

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
            untranslated = True
            _add_residual(
                residual_index,
                residual_rows,
                key=f"MISSING_FX:{label}",
                etf="",
                reason="missing_fx",
                weight=float("nan"),
                market_value=0.0,
                exposure=0.0,
                currency=currency,
                market_value_local=local_mv,
            )
            continue
        base_mv = local_mv * rate
        book_nav += base_mv
        snapshot = snapshots.get(label)
        if snapshot is not None and label not in etf_set:
            if policy == "raise":
                raise ExposureError(
                    f"held identifier {label!r} has a constituent snapshot but is missing from etfs"
                )
            _add_residual(
                residual_index,
                residual_rows,
                key=f"UNLISTED_ETF:{label}",
                etf=label,
                reason="unlisted_etf",
                weight=1.0,
                market_value=base_mv,
                exposure=base_mv,
                currency=currency,
                market_value_local=local_mv,
            )
            continue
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
        factor = _resolve_leverage(label, factors=factors, flagged=flagged)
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
                exposure=base_mv * factor,
                currency=currency,
                market_value_local=local_mv,
            )
            continue
        snapshot.verify()
        hashes[f"constituents:{label}"] = hash_table(snapshot.table)
        hashes[f"constituents_etf:{label}"] = hash_bytes(snapshot.etf.value.encode("utf-8"))
        check_stale(
            etf=label,
            positions_as_of=positions_as_of,
            constituents_as_of=snapshot.as_of,
            stale_tolerance=stale_limit,
            on_stale=stale_policy,
        )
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
            etf_set=etf_set,
            snapshot_ids=set(snapshots),
            policy=policy,
            weight_sum_tolerance=weight_tol,
        )

    looked_through_mv = sum(_number(item["market_value"]) for item in holdings.values())
    residual_mv = sum(_number(item["market_value"]) for item in residual_rows)
    nav_value, nav_source = resolve_nav(
        nav,
        computed_nav=book_nav,
        nav_required=untranslated,
    )
    gap = nav_value - looked_through_mv - residual_mv
    allowed = 0.0 if policy == "raise" else tolerance
    enforce_reconciliation(gap, nav=nav_value, tolerance=allowed)
    reconciled = within_tolerance(gap, nav=nav_value, tolerance=allowed)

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
    hashes = protect_input_hashes(hashes, input_hashes)
    params = merge_parameters(
        parameters,
        {
            "as_of": str(positions_as_of),
            "contract": "look_through",
            "on_missing": policy,
            "on_stale": stale_policy,
            "stale_tolerance": str(stale_limit),
            "residual_tolerance": tolerance,
            "weight_sum_tolerance": weight_tol,
            "etfs": sorted(etf_set),
            "leveraged_etfs": sorted(flagged),
            "residual_identifiers": sorted(residual_ids),
            "mapped_identifiers": None if mapped is None else sorted(mapped),
            "nav_source": nav_source,
            "base_currency": base,
        },
    )
    attached_holdings, _ = attach_output(
        holdings_table,
        timestamp=timestamp,
        parameters=params,
        input_hashes=hashes,
        as_of=positions_as_of,
        on_missing=policy,
    )
    attached_residuals, _ = attach_output(
        residuals_table,
        timestamp=timestamp,
        parameters=params,
        input_hashes=hashes,
        as_of=positions_as_of,
        on_missing=policy,
    )
    attached_recon, record = attach_output(
        recon_table,
        timestamp=timestamp,
        parameters=params,
        input_hashes=hashes,
        as_of=positions_as_of,
        on_missing=policy,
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


def _canonical_constituents(
    constituents: Mapping[str, Constituents],
) -> dict[str, Constituents]:
    cleaned: dict[str, Constituents] = {}
    for key, snapshot in constituents.items():
        canon = canonical_label(key, label="constituents key")
        if snapshot.etf.value != canon:
            raise ExposureError(
                f"constituents key {canon!r} does not match snapshot ETF {snapshot.etf.value!r}"
            )
        if canon in cleaned:
            raise ExposureError(f"duplicate constituents key {canon!r}")
        cleaned[canon] = snapshot
    return cleaned


def _reject_cycles(snapshots: Mapping[str, Constituents], etf_set: set[str]) -> None:
    graph: dict[str, list[str]] = {}
    nested_ids = etf_set | set(snapshots)
    for etf, snapshot in snapshots.items():
        children: list[str] = []
        for identifier, _row in iter_table_rows(snapshot.table):
            label = canonical_label(identifier, label="constituent identifier")
            if label == etf or label in nested_ids:
                children.append(label)
        graph[etf] = children
    visiting: set[str] = set()
    visited: set[str] = set()

    def walk(node: str) -> None:
        if node in visiting:
            raise ExposureError(f"ETF look-through cycle involving {node!r}")
        if node in visited:
            return
        visiting.add(node)
        for child in graph.get(node, ()):
            if child == node or child in graph:
                walk(child)
        visiting.remove(node)
        visited.add(node)

    for etf in graph:
        walk(etf)


def _leverage_map(leverage: Mapping[str, float] | None) -> dict[str, float]:
    if leverage is None:
        return {}
    cleaned: dict[str, float] = {}
    for key, value in leverage.items():
        canon = canonical_label(key, label="leverage key")
        factor = require_finite_number(value, label=f"leverage[{canon}]")
        if factor == 0.0:
            raise ExposureError(f"leverage[{canon}] must be non-zero")
        if canon in cleaned:
            raise ExposureError(f"duplicate leverage key {canon!r}")
        cleaned[canon] = factor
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
    etf_set: set[str],
    snapshot_ids: set[str],
    policy: Literal["raise", "residual"],
    weight_sum_tolerance: float,
) -> None:
    table = snapshot.table
    weight_sum = 0.0
    nested_ids = etf_set | snapshot_ids
    for identifier, row in iter_table_rows(table):
        label = canonical_label(identifier, label="constituent identifier")
        weight = require_finite_number(row["weight"], label=f"weight[{label}]")
        weight_sum += weight
        kind = str(row["identifier_kind"])
        allocated = etf_market_value * weight
        exposure = allocated * leverage
        if label == etf or label in nested_ids:
            if policy == "raise":
                raise ExposureError(
                    f"nested ETF constituent {label!r} in ETF {etf!r} is not expanded"
                )
            _add_residual(
                residual_index,
                residual_rows,
                key=f"NESTED:{etf}:{label}",
                etf=etf,
                reason="nested_etf",
                weight=weight,
                market_value=allocated,
                exposure=exposure,
                currency="",
                market_value_local=float("nan"),
            )
            continue
        if label in residual_ids:
            _add_residual(
                residual_index,
                residual_rows,
                key=f"RESIDUAL_ID:{etf}:{label}",
                etf=etf,
                reason="residual_identifier",
                weight=weight,
                market_value=allocated,
                exposure=exposure,
                currency="",
                market_value_local=float("nan"),
            )
            continue
        residual_reason = _residual_reason(label, mapped=mapped)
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
                currency="",
                market_value_local=float("nan"),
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
    if abs(gap_weight) <= weight_sum_tolerance:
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
        currency="",
        market_value_local=float("nan"),
    )


def _residual_reason(identifier: str, *, mapped: set[str] | None) -> str | None:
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
    currency: str,
    market_value_local: float,
) -> None:
    residual_index.append(key)
    residual_rows.append(
        {
            "etf": etf,
            "reason": reason,
            "weight": weight,
            "market_value": market_value,
            "exposure": exposure,
            "currency": currency,
            "market_value_local": market_value_local,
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
                "exposure_weight": pd.Series(dtype="float64"),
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
    frame["exposure_weight"] = frame["exposure"] / nav
    frame = frame.astype(
        {
            "identifier_kind": "string",
            "market_value": "float64",
            "exposure": "float64",
            "weight": "float64",
            "exposure_weight": "float64",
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
                "currency": pd.Series(dtype="string"),
                "market_value_local": pd.Series(dtype="float64"),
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
            "currency": "string",
            "market_value_local": "float64",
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
