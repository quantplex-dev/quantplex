"""Read-only expiry ladder, pin-risk, and gamma-profile diagnostics.

Phase 1 reports European option books only. Any other ``exercise_style``
raises ``NotImplementedError``. The functions report. They do not construct
hedges or emit orders.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any, Literal, cast

import pandas as pd

from quantplex.risk.derivatives._common import (
    CONVENTIONS,
    EXPIRY_RESERVED_INPUT_HASH_KEYS,
    align_market_table,
    attach_output_record,
    canonical_identifier,
    hash_mapping,
    parse_option_type,
    parse_theta_period,
    parse_vega_scale,
    protect_caller_input_hashes,
    require_as_of_on_or_after_valuation,
    require_derivatives_on_missing,
    require_european,
    require_finite_number,
    require_numeric_cell,
    require_parameters,
    require_positive_number,
    resolve_time_to_expiry,
    scale_theta,
    scale_vega,
    stamp_units,
    theta_unit,
    vega_unit,
)
from quantplex.risk.derivatives.bsm import model_price
from quantplex.risk.derivatives.errors import DerivativesError
from quantplex.risk.derivatives.greeks import analytic_greeks
from quantplex.risk.schema.errors import IdentifierError, SchemaError
from quantplex.risk.schema.provenance import hash_table
from quantplex.risk.schema.tables import ColumnSpec, TableSpec, Unit, copy_frame

OPTION_BOOK_SPEC = TableSpec(
    name="option_book",
    columns=(
        ColumnSpec("identifier_kind", "string", False, Unit.LABEL),
        ColumnSpec("option_type", "string", False, Unit.LABEL),
        ColumnSpec("exercise_style", "string", False, Unit.LABEL),
        ColumnSpec("spot", "float64", False, Unit.UNDERLYING_PRICE),
        ColumnSpec("strike", "float64", False, Unit.STRIKE),
        ColumnSpec("volatility", "float64", False, Unit.VOLATILITY),
        ColumnSpec("expiry", "string", False, Unit.LABEL),
        ColumnSpec("contract_multiplier", "float64", False, Unit.CONTRACT_MULTIPLIER),
        ColumnSpec("quantity", "float64", False, Unit.SHARES),
    ),
    index_unique=True,
    index_name="identifier",
)

EXPIRY_LADDER_SPEC = TableSpec(
    name="expiry_ladder",
    columns=(
        ColumnSpec("bucket", "string", False, Unit.LABEL),
        ColumnSpec("group_by", "string", False, Unit.LABEL),
        ColumnSpec("notional", "float64", False, Unit.NOTIONAL),
        ColumnSpec("contract_count", "float64", False, Unit.COUNT),
        ColumnSpec("n_rows", "float64", False, Unit.COUNT),
        ColumnSpec("delta", "float64", False, Unit.DELTA),
        ColumnSpec("gamma", "float64", False, Unit.GAMMA),
        ColumnSpec("vega", "float64", False, Unit.VEGA_PER_1),
        ColumnSpec("theta", "float64", False, Unit.THETA_PER_YEAR),
        ColumnSpec("pin_contract_count", "float64", False, Unit.COUNT),
        ColumnSpec("pin_gamma", "float64", False, Unit.GAMMA),
        ColumnSpec("min_pin_distance", "float64", True, Unit.PIN_DISTANCE),
        ColumnSpec("near_expiry_gamma", "float64", False, Unit.GAMMA),
        ColumnSpec("gamma_concentration", "float64", False, Unit.DECIMAL_RETURN),
        ColumnSpec("pin_band", "float64", False, Unit.PIN_DISTANCE),
        ColumnSpec("near_expiry_year_fraction", "float64", False, Unit.YEAR_FRACTION),
        ColumnSpec("vega_scale", "string", False, Unit.LABEL),
        ColumnSpec("theta_period", "string", False, Unit.LABEL),
    ),
    index_unique=True,
    index_name="identifier",
)

PIN_RISK_SPEC = TableSpec(
    name="pin_risk",
    columns=(
        ColumnSpec("option_type", "string", False, Unit.LABEL),
        ColumnSpec("exercise_style", "string", False, Unit.LABEL),
        ColumnSpec("spot", "float64", False, Unit.UNDERLYING_PRICE),
        ColumnSpec("strike", "float64", False, Unit.STRIKE),
        ColumnSpec("pin_distance", "float64", False, Unit.PIN_DISTANCE),
        ColumnSpec("pin_band", "float64", False, Unit.PIN_DISTANCE),
        ColumnSpec("in_pin_band", "bool", False, Unit.FLAG),
        ColumnSpec("time_to_expiry", "float64", False, Unit.YEAR_FRACTION),
        ColumnSpec("near_expiry", "bool", False, Unit.FLAG),
        ColumnSpec("quantity", "float64", False, Unit.SHARES),
        ColumnSpec("gamma", "float64", False, Unit.GAMMA),
        ColumnSpec("notional", "float64", False, Unit.NOTIONAL),
        ColumnSpec("near_expiry_year_fraction", "float64", False, Unit.YEAR_FRACTION),
    ),
    index_unique=True,
    index_name="identifier",
)

GAMMA_PROFILE_SPEC = TableSpec(
    name="gamma_profile",
    columns=(
        ColumnSpec("spot_level", "float64", False, Unit.UNDERLYING_PRICE),
        ColumnSpec("spot_level_mode", "string", False, Unit.LABEL),
        ColumnSpec("share_gamma", "float64", False, Unit.SHARE_GAMMA),
        ColumnSpec("dollar_gamma", "float64", False, Unit.DOLLAR_GAMMA),
        ColumnSpec("local_convexity", "float64", False, Unit.LOCAL_CONVEXITY),
        ColumnSpec("book_value", "float64", False, Unit.CURRENCY_AMOUNT),
        ColumnSpec("local_spot_step", "float64", False, Unit.UNDERLYING_PRICE),
        ColumnSpec("share_gamma_unit", "string", False, Unit.LABEL),
        ColumnSpec("dollar_gamma_unit", "string", False, Unit.LABEL),
        ColumnSpec("local_convexity_unit", "string", False, Unit.LABEL),
    ),
    index_unique=True,
    index_name="identifier",
)


def parse_group_by(value: object) -> Literal["expiry_date", "day_count_bucket"]:
    """Return the required expiry grouping. There is no default."""
    if not isinstance(value, str) or not value:
        raise TypeError("group_by must be 'expiry_date' or 'day_count_bucket'")
    if value not in {"expiry_date", "day_count_bucket"}:
        raise DerivativesError("group_by must be 'expiry_date' or 'day_count_bucket'")
    if value == "day_count_bucket":
        return "day_count_bucket"
    return "expiry_date"


def parse_spot_level_mode(value: object) -> Literal["absolute", "relative_to_contract"]:
    """Return the required gamma-profile spot mode. There is no default."""
    if not isinstance(value, str) or not value:
        raise TypeError("spot_level_mode must be 'absolute' or 'relative_to_contract'")
    if value not in {"absolute", "relative_to_contract"}:
        raise DerivativesError("spot_level_mode must be 'absolute' or 'relative_to_contract'")
    if value == "relative_to_contract":
        return "relative_to_contract"
    return "absolute"


def require_bucket_edges(values: object) -> tuple[float, ...]:
    """Return strictly increasing non-negative bucket edges."""
    if isinstance(values, (str, bytes)) or not isinstance(values, Sequence):
        raise TypeError("bucket_edges must be a sequence of real numbers")
    sequence = cast(Sequence[object], values)
    if len(sequence) < 2:
        raise ValueError("bucket_edges must contain at least two edges")
    parsed: list[float] = []
    previous: float | None = None
    for item in sequence:
        number = require_finite_number(item, label="bucket_edges")
        if number < 0.0:
            raise ValueError("bucket_edges must be non-negative")
        if previous is not None and number <= previous:
            raise ValueError("bucket_edges must be strictly increasing")
        parsed.append(number)
        previous = number
    return tuple(parsed)


def expiry_ladder(
    contracts: pd.DataFrame,
    market: pd.DataFrame | None = None,
    *,
    valuation_date: object,
    risk_free_rate: float,
    dividend_yield: float,
    borrow_cost: float,
    day_count: str,
    calendar: str | None,
    group_by: str,
    pin_band: float,
    near_expiry_year_fraction: float,
    vega_scale: str,
    theta_period: str,
    timestamp: object,
    parameters: Mapping[str, Any],
    as_of: object,
    bucket_edges: Sequence[float] | None = None,
    input_hashes: Mapping[str, str] | None = None,
    on_missing: str = "raise",
) -> pd.DataFrame:
    """Return an expiry ladder for a European option book.

    ``group_by``, ``pin_band``, ``near_expiry_year_fraction``, ``vega_scale``,
    and ``theta_period`` are required. ``day_count_bucket`` also requires
    strictly increasing ``bucket_edges``.

    ``contract_count`` is the signed net quantity. ``pin_contract_count`` is
    the unsigned gross quantity ``abs(quantity)`` of contracts inside the pin
    band. ``gamma_concentration`` is the gross ``abs(gamma)`` share of
    near-expiry contracts, in ``[0, 1]`` when total gross gamma is positive.
    """
    policy = require_derivatives_on_missing(on_missing)
    require_as_of_on_or_after_valuation(as_of=as_of, valuation_date=valuation_date)
    if contracts.empty:
        raise DerivativesError("contracts must be non-empty")
    grouping = parse_group_by(group_by)
    band = require_positive_number(pin_band, label="pin_band")
    near = require_finite_number(near_expiry_year_fraction, label="near_expiry_year_fraction")
    if near < 0.0:
        raise ValueError("near_expiry_year_fraction must be non-negative")
    vega_choice = parse_vega_scale(vega_scale)
    theta_choice = parse_theta_period(theta_period)
    rate = require_finite_number(risk_free_rate, label="risk_free_rate")
    dividend = require_finite_number(dividend_yield, label="dividend_yield")
    borrow = require_finite_number(borrow_cost, label="borrow_cost")
    edges: tuple[float, ...] | None
    if grouping == "day_count_bucket":
        if bucket_edges is None:
            raise DerivativesError("bucket_edges is required when group_by is 'day_count_bucket'")
        edges = require_bucket_edges(bucket_edges)
    else:
        if bucket_edges is not None:
            raise DerivativesError("bucket_edges is used only when group_by is 'day_count_bucket'")
        edges = None
    book, spots, vols, hashes = _prepare_book(
        contracts, market, on_missing=policy, input_hashes=input_hashes
    )
    rows_by_bucket: dict[str, dict[str, float]] = {}
    order: list[str] = []
    if grouping == "day_count_bucket" and edges is not None:
        for left, right in zip(edges[:-1], edges[1:], strict=True):
            label = _bucket_label(left, right)
            order.append(label)
            rows_by_bucket[label] = _empty_bucket()
    identifiers = [str(label) for label in book.index]
    for identifier in identifiers:
        measured = _measure_contract(
            book,
            identifier,
            spots=spots,
            vols=vols,
            valuation_date=valuation_date,
            day_count=day_count,
            calendar=calendar,
            risk_free_rate=rate,
            dividend_yield=dividend,
            borrow_cost=borrow,
            vega_scale=vega_choice,
            theta_period=theta_choice,
            pin_band=band,
            near_expiry_year_fraction=near,
            on_missing=policy,
        )
        if grouping == "expiry_date":
            bucket = str(book.at[identifier, "expiry"])
        else:
            assert edges is not None
            bucket = _assign_day_count_bucket(measured["time_to_expiry"], edges)
        if bucket not in rows_by_bucket:
            order.append(bucket)
            rows_by_bucket[bucket] = _empty_bucket()
        _accumulate(rows_by_bucket[bucket], measured)
    output_rows: list[dict[str, object]] = []
    labels: list[str] = []
    for bucket in order:
        totals = rows_by_bucket[bucket]
        gamma = totals["gamma"]
        gross_gamma = totals["gross_gamma"]
        concentration = (
            0.0 if gross_gamma == 0.0 else totals["near_expiry_gross_gamma"] / gross_gamma
        )
        min_distance = totals["min_pin_distance"]
        output_rows.append(
            {
                "bucket": bucket,
                "group_by": grouping,
                "notional": totals["notional"],
                "contract_count": totals["contract_count"],
                "n_rows": totals["n_rows"],
                "delta": totals["delta"],
                "gamma": gamma,
                "vega": totals["vega"],
                "theta": totals["theta"],
                "pin_contract_count": totals["pin_contract_count"],
                "pin_gamma": totals["pin_gamma"],
                "min_pin_distance": None if math.isinf(min_distance) else min_distance,
                "near_expiry_gamma": totals["near_expiry_gamma"],
                "gamma_concentration": concentration,
                "pin_band": band,
                "near_expiry_year_fraction": near,
                "vega_scale": vega_choice,
                "theta_period": theta_choice,
            }
        )
        labels.append(bucket)
    if grouping == "expiry_date":
        paired = sorted(zip(labels, output_rows, strict=True), key=lambda item: item[0])
        labels = [item[0] for item in paired]
        output_rows = [item[1] for item in paired]
    spec = _ladder_spec(vega_scale=vega_choice, theta_period=theta_choice)
    recorded = require_parameters(
        parameters,
        extra={
            "conventions": parameters.get("conventions", CONVENTIONS),
            "group_by": grouping,
            "bucket_edges": None if edges is None else list(edges),
            "pin_band": band,
            "near_expiry_year_fraction": near,
            "risk_free_rate": rate,
            "dividend_yield": dividend,
            "borrow_cost": borrow,
            "day_count": day_count,
            "calendar": calendar,
            "valuation_date": str(valuation_date),
            "vega_scale": vega_choice,
            "theta_period": theta_choice,
            "vega_unit": vega_unit(vega_choice),
            "theta_unit": theta_unit(theta_choice),
            "notional": "quantity * contract_multiplier * spot",
            "contract_count": "signed net quantity",
            "pin_contract_count": "unsigned gross abs(quantity) inside the pin band",
            "pin_distance": "abs(spot - strike)",
            "gamma_concentration": (
                "near-expiry gross abs(gamma) / total gross abs(gamma), or 0 when gross gamma is 0"
            ),
        },
    )
    hashes["parameters"] = hash_mapping({key: recorded[key] for key in sorted(recorded)})
    return _finalize(output_rows, labels, spec, recorded, hashes, timestamp, as_of, policy)


def pin_risk_diagnostics(
    contracts: pd.DataFrame,
    market: pd.DataFrame | None = None,
    *,
    valuation_date: object,
    risk_free_rate: float,
    dividend_yield: float,
    borrow_cost: float,
    day_count: str,
    calendar: str | None,
    pin_band: float,
    near_expiry_year_fraction: float,
    timestamp: object,
    parameters: Mapping[str, Any],
    as_of: object,
    input_hashes: Mapping[str, str] | None = None,
    on_missing: str = "raise",
) -> pd.DataFrame:
    """Return per-contract pin-risk proximity diagnostics.

    ``pin_band`` and ``near_expiry_year_fraction`` are required. Distance is
    ``abs(spot - strike)``. A contract is in the pin band when that distance
    is less than or equal to ``pin_band``.
    """
    policy = require_derivatives_on_missing(on_missing)
    require_as_of_on_or_after_valuation(as_of=as_of, valuation_date=valuation_date)
    if contracts.empty:
        raise DerivativesError("contracts must be non-empty")
    band = require_positive_number(pin_band, label="pin_band")
    near = require_finite_number(near_expiry_year_fraction, label="near_expiry_year_fraction")
    if near < 0.0:
        raise ValueError("near_expiry_year_fraction must be non-negative")
    rate = require_finite_number(risk_free_rate, label="risk_free_rate")
    dividend = require_finite_number(dividend_yield, label="dividend_yield")
    borrow = require_finite_number(borrow_cost, label="borrow_cost")
    book, spots, vols, hashes = _prepare_book(
        contracts, market, on_missing=policy, input_hashes=input_hashes
    )
    rows: list[dict[str, object]] = []
    identifiers = [str(label) for label in book.index]
    for identifier in identifiers:
        measured = _measure_contract(
            book,
            identifier,
            spots=spots,
            vols=vols,
            valuation_date=valuation_date,
            day_count=day_count,
            calendar=calendar,
            risk_free_rate=rate,
            dividend_yield=dividend,
            borrow_cost=borrow,
            vega_scale="1.00",
            theta_period="year",
            pin_band=band,
            near_expiry_year_fraction=near,
            on_missing=policy,
        )
        rows.append(
            {
                "option_type": measured["option_type"],
                "exercise_style": "european",
                "spot": measured["spot"],
                "strike": measured["strike"],
                "pin_distance": measured["pin_distance"],
                "pin_band": band,
                "in_pin_band": measured["in_pin_band"],
                "time_to_expiry": measured["time_to_expiry"],
                "near_expiry": measured["near_expiry"],
                "quantity": measured["quantity"],
                "gamma": measured["gamma"],
                "notional": measured["notional"],
                "near_expiry_year_fraction": near,
            }
        )
    recorded = require_parameters(
        parameters,
        extra={
            "conventions": parameters.get("conventions", CONVENTIONS),
            "pin_band": band,
            "near_expiry_year_fraction": near,
            "pin_distance": "abs(spot - strike)",
            "risk_free_rate": rate,
            "dividend_yield": dividend,
            "borrow_cost": borrow,
            "day_count": day_count,
            "calendar": calendar,
            "valuation_date": str(valuation_date),
        },
    )
    hashes["parameters"] = hash_mapping({key: recorded[key] for key in sorted(recorded)})
    return _finalize(rows, identifiers, PIN_RISK_SPEC, recorded, hashes, timestamp, as_of, policy)


def gamma_profile(
    contracts: pd.DataFrame,
    market: pd.DataFrame | None = None,
    *,
    valuation_date: object,
    risk_free_rate: float,
    dividend_yield: float,
    borrow_cost: float,
    day_count: str,
    calendar: str | None,
    spot_levels: Sequence[float],
    spot_level_mode: str,
    local_spot_step: float,
    timestamp: object,
    parameters: Mapping[str, Any],
    as_of: object,
    reference_spot: float | None = None,
    input_hashes: Mapping[str, str] | None = None,
    on_missing: str = "raise",
) -> pd.DataFrame:
    """Return a gamma-profile diagnostic table across an explicit spot grid.

    ``spot_level_mode`` and ``local_spot_step`` are required. ``absolute``
    sets every contract spot to the grid level. ``relative_to_contract``
    scales each contract spot by ``spot_level / reference_spot`` and requires
    ``reference_spot``. Share gamma is signed. Dollar gamma is share gamma
    times the evaluated spot. Local convexity is the central second
    difference of book value over ``local_spot_step``.
    """
    policy = require_derivatives_on_missing(on_missing)
    require_as_of_on_or_after_valuation(as_of=as_of, valuation_date=valuation_date)
    if contracts.empty:
        raise DerivativesError("contracts must be non-empty")
    mode = parse_spot_level_mode(spot_level_mode)
    step = require_positive_number(local_spot_step, label="local_spot_step")
    levels = _require_spot_levels(spot_levels)
    rate = require_finite_number(risk_free_rate, label="risk_free_rate")
    dividend = require_finite_number(dividend_yield, label="dividend_yield")
    borrow = require_finite_number(borrow_cost, label="borrow_cost")
    reference: float | None
    if mode == "relative_to_contract":
        if reference_spot is None:
            raise DerivativesError("reference_spot is required when spot_level_mode is relative")
        reference = require_positive_number(reference_spot, label="reference_spot")
    else:
        if reference_spot is not None:
            raise DerivativesError("reference_spot is used only with relative_to_contract")
        reference = None
    book, spots, vols, hashes = _prepare_book(
        contracts, market, on_missing=policy, input_hashes=input_hashes
    )
    hashes["spot_levels"] = hash_table(pd.DataFrame({"spot_levels": list(levels)}))
    rows: list[dict[str, object]] = []
    labels: list[str] = []
    for level in levels:
        share_gamma = 0.0
        dollar_gamma = 0.0
        value = 0.0
        value_up = 0.0
        value_down = 0.0
        identifiers = [str(label) for label in book.index]
        for identifier in identifiers:
            measured = _measure_contract(
                book,
                identifier,
                spots=spots,
                vols=vols,
                valuation_date=valuation_date,
                day_count=day_count,
                calendar=calendar,
                risk_free_rate=rate,
                dividend_yield=dividend,
                borrow_cost=borrow,
                vega_scale="1.00",
                theta_period="year",
                pin_band=1.0,
                near_expiry_year_fraction=0.0,
                on_missing=policy,
            )
            evaluated = _evaluated_spot(
                measured["spot"],
                level=level,
                mode=mode,
                reference_spot=reference,
            )
            if evaluated <= step:
                raise ValueError("local_spot_step must be smaller than every evaluated spot")
            greeks = analytic_greeks(
                option_type=str(measured["option_type"]),
                spot=evaluated,
                strike=measured["strike"],
                volatility=measured["volatility"],
                risk_free_rate=rate,
                dividend_yield=dividend,
                borrow_cost=borrow,
                time_to_expiry=measured["time_to_expiry"],
            )
            scale = measured["quantity"] * measured["contract_multiplier"]
            share_gamma += greeks["gamma"] * scale
            dollar_gamma += greeks["gamma"] * scale * evaluated
            value += (
                model_price(
                    option_type=str(measured["option_type"]),
                    spot=evaluated,
                    strike=measured["strike"],
                    volatility=measured["volatility"],
                    risk_free_rate=rate,
                    dividend_yield=dividend,
                    borrow_cost=borrow,
                    time_to_expiry=measured["time_to_expiry"],
                )
                * scale
            )
            value_up += (
                model_price(
                    option_type=str(measured["option_type"]),
                    spot=evaluated + step,
                    strike=measured["strike"],
                    volatility=measured["volatility"],
                    risk_free_rate=rate,
                    dividend_yield=dividend,
                    borrow_cost=borrow,
                    time_to_expiry=measured["time_to_expiry"],
                )
                * scale
            )
            value_down += (
                model_price(
                    option_type=str(measured["option_type"]),
                    spot=evaluated - step,
                    strike=measured["strike"],
                    volatility=measured["volatility"],
                    risk_free_rate=rate,
                    dividend_yield=dividend,
                    borrow_cost=borrow,
                    time_to_expiry=measured["time_to_expiry"],
                )
                * scale
            )
        local_convexity = (value_up - 2.0 * value + value_down) / (step * step)
        label = f"spot_level={level!r}"
        labels.append(label)
        rows.append(
            {
                "spot_level": level,
                "spot_level_mode": mode,
                "share_gamma": share_gamma,
                "dollar_gamma": dollar_gamma,
                "local_convexity": local_convexity,
                "book_value": value,
                "local_spot_step": step,
                "share_gamma_unit": "share_gamma",
                "dollar_gamma_unit": "dollar_gamma",
                "local_convexity_unit": "local_convexity",
            }
        )
    recorded = require_parameters(
        parameters,
        extra={
            "conventions": parameters.get("conventions", CONVENTIONS),
            "spot_levels": list(levels),
            "spot_level_mode": mode,
            "local_spot_step": step,
            "reference_spot": reference,
            "share_gamma_unit": "share_gamma: signed gamma per 1 unit of underlying, scaled by quantity and multiplier",
            "dollar_gamma_unit": "dollar_gamma: share_gamma * evaluated spot",
            "local_convexity_unit": "local_convexity: (V(S+h) - 2 V(S) + V(S-h)) / h^2",
            "risk_free_rate": rate,
            "dividend_yield": dividend,
            "borrow_cost": borrow,
            "day_count": day_count,
            "calendar": calendar,
            "valuation_date": str(valuation_date),
        },
    )
    hashes["parameters"] = hash_mapping({key: recorded[key] for key in sorted(recorded)})
    return _finalize(rows, labels, GAMMA_PROFILE_SPEC, recorded, hashes, timestamp, as_of, policy)


def _ladder_spec(
    *,
    vega_scale: Literal["1.00", "0.01"],
    theta_period: Literal["year", "calendar_day", "trading_day"],
) -> TableSpec:
    columns: list[ColumnSpec] = []
    for column in EXPIRY_LADDER_SPEC.columns:
        if column.name == "vega":
            columns.append(ColumnSpec("vega", "float64", False, vega_unit(vega_scale)))
        elif column.name == "theta":
            columns.append(ColumnSpec("theta", "float64", False, theta_unit(theta_period)))
        else:
            columns.append(column)
    return TableSpec(
        name=EXPIRY_LADDER_SPEC.name,
        columns=tuple(columns),
        index_unique=True,
        index_name="identifier",
    )


def _prepare_book(
    contracts: pd.DataFrame,
    market: pd.DataFrame | None,
    *,
    on_missing: Literal["raise", "propagate"],
    input_hashes: Mapping[str, str] | None,
) -> tuple[pd.DataFrame, pd.Series, pd.Series, dict[str, str]]:
    canonical = _canonicalize_book(contracts)
    frozen = OPTION_BOOK_SPEC.validate(canonical, on_missing=on_missing)
    identifiers = [str(label) for label in frozen.index]
    spots = frozen["spot"]
    vols = frozen["volatility"]
    hashes = protect_caller_input_hashes(input_hashes, reserved=EXPIRY_RESERVED_INPUT_HASH_KEYS)
    hashes["contracts"] = hash_table(frozen)
    if market is not None:
        aligned = align_market_table(market, identifiers, on_missing=on_missing)
        spots = aligned["spot"]
        vols = aligned["volatility"]
        hashes["market"] = hash_table(aligned)
    return frozen, spots, vols, hashes


def _canonicalize_book(table: pd.DataFrame) -> pd.DataFrame:
    copied = copy_frame(table)
    if "identifier_kind" not in copied.columns:
        raise SchemaError("column 'identifier_kind': required column is missing")
    labels: list[str] = []
    for identifier, kind in zip(copied.index, copied["identifier_kind"], strict=True):
        if not isinstance(identifier, str):
            raise IdentifierError("option book index labels must be identifier strings")
        labels.append(canonical_identifier(identifier, kind))
    copied.index = pd.Index(labels, name=copied.index.name)
    if "exercise_style" in copied.columns:
        for style in copied["exercise_style"].tolist():
            require_european(style)
    return copied


def _measure_contract(
    book: pd.DataFrame,
    identifier: str,
    *,
    spots: pd.Series,
    vols: pd.Series,
    valuation_date: object,
    day_count: str,
    calendar: str | None,
    risk_free_rate: float,
    dividend_yield: float,
    borrow_cost: float,
    vega_scale: Literal["1.00", "0.01"],
    theta_period: Literal["year", "calendar_day", "trading_day"],
    pin_band: float,
    near_expiry_year_fraction: float,
    on_missing: Literal["raise", "propagate"],
) -> dict[str, Any]:
    require_european(book.at[identifier, "exercise_style"])
    kind = parse_option_type(book.at[identifier, "option_type"])
    tenor, _recorded = resolve_time_to_expiry(
        valuation_date=valuation_date,
        expiry=book.at[identifier, "expiry"],
        day_count=day_count,
        calendar=calendar,
        time_to_expiry=None,
        expiry_supplied=True,
        calendar_supplied=True,
    )
    spot = require_numeric_cell(spots.loc[identifier], label="spot", on_missing=on_missing)
    strike = require_numeric_cell(
        book.at[identifier, "strike"], label="strike", on_missing=on_missing
    )
    vol = require_numeric_cell(vols.loc[identifier], label="volatility", on_missing=on_missing)
    multiplier = require_numeric_cell(
        book.at[identifier, "contract_multiplier"],
        label="contract_multiplier",
        on_missing=on_missing,
    )
    quantity = require_numeric_cell(
        book.at[identifier, "quantity"], label="quantity", on_missing=on_missing
    )
    if any(math.isnan(value) for value in (spot, strike, vol, multiplier, quantity)):
        raise SchemaError("expiry diagnostics do not propagate missing contract inputs")
    require_positive_number(spot, label="spot")
    require_positive_number(strike, label="strike")
    require_positive_number(vol, label="volatility")
    require_positive_number(multiplier, label="contract_multiplier")
    raw = analytic_greeks(
        option_type=kind,
        spot=spot,
        strike=strike,
        volatility=vol,
        risk_free_rate=risk_free_rate,
        dividend_yield=dividend_yield,
        borrow_cost=borrow_cost,
        time_to_expiry=tenor,
    )
    scale = quantity * multiplier
    pin_distance = abs(spot - strike)
    return {
        "option_type": kind,
        "spot": spot,
        "strike": strike,
        "volatility": vol,
        "contract_multiplier": multiplier,
        "quantity": quantity,
        "time_to_expiry": tenor,
        "notional": quantity * multiplier * spot,
        "delta": raw["delta"] * scale,
        "gamma": raw["gamma"] * scale,
        "vega": scale_vega(raw["vega"], vega_scale=vega_scale) * scale,
        "theta": scale_theta(raw["theta"], theta_period=theta_period) * scale,
        "pin_distance": pin_distance,
        "in_pin_band": pin_distance <= pin_band,
        "near_expiry": tenor <= near_expiry_year_fraction,
    }


def _empty_bucket() -> dict[str, float]:
    return {
        "notional": 0.0,
        "contract_count": 0.0,
        "n_rows": 0.0,
        "delta": 0.0,
        "gamma": 0.0,
        "gross_gamma": 0.0,
        "vega": 0.0,
        "theta": 0.0,
        "pin_contract_count": 0.0,
        "pin_gamma": 0.0,
        "min_pin_distance": math.inf,
        "near_expiry_gamma": 0.0,
        "near_expiry_gross_gamma": 0.0,
    }


def _accumulate(totals: dict[str, float], measured: Mapping[str, Any]) -> None:
    totals["notional"] += float(measured["notional"])
    totals["contract_count"] += float(measured["quantity"])
    totals["n_rows"] += 1.0
    totals["delta"] += float(measured["delta"])
    totals["gamma"] += float(measured["gamma"])
    totals["gross_gamma"] += abs(float(measured["gamma"]))
    totals["vega"] += float(measured["vega"])
    totals["theta"] += float(measured["theta"])
    if measured["in_pin_band"]:
        totals["pin_contract_count"] += abs(float(measured["quantity"]))
        totals["pin_gamma"] += float(measured["gamma"])
    totals["min_pin_distance"] = min(totals["min_pin_distance"], float(measured["pin_distance"]))
    if measured["near_expiry"]:
        totals["near_expiry_gamma"] += float(measured["gamma"])
        totals["near_expiry_gross_gamma"] += abs(float(measured["gamma"]))


def _bucket_label(left: float, right: float) -> str:
    return f"({left:.16g}, {right:.16g}]"


def _assign_day_count_bucket(tenor: float, edges: tuple[float, ...]) -> str:
    if tenor < edges[0] or tenor > edges[-1]:
        raise DerivativesError(
            f"time_to_expiry {tenor} is outside bucket_edges [{edges[0]}, {edges[-1]}]"
        )
    if tenor == edges[0]:
        return _bucket_label(edges[0], edges[1])
    for left, right in zip(edges[:-1], edges[1:], strict=True):
        if left < tenor <= right:
            return _bucket_label(left, right)
    return _bucket_label(edges[-2], edges[-1])


def _require_spot_levels(values: object) -> tuple[float, ...]:
    if isinstance(values, (str, bytes)) or not isinstance(values, Sequence):
        raise TypeError("spot_levels must be a sequence of real numbers")
    sequence = cast(Sequence[object], values)
    if len(sequence) == 0:
        raise ValueError("spot_levels must be non-empty")
    parsed: list[float] = []
    seen: set[float] = set()
    for item in sequence:
        number = require_positive_number(item, label="spot_levels")
        if number in seen:
            raise ValueError("spot_levels values must be unique")
        seen.add(number)
        parsed.append(number)
    return tuple(parsed)


def _evaluated_spot(
    contract_spot: float,
    *,
    level: float,
    mode: Literal["absolute", "relative_to_contract"],
    reference_spot: float | None,
) -> float:
    if mode == "absolute":
        return level
    assert reference_spot is not None
    return contract_spot * (level / reference_spot)


def _finalize(
    rows: list[dict[str, object]],
    labels: list[str],
    spec: TableSpec,
    parameters: Mapping[str, Any],
    input_hashes: Mapping[str, str],
    timestamp: object,
    as_of: object,
    on_missing: str,
) -> pd.DataFrame:
    output = pd.DataFrame(rows, index=pd.Index(labels, name="identifier"))
    units = {column.name: str(column.unit) for column in spec.columns}
    stamp_units(output, units)
    validated = spec.validate(output, on_missing=on_missing)
    stamp_units(validated, units)
    return attach_output_record(
        validated,
        timestamp=timestamp,
        parameters=parameters,
        input_hashes=input_hashes,
        as_of=as_of,
        on_missing=on_missing,
    )
