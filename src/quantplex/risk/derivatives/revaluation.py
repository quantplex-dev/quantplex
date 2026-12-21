"""Full-revaluation spot-by-vol grids for European options.

Each grid point reprices with Black-Scholes-Merton. Delta-only and
delta-gamma figures are diagnostic approximations of that full
revaluation. Shock grids and shock modes are required. Phase 1
revalues European exercise only.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any, Literal, cast

import pandas as pd

from quantplex.risk.derivatives._common import (
    CONVENTIONS,
    UNSET,
    align_market_table,
    attach_output_record,
    canonical_identifier,
    hash_mapping,
    library_input_hashes,
    parse_option_type,
    require_as_of_on_or_after_valuation,
    require_derivatives_on_missing,
    require_european,
    require_finite_number,
    require_numeric_cell,
    require_parameters,
    require_positive_number,
    resolve_time_to_expiry,
    stamp_units,
)
from quantplex.risk.derivatives.bsm import model_price
from quantplex.risk.derivatives.contracts import OPTION_CONTRACTS_SPEC, canonicalize_contracts
from quantplex.risk.derivatives.errors import DerivativesError
from quantplex.risk.derivatives.greeks import analytic_greeks
from quantplex.risk.schema.errors import SchemaError
from quantplex.risk.schema.provenance import hash_table
from quantplex.risk.schema.tables import ColumnSpec, TableSpec, Unit

REVALUATION_SPEC = TableSpec(
    name="european_revaluation_grid",
    columns=(
        ColumnSpec("contract_identifier", "string", False, Unit.IDENTIFIER),
        ColumnSpec("option_type", "string", False, Unit.LABEL),
        ColumnSpec("exercise_style", "string", False, Unit.LABEL),
        ColumnSpec("spot_shock", "float64", False, Unit.SPOT_SHOCK),
        ColumnSpec("vol_shock", "float64", False, Unit.VOL_SHOCK),
        ColumnSpec("spot_shock_mode", "string", False, Unit.LABEL),
        ColumnSpec("vol_shock_mode", "string", False, Unit.LABEL),
        ColumnSpec("base_spot", "float64", False, Unit.UNDERLYING_PRICE),
        ColumnSpec("shocked_spot", "float64", False, Unit.UNDERLYING_PRICE),
        ColumnSpec("base_volatility", "float64", False, Unit.VOLATILITY),
        ColumnSpec("shocked_volatility", "float64", False, Unit.VOLATILITY),
        ColumnSpec("strike", "float64", False, Unit.STRIKE),
        ColumnSpec("time_to_expiry", "float64", False, Unit.YEAR_FRACTION),
        ColumnSpec("contract_multiplier", "float64", False, Unit.CONTRACT_MULTIPLIER),
        ColumnSpec("base_price", "float64", False, Unit.CURRENCY_AMOUNT),
        ColumnSpec("shocked_price", "float64", False, Unit.CURRENCY_AMOUNT),
        ColumnSpec("pnl_full", "float64", False, Unit.CURRENCY_AMOUNT),
        ColumnSpec("delta", "float64", False, Unit.DELTA),
        ColumnSpec("gamma", "float64", False, Unit.GAMMA),
        ColumnSpec("pnl_delta", "float64", False, Unit.CURRENCY_AMOUNT),
        ColumnSpec("pnl_delta_gamma", "float64", False, Unit.CURRENCY_AMOUNT),
        ColumnSpec("residual_delta", "float64", False, Unit.CURRENCY_AMOUNT),
        ColumnSpec("residual_delta_gamma", "float64", False, Unit.CURRENCY_AMOUNT),
    ),
    index_unique=True,
    index_name="identifier",
)


def parse_shock_mode(value: object, *, label: str) -> Literal["relative", "absolute"]:
    """Return ``relative`` or ``absolute``. There is no default."""
    if not isinstance(value, str) or not value:
        raise TypeError(f"{label} must be 'relative' or 'absolute'")
    if value not in {"relative", "absolute"}:
        raise DerivativesError(f"{label} must be 'relative' or 'absolute'")
    if value == "absolute":
        return "absolute"
    return "relative"


def apply_shock(
    base: float, shock: float, *, mode: Literal["relative", "absolute"], label: str
) -> float:
    """Return the shocked level. The shocked value must stay positive."""
    if mode == "relative":
        shocked = base * (1.0 + shock)
    else:
        shocked = base + shock
    if not math.isfinite(shocked) or shocked <= 0.0:
        raise ValueError(f"shocked {label} must be positive and finite")
    return shocked


def require_shock_grid(values: object, *, label: str) -> tuple[float, ...]:
    """Return a non-empty tuple of finite shock values. Booleans are rejected."""
    if isinstance(values, (str, bytes)) or not isinstance(values, Sequence):
        raise TypeError(f"{label} must be a sequence of real numbers")
    sequence = cast(Sequence[object], values)
    if len(sequence) == 0:
        raise ValueError(f"{label} must be non-empty")
    parsed: list[float] = []
    seen: set[float] = set()
    for item in sequence:
        number = require_finite_number(item, label=label)
        if number in seen:
            raise ValueError(f"{label} values must be unique")
        seen.add(number)
        parsed.append(number)
    return tuple(parsed)


def revaluation_grid(
    *,
    identifier: str,
    identifier_kind: str,
    option_type: str,
    exercise_style: str,
    spot: float,
    strike: float,
    volatility: float,
    risk_free_rate: float,
    dividend_yield: float,
    borrow_cost: float,
    contract_multiplier: float,
    spot_shocks: Sequence[float],
    vol_shocks: Sequence[float],
    spot_shock_mode: str,
    vol_shock_mode: str,
    timestamp: object,
    parameters: Mapping[str, Any],
    as_of: object,
    valuation_date: object | None = None,
    expiry: object | None = None,
    day_count: str | None = None,
    calendar: object = UNSET,
    time_to_expiry: float | None = None,
    on_missing: str = "raise",
) -> pd.DataFrame:
    """Return a full-revaluation spot-by-vol grid for one European contract.

    ``spot_shock_mode`` and ``vol_shock_mode`` are required. ``relative``
    applies ``level * (1 + shock)``. ``absolute`` applies ``level + shock``.
    """
    policy = require_derivatives_on_missing(on_missing)
    require_european(exercise_style)
    kind = parse_option_type(option_type)
    if not identifier:
        raise TypeError("identifier must be a non-empty string")
    contract_id = canonical_identifier(identifier, identifier_kind)
    spot_value = require_positive_number(spot, label="spot")
    strike_value = require_positive_number(strike, label="strike")
    vol = require_positive_number(volatility, label="volatility")
    rate = require_finite_number(risk_free_rate, label="risk_free_rate")
    dividend = require_finite_number(dividend_yield, label="dividend_yield")
    borrow = require_finite_number(borrow_cost, label="borrow_cost")
    multiplier = require_positive_number(contract_multiplier, label="contract_multiplier")
    tenor, recorded_time = resolve_time_to_expiry(
        valuation_date=valuation_date,
        expiry=expiry,
        day_count=day_count,
        calendar=calendar,
        time_to_expiry=time_to_expiry,
        expiry_supplied=expiry is not None,
        calendar_supplied=calendar is not UNSET,
    )
    if tenor <= 0.0:
        raise ValueError("time_to_expiry must be positive")
    spot_mode = parse_shock_mode(spot_shock_mode, label="spot_shock_mode")
    vol_mode = parse_shock_mode(vol_shock_mode, label="vol_shock_mode")
    spots = require_shock_grid(spot_shocks, label="spot_shocks")
    vols = require_shock_grid(vol_shocks, label="vol_shocks")
    rows, labels = _grid_rows(
        contract_identifier=contract_id,
        option_type=kind,
        spot=spot_value,
        strike=strike_value,
        volatility=vol,
        risk_free_rate=rate,
        dividend_yield=dividend,
        borrow_cost=borrow,
        contract_multiplier=multiplier,
        time_to_expiry=tenor,
        spot_shocks=spots,
        vol_shocks=vols,
        spot_shock_mode=spot_mode,
        vol_shock_mode=vol_mode,
    )
    hashes = {
        "spot_shocks": _hash_sequence("spot_shocks", spots),
        "vol_shocks": _hash_sequence("vol_shocks", vols),
        "contract": hash_mapping(
            {
                "identifier": contract_id,
                "option_type": kind,
                "spot": spot_value,
                "strike": strike_value,
                "volatility": vol,
                "time_to_expiry": tenor,
                "contract_multiplier": multiplier,
            }
        ),
    }
    recorded_params = require_parameters(
        parameters,
        extra={
            "conventions": parameters.get("conventions", CONVENTIONS),
            "option_type": kind,
            "contract_multiplier": multiplier,
            "risk_free_rate": rate,
            "dividend_yield": dividend,
            "borrow_cost": borrow,
            "cost_of_carry": "b = r - q - borrow_cost",
            "spot_shock_mode": spot_mode,
            "vol_shock_mode": vol_mode,
            "spot_shocks": list(spots),
            "vol_shocks": list(vols),
            "time_to_expiry": recorded_time["time_to_expiry"],
            "time_input": recorded_time["time_input"],
            "valuation_date": recorded_time["valuation_date"],
            "day_count": recorded_time["day_count"],
            "calendar": recorded_time["calendar"],
            "revaluation": "black_scholes_merton",
            "delta_approximation": "delta * d_spot",
            "delta_gamma_approximation": "delta * d_spot + 0.5 * gamma * d_spot ** 2",
        },
    )
    hashes["parameters"] = hash_mapping(
        {key: recorded_params[key] for key in sorted(recorded_params)}
    )
    return _finalize_grid(
        rows,
        labels,
        timestamp=timestamp,
        parameters=recorded_params,
        input_hashes=hashes,
        as_of=as_of,
        on_missing=policy,
    )


def revaluation_grid_option_contracts(
    contracts: pd.DataFrame,
    market: pd.DataFrame | None = None,
    *,
    valuation_date: object,
    risk_free_rate: float,
    dividend_yield: float,
    borrow_cost: float,
    day_count: str,
    calendar: str | None,
    spot_shocks: Sequence[float],
    vol_shocks: Sequence[float],
    spot_shock_mode: str,
    vol_shock_mode: str,
    timestamp: object,
    parameters: Mapping[str, Any],
    as_of: object,
    input_hashes: Mapping[str, str] | None = None,
    on_missing: str = "raise",
) -> pd.DataFrame:
    """Return a full-revaluation grid for an option-contract table.

    Rows of ``contracts`` and ``market`` align by identifier. Shock modes
    and shock grids are required. A non-European ``exercise_style`` raises
    ``NotImplementedError``.
    """
    policy = require_derivatives_on_missing(on_missing)
    require_as_of_on_or_after_valuation(as_of=as_of, valuation_date=valuation_date)
    if contracts.empty:
        raise DerivativesError("contracts must be non-empty")
    rate = require_finite_number(risk_free_rate, label="risk_free_rate")
    dividend = require_finite_number(dividend_yield, label="dividend_yield")
    borrow = require_finite_number(borrow_cost, label="borrow_cost")
    spot_mode = parse_shock_mode(spot_shock_mode, label="spot_shock_mode")
    vol_mode = parse_shock_mode(vol_shock_mode, label="vol_shock_mode")
    spots = require_shock_grid(spot_shocks, label="spot_shocks")
    vols = require_shock_grid(vol_shocks, label="vol_shocks")
    canonical = canonicalize_contracts(contracts)
    frozen = OPTION_CONTRACTS_SPEC.validate(canonical, on_missing=policy)
    identifiers = [str(label) for label in frozen.index]
    market_spots = frozen["spot"]
    market_vols = frozen["volatility"]
    market_hash = None
    if market is not None:
        aligned_market = align_market_table(market, identifiers, on_missing=policy)
        market_spots = aligned_market["spot"]
        market_vols = aligned_market["volatility"]
        market_hash = hash_table(aligned_market)
    hashes = library_input_hashes(
        input_hashes, contracts_hash=hash_table(frozen), market_hash=market_hash
    )
    hashes["spot_shocks"] = _hash_sequence("spot_shocks", spots)
    hashes["vol_shocks"] = _hash_sequence("vol_shocks", vols)
    rows: list[dict[str, object]] = []
    labels: list[str] = []
    for identifier in identifiers:
        require_european(frozen.at[identifier, "exercise_style"])
        kind = parse_option_type(frozen.at[identifier, "option_type"])
        tenor, _recorded = resolve_time_to_expiry(
            valuation_date=valuation_date,
            expiry=frozen.at[identifier, "expiry"],
            day_count=day_count,
            calendar=calendar,
            time_to_expiry=None,
            expiry_supplied=True,
            calendar_supplied=True,
        )
        if tenor <= 0.0:
            raise ValueError("time_to_expiry must be positive")
        spot = require_numeric_cell(market_spots.loc[identifier], label="spot", on_missing=policy)
        strike = require_numeric_cell(
            frozen.at[identifier, "strike"], label="strike", on_missing=policy
        )
        vol = require_numeric_cell(
            market_vols.loc[identifier], label="volatility", on_missing=policy
        )
        multiplier = require_numeric_cell(
            frozen.at[identifier, "contract_multiplier"],
            label="contract_multiplier",
            on_missing=policy,
        )
        if any(math.isnan(value) for value in (spot, strike, vol, multiplier)):
            raise SchemaError("revaluation grid does not propagate missing contract inputs")
        require_positive_number(spot, label="spot")
        require_positive_number(strike, label="strike")
        require_positive_number(vol, label="volatility")
        require_positive_number(multiplier, label="contract_multiplier")
        contract_rows, contract_labels = _grid_rows(
            contract_identifier=identifier,
            option_type=kind,
            spot=spot,
            strike=strike,
            volatility=vol,
            risk_free_rate=rate,
            dividend_yield=dividend,
            borrow_cost=borrow,
            contract_multiplier=multiplier,
            time_to_expiry=tenor,
            spot_shocks=spots,
            vol_shocks=vols,
            spot_shock_mode=spot_mode,
            vol_shock_mode=vol_mode,
        )
        rows.extend(contract_rows)
        labels.extend(contract_labels)
    recorded_params = require_parameters(
        parameters,
        extra={
            "conventions": parameters.get("conventions", CONVENTIONS),
            "risk_free_rate": rate,
            "dividend_yield": dividend,
            "borrow_cost": borrow,
            "cost_of_carry": "b = r - q - borrow_cost",
            "day_count": day_count,
            "calendar": calendar,
            "valuation_date": str(valuation_date),
            "spot_shock_mode": spot_mode,
            "vol_shock_mode": vol_mode,
            "spot_shocks": list(spots),
            "vol_shocks": list(vols),
            "revaluation": "black_scholes_merton",
            "delta_approximation": "delta * d_spot",
            "delta_gamma_approximation": "delta * d_spot + 0.5 * gamma * d_spot ** 2",
        },
    )
    hashes["parameters"] = hash_mapping(
        {key: recorded_params[key] for key in sorted(recorded_params)}
    )
    return _finalize_grid(
        rows,
        labels,
        timestamp=timestamp,
        parameters=recorded_params,
        input_hashes=hashes,
        as_of=as_of,
        on_missing=policy,
    )


def _grid_rows(
    *,
    contract_identifier: str,
    option_type: str,
    spot: float,
    strike: float,
    volatility: float,
    risk_free_rate: float,
    dividend_yield: float,
    borrow_cost: float,
    contract_multiplier: float,
    time_to_expiry: float,
    spot_shocks: tuple[float, ...],
    vol_shocks: tuple[float, ...],
    spot_shock_mode: Literal["relative", "absolute"],
    vol_shock_mode: Literal["relative", "absolute"],
) -> tuple[list[dict[str, object]], list[str]]:
    base_model = model_price(
        option_type=option_type,
        spot=spot,
        strike=strike,
        volatility=volatility,
        risk_free_rate=risk_free_rate,
        dividend_yield=dividend_yield,
        borrow_cost=borrow_cost,
        time_to_expiry=time_to_expiry,
    )
    base_price = base_model * contract_multiplier
    greeks = analytic_greeks(
        option_type=option_type,
        spot=spot,
        strike=strike,
        volatility=volatility,
        risk_free_rate=risk_free_rate,
        dividend_yield=dividend_yield,
        borrow_cost=borrow_cost,
        time_to_expiry=time_to_expiry,
    )
    delta = greeks["delta"] * contract_multiplier
    gamma = greeks["gamma"] * contract_multiplier
    rows: list[dict[str, object]] = []
    labels: list[str] = []
    for spot_shock in spot_shocks:
        shocked_spot = apply_shock(spot, spot_shock, mode=spot_shock_mode, label="spot")
        d_spot = shocked_spot - spot
        pnl_delta = delta * d_spot
        pnl_delta_gamma = pnl_delta + 0.5 * gamma * d_spot * d_spot
        for vol_shock in vol_shocks:
            shocked_vol = apply_shock(
                volatility, vol_shock, mode=vol_shock_mode, label="volatility"
            )
            shocked_model = model_price(
                option_type=option_type,
                spot=shocked_spot,
                strike=strike,
                volatility=shocked_vol,
                risk_free_rate=risk_free_rate,
                dividend_yield=dividend_yield,
                borrow_cost=borrow_cost,
                time_to_expiry=time_to_expiry,
            )
            shocked_price = shocked_model * contract_multiplier
            pnl_full = shocked_price - base_price
            label = f"{contract_identifier}|spot_shock={spot_shock!r}|vol_shock={vol_shock!r}"
            labels.append(label)
            rows.append(
                {
                    "contract_identifier": contract_identifier,
                    "option_type": option_type,
                    "exercise_style": "european",
                    "spot_shock": spot_shock,
                    "vol_shock": vol_shock,
                    "spot_shock_mode": spot_shock_mode,
                    "vol_shock_mode": vol_shock_mode,
                    "base_spot": spot,
                    "shocked_spot": shocked_spot,
                    "base_volatility": volatility,
                    "shocked_volatility": shocked_vol,
                    "strike": strike,
                    "time_to_expiry": time_to_expiry,
                    "contract_multiplier": contract_multiplier,
                    "base_price": base_price,
                    "shocked_price": shocked_price,
                    "pnl_full": pnl_full,
                    "delta": delta,
                    "gamma": gamma,
                    "pnl_delta": pnl_delta,
                    "pnl_delta_gamma": pnl_delta_gamma,
                    "residual_delta": pnl_full - pnl_delta,
                    "residual_delta_gamma": pnl_full - pnl_delta_gamma,
                }
            )
    return rows, labels


def _finalize_grid(
    rows: list[dict[str, object]],
    labels: list[str],
    *,
    timestamp: object,
    parameters: Mapping[str, Any],
    input_hashes: Mapping[str, str],
    as_of: object,
    on_missing: str,
) -> pd.DataFrame:
    output = pd.DataFrame(rows, index=pd.Index(labels, name="identifier"))
    units = {column.name: str(column.unit) for column in REVALUATION_SPEC.columns}
    stamp_units(output, units)
    validated = REVALUATION_SPEC.validate(output, on_missing=on_missing)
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
