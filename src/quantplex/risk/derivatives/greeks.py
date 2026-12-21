"""Analytic European Greeks and bump-and-reprice verification.

Delta and gamma are per 1 unit of underlying price. ``vega_scale``,
``rho_scale``, and ``theta_period`` are required keyword-only arguments
with no default. Theta is the calendar-time derivative: the change in
value as time passes, usually negative for a long option.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Literal

import pandas as pd

from quantplex.risk.derivatives._common import (
    CONVENTIONS,
    UNSET,
    align_market_table,
    attach_output_record,
    cost_of_carry,
    hash_mapping,
    iso_date,
    library_input_hashes,
    norm_cdf,
    norm_pdf,
    parse_option_type,
    parse_rho_scale,
    parse_theta_period,
    parse_vega_scale,
    require_as_of_on_or_after_valuation,
    require_derivatives_on_missing,
    require_european,
    require_finite_number,
    require_model_domain,
    require_numeric_cell,
    require_parameters,
    require_positive_number,
    resolve_time_to_expiry,
    rho_unit,
    scale_rho,
    scale_theta,
    scale_vega,
    stamp_units,
    theta_day_divisor,
    theta_unit,
    vega_unit,
)
from quantplex.risk.derivatives.bsm import model_price
from quantplex.risk.derivatives.contracts import OPTION_CONTRACTS_SPEC, canonicalize_contracts
from quantplex.risk.schema.provenance import hash_table
from quantplex.risk.schema.tables import ColumnSpec, TableSpec, Unit


@dataclass(frozen=True)
class EuropeanGreeks:
    """Analytic Greeks for one European contract.

    ``delta`` and ``gamma`` are per 1 unit of underlying price, then scaled
    by ``contract_multiplier``. Vega, rho, and theta use the selected units.
    """

    delta: float
    gamma: float
    vega: float
    rho: float
    theta: float
    vega_scale: str
    rho_scale: str
    theta_period: str
    contract_multiplier: float


def european_greeks(
    *,
    option_type: str,
    exercise_style: str,
    spot: float,
    strike: float,
    volatility: float,
    risk_free_rate: float,
    dividend_yield: float,
    borrow_cost: float,
    contract_multiplier: float,
    vega_scale: Literal["1.00", "0.01"],
    rho_scale: Literal["1.00", "0.01"],
    theta_period: Literal["year", "calendar_day", "trading_day"],
    valuation_date: object | None = None,
    expiry: object | None = None,
    day_count: str | None = None,
    calendar: object = UNSET,
    time_to_expiry: float | None = None,
) -> EuropeanGreeks:
    """Return analytic first-order and gamma Greeks for one contract.

    Omitting ``vega_scale``, ``rho_scale``, or ``theta_period`` raises
    ``TypeError``.
    """
    require_european(exercise_style)
    kind = parse_option_type(option_type)
    vega_choice = parse_vega_scale(vega_scale)
    rho_choice = parse_rho_scale(rho_scale)
    theta_choice = parse_theta_period(theta_period)
    spot_value = require_positive_number(spot, label="spot")
    strike_value = require_positive_number(strike, label="strike")
    vol = require_positive_number(volatility, label="volatility")
    rate = require_finite_number(risk_free_rate, label="risk_free_rate")
    dividend = require_finite_number(dividend_yield, label="dividend_yield")
    borrow = require_finite_number(borrow_cost, label="borrow_cost")
    multiplier = require_positive_number(contract_multiplier, label="contract_multiplier")
    tenor, recorded = resolve_time_to_expiry(
        valuation_date=valuation_date,
        expiry=expiry,
        day_count=day_count,
        calendar=calendar,
        time_to_expiry=time_to_expiry,
        expiry_supplied=expiry is not None,
        calendar_supplied=calendar is not UNSET,
    )
    recorded_day_count = recorded["day_count"]
    day_count_name = recorded_day_count if isinstance(recorded_day_count, str) else None
    raw = analytic_greeks(
        option_type=kind,
        spot=spot_value,
        strike=strike_value,
        volatility=vol,
        risk_free_rate=rate,
        dividend_yield=dividend,
        borrow_cost=borrow,
        time_to_expiry=tenor,
    )
    return EuropeanGreeks(
        delta=raw["delta"] * multiplier,
        gamma=raw["gamma"] * multiplier,
        vega=scale_vega(raw["vega"], vega_scale=vega_choice) * multiplier,
        rho=scale_rho(raw["rho"], rho_scale=rho_choice) * multiplier,
        theta=scale_theta(raw["theta"], theta_period=theta_choice, day_count=day_count_name)
        * multiplier,
        vega_scale=vega_choice,
        rho_scale=rho_choice,
        theta_period=theta_choice,
        contract_multiplier=multiplier,
    )


def analytic_greeks(
    *,
    option_type: str,
    spot: float,
    strike: float,
    volatility: float,
    risk_free_rate: float,
    dividend_yield: float,
    borrow_cost: float,
    time_to_expiry: float,
) -> dict[str, float]:
    """Return per-unit analytic Greeks with vega and rho per 1.00 and theta per year."""
    kind = parse_option_type(option_type)
    if time_to_expiry == 0.0:
        if kind == "call":
            if spot > strike:
                delta = 1.0
            elif spot < strike:
                delta = 0.0
            else:
                delta = 0.5
        elif spot < strike:
            delta = -1.0
        elif spot > strike:
            delta = 0.0
        else:
            delta = -0.5
        return {"delta": delta, "gamma": 0.0, "vega": 0.0, "rho": 0.0, "theta": 0.0}
    require_model_domain(
        volatility=volatility,
        risk_free_rate=risk_free_rate,
        dividend_yield=dividend_yield,
        borrow_cost=borrow_cost,
        time_to_expiry=time_to_expiry,
    )
    carry = cost_of_carry(
        risk_free_rate=risk_free_rate,
        dividend_yield=dividend_yield,
        borrow_cost=borrow_cost,
    )
    root_t = math.sqrt(time_to_expiry)
    d1 = (math.log(spot / strike) + (carry + 0.5 * volatility * volatility) * time_to_expiry) / (
        volatility * root_t
    )
    d2 = d1 - volatility * root_t
    prepaid = math.exp((carry - risk_free_rate) * time_to_expiry)
    discount = math.exp(-risk_free_rate * time_to_expiry)
    density = norm_pdf(d1)
    gamma = prepaid * density / (spot * volatility * root_t)
    vega = spot * prepaid * density * root_t
    if kind == "call":
        delta = prepaid * norm_cdf(d1)
        rho = strike * time_to_expiry * discount * norm_cdf(d2)
        theta = (
            -spot * prepaid * density * volatility / (2.0 * root_t)
            - (carry - risk_free_rate) * spot * prepaid * norm_cdf(d1)
            - risk_free_rate * strike * discount * norm_cdf(d2)
        )
    else:
        delta = prepaid * (norm_cdf(d1) - 1.0)
        rho = -strike * time_to_expiry * discount * norm_cdf(-d2)
        theta = (
            -spot * prepaid * density * volatility / (2.0 * root_t)
            + (carry - risk_free_rate) * spot * prepaid * norm_cdf(-d1)
            + risk_free_rate * strike * discount * norm_cdf(-d2)
        )
    return {"delta": delta, "gamma": gamma, "vega": vega, "rho": rho, "theta": theta}


def bump_and_reprice_greeks(
    *,
    option_type: str,
    exercise_style: str,
    spot: float,
    strike: float,
    volatility: float,
    risk_free_rate: float,
    dividend_yield: float,
    borrow_cost: float,
    contract_multiplier: float,
    vega_scale: Literal["1.00", "0.01"],
    rho_scale: Literal["1.00", "0.01"],
    theta_period: Literal["year", "calendar_day", "trading_day"],
    spot_bump: float,
    volatility_bump: float,
    rate_bump: float,
    time_bump: float,
    valuation_date: object | None = None,
    expiry: object | None = None,
    day_count: str | None = None,
    calendar: object = UNSET,
    time_to_expiry: float | None = None,
) -> EuropeanGreeks:
    """Return central-difference Greeks from bumped Black-Scholes-Merton prices.

    ``spot_bump``, ``volatility_bump``, ``rate_bump``, and ``time_bump`` are
    required. Theta uses a bump in time to expiry and flips the sign so the
    result is the calendar-time derivative.
    """
    require_european(exercise_style)
    kind = parse_option_type(option_type)
    vega_choice = parse_vega_scale(vega_scale)
    rho_choice = parse_rho_scale(rho_scale)
    theta_choice = parse_theta_period(theta_period)
    spot_value = require_positive_number(spot, label="spot")
    strike_value = require_positive_number(strike, label="strike")
    vol = require_positive_number(volatility, label="volatility")
    rate = require_finite_number(risk_free_rate, label="risk_free_rate")
    dividend = require_finite_number(dividend_yield, label="dividend_yield")
    borrow = require_finite_number(borrow_cost, label="borrow_cost")
    multiplier = require_positive_number(contract_multiplier, label="contract_multiplier")
    d_spot = require_positive_number(spot_bump, label="spot_bump")
    d_vol = require_positive_number(volatility_bump, label="volatility_bump")
    d_rate = require_positive_number(rate_bump, label="rate_bump")
    d_time = require_positive_number(time_bump, label="time_bump")
    tenor, recorded = resolve_time_to_expiry(
        valuation_date=valuation_date,
        expiry=expiry,
        day_count=day_count,
        calendar=calendar,
        time_to_expiry=time_to_expiry,
        expiry_supplied=expiry is not None,
        calendar_supplied=calendar is not UNSET,
    )
    recorded_day_count = recorded["day_count"]
    day_count_name = recorded_day_count if isinstance(recorded_day_count, str) else None
    if tenor <= d_time:
        raise ValueError("time_bump must be smaller than time_to_expiry")
    if vol <= d_vol:
        raise ValueError("volatility_bump must be smaller than volatility")
    if spot_value <= d_spot:
        raise ValueError("spot_bump must be smaller than spot")

    def price(*, spot: float, volatility: float, rate: float, tenor: float) -> float:
        return model_price(
            option_type=kind,
            spot=spot,
            strike=strike_value,
            volatility=volatility,
            risk_free_rate=rate,
            dividend_yield=dividend,
            borrow_cost=borrow,
            time_to_expiry=tenor,
        )

    up_spot = price(spot=spot_value + d_spot, volatility=vol, rate=rate, tenor=tenor)
    down_spot = price(spot=spot_value - d_spot, volatility=vol, rate=rate, tenor=tenor)
    mid = price(spot=spot_value, volatility=vol, rate=rate, tenor=tenor)
    delta = (up_spot - down_spot) / (2.0 * d_spot)
    gamma = (up_spot - 2.0 * mid + down_spot) / (d_spot * d_spot)
    vega_abs = (
        price(spot=spot_value, volatility=vol + d_vol, rate=rate, tenor=tenor)
        - price(spot=spot_value, volatility=vol - d_vol, rate=rate, tenor=tenor)
    ) / (2.0 * d_vol)
    rho_abs = (
        price(spot=spot_value, volatility=vol, rate=rate + d_rate, tenor=tenor)
        - price(spot=spot_value, volatility=vol, rate=rate - d_rate, tenor=tenor)
    ) / (2.0 * d_rate)
    theta_year = -(
        price(spot=spot_value, volatility=vol, rate=rate, tenor=tenor + d_time)
        - price(spot=spot_value, volatility=vol, rate=rate, tenor=tenor - d_time)
    ) / (2.0 * d_time)
    return EuropeanGreeks(
        delta=delta * multiplier,
        gamma=gamma * multiplier,
        vega=scale_vega(vega_abs, vega_scale=vega_choice) * multiplier,
        rho=scale_rho(rho_abs, rho_scale=rho_choice) * multiplier,
        theta=scale_theta(theta_year, theta_period=theta_choice, day_count=day_count_name)
        * multiplier,
        vega_scale=vega_choice,
        rho_scale=rho_choice,
        theta_period=theta_choice,
        contract_multiplier=multiplier,
    )


def greeks_spec(
    *,
    vega_scale: Literal["1.00", "0.01"],
    rho_scale: Literal["1.00", "0.01"],
    theta_period: Literal["year", "calendar_day", "trading_day"],
) -> TableSpec:
    """Return the Greeks output contract for the selected units."""
    return TableSpec(
        name="european_greeks",
        columns=(
            ColumnSpec("option_type", "string", False, Unit.LABEL),
            ColumnSpec("exercise_style", "string", False, Unit.LABEL),
            ColumnSpec("delta", "float64", False, Unit.DELTA),
            ColumnSpec("gamma", "float64", False, Unit.GAMMA),
            ColumnSpec("vega", "float64", False, vega_unit(vega_scale)),
            ColumnSpec("rho", "float64", False, rho_unit(rho_scale)),
            ColumnSpec("theta", "float64", False, theta_unit(theta_period)),
            ColumnSpec("time_to_expiry", "float64", False, Unit.YEAR_FRACTION),
            ColumnSpec("contract_multiplier", "float64", False, Unit.CONTRACT_MULTIPLIER),
            ColumnSpec("vega_scale", "string", False, Unit.LABEL),
            ColumnSpec("rho_scale", "string", False, Unit.LABEL),
            ColumnSpec("theta_period", "string", False, Unit.LABEL),
        ),
        index_unique=True,
        index_name="identifier",
    )


def greeks_option_contracts(
    contracts: pd.DataFrame,
    market: pd.DataFrame | None = None,
    *,
    valuation_date: object,
    risk_free_rate: float,
    dividend_yield: float,
    borrow_cost: float,
    day_count: str,
    calendar: str | None,
    vega_scale: Literal["1.00", "0.01"],
    rho_scale: Literal["1.00", "0.01"],
    theta_period: Literal["year", "calendar_day", "trading_day"],
    timestamp: object,
    parameters: Mapping[str, Any],
    as_of: object,
    input_hashes: Mapping[str, str] | None = None,
    on_missing: str = "raise",
) -> pd.DataFrame:
    """Return analytic Greeks for an option-contract table."""
    policy = require_derivatives_on_missing(on_missing)
    require_as_of_on_or_after_valuation(as_of=as_of, valuation_date=valuation_date)
    vega_choice = parse_vega_scale(vega_scale)
    rho_choice = parse_rho_scale(rho_scale)
    theta_choice = parse_theta_period(theta_period)
    divisor = theta_day_divisor(theta_period=theta_choice, day_count=day_count)
    rate = require_finite_number(risk_free_rate, label="risk_free_rate")
    dividend = require_finite_number(dividend_yield, label="dividend_yield")
    borrow = require_finite_number(borrow_cost, label="borrow_cost")
    canonical = canonicalize_contracts(contracts)
    frozen = OPTION_CONTRACTS_SPEC.validate(canonical, on_missing=policy)
    identifiers = [str(label) for label in frozen.index]
    spots = frozen["spot"]
    vols = frozen["volatility"]
    market_hash = None
    if market is not None:
        aligned_market = align_market_table(market, identifiers, on_missing=policy)
        spots = aligned_market["spot"]
        vols = aligned_market["volatility"]
        market_hash = hash_table(aligned_market)
    hashes = library_input_hashes(
        input_hashes, contracts_hash=hash_table(frozen), market_hash=market_hash
    )
    rows: list[dict[str, object]] = []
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
        spot = require_numeric_cell(spots.loc[identifier], label="spot", on_missing=policy)
        strike = require_numeric_cell(
            frozen.at[identifier, "strike"], label="strike", on_missing=policy
        )
        vol = require_numeric_cell(vols.loc[identifier], label="volatility", on_missing=policy)
        multiplier = require_numeric_cell(
            frozen.at[identifier, "contract_multiplier"],
            label="contract_multiplier",
            on_missing=policy,
        )
        require_positive_number(spot, label="spot")
        require_positive_number(strike, label="strike")
        require_positive_number(vol, label="volatility")
        require_positive_number(multiplier, label="contract_multiplier")
        raw = analytic_greeks(
            option_type=kind,
            spot=spot,
            strike=strike,
            volatility=vol,
            risk_free_rate=rate,
            dividend_yield=dividend,
            borrow_cost=borrow,
            time_to_expiry=tenor,
        )
        greeks = {
            "delta": raw["delta"] * multiplier,
            "gamma": raw["gamma"] * multiplier,
            "vega": scale_vega(raw["vega"], vega_scale=vega_choice) * multiplier,
            "rho": scale_rho(raw["rho"], rho_scale=rho_choice) * multiplier,
            "theta": scale_theta(raw["theta"], theta_period=theta_choice, day_count=day_count)
            * multiplier,
        }
        rows.append(
            {
                "option_type": kind,
                "exercise_style": "european",
                **greeks,
                "time_to_expiry": tenor,
                "contract_multiplier": multiplier,
                "vega_scale": vega_choice,
                "rho_scale": rho_choice,
                "theta_period": theta_choice,
            }
        )
    spec = greeks_spec(vega_scale=vega_choice, rho_scale=rho_choice, theta_period=theta_choice)
    output = pd.DataFrame(rows, index=pd.Index(identifiers, name="identifier"))
    units: dict[str, str] = {}
    for column in spec.columns:
        unit = column.unit
        units[column.name] = unit.value if isinstance(unit, Unit) else str(unit)
    stamp_units(output, units)
    validated = spec.validate(output, on_missing=policy)
    stamp_units(validated, units)
    recorded_params = require_parameters(
        parameters,
        extra={
            "risk_free_rate": rate,
            "dividend_yield": dividend,
            "borrow_cost": borrow,
            "cost_of_carry": "b = r - q - borrow_cost",
            "day_count": day_count,
            "calendar": calendar,
            "valuation_date": iso_date(valuation_date, label="valuation_date"),
            "vega_scale": vega_choice,
            "rho_scale": rho_choice,
            "theta_period": theta_choice,
            "delta_unit": "delta_per_underlying",
            "gamma_unit": "gamma_per_underlying",
            "vega_unit": vega_unit(vega_choice),
            "rho_unit": rho_unit(rho_choice),
            "theta_unit": theta_unit(theta_choice),
            "theta_day_divisor": divisor,
        },
    )
    if "conventions" not in recorded_params:
        recorded_params["conventions"] = CONVENTIONS
    hashes["parameters"] = hash_mapping(
        {key: recorded_params[key] for key in sorted(recorded_params)}
    )
    return attach_output_record(
        validated,
        timestamp=timestamp,
        parameters=recorded_params,
        input_hashes=hashes,
        as_of=as_of,
        on_missing=policy,
    )
