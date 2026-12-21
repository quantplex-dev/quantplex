"""European Black-Scholes-Merton prices.

The cost of carry is ``b = r - q - borrow_cost``. ``r`` is a flat
continuously compounded risk-free rate. ``q`` is a continuous dividend
yield. Discrete dividends and a rate curve are outside this module.

The returned price is the model price for one unit of the underlying,
multiplied by ``contract_multiplier``.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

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
    parse_option_type,
    require_as_of_on_or_after_valuation,
    require_derivatives_on_missing,
    require_european,
    require_finite_number,
    require_model_domain,
    require_numeric_cell,
    require_parameters,
    require_positive_number,
    resolve_time_to_expiry,
    stamp_units,
)
from quantplex.risk.derivatives.contracts import OPTION_CONTRACTS_SPEC, canonicalize_contracts
from quantplex.risk.schema.provenance import hash_table
from quantplex.risk.schema.tables import ColumnSpec, TableSpec, Unit

PRICE_SPEC = TableSpec(
    name="european_prices",
    columns=(
        ColumnSpec("option_type", "string", False, Unit.LABEL),
        ColumnSpec("exercise_style", "string", False, Unit.LABEL),
        ColumnSpec("time_to_expiry", "float64", False, Unit.YEAR_FRACTION),
        ColumnSpec("model_price", "float64", False, Unit.CURRENCY_AMOUNT),
        ColumnSpec("price", "float64", False, Unit.CURRENCY_AMOUNT),
        ColumnSpec("contract_multiplier", "float64", False, Unit.CONTRACT_MULTIPLIER),
    ),
    index_unique=True,
    index_name="identifier",
)


def european_price(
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
    valuation_date: object | None = None,
    expiry: object | None = None,
    day_count: str | None = None,
    calendar: object = UNSET,
    time_to_expiry: float | None = None,
) -> float:
    """Return the European Black-Scholes-Merton price of one contract.

    Every market input is keyword-only. ``valuation_date``, ``expiry``,
    ``day_count``, and ``calendar`` are required together, or
    ``time_to_expiry`` is required on its own. The clock is never read.

    Parameters
    ----------
    option_type :
        ``call`` or ``put``.
    exercise_style :
        ``european``. Any other style raises ``NotImplementedError``.
    spot :
        Underlying price. Must be positive.
    strike :
        Strike. Must be positive.
    volatility :
        Black volatility as a decimal. Must be positive. ``sigma = 0`` is
        rejected on purpose; use ``time_to_expiry = 0`` for intrinsic value.
    risk_free_rate :
        Flat continuously compounded rate.
    dividend_yield :
        Continuous dividend yield.
    borrow_cost :
        Continuous borrow cost, folded into ``b = r - q - borrow_cost``.
    contract_multiplier :
        Multiplier applied to the per-unit model price.
    valuation_date :
        Valuation date. Required with ``expiry`` and ``day_count``.
    expiry :
        Expiry date.
    day_count :
        Day-count basis passed to ``quantplex.dates.year_fraction``.
    calendar :
        Calendar passed to ``year_fraction``. Required with dates; pass
        ``None`` when the day count does not use a calendar.
    time_to_expiry :
        Year fraction. Mutually exclusive with the date inputs.
    """
    require_european(exercise_style)
    kind = parse_option_type(option_type)
    spot_value = require_positive_number(spot, label="spot")
    strike_value = require_positive_number(strike, label="strike")
    vol = require_positive_number(volatility, label="volatility")
    rate = require_finite_number(risk_free_rate, label="risk_free_rate")
    dividend = require_finite_number(dividend_yield, label="dividend_yield")
    borrow = require_finite_number(borrow_cost, label="borrow_cost")
    multiplier = require_positive_number(contract_multiplier, label="contract_multiplier")
    tenor, _recorded = resolve_time_to_expiry(
        valuation_date=valuation_date,
        expiry=expiry,
        day_count=day_count,
        calendar=calendar,
        time_to_expiry=time_to_expiry,
        expiry_supplied=expiry is not None,
        calendar_supplied=calendar is not UNSET,
    )
    model = model_price(
        option_type=kind,
        spot=spot_value,
        strike=strike_value,
        volatility=vol,
        risk_free_rate=rate,
        dividend_yield=dividend,
        borrow_cost=borrow,
        time_to_expiry=tenor,
    )
    return model * multiplier


def model_price(
    *,
    option_type: str,
    spot: float,
    strike: float,
    volatility: float,
    risk_free_rate: float,
    dividend_yield: float,
    borrow_cost: float,
    time_to_expiry: float,
    clamp: bool = True,
) -> float:
    """Return the undiscounted-multiplier Black-Scholes-Merton price."""
    kind = parse_option_type(option_type)
    if time_to_expiry == 0.0:
        if kind == "call":
            return max(spot - strike, 0.0)
        return max(strike - spot, 0.0)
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
    discounted_spot = spot * math.exp((carry - risk_free_rate) * time_to_expiry)
    discounted_strike = strike * math.exp(-risk_free_rate * time_to_expiry)
    if kind == "call":
        price = discounted_spot * norm_cdf(d1) - discounted_strike * norm_cdf(d2)
        lower = max(discounted_spot - discounted_strike, 0.0)
    else:
        price = discounted_strike * norm_cdf(-d2) - discounted_spot * norm_cdf(-d1)
        lower = max(discounted_strike - discounted_spot, 0.0)
    if clamp:
        return max(price, lower)
    return price


def price_option_contracts(
    contracts: pd.DataFrame,
    market: pd.DataFrame | None = None,
    *,
    valuation_date: object,
    risk_free_rate: float,
    dividend_yield: float,
    borrow_cost: float,
    day_count: str,
    calendar: str | None,
    timestamp: object,
    parameters: Mapping[str, Any],
    as_of: object,
    input_hashes: Mapping[str, str] | None = None,
    on_missing: str = "raise",
) -> pd.DataFrame:
    """Price an option-contract table and return a frozen output table.

    Rows align by identifier. ``market``, when supplied, must carry the same
    identifier labels and overwrites ``spot`` and ``volatility`` after that
    alignment. A non-European ``exercise_style`` raises ``NotImplementedError``.
    """
    policy = require_derivatives_on_missing(on_missing)
    require_as_of_on_or_after_valuation(as_of=as_of, valuation_date=valuation_date)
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
        style = frozen.at[identifier, "exercise_style"]
        require_european(style)
        kind = parse_option_type(frozen.at[identifier, "option_type"])
        tenor, recorded = resolve_time_to_expiry(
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
        model = model_price(
            option_type=kind,
            spot=spot,
            strike=strike,
            volatility=vol,
            risk_free_rate=rate,
            dividend_yield=dividend,
            borrow_cost=borrow,
            time_to_expiry=tenor,
        )
        price = model * multiplier
        rows.append(
            {
                "option_type": kind,
                "exercise_style": "european",
                "time_to_expiry": recorded["time_to_expiry"],
                "model_price": model,
                "price": price,
                "contract_multiplier": multiplier,
            }
        )
    output = pd.DataFrame(rows, index=pd.Index(identifiers, name="identifier"))
    units = {column.name: str(column.unit) for column in PRICE_SPEC.columns}
    stamp_units(output, units)
    validated = PRICE_SPEC.validate(output, on_missing=policy)
    stamp_units(validated, units)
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
            "valuation_date": iso_date(valuation_date, label="valuation_date"),
            "price_unit": "currency_amount_per_contract",
        },
    )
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
