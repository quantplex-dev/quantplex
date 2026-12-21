"""Implied volatility with explicit failure modes.

The solver is safeguarded Newton with a Brent fallback. A price outside
the no-arbitrage bounds, a near-zero vega, and non-convergence are
reported as ``ImpliedVolatilityError`` statuses. The solver never returns
NaN in silence.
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
    attach_output_record,
    cost_of_carry,
    hash_mapping,
    parse_option_type,
    require_european,
    require_finite_number,
    require_numeric_cell,
    require_parameters,
    require_positive_number,
    resolve_time_to_expiry,
    stamp_units,
)
from quantplex.risk.derivatives.bsm import model_price
from quantplex.risk.derivatives.contracts import OPTION_IV_SPEC, canonicalize_contracts
from quantplex.risk.derivatives.errors import ImpliedVolatilityError
from quantplex.risk.derivatives.greeks import analytic_greeks
from quantplex.risk.schema.provenance import hash_table
from quantplex.risk.schema.tables import ColumnSpec, TableSpec, Unit, check_on_missing

_VOL_MIN = 1e-8
_VOL_MAX = 5.0
_PRICE_TOL = 1e-12
_VEGA_TOL = 1e-12
_MAX_NEWTON = 50
_MAX_BRENT = 100

IV_SPEC = TableSpec(
    name="implied_volatility",
    columns=(
        ColumnSpec("option_type", "string", False, Unit.LABEL),
        ColumnSpec("exercise_style", "string", False, Unit.LABEL),
        ColumnSpec("implied_volatility", "float64", True, Unit.IMPLIED_VOLATILITY),
        ColumnSpec("iv_status", "string", False, Unit.STATUS),
        ColumnSpec("time_to_expiry", "float64", False, Unit.YEAR_FRACTION),
    ),
    index_unique=True,
    index_name="identifier",
)


@dataclass(frozen=True)
class ImpliedVolatilityResult:
    """Implied volatility and the solver status."""

    implied_volatility: float | None
    status: Literal["ok", "price_outside_bounds", "near_zero_vega", "non_convergence"]
    iterations: int


def implied_volatility(
    *,
    option_type: str,
    exercise_style: str,
    spot: float,
    strike: float,
    market_price: float,
    risk_free_rate: float,
    dividend_yield: float,
    borrow_cost: float,
    contract_multiplier: float,
    on_failure: str = "raise",
    valuation_date: object | None = None,
    expiry: object | None = None,
    day_count: str | None = None,
    calendar: object = UNSET,
    time_to_expiry: float | None = None,
) -> ImpliedVolatilityResult:
    """Return the Black-Scholes-Merton implied volatility of one contract.

    ``market_price`` is the contract price, including ``contract_multiplier``.
    ``on_failure='raise'`` raises :class:`ImpliedVolatilityError`.
    ``on_failure='record'`` returns the status and ``implied_volatility=None``.
    """
    require_european(exercise_style)
    kind = parse_option_type(option_type)
    policy = _failure_policy(on_failure)
    spot_value = require_positive_number(spot, label="spot")
    strike_value = require_positive_number(strike, label="strike")
    multiplier = require_positive_number(contract_multiplier, label="contract_multiplier")
    price = require_finite_number(market_price, label="market_price")
    rate = require_finite_number(risk_free_rate, label="risk_free_rate")
    dividend = require_finite_number(dividend_yield, label="dividend_yield")
    borrow = require_finite_number(borrow_cost, label="borrow_cost")
    tenor, _recorded = resolve_time_to_expiry(
        valuation_date=valuation_date,
        expiry=expiry,
        day_count=day_count,
        calendar=calendar,
        time_to_expiry=time_to_expiry,
        expiry_supplied=expiry is not None,
        calendar_supplied=calendar is not UNSET,
    )
    unit_price = price / multiplier
    result = solve_implied_volatility(
        option_type=kind,
        spot=spot_value,
        strike=strike_value,
        market_price=unit_price,
        risk_free_rate=rate,
        dividend_yield=dividend,
        borrow_cost=borrow,
        time_to_expiry=tenor,
    )
    if result.status != "ok" and policy == "raise":
        raise ImpliedVolatilityError(result.status, f"implied volatility failed: {result.status}")
    return result


def solve_implied_volatility(
    *,
    option_type: str,
    spot: float,
    strike: float,
    market_price: float,
    risk_free_rate: float,
    dividend_yield: float,
    borrow_cost: float,
    time_to_expiry: float,
) -> ImpliedVolatilityResult:
    """Solve for volatility. ``market_price`` is per unit of the underlying."""
    kind = parse_option_type(option_type)
    if time_to_expiry <= 0.0:
        return ImpliedVolatilityResult(None, "near_zero_vega", 0)
    lower, upper = _no_arbitrage_bounds(
        option_type=kind,
        spot=spot,
        strike=strike,
        risk_free_rate=risk_free_rate,
        dividend_yield=dividend_yield,
        borrow_cost=borrow_cost,
        time_to_expiry=time_to_expiry,
    )
    if market_price < lower - _PRICE_TOL or market_price > upper + _PRICE_TOL:
        return ImpliedVolatilityResult(None, "price_outside_bounds", 0)
    if market_price <= lower + _PRICE_TOL or market_price >= upper - _PRICE_TOL:
        return ImpliedVolatilityResult(None, "near_zero_vega", 0)

    def objective(vol: float) -> float:
        return (
            model_price(
                option_type=kind,
                spot=spot,
                strike=strike,
                volatility=vol,
                risk_free_rate=risk_free_rate,
                dividend_yield=dividend_yield,
                borrow_cost=borrow_cost,
                time_to_expiry=time_to_expiry,
            )
            - market_price
        )

    guess = min(max(math.sqrt(2.0 * math.pi / time_to_expiry) * market_price / spot, 0.05), 1.0)
    newton = _newton(
        objective,
        guess=guess,
        option_type=kind,
        spot=spot,
        strike=strike,
        risk_free_rate=risk_free_rate,
        dividend_yield=dividend_yield,
        borrow_cost=borrow_cost,
        time_to_expiry=time_to_expiry,
    )
    if newton is not None:
        vol, iterations = newton
        vega = analytic_greeks(
            option_type=kind,
            spot=spot,
            strike=strike,
            volatility=vol,
            risk_free_rate=risk_free_rate,
            dividend_yield=dividend_yield,
            borrow_cost=borrow_cost,
            time_to_expiry=time_to_expiry,
        )["vega"]
        if abs(vega) < _VEGA_TOL:
            return ImpliedVolatilityResult(None, "near_zero_vega", iterations)
        return ImpliedVolatilityResult(vol, "ok", iterations)
    brent = _brent(objective, low=_VOL_MIN, high=_VOL_MAX)
    if brent is None:
        vega_mid = analytic_greeks(
            option_type=kind,
            spot=spot,
            strike=strike,
            volatility=0.2,
            risk_free_rate=risk_free_rate,
            dividend_yield=dividend_yield,
            borrow_cost=borrow_cost,
            time_to_expiry=time_to_expiry,
        )["vega"]
        if abs(vega_mid) < _VEGA_TOL:
            return ImpliedVolatilityResult(None, "near_zero_vega", _MAX_NEWTON)
        return ImpliedVolatilityResult(None, "non_convergence", _MAX_NEWTON + _MAX_BRENT)
    vol, iterations = brent
    vega = analytic_greeks(
        option_type=kind,
        spot=spot,
        strike=strike,
        volatility=vol,
        risk_free_rate=risk_free_rate,
        dividend_yield=dividend_yield,
        borrow_cost=borrow_cost,
        time_to_expiry=time_to_expiry,
    )["vega"]
    if abs(vega) < _VEGA_TOL:
        return ImpliedVolatilityResult(None, "near_zero_vega", iterations)
    return ImpliedVolatilityResult(vol, "ok", _MAX_NEWTON + iterations)


def implied_volatility_option_contracts(
    contracts: pd.DataFrame,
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
    on_failure: str = "raise",
    input_hashes: Mapping[str, str] | None = None,
    on_missing: str = "raise",
) -> pd.DataFrame:
    """Return implied volatilities for an option-contract table."""
    policy = check_on_missing(on_missing)
    failure = _failure_policy(on_failure)
    rate = require_finite_number(risk_free_rate, label="risk_free_rate")
    dividend = require_finite_number(dividend_yield, label="dividend_yield")
    borrow = require_finite_number(borrow_cost, label="borrow_cost")
    canonical = canonicalize_contracts(contracts)
    frozen = OPTION_IV_SPEC.validate(canonical, on_missing=policy)
    identifiers = [str(label) for label in frozen.index]
    hashes = dict(input_hashes or {})
    hashes.setdefault("contracts", hash_table(frozen))
    rows: list[dict[str, object]] = []
    for identifier in identifiers:
        require_european(frozen.at[identifier, "exercise_style"])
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
        spot = require_numeric_cell(frozen.at[identifier, "spot"], label="spot", on_missing=policy)
        strike = require_numeric_cell(
            frozen.at[identifier, "strike"], label="strike", on_missing=policy
        )
        price = require_numeric_cell(
            frozen.at[identifier, "market_price"], label="market_price", on_missing=policy
        )
        multiplier = require_numeric_cell(
            frozen.at[identifier, "contract_multiplier"],
            label="contract_multiplier",
            on_missing=policy,
        )
        if any(math.isnan(value) for value in (spot, strike, price, multiplier)):
            rows.append(
                {
                    "option_type": kind,
                    "exercise_style": "european",
                    "implied_volatility": float("nan"),
                    "iv_status": "missing",
                    "time_to_expiry": recorded["time_to_expiry"],
                }
            )
            continue
        require_positive_number(spot, label="spot")
        require_positive_number(strike, label="strike")
        require_positive_number(multiplier, label="contract_multiplier")
        result = solve_implied_volatility(
            option_type=kind,
            spot=spot,
            strike=strike,
            market_price=price / multiplier,
            risk_free_rate=rate,
            dividend_yield=dividend,
            borrow_cost=borrow,
            time_to_expiry=tenor,
        )
        if result.status != "ok" and failure == "raise":
            raise ImpliedVolatilityError(
                result.status,
                f"implied volatility failed for {identifier}: {result.status}",
            )
        rows.append(
            {
                "option_type": kind,
                "exercise_style": "european",
                "implied_volatility": (
                    float("nan") if result.implied_volatility is None else result.implied_volatility
                ),
                "iv_status": result.status,
                "time_to_expiry": recorded["time_to_expiry"],
            }
        )
    output = pd.DataFrame(rows, index=pd.Index(identifiers, name="identifier"))
    units = {column.name: str(column.unit) for column in IV_SPEC.columns}
    stamp_units(output, units)
    validated = IV_SPEC.validate(output, on_missing="propagate")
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
            "valuation_date": str(valuation_date),
            "on_failure": failure,
            "iv_solver": "safeguarded_newton_brent",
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


def _failure_policy(value: object) -> Literal["raise", "record"]:
    if not isinstance(value, str):
        raise TypeError("on_failure must be 'raise' or 'record'")
    if value not in {"raise", "record"}:
        raise ValueError("on_failure must be 'raise' or 'record'")
    if value == "record":
        return "record"
    return "raise"


def _no_arbitrage_bounds(
    *,
    option_type: str,
    spot: float,
    strike: float,
    risk_free_rate: float,
    dividend_yield: float,
    borrow_cost: float,
    time_to_expiry: float,
) -> tuple[float, float]:
    carry = cost_of_carry(
        risk_free_rate=risk_free_rate,
        dividend_yield=dividend_yield,
        borrow_cost=borrow_cost,
    )
    discounted_spot = spot * math.exp((carry - risk_free_rate) * time_to_expiry)
    discounted_strike = strike * math.exp(-risk_free_rate * time_to_expiry)
    if option_type == "call":
        lower = max(discounted_spot - discounted_strike, 0.0)
        upper = discounted_spot
        return lower, upper
    lower = max(discounted_strike - discounted_spot, 0.0)
    upper = discounted_strike
    return lower, upper


def _newton(
    objective: Any,
    *,
    guess: float,
    option_type: str,
    spot: float,
    strike: float,
    risk_free_rate: float,
    dividend_yield: float,
    borrow_cost: float,
    time_to_expiry: float,
) -> tuple[float, int] | None:
    vol = min(max(guess, _VOL_MIN), _VOL_MAX)
    for iteration in range(1, _MAX_NEWTON + 1):
        diff = float(objective(vol))
        if abs(diff) <= _PRICE_TOL:
            return vol, iteration
        vega = analytic_greeks(
            option_type=option_type,
            spot=spot,
            strike=strike,
            volatility=vol,
            risk_free_rate=risk_free_rate,
            dividend_yield=dividend_yield,
            borrow_cost=borrow_cost,
            time_to_expiry=time_to_expiry,
        )["vega"]
        if abs(vega) < _VEGA_TOL:
            return None
        candidate = vol - diff / vega
        if candidate <= _VOL_MIN or candidate >= _VOL_MAX or not math.isfinite(candidate):
            candidate = 0.5 * (vol + (_VOL_MIN if candidate <= _VOL_MIN else _VOL_MAX))
        vol = candidate
    return None


def _brent(objective: Any, *, low: float, high: float) -> tuple[float, int] | None:
    fa = float(objective(low))
    fb = float(objective(high))
    if fa == 0.0:
        return low, 1
    if fb == 0.0:
        return high, 1
    if fa * fb > 0.0:
        return None
    a, b = low, high
    c, fc = a, fa
    d = e = b - a
    for iteration in range(1, _MAX_BRENT + 1):
        if fb * fc > 0.0:
            c, fc = a, fa
            d = e = b - a
        if abs(fc) < abs(fb):
            a, b, c = b, c, b
            fa, fb, fc = fb, fc, fb
        tol = 2.0 * 1e-15 * abs(b) + 0.5 * _PRICE_TOL
        mid = 0.5 * (c - b)
        if abs(mid) <= tol or fb == 0.0:
            return b, iteration
        if abs(e) >= tol and abs(fa) > abs(fb):
            s = fb / fa
            if a == c:
                p = 2.0 * mid * s
                q = 1.0 - s
            else:
                q = fa / fc
                r = fb / fc
                p = s * (2.0 * mid * q * (q - r) - (b - a) * (r - 1.0))
                q = (q - 1.0) * (r - 1.0) * (s - 1.0)
            if p > 0.0:
                q = -q
            p = abs(p)
            min1 = 3.0 * mid * q - abs(tol * q)
            min2 = abs(e * q)
            if 2.0 * p < (min1 if min1 < min2 else min2):
                e = d
                d = p / q
            else:
                d = mid
                e = mid
        else:
            d = mid
            e = mid
        a, fa = b, fb
        if abs(d) > tol:
            b += d
        else:
            b += tol if mid > 0.0 else -tol
        fb = float(objective(b))
    return None
