"""Implied volatility with explicit failure modes.

The solver is safeguarded Newton with a Brent fallback. The upper
volatility bracket expands until ``sigma * sqrt(T)`` reaches 40, or until
the root is bracketed. Convergence requires both a price residual and a
volatility-space residual. A price outside the no-arbitrage bounds, a
near-zero vega, and non-convergence are reported as
``ImpliedVolatilityError`` statuses. The solver never returns NaN in
silence.
"""

from __future__ import annotations

import math
import sys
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
    iso_date,
    library_input_hashes,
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
from quantplex.risk.derivatives.bsm import model_price
from quantplex.risk.derivatives.contracts import OPTION_IV_SPEC, canonicalize_contracts
from quantplex.risk.derivatives.errors import DerivativesError, ImpliedVolatilityError
from quantplex.risk.derivatives.greeks import analytic_greeks
from quantplex.risk.schema.provenance import hash_table
from quantplex.risk.schema.tables import ColumnSpec, TableSpec, Unit

_VOL_MIN = 1e-8
_TOTAL_VOL_CEILING = 40.0
_PRICE_TOL = 1e-14
_SIGMA_REL_TOL = 1e-10
_SIGMA_FLOOR = 1e-4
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
    result = _solve_implied_volatility(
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


def _solve_implied_volatility(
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
    spot = require_positive_number(spot, label="spot")
    strike = require_positive_number(strike, label="strike")
    market_price = require_finite_number(market_price, label="market_price")
    risk_free_rate = require_finite_number(risk_free_rate, label="risk_free_rate")
    dividend_yield = require_finite_number(dividend_yield, label="dividend_yield")
    borrow_cost = require_finite_number(borrow_cost, label="borrow_cost")
    time_to_expiry = require_finite_number(time_to_expiry, label="time_to_expiry")
    if time_to_expiry <= 0.0:
        return ImpliedVolatilityResult(None, "near_zero_vega", 0)
    vol_max = _vol_max(time_to_expiry)
    if vol_max <= _VOL_MIN:
        raise DerivativesError(
            "time_to_expiry is too large for the implied-volatility volatility bracket"
        )
    require_model_domain(
        volatility=min(vol_max, 1.0),
        risk_free_rate=risk_free_rate,
        dividend_yield=dividend_yield,
        borrow_cost=borrow_cost,
        time_to_expiry=time_to_expiry,
    )
    spot_norm = 1.0
    strike_norm = require_finite_number(strike / spot, label="strike_norm")
    price_norm = require_finite_number(market_price / spot, label="price_norm")
    price_tol = _price_tol(price_norm)
    lower, upper = _no_arbitrage_bounds(
        option_type=kind,
        spot=spot_norm,
        strike=strike_norm,
        risk_free_rate=risk_free_rate,
        dividend_yield=dividend_yield,
        borrow_cost=borrow_cost,
        time_to_expiry=time_to_expiry,
    )
    if price_norm < lower - price_tol or price_norm > upper + price_tol:
        return ImpliedVolatilityResult(None, "price_outside_bounds", 0)
    if price_norm <= lower + price_tol or price_norm >= upper - price_tol:
        return ImpliedVolatilityResult(None, "near_zero_vega", 0)

    def objective(vol: float) -> float:
        return (
            model_price(
                option_type=kind,
                spot=spot_norm,
                strike=strike_norm,
                volatility=vol,
                risk_free_rate=risk_free_rate,
                dividend_yield=dividend_yield,
                borrow_cost=borrow_cost,
                time_to_expiry=time_to_expiry,
                clamp=False,
            )
            - price_norm
        )

    guess = min(max(math.sqrt(2.0 * math.pi / time_to_expiry) * price_norm, 0.05), 1.0)
    newton = _newton(
        objective,
        guess=guess,
        option_type=kind,
        spot=spot_norm,
        strike=strike_norm,
        risk_free_rate=risk_free_rate,
        dividend_yield=dividend_yield,
        borrow_cost=borrow_cost,
        time_to_expiry=time_to_expiry,
        vol_max=vol_max,
        price_tol=price_tol,
    )
    solved: tuple[float, int] | None = newton
    iterations_offset = 0
    if solved is None:
        high = _expand_upper_bracket(objective, vol_max=vol_max)
        if high is None:
            return ImpliedVolatilityResult(None, "non_convergence", _MAX_NEWTON)
        solved = _brent(
            objective,
            low=_VOL_MIN,
            high=high,
            price_tol=price_tol,
            option_type=kind,
            spot=spot_norm,
            strike=strike_norm,
            risk_free_rate=risk_free_rate,
            dividend_yield=dividend_yield,
            borrow_cost=borrow_cost,
            time_to_expiry=time_to_expiry,
        )
        iterations_offset = _MAX_NEWTON
        if solved is None:
            return ImpliedVolatilityResult(None, "non_convergence", _MAX_NEWTON + _MAX_BRENT)
    vol, iterations = solved
    resolved = _sigma_resolved(
        vol,
        option_type=kind,
        spot=spot_norm,
        strike=strike_norm,
        market_price=price_norm,
        risk_free_rate=risk_free_rate,
        dividend_yield=dividend_yield,
        borrow_cost=borrow_cost,
        time_to_expiry=time_to_expiry,
        price_tol=price_tol,
    )
    if _vega_unresolved(
        vol,
        option_type=kind,
        spot=spot_norm,
        strike=strike_norm,
        risk_free_rate=risk_free_rate,
        dividend_yield=dividend_yield,
        borrow_cost=borrow_cost,
        time_to_expiry=time_to_expiry,
        price_tol=price_tol,
    ):
        return ImpliedVolatilityResult(None, "near_zero_vega", iterations_offset + iterations)
    if not resolved:
        return ImpliedVolatilityResult(None, "non_convergence", iterations_offset + iterations)
    return ImpliedVolatilityResult(vol, "ok", iterations_offset + iterations)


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
    policy = require_derivatives_on_missing(on_missing)
    require_as_of_on_or_after_valuation(as_of=as_of, valuation_date=valuation_date)
    failure = _failure_policy(on_failure)
    rate = require_finite_number(risk_free_rate, label="risk_free_rate")
    dividend = require_finite_number(dividend_yield, label="dividend_yield")
    borrow = require_finite_number(borrow_cost, label="borrow_cost")
    canonical = canonicalize_contracts(contracts)
    frozen = OPTION_IV_SPEC.validate(canonical, on_missing=policy)
    identifiers = [str(label) for label in frozen.index]
    hashes = library_input_hashes(input_hashes, contracts_hash=hash_table(frozen))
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
        require_positive_number(spot, label="spot")
        require_positive_number(strike, label="strike")
        require_positive_number(multiplier, label="contract_multiplier")
        result = _solve_implied_volatility(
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
            "valuation_date": iso_date(valuation_date, label="valuation_date"),
            "on_failure": failure,
            "iv_solver": "safeguarded_newton_brent",
            "iv_price_tol": _PRICE_TOL,
            "iv_sigma_rel_tol": _SIGMA_REL_TOL,
            "iv_sigma_floor": _SIGMA_FLOOR,
            "iv_vol_min": _VOL_MIN,
            "iv_total_vol_ceiling": _TOTAL_VOL_CEILING,
            "iv_max_newton": _MAX_NEWTON,
            "iv_max_brent": _MAX_BRENT,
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


def _vol_max(time_to_expiry: float) -> float:
    return _TOTAL_VOL_CEILING / math.sqrt(time_to_expiry)


def _sigma_tol(volatility: float) -> float:
    return _SIGMA_REL_TOL * max(volatility, _SIGMA_FLOOR)


def _price_tol(price_norm: float) -> float:
    return max(_PRICE_TOL, 64.0 * sys.float_info.epsilon * max(1.0, abs(price_norm)))


def _vega_floor(volatility: float, *, price_tol: float) -> float:
    return price_tol / _sigma_tol(volatility)


def _vega_unresolved(
    volatility: float,
    *,
    option_type: str,
    spot: float,
    strike: float,
    risk_free_rate: float,
    dividend_yield: float,
    borrow_cost: float,
    time_to_expiry: float,
    price_tol: float,
) -> bool:
    vega = abs(
        _vega(
            option_type=option_type,
            spot=spot,
            strike=strike,
            volatility=volatility,
            risk_free_rate=risk_free_rate,
            dividend_yield=dividend_yield,
            borrow_cost=borrow_cost,
            time_to_expiry=time_to_expiry,
        )
    )
    if vega >= _vega_floor(volatility, price_tol=price_tol):
        return False
    bump = max(_sigma_tol(volatility), 1e-8)
    base = model_price(
        option_type=option_type,
        spot=spot,
        strike=strike,
        volatility=volatility,
        risk_free_rate=risk_free_rate,
        dividend_yield=dividend_yield,
        borrow_cost=borrow_cost,
        time_to_expiry=time_to_expiry,
        clamp=False,
    )
    moved = model_price(
        option_type=option_type,
        spot=spot,
        strike=strike,
        volatility=volatility + bump,
        risk_free_rate=risk_free_rate,
        dividend_yield=dividend_yield,
        borrow_cost=borrow_cost,
        time_to_expiry=time_to_expiry,
        clamp=False,
    )
    return abs(moved - base) <= price_tol


def _vega(
    *,
    option_type: str,
    spot: float,
    strike: float,
    volatility: float,
    risk_free_rate: float,
    dividend_yield: float,
    borrow_cost: float,
    time_to_expiry: float,
) -> float:
    return analytic_greeks(
        option_type=option_type,
        spot=spot,
        strike=strike,
        volatility=volatility,
        risk_free_rate=risk_free_rate,
        dividend_yield=dividend_yield,
        borrow_cost=borrow_cost,
        time_to_expiry=time_to_expiry,
    )["vega"]


def _sigma_resolved(
    volatility: float,
    *,
    option_type: str,
    spot: float,
    strike: float,
    market_price: float,
    risk_free_rate: float,
    dividend_yield: float,
    borrow_cost: float,
    time_to_expiry: float,
    price_tol: float,
) -> bool:
    price = model_price(
        option_type=option_type,
        spot=spot,
        strike=strike,
        volatility=volatility,
        risk_free_rate=risk_free_rate,
        dividend_yield=dividend_yield,
        borrow_cost=borrow_cost,
        time_to_expiry=time_to_expiry,
        clamp=False,
    )
    residual = abs(price - market_price)
    vega = abs(
        _vega(
            option_type=option_type,
            spot=spot,
            strike=strike,
            volatility=volatility,
            risk_free_rate=risk_free_rate,
            dividend_yield=dividend_yield,
            borrow_cost=borrow_cost,
            time_to_expiry=time_to_expiry,
        )
    )
    if residual <= price_tol:
        return True
    if vega <= 0.0:
        return False
    return residual / vega <= _sigma_tol(volatility)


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


def _expand_upper_bracket(objective: Any, *, vol_max: float) -> float | None:
    high = 1.0
    previous = float(objective(_VOL_MIN))
    while high <= vol_max:
        value = float(objective(high))
        if previous == 0.0 or value == 0.0 or previous * value < 0.0:
            return high
        high *= 2.0
    value = float(objective(vol_max))
    if previous == 0.0 or value == 0.0 or previous * value < 0.0:
        return vol_max
    return None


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
    vol_max: float,
    price_tol: float,
) -> tuple[float, int] | None:
    vol = min(max(guess, _VOL_MIN), vol_max)
    for iteration in range(1, _MAX_NEWTON + 1):
        diff = float(objective(vol))
        vega = _vega(
            option_type=option_type,
            spot=spot,
            strike=strike,
            volatility=vol,
            risk_free_rate=risk_free_rate,
            dividend_yield=dividend_yield,
            borrow_cost=borrow_cost,
            time_to_expiry=time_to_expiry,
        )
        if abs(diff) <= price_tol or (abs(vega) > 0.0 and abs(diff) / abs(vega) <= _sigma_tol(vol)):
            return vol, iteration
        if abs(vega) == 0.0:
            return None
        candidate = vol - diff / vega
        if candidate <= _VOL_MIN or candidate >= vol_max or not math.isfinite(candidate):
            candidate = 0.5 * (vol + (_VOL_MIN if candidate <= _VOL_MIN else vol_max))
        vol = candidate
    return None


def _brent(
    objective: Any,
    *,
    low: float,
    high: float,
    price_tol: float,
    option_type: str,
    spot: float,
    strike: float,
    risk_free_rate: float,
    dividend_yield: float,
    borrow_cost: float,
    time_to_expiry: float,
) -> tuple[float, int] | None:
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
        mid = 0.5 * (c - b)
        vega = abs(
            _vega(
                option_type=option_type,
                spot=spot,
                strike=strike,
                volatility=max(b, _VOL_MIN),
                risk_free_rate=risk_free_rate,
                dividend_yield=dividend_yield,
                borrow_cost=borrow_cost,
                time_to_expiry=time_to_expiry,
            )
        )
        price_limit = max(price_tol, _sigma_tol(b) * vega)
        if fb == 0.0 or abs(fb) <= price_tol:
            return b, iteration
        if abs(mid) <= 0.5 * _sigma_tol(b) and abs(fb) <= price_limit:
            return b, iteration
        tol = 0.5 * _sigma_tol(b)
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
    vega = abs(
        _vega(
            option_type=option_type,
            spot=spot,
            strike=strike,
            volatility=max(b, _VOL_MIN),
            risk_free_rate=risk_free_rate,
            dividend_yield=dividend_yield,
            borrow_cost=borrow_cost,
            time_to_expiry=time_to_expiry,
        )
    )
    if abs(fb) <= price_tol or (
        abs(0.5 * (c - b)) <= 0.5 * _sigma_tol(b)
        and abs(fb) <= max(price_tol, _sigma_tol(b) * vega)
    ):
        return b, _MAX_BRENT
    return None


def solver_limits() -> dict[str, float | int]:
    """Return the documented IV solver limits."""
    return {
        "iv_price_tol": _PRICE_TOL,
        "iv_sigma_rel_tol": _SIGMA_REL_TOL,
        "iv_sigma_floor": _SIGMA_FLOOR,
        "iv_vol_min": _VOL_MIN,
        "iv_total_vol_ceiling": _TOTAL_VOL_CEILING,
        "iv_max_newton": _MAX_NEWTON,
        "iv_max_brent": _MAX_BRENT,
    }
