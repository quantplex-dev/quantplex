"""European prices, Greeks, implied volatility, and contract checks."""

from __future__ import annotations

import math
from datetime import date

import pytest

from derivatives_fixtures import (
    EXPIRY_1Y,
    PARAMETERS,
    VALUATION_DATE,
    market_frame,
    option_contracts_frame,
    option_iv_frame,
)
from quantplex.risk._optional import risk_extra_installed
from schema_fixtures import AS_OF, SYNTHETIC_ISIN, TIMESTAMP

pytest.importorskip("pandas")

pytestmark = pytest.mark.skipif(
    not risk_extra_installed(),
    reason="quantplex[risk] is not installed",
)

SCALAR = {
    "option_type": "call",
    "exercise_style": "european",
    "spot": 100.0,
    "strike": 100.0,
    "volatility": 0.20,
    "risk_free_rate": 0.05,
    "dividend_yield": 0.01,
    "borrow_cost": 0.0,
    "contract_multiplier": 1.0,
    "time_to_expiry": 1.0,
}

GREEK_UNITS = {
    "vega_scale": "1.00",
    "rho_scale": "1.00",
    "theta_period": "year",
}


def _deriv():
    import quantplex.risk.derivatives as derivatives

    return derivatives


def test_european_price_matches_known_value() -> None:
    derivatives = _deriv()
    price = derivatives.european_price(**SCALAR)
    assert price == pytest.approx(9.826297782739122, abs=1e-12)


def test_put_call_and_multiplier() -> None:
    derivatives = _deriv()
    call = derivatives.european_price(**SCALAR)
    put = derivatives.european_price(**{**SCALAR, "option_type": "put"})
    scaled = derivatives.european_price(**{**SCALAR, "contract_multiplier": 100.0})
    assert scaled == pytest.approx(call * 100.0)
    carry_spot = 100.0 * math.exp(-0.01)
    discounted_strike = 100.0 * math.exp(-0.05)
    assert call - put == pytest.approx(carry_spot - discounted_strike, abs=1e-12)


def test_dates_use_year_fraction() -> None:
    derivatives = _deriv()
    from quantplex.dates import year_fraction

    tenor = year_fraction(VALUATION_DATE, date(2027, 1, 15), day_count="ACT/365", calendar=None)
    dated = derivatives.european_price(
        **{key: value for key, value in SCALAR.items() if key != "time_to_expiry"},
        valuation_date=VALUATION_DATE,
        expiry=EXPIRY_1Y,
        day_count="ACT/365",
        calendar=None,
    )
    timed = derivatives.european_price(**{**SCALAR, "time_to_expiry": tenor})
    assert dated == timed


def test_non_european_exercise_style_raises() -> None:
    derivatives = _deriv()
    with pytest.raises(NotImplementedError, match="american"):
        derivatives.european_price(**{**SCALAR, "exercise_style": "american"})
    with pytest.raises(NotImplementedError, match="bermudan"):
        derivatives.european_greeks(
            **{**SCALAR, "exercise_style": "bermudan"},
            **GREEK_UNITS,
        )


def test_omitting_greek_units_raises() -> None:
    derivatives = _deriv()
    with pytest.raises(TypeError, match="vega_scale"):
        derivatives.european_greeks(**SCALAR, rho_scale="1.00", theta_period="year")
    with pytest.raises(TypeError, match="rho_scale"):
        derivatives.european_greeks(**SCALAR, vega_scale="1.00", theta_period="year")
    with pytest.raises(TypeError, match="theta_period"):
        derivatives.european_greeks(**SCALAR, vega_scale="1.00", rho_scale="1.00")


def test_greek_unit_scales() -> None:
    derivatives = _deriv()
    absolute = derivatives.european_greeks(**SCALAR, **GREEK_UNITS)
    scaled = derivatives.european_greeks(
        **SCALAR,
        vega_scale="0.01",
        rho_scale="0.01",
        theta_period="calendar_day",
    )
    assert scaled.vega == pytest.approx(absolute.vega * 0.01)
    assert scaled.rho == pytest.approx(absolute.rho * 0.01)
    assert scaled.theta == pytest.approx(absolute.theta / 365.0)
    trading = derivatives.european_greeks(
        **SCALAR,
        vega_scale="1.00",
        rho_scale="1.00",
        theta_period="trading_day",
    )
    assert trading.theta == pytest.approx(absolute.theta / 252.0)


@pytest.mark.parametrize(
    ("option_type", "spot", "strike", "tenor", "dividend", "borrow"),
    [
        ("call", 100.0, 100.0, 1.0, 0.01, 0.0),
        ("put", 100.0, 100.0, 1.0, 0.01, 0.0),
        ("call", 120.0, 100.0, 0.25, 0.00, 0.0),
        ("put", 80.0, 100.0, 0.25, 0.00, 0.0),
        ("call", 80.0, 100.0, 2.0, 0.02, 0.01),
        ("put", 120.0, 100.0, 2.0, 0.02, 0.01),
        ("call", 100.0, 100.0, 0.08, 0.03, 0.015),
        ("put", 100.0, 90.0, 1.5, 0.00, 0.02),
    ],
)
def test_bump_and_reprice_matches_analytic(
    option_type: str,
    spot: float,
    strike: float,
    tenor: float,
    dividend: float,
    borrow: float,
) -> None:
    derivatives = _deriv()
    payload = {
        **SCALAR,
        "option_type": option_type,
        "spot": spot,
        "strike": strike,
        "time_to_expiry": tenor,
        "dividend_yield": dividend,
        "borrow_cost": borrow,
    }
    analytic = derivatives.european_greeks(**payload, **GREEK_UNITS)
    bumped = derivatives.bump_and_reprice_greeks(
        **payload,
        **GREEK_UNITS,
        spot_bump=1e-4,
        volatility_bump=1e-5,
        rate_bump=1e-5,
        time_bump=1e-5,
    )
    assert bumped.delta == pytest.approx(analytic.delta, abs=1e-6)
    assert bumped.gamma == pytest.approx(analytic.gamma, abs=5e-5)
    assert bumped.vega == pytest.approx(analytic.vega, abs=1e-6)
    assert bumped.rho == pytest.approx(analytic.rho, abs=1e-6)
    assert bumped.theta == pytest.approx(analytic.theta, abs=1e-6)


def test_implied_volatility_round_trip() -> None:
    derivatives = _deriv()
    price = derivatives.european_price(**SCALAR)
    result = derivatives.implied_volatility(
        option_type="call",
        exercise_style="european",
        spot=100.0,
        strike=100.0,
        market_price=price,
        risk_free_rate=0.05,
        dividend_yield=0.01,
        borrow_cost=0.0,
        contract_multiplier=1.0,
        time_to_expiry=1.0,
    )
    assert result.status == "ok"
    assert result.implied_volatility == pytest.approx(0.20, abs=1e-10)


def test_implied_volatility_failure_modes() -> None:
    derivatives = _deriv()
    with pytest.raises(derivatives.ImpliedVolatilityError) as bounds:
        derivatives.implied_volatility(
            option_type="call",
            exercise_style="european",
            spot=100.0,
            strike=100.0,
            market_price=200.0,
            risk_free_rate=0.05,
            dividend_yield=0.0,
            borrow_cost=0.0,
            contract_multiplier=1.0,
            time_to_expiry=1.0,
        )
    assert bounds.value.status == "price_outside_bounds"
    with pytest.raises(derivatives.ImpliedVolatilityError) as vega:
        derivatives.implied_volatility(
            option_type="call",
            exercise_style="european",
            spot=100.0,
            strike=50.0,
            market_price=50.0,
            risk_free_rate=0.0,
            dividend_yield=0.0,
            borrow_cost=0.0,
            contract_multiplier=1.0,
            time_to_expiry=0.01,
        )
    assert vega.value.status == "near_zero_vega"
    with pytest.raises(derivatives.ImpliedVolatilityError) as failed:
        derivatives.implied_volatility(
            option_type="call",
            exercise_style="european",
            spot=100.0,
            strike=100.0,
            market_price=90.0,
            risk_free_rate=0.0,
            dividend_yield=0.0,
            borrow_cost=0.0,
            contract_multiplier=1.0,
            time_to_expiry=0.05,
        )
    assert failed.value.status == "non_convergence"
    recorded = derivatives.implied_volatility(
        option_type="call",
        exercise_style="european",
        spot=100.0,
        strike=100.0,
        market_price=200.0,
        risk_free_rate=0.05,
        dividend_yield=0.0,
        borrow_cost=0.0,
        contract_multiplier=1.0,
        time_to_expiry=1.0,
        on_failure="record",
    )
    assert recorded.status == "price_outside_bounds"
    assert recorded.implied_volatility is None


def test_rejects_bool_inf_nan_and_non_positive() -> None:
    derivatives = _deriv()
    with pytest.raises(TypeError, match="spot"):
        derivatives.european_price(**{**SCALAR, "spot": True})
    with pytest.raises(ValueError, match="spot"):
        derivatives.european_price(**{**SCALAR, "spot": float("inf")})
    with pytest.raises(ValueError, match="volatility"):
        derivatives.european_price(**{**SCALAR, "volatility": float("nan")})
    with pytest.raises(ValueError, match="strike"):
        derivatives.european_price(**{**SCALAR, "strike": 0.0})
    with pytest.raises(ValueError, match="volatility"):
        derivatives.european_price(**{**SCALAR, "volatility": -0.2})


def _price_table(**overrides):
    derivatives = _deriv()
    payload = {
        "valuation_date": VALUATION_DATE,
        "risk_free_rate": 0.05,
        "dividend_yield": 0.01,
        "borrow_cost": 0.0,
        "day_count": "ACT/365",
        "calendar": None,
        "timestamp": TIMESTAMP,
        "parameters": PARAMETERS,
        "as_of": AS_OF,
    }
    payload.update(overrides)
    return derivatives.price_option_contracts(option_contracts_frame(), **payload)


def test_price_table_carries_run_record_and_units() -> None:
    schema = __import__("quantplex.risk.schema", fromlist=["schema"])
    priced = _price_table()
    record = schema.verify_run_record(priced)
    assert record.parameters["day_count"] == "ACT/365"
    assert record.parameters["cost_of_carry"] == "b = r - q - borrow_cost"
    assert priced.attrs["quantplex_units"]["price"] == "currency_amount"
    assert priced.index.name == "identifier"
    assert priced.loc[SYNTHETIC_ISIN, "price"] == pytest.approx(9.826297782739122, abs=1e-12)
    values = priced["price"].to_numpy(copy=False)
    assert values.flags.writeable is False


def test_tables_align_by_identifier_not_row_position() -> None:
    derivatives = _deriv()
    baseline = _price_table()
    shuffled = derivatives.price_option_contracts(
        option_contracts_frame(),
        market_frame(reverse=True),
        valuation_date=VALUATION_DATE,
        risk_free_rate=0.05,
        dividend_yield=0.01,
        borrow_cost=0.0,
        day_count="ACT/365",
        calendar=None,
        timestamp=TIMESTAMP,
        parameters=PARAMETERS,
        as_of=AS_OF,
    )
    assert list(shuffled.index) == list(baseline.index)
    assert shuffled["price"].tolist() == pytest.approx(baseline["price"].tolist())


def test_american_row_raises_on_table() -> None:
    derivatives = _deriv()
    frame = option_contracts_frame()
    frame.loc[SYNTHETIC_ISIN, "exercise_style"] = "american"
    with pytest.raises(NotImplementedError, match="american"):
        derivatives.price_option_contracts(
            frame,
            valuation_date=VALUATION_DATE,
            risk_free_rate=0.05,
            dividend_yield=0.01,
            borrow_cost=0.0,
            day_count="ACT/365",
            calendar=None,
            timestamp=TIMESTAMP,
            parameters=PARAMETERS,
            as_of=AS_OF,
        )


def test_greeks_table_records_selected_units() -> None:
    derivatives = _deriv()
    schema = __import__("quantplex.risk.schema", fromlist=["schema"])
    table = derivatives.greeks_option_contracts(
        option_contracts_frame(),
        valuation_date=VALUATION_DATE,
        risk_free_rate=0.05,
        dividend_yield=0.01,
        borrow_cost=0.0,
        day_count="ACT/365",
        calendar=None,
        vega_scale="0.01",
        rho_scale="0.01",
        theta_period="calendar_day",
        timestamp=TIMESTAMP,
        parameters=PARAMETERS,
        as_of=AS_OF,
    )
    record = schema.verify_run_record(table)
    assert record.parameters["vega_scale"] == "0.01"
    assert record.parameters["rho_scale"] == "0.01"
    assert record.parameters["theta_period"] == "calendar_day"
    assert table.attrs["quantplex_units"]["vega"] == "vega_per_0_01"
    assert table.attrs["quantplex_units"]["rho"] == "rho_per_0_01"
    assert table.attrs["quantplex_units"]["theta"] == "theta_per_calendar_day"
    with pytest.raises(TypeError, match="vega_scale"):
        derivatives.greeks_option_contracts(
            option_contracts_frame(),
            valuation_date=VALUATION_DATE,
            risk_free_rate=0.05,
            dividend_yield=0.01,
            borrow_cost=0.0,
            day_count="ACT/365",
            calendar=None,
            rho_scale="1.00",
            theta_period="year",
            timestamp=TIMESTAMP,
            parameters=PARAMETERS,
            as_of=AS_OF,
        )


def test_iv_table_records_status() -> None:
    derivatives = _deriv()
    priced = _price_table()
    prices = [
        float(priced.loc[identifier, "price"]) for identifier in option_contracts_frame().index
    ]
    table = derivatives.implied_volatility_option_contracts(
        option_iv_frame(prices),
        valuation_date=VALUATION_DATE,
        risk_free_rate=0.05,
        dividend_yield=0.01,
        borrow_cost=0.0,
        day_count="ACT/365",
        calendar=None,
        timestamp=TIMESTAMP,
        parameters=PARAMETERS,
        as_of=AS_OF,
    )
    assert list(table["iv_status"]) == ["ok", "ok", "ok"]
    assert table["implied_volatility"].tolist() == pytest.approx([0.20, 0.25, 0.30], abs=1e-8)


def test_derivatives_public_names_stay_read_only() -> None:
    derivatives = _deriv()
    blocked = (
        "optimize",
        "rebalance",
        "allocate",
        "build_portfolio",
        "target_weight",
        "hedge",
        "order",
    )
    for name in derivatives.__all__:
        lowered = name.lower()
        assert not any(token in lowered for token in blocked), name
        assert lowered not in {"order", "orders"}
