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


def test_implied_volatility_non_convergence_iteration_cap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    derivatives = _deriv()
    from quantplex.risk.derivatives import iv as iv_module

    monkeypatch.setattr(iv_module, "_MAX_NEWTON", 0)
    monkeypatch.setattr(iv_module, "_MAX_BRENT", 0)
    price = derivatives.european_price(**SCALAR)
    with pytest.raises(derivatives.ImpliedVolatilityError) as failed:
        derivatives.implied_volatility(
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
    assert failed.value.status == "non_convergence"


@pytest.mark.parametrize(
    ("sigma", "tenor"),
    [(6.0, 1.0), (10.0, 1.0), (8.0, 1.0 / 365.0), (14.7, 1.0 / 365.0)],
)
def test_high_implied_volatility_round_trip(sigma: float, tenor: float) -> None:
    derivatives = _deriv()
    price = derivatives.european_price(**{**SCALAR, "volatility": sigma, "time_to_expiry": tenor})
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
        time_to_expiry=tenor,
    )
    assert result.status == "ok"
    assert result.implied_volatility == pytest.approx(sigma, abs=1e-8)


@pytest.mark.parametrize(
    ("option_type", "strike", "tenor", "sigma"),
    [
        ("call", 105.0, 5.0, 0.01),
        ("call", 50.0, 30.0, 0.05),
        ("put", 200.0, 0.25, 0.20),
    ],
)
def test_low_vega_implied_volatility_is_explicit(
    option_type: str, strike: float, tenor: float, sigma: float
) -> None:
    derivatives = _deriv()
    price = derivatives.european_price(
        option_type=option_type,
        exercise_style="european",
        spot=100.0,
        strike=strike,
        volatility=sigma,
        risk_free_rate=0.05,
        dividend_yield=0.01,
        borrow_cost=0.0,
        contract_multiplier=1.0,
        time_to_expiry=tenor,
    )
    result = derivatives.implied_volatility(
        option_type=option_type,
        exercise_style="european",
        spot=100.0,
        strike=strike,
        market_price=price,
        risk_free_rate=0.05,
        dividend_yield=0.01,
        borrow_cost=0.0,
        contract_multiplier=1.0,
        time_to_expiry=tenor,
        on_failure="record",
    )
    if result.status == "ok":
        assert result.implied_volatility == pytest.approx(sigma, rel=1e-8, abs=1e-10)
    else:
        assert result.status == "near_zero_vega"
        assert result.implied_volatility is None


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
    assert "time_to_expiry" in table.columns
    assert "contract_multiplier" in table.columns
    assert record.parameters["theta_day_divisor"] == 365.0
    assert record.parameters["valuation_date"] == "2026-01-15"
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


def test_deep_otm_put_price_is_not_negative() -> None:
    derivatives = _deriv()
    price = derivatives.european_price(
        option_type="put",
        exercise_style="european",
        spot=100.0,
        strike=1.0,
        volatility=0.2,
        risk_free_rate=0.05,
        dividend_yield=0.01,
        borrow_cost=0.0,
        contract_multiplier=1.0,
        time_to_expiry=10.0,
    )
    assert price >= 0.0


def test_atm_expiry_delta_uses_half() -> None:
    derivatives = _deriv()
    call = derivatives.european_greeks(
        **{**SCALAR, "time_to_expiry": 0.0},
        **GREEK_UNITS,
    )
    put = derivatives.european_greeks(
        **{**SCALAR, "option_type": "put", "time_to_expiry": 0.0},
        **GREEK_UNITS,
    )
    assert call.delta == 0.5
    assert put.delta == -0.5


def test_extreme_sigma_raises_derivatives_error() -> None:
    derivatives = _deriv()
    with pytest.raises(derivatives.DerivativesError, match="sigma"):
        derivatives.european_price(**{**SCALAR, "volatility": 1e200})


def test_act_360_calendar_day_theta_uses_360() -> None:
    derivatives = _deriv()
    annual = derivatives.european_greeks(
        **{key: value for key, value in SCALAR.items() if key != "time_to_expiry"},
        valuation_date=VALUATION_DATE,
        expiry=EXPIRY_1Y,
        day_count="ACT/360",
        calendar=None,
        **GREEK_UNITS,
    )
    daily = derivatives.european_greeks(
        **{key: value for key, value in SCALAR.items() if key != "time_to_expiry"},
        valuation_date=VALUATION_DATE,
        expiry=EXPIRY_1Y,
        day_count="ACT/360",
        calendar=None,
        vega_scale="1.00",
        rho_scale="1.00",
        theta_period="calendar_day",
    )
    assert daily.theta == pytest.approx(annual.theta / 360.0)


def test_bus_252_calendar_day_theta_is_rejected() -> None:
    derivatives = _deriv()
    with pytest.raises(derivatives.DerivativesError, match="BUS/252"):
        derivatives.european_greeks(
            **{key: value for key, value in SCALAR.items() if key != "time_to_expiry"},
            valuation_date=VALUATION_DATE,
            expiry="2026-01-22",
            day_count="BUS/252",
            calendar="WEEKEND",
            vega_scale="1.00",
            rho_scale="1.00",
            theta_period="calendar_day",
        )


def test_reserved_input_hashes_are_rejected() -> None:
    derivatives = _deriv()
    with pytest.raises(derivatives.DerivativesError, match="reserved"):
        _price_table(input_hashes={"contracts": "a" * 64})
    with pytest.raises(derivatives.DerivativesError, match="reserved"):
        _price_table(input_hashes={"market": "b" * 64})
    priced = _price_table()
    schema = __import__("quantplex.risk.schema", fromlist=["schema"])
    record = schema.verify_run_record(priced)
    assert "market" not in record.input_hashes
    assert record.parameters["valuation_date"] == "2026-01-15"


def test_as_of_before_valuation_date_is_rejected() -> None:
    with pytest.raises(Exception, match="as_of"):
        _price_table(as_of=date(2026, 1, 1))


def test_propagate_on_missing_is_rejected() -> None:
    derivatives = _deriv()
    with pytest.raises(derivatives.DerivativesError, match="on_missing"):
        _price_table(on_missing="propagate")


def test_duplicate_market_identifiers_raise() -> None:
    derivatives = _deriv()
    pd = pytest.importorskip("pandas")
    market = market_frame()
    duplicated = pd.concat([market, market.iloc[[0]]])
    with pytest.raises(Exception, match="uniqueness"):
        derivatives.price_option_contracts(
            option_contracts_frame(),
            duplicated,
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


@pytest.mark.parametrize(
    ("spot", "tenor"),
    [
        (100.0, 1.0),
        (1000.0, 1.0),
        (5000.0, 1.0),
        (5000.0, 0.25),
        (38000.0, 1.0),
        (100000.0, 1.0),
    ],
)
def test_two_decimal_atm_quotes_converge(spot: float, tenor: float) -> None:
    derivatives = _deriv()
    base = derivatives.european_price(
        option_type="call",
        exercise_style="european",
        spot=spot,
        strike=spot,
        volatility=0.20,
        risk_free_rate=0.05,
        dividend_yield=0.01,
        borrow_cost=0.0,
        contract_multiplier=1.0,
        time_to_expiry=tenor,
    )
    start = round(base, 2) - 0.50
    for step in range(100):
        quote = round(start + 0.01 * step, 2)
        result = derivatives.implied_volatility(
            option_type="call",
            exercise_style="european",
            spot=spot,
            strike=spot,
            market_price=quote,
            risk_free_rate=0.05,
            dividend_yield=0.01,
            borrow_cost=0.0,
            contract_multiplier=1.0,
            time_to_expiry=tenor,
            on_failure="record",
        )
        assert result.status == "ok", (spot, tenor, quote, result.status)
        assert result.implied_volatility is not None
        repriced = derivatives.european_price(
            option_type="call",
            exercise_style="european",
            spot=spot,
            strike=spot,
            volatility=result.implied_volatility,
            risk_free_rate=0.05,
            dividend_yield=0.01,
            borrow_cost=0.0,
            contract_multiplier=1.0,
            time_to_expiry=tenor,
        )
        assert repriced == pytest.approx(quote, abs=0.005 + 1e-8 * spot)


def test_atm_price_plus_minus_one_ulp_converges() -> None:
    derivatives = _deriv()
    spot = 100000.0
    price = derivatives.european_price(
        option_type="call",
        exercise_style="european",
        spot=spot,
        strike=spot,
        volatility=0.20,
        risk_free_rate=0.05,
        dividend_yield=0.01,
        borrow_cost=0.0,
        contract_multiplier=1.0,
        time_to_expiry=1.0,
    )
    for quote in (price, math.nextafter(price, math.inf), math.nextafter(price, -math.inf)):
        result = derivatives.implied_volatility(
            option_type="call",
            exercise_style="european",
            spot=spot,
            strike=spot,
            market_price=quote,
            risk_free_rate=0.05,
            dividend_yield=0.01,
            borrow_cost=0.0,
            contract_multiplier=1.0,
            time_to_expiry=1.0,
        )
        assert result.status == "ok"
        assert result.implied_volatility == pytest.approx(0.20, abs=1e-8)
        repriced = derivatives.european_price(
            option_type="call",
            exercise_style="european",
            spot=spot,
            strike=spot,
            volatility=result.implied_volatility,
            risk_free_rate=0.05,
            dividend_yield=0.01,
            borrow_cost=0.0,
            contract_multiplier=1.0,
            time_to_expiry=1.0,
        )
        assert repriced == pytest.approx(quote, abs=1e-8 * spot)


@pytest.mark.parametrize("moneyness", [0.95, 0.98, 1.00, 1.02, 1.05, 1.08, 1.10, 1.15])
def test_small_spot_fx_chain_converges(moneyness: float) -> None:
    derivatives = _deriv()
    spot = 0.0067
    strike = spot * moneyness
    price = derivatives.european_price(
        option_type="call",
        exercise_style="european",
        spot=spot,
        strike=strike,
        volatility=0.10,
        risk_free_rate=0.04,
        dividend_yield=0.005,
        borrow_cost=0.0,
        contract_multiplier=1.0,
        time_to_expiry=0.25,
    )
    result = derivatives.implied_volatility(
        option_type="call",
        exercise_style="european",
        spot=spot,
        strike=strike,
        market_price=price,
        risk_free_rate=0.04,
        dividend_yield=0.005,
        borrow_cost=0.0,
        contract_multiplier=1.0,
        time_to_expiry=0.25,
    )
    assert result.status == "ok"
    assert result.implied_volatility == pytest.approx(0.10, abs=1e-10)


@pytest.mark.parametrize("scale", [1e-4, 1.0, 1e4])
def test_implied_volatility_is_scale_invariant(scale: float) -> None:
    derivatives = _deriv()
    base_price = derivatives.european_price(**SCALAR)
    base = derivatives.implied_volatility(
        option_type="call",
        exercise_style="european",
        spot=100.0,
        strike=100.0,
        market_price=base_price,
        risk_free_rate=0.05,
        dividend_yield=0.01,
        borrow_cost=0.0,
        contract_multiplier=1.0,
        time_to_expiry=1.0,
    )
    scaled_price = derivatives.european_price(
        **{**SCALAR, "spot": 100.0 * scale, "strike": 100.0 * scale}
    )
    scaled = derivatives.implied_volatility(
        option_type="call",
        exercise_style="european",
        spot=100.0 * scale,
        strike=100.0 * scale,
        market_price=scaled_price,
        risk_free_rate=0.05,
        dividend_yield=0.01,
        borrow_cost=0.0,
        contract_multiplier=1.0,
        time_to_expiry=1.0,
    )
    assert base.implied_volatility == pytest.approx(scaled.implied_volatility, abs=1e-12)


def test_extreme_expiry_raises_derivatives_error() -> None:
    derivatives = _deriv()
    with pytest.raises(derivatives.DerivativesError):
        derivatives.implied_volatility(
            option_type="call",
            exercise_style="european",
            spot=100.0,
            strike=100.0,
            market_price=10.0,
            risk_free_rate=0.0,
            dividend_yield=0.0,
            borrow_cost=0.0,
            contract_multiplier=1.0,
            time_to_expiry=1e20,
        )


def test_solve_rejects_nan_market_price() -> None:
    from quantplex.risk.derivatives.iv import _solve_implied_volatility

    with pytest.raises(ValueError, match="market_price"):
        _solve_implied_volatility(
            option_type="call",
            spot=100.0,
            strike=100.0,
            market_price=float("nan"),
            risk_free_rate=0.05,
            dividend_yield=0.01,
            borrow_cost=0.0,
            time_to_expiry=1.0,
        )
