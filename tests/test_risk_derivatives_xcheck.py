"""Cross-check European prices and Greeks against QuantLib and vollib.

These packages are test-only. They are not part of ``quantplex[risk]``.
The 1e-10 criterion applies after aligning T, day count, and units.
"""

from __future__ import annotations

from datetime import date

import pytest

from quantplex.dates import year_fraction
from quantplex.risk._optional import risk_extra_installed

pytest.importorskip("pandas")
ql = pytest.importorskip("QuantLib")
vollib_bsm = pytest.importorskip("vollib.black_scholes_merton")
vollib_greeks = pytest.importorskip("vollib.black_scholes_merton.greeks.analytical")

pytestmark = pytest.mark.skipif(
    not risk_extra_installed(),
    reason="quantplex[risk] is not installed",
)

# Convention map
# - Time: ACT/365 year fraction. QuantLib Actual365Fixed on the same dates.
# - vollib is scalar-only; tests wrap calls element-wise.
# - vollib vega and rho are per 1% (0.01). QuantLib vega and rho are per 1.00.
# - vollib theta is per calendar day (annual / 365). QuantLib theta() is per year.
# Residual tolerance after alignment: 1e-10 for price, delta, gamma, vega, rho, theta.

VALUATION = date(2026, 1, 15)
EXPIRY = date(2027, 1, 15)
SPOT = 100.0
STRIKE = 100.0
RATE = 0.05
DIVIDEND = 0.01
VOL = 0.20
ABS_TOL = 1e-10

GRID = (
    ("call", 100.0, 100.0, 1.0, 0.01, 0.0, 0.20),
    ("put", 100.0, 100.0, 1.0, 0.01, 0.0, 0.20),
    ("call", 120.0, 100.0, 0.25, 0.00, 0.0, 0.25),
    ("put", 80.0, 100.0, 0.25, 0.00, 0.0, 0.25),
    ("call", 80.0, 100.0, 2.0, 0.02, 0.0, 0.30),
    ("put", 120.0, 100.0, 2.0, 0.02, 0.0, 0.30),
)


def _deriv():
    import quantplex.risk.derivatives as derivatives

    return derivatives


def _tenor() -> float:
    return year_fraction(VALUATION, EXPIRY, day_count="ACT/365", calendar=None)


def _quantlib_option(
    *,
    option_type: str,
    spot: float,
    strike: float,
    tenor_date: date,
    rate: float,
    dividend: float,
    vol: float,
):
    today = ql.Date(VALUATION.day, VALUATION.month, VALUATION.year)
    ql.Settings.instance().evaluationDate = today
    expiry = ql.Date(tenor_date.day, tenor_date.month, tenor_date.year)
    day_count = ql.Actual365Fixed()
    process = ql.BlackScholesMertonProcess(
        ql.QuoteHandle(ql.SimpleQuote(spot)),
        ql.YieldTermStructureHandle(ql.FlatForward(today, dividend, day_count, ql.Continuous)),
        ql.YieldTermStructureHandle(ql.FlatForward(today, rate, day_count, ql.Continuous)),
        ql.BlackVolTermStructureHandle(
            ql.BlackConstantVol(today, ql.NullCalendar(), vol, day_count)
        ),
    )
    payoff_type = ql.Option.Call if option_type == "call" else ql.Option.Put
    option = ql.VanillaOption(
        ql.PlainVanillaPayoff(payoff_type, strike), ql.EuropeanExercise(expiry)
    )
    option.setPricingEngine(ql.AnalyticEuropeanEngine(process))
    return option, day_count.yearFraction(today, expiry)


def test_convention_map_is_documented() -> None:
    from pathlib import Path

    text = (Path(__file__).resolve().parents[1] / "docs" / "chapters" / "derivatives.md").read_text(
        encoding="utf-8"
    )
    for snippet in (
        "vega and rho per 1%",
        "vega and rho per 1.00",
        "theta per calendar day",
        "theta per year",
        "Actual365Fixed",
        "scalar-only",
        "1e-10",
    ):
        assert snippet in text, snippet


def test_quantlib_time_matches_act_365() -> None:
    option, tenor = _quantlib_option(
        option_type="call",
        spot=SPOT,
        strike=STRIKE,
        tenor_date=EXPIRY,
        rate=RATE,
        dividend=DIVIDEND,
        vol=VOL,
    )
    assert tenor == pytest.approx(_tenor(), abs=0.0)
    assert option.NPV() > 0.0


@pytest.mark.parametrize(
    ("option_type", "spot", "strike", "tenor", "dividend", "borrow", "vol"),
    GRID,
)
def test_vollib_prices_and_greeks_match_after_unit_map(
    option_type: str,
    spot: float,
    strike: float,
    tenor: float,
    dividend: float,
    borrow: float,
    vol: float,
) -> None:
    derivatives = _deriv()
    flag = "c" if option_type == "call" else "p"
    # vollib has no borrow input. Compare the zero-borrow slice here; borrow
    # is covered by QuantLib through the dividend yield plus borrow mapping.
    if borrow != 0.0:
        pytest.skip("vollib black_scholes_merton has no borrow_cost input")
    price = derivatives.european_price(
        option_type=option_type,
        exercise_style="european",
        spot=spot,
        strike=strike,
        volatility=vol,
        risk_free_rate=RATE,
        dividend_yield=dividend,
        borrow_cost=borrow,
        contract_multiplier=1.0,
        time_to_expiry=tenor,
    )
    greeks = derivatives.european_greeks(
        option_type=option_type,
        exercise_style="european",
        spot=spot,
        strike=strike,
        volatility=vol,
        risk_free_rate=RATE,
        dividend_yield=dividend,
        borrow_cost=borrow,
        contract_multiplier=1.0,
        time_to_expiry=tenor,
        vega_scale="1.00",
        rho_scale="1.00",
        theta_period="year",
    )
    assert price == pytest.approx(
        vollib_bsm.black_scholes_merton(flag, spot, strike, tenor, RATE, vol, dividend),
        abs=ABS_TOL,
    )
    assert greeks.delta == pytest.approx(
        vollib_greeks.delta(flag, spot, strike, tenor, RATE, vol, dividend),
        abs=ABS_TOL,
    )
    assert greeks.gamma == pytest.approx(
        vollib_greeks.gamma(flag, spot, strike, tenor, RATE, vol, dividend),
        abs=ABS_TOL,
    )
    # vollib reports vega and rho per 1%, and theta per calendar day.
    assert greeks.vega == pytest.approx(
        vollib_greeks.vega(flag, spot, strike, tenor, RATE, vol, dividend) * 100.0,
        abs=ABS_TOL,
    )
    assert greeks.rho == pytest.approx(
        vollib_greeks.rho(flag, spot, strike, tenor, RATE, vol, dividend) * 100.0,
        abs=ABS_TOL,
    )
    assert greeks.theta == pytest.approx(
        vollib_greeks.theta(flag, spot, strike, tenor, RATE, vol, dividend) * 365.0,
        abs=ABS_TOL,
    )


@pytest.mark.parametrize(
    ("option_type", "spot", "strike", "expiry", "dividend", "vol"),
    [
        ("call", 100.0, 100.0, date(2027, 1, 15), 0.01, 0.20),
        ("put", 100.0, 100.0, date(2027, 1, 15), 0.01, 0.20),
        ("call", 120.0, 100.0, date(2026, 4, 16), 0.00, 0.25),
        ("put", 80.0, 100.0, date(2026, 4, 16), 0.00, 0.25),
        ("call", 80.0, 100.0, date(2028, 1, 15), 0.03, 0.30),
        ("put", 120.0, 100.0, date(2028, 1, 15), 0.03, 0.30),
    ],
)
def test_quantlib_prices_and_greeks_match_after_unit_map(
    option_type: str,
    spot: float,
    strike: float,
    expiry: date,
    dividend: float,
    vol: float,
) -> None:
    derivatives = _deriv()
    option, tenor = _quantlib_option(
        option_type=option_type,
        spot=spot,
        strike=strike,
        tenor_date=expiry,
        rate=RATE,
        dividend=dividend,
        vol=vol,
    )
    library_tenor = year_fraction(VALUATION, expiry, day_count="ACT/365", calendar=None)
    assert tenor == pytest.approx(library_tenor, abs=0.0)
    price = derivatives.european_price(
        option_type=option_type,
        exercise_style="european",
        spot=spot,
        strike=strike,
        volatility=vol,
        risk_free_rate=RATE,
        dividend_yield=dividend,
        borrow_cost=0.0,
        contract_multiplier=1.0,
        valuation_date=VALUATION,
        expiry=expiry,
        day_count="ACT/365",
        calendar=None,
    )
    greeks = derivatives.european_greeks(
        option_type=option_type,
        exercise_style="european",
        spot=spot,
        strike=strike,
        volatility=vol,
        risk_free_rate=RATE,
        dividend_yield=dividend,
        borrow_cost=0.0,
        contract_multiplier=1.0,
        valuation_date=VALUATION,
        expiry=expiry,
        day_count="ACT/365",
        calendar=None,
        vega_scale="1.00",
        rho_scale="1.00",
        theta_period="year",
    )
    assert price == pytest.approx(option.NPV(), abs=ABS_TOL)
    assert greeks.delta == pytest.approx(option.delta(), abs=ABS_TOL)
    assert greeks.gamma == pytest.approx(option.gamma(), abs=ABS_TOL)
    assert greeks.vega == pytest.approx(option.vega(), abs=ABS_TOL)
    assert greeks.rho == pytest.approx(option.rho(), abs=ABS_TOL)
    assert greeks.theta == pytest.approx(option.theta(), abs=ABS_TOL)


def test_borrow_cost_matches_quantlib_effective_yield() -> None:
    derivatives = _deriv()
    borrow = 0.015
    option, tenor = _quantlib_option(
        option_type="call",
        spot=SPOT,
        strike=STRIKE,
        tenor_date=EXPIRY,
        rate=RATE,
        dividend=DIVIDEND + borrow,
        vol=VOL,
    )
    price = derivatives.european_price(
        option_type="call",
        exercise_style="european",
        spot=SPOT,
        strike=STRIKE,
        volatility=VOL,
        risk_free_rate=RATE,
        dividend_yield=DIVIDEND,
        borrow_cost=borrow,
        contract_multiplier=1.0,
        time_to_expiry=tenor,
    )
    assert price == pytest.approx(option.NPV(), abs=ABS_TOL)
