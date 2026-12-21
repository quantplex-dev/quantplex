"""Greek unit mix-ups for a European option.

quantplex.risk.derivatives requires ``vega_scale``, ``rho_scale``, and
``theta_period``. Omitting one raises ``TypeError``. Mixing a per-1%
vega with a per-1.00 vega is a factor of 100. Mixing per-year theta with
per-calendar-day theta is a factor of 365.

    python examples/pitfalls/options_greek_units.py
"""

from __future__ import annotations

from quantplex.risk.derivatives import european_greeks, european_price

SPOT = 100.0
STRIKE = 100.0
VOL = 0.20
RATE = 0.05
DIVIDEND = 0.01
TENOR = 1.0


def _base() -> dict[str, object]:
    return {
        "option_type": "call",
        "exercise_style": "european",
        "spot": SPOT,
        "strike": STRIKE,
        "volatility": VOL,
        "risk_free_rate": RATE,
        "dividend_yield": DIVIDEND,
        "borrow_cost": 0.0,
        "contract_multiplier": 1.0,
        "time_to_expiry": TENOR,
    }


def unit_results() -> dict[str, object]:
    """Return the figures quoted in the derivatives chapter."""
    price = european_price(**_base())  # type: ignore[arg-type]
    per_one = european_greeks(
        **_base(),  # type: ignore[arg-type]
        vega_scale="1.00",
        rho_scale="1.00",
        theta_period="year",
    )
    per_cent = european_greeks(
        **_base(),  # type: ignore[arg-type]
        vega_scale="0.01",
        rho_scale="0.01",
        theta_period="calendar_day",
    )
    omitted: str
    try:
        european_greeks(
            **_base(),  # type: ignore[arg-type]
            rho_scale="1.00",
            theta_period="year",
        )
    except TypeError as exc:
        omitted = str(exc)
    else:
        raise RuntimeError("omitting vega_scale did not raise")
    return {
        "price": price,
        "vega_per_1": per_one.vega,
        "vega_per_0_01": per_cent.vega,
        "rho_per_1": per_one.rho,
        "rho_per_0_01": per_cent.rho,
        "theta_per_year": per_one.theta,
        "theta_per_calendar_day": per_cent.theta,
        "vega_ratio": per_one.vega / per_cent.vega,
        "rho_ratio": per_one.rho / per_cent.rho,
        "theta_ratio": per_one.theta / per_cent.theta,
        "omitted_vega_scale": omitted,
    }


def main() -> None:
    results = unit_results()
    print(f"price {results['price']:.12f}")
    print(f"vega per 1.00 {results['vega_per_1']:.12f}")
    print(f"vega per 0.01 {results['vega_per_0_01']:.12f}")
    print(f"rho per 1.00 {results['rho_per_1']:.12f}")
    print(f"rho per 0.01 {results['rho_per_0_01']:.12f}")
    print(f"theta per year {results['theta_per_year']:.12f}")
    print(f"theta per calendar day {results['theta_per_calendar_day']:.12f}")
    print(f"vega ratio {results['vega_ratio']:.1f}")
    print(f"rho ratio {results['rho_ratio']:.1f}")
    print(f"theta ratio {results['theta_ratio']:.1f}")
    print(f"omitted vega_scale: {results['omitted_vega_scale']}")


if __name__ == "__main__":
    main()
