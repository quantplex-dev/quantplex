"""Delta-only and delta-gamma P&L versus full revaluation.

A linear delta approximation, and a delta-gamma approximation, miss the
curvature and the volatility move that a full Black-Scholes-Merton
revaluation prices. The shock modes and the shock grid are explicit.

    python examples/pitfalls/delta_vs_full_revaluation.py
"""

from __future__ import annotations

from datetime import UTC, date, datetime

from quantplex.risk.derivatives import revaluation_grid

SPOT = 100.0
STRIKE = 100.0
VOL = 0.20
RATE = 0.05
DIVIDEND = 0.01
TENOR = 1.0
SPOT_SHOCK = -0.20
VOL_SHOCK = 0.10
TIMESTAMP = datetime(2026, 12, 18, 21, 0, tzinfo=UTC)
AS_OF = date(2026, 12, 18)
PARAMETERS = {"conventions": "quantplex.risk.derivatives.v1", "seed": 7}


def revaluation_results() -> dict[str, float]:
    """Return the figures quoted in the derivatives chapter."""
    grid = revaluation_grid(
        identifier="QPXA",
        identifier_kind="TICKER",
        option_type="call",
        exercise_style="european",
        spot=SPOT,
        strike=STRIKE,
        volatility=VOL,
        risk_free_rate=RATE,
        dividend_yield=DIVIDEND,
        borrow_cost=0.0,
        contract_multiplier=1.0,
        time_to_expiry=TENOR,
        spot_shocks=(SPOT_SHOCK, 0.0),
        vol_shocks=(0.0, VOL_SHOCK),
        spot_shock_mode="relative",
        vol_shock_mode="absolute",
        timestamp=TIMESTAMP,
        parameters=PARAMETERS,
        as_of=AS_OF,
    )
    spot_vol = grid.loc["QPXA|spot_shock=-0.2|vol_shock=0.1"]
    spot_only = grid.loc["QPXA|spot_shock=-0.2|vol_shock=0.0"]
    vol_only = grid.loc["QPXA|spot_shock=0.0|vol_shock=0.1"]
    return {
        "base_price": float(spot_only["base_price"]),
        "spot_only_full": float(spot_only["pnl_full"]),
        "spot_only_delta": float(spot_only["pnl_delta"]),
        "spot_only_delta_gamma": float(spot_only["pnl_delta_gamma"]),
        "vol_only_full": float(vol_only["pnl_full"]),
        "vol_only_delta": float(vol_only["pnl_delta"]),
        "vol_only_delta_gamma": float(vol_only["pnl_delta_gamma"]),
        "combined_full": float(spot_vol["pnl_full"]),
        "combined_delta": float(spot_vol["pnl_delta"]),
        "combined_delta_gamma": float(spot_vol["pnl_delta_gamma"]),
        "combined_residual_delta": float(spot_vol["residual_delta"]),
        "combined_residual_delta_gamma": float(spot_vol["residual_delta_gamma"]),
    }


def main() -> None:
    results = revaluation_results()
    print(f"base price {results['base_price']:.12f}")
    print(f"spot -20 percent full pnl {results['spot_only_full']:.12f}")
    print(f"spot -20 percent delta pnl {results['spot_only_delta']:.12f}")
    print(f"spot -20 percent delta-gamma pnl {results['spot_only_delta_gamma']:.12f}")
    print(f"vol +0.10 full pnl {results['vol_only_full']:.12f}")
    print(f"vol +0.10 delta pnl {results['vol_only_delta']:.12f}")
    print(f"vol +0.10 delta-gamma pnl {results['vol_only_delta_gamma']:.12f}")
    print(f"combined full pnl {results['combined_full']:.12f}")
    print(f"combined delta pnl {results['combined_delta']:.12f}")
    print(f"combined delta-gamma pnl {results['combined_delta_gamma']:.12f}")
    print(f"combined delta residual {results['combined_residual_delta']:.12f}")
    print(f"combined delta-gamma residual {results['combined_residual_delta_gamma']:.12f}")


if __name__ == "__main__":
    main()
