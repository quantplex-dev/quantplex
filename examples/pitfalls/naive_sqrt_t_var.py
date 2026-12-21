"""Naive square-root-of-time VaR misstates multi-day risk under clustering.

The figures are QuantPlex filtered-historical-simulation results on a
synthetic GARCH return path.

    python examples/pitfalls/naive_sqrt_t_var.py

A one-day VaR scaled by ``sqrt(10)`` is compared with a ten-day filtered
historical simulation that iterates the GARCH variance recursion and
compounds resampled returns. Under volatility clustering the two numbers
differ. The quoted figures are the ones asserted by the test suite.
"""

from __future__ import annotations

from datetime import UTC, datetime

import numpy as np
import pandas as pd

from quantplex.risk._optional import RiskExtraError, risk_extra_installed

AS_OF_TIMESTAMP = datetime(2026, 12, 18, 21, 0, tzinfo=UTC)
SEED = 19
PATH_SEED = 23
N_OBS = 360
HORIZON = 10
CONFIDENCE = 0.99
N_SIMULATIONS = 4000


def synthetic_garch_returns() -> pd.Series:
    """Return a decimal GARCH(1,1) path with volatility clustering."""
    rng = np.random.default_rng(PATH_SEED)
    omega = 0.000002
    alpha = 0.09
    beta = 0.90
    variance = omega / (1.0 - alpha - beta)
    values = np.empty(N_OBS, dtype="float64")
    shock = 0.0
    for index in range(N_OBS):
        variance = omega + alpha * shock * shock + beta * variance
        # A late burst leaves the one-day forecast in a high-volatility state.
        # Square-root-of-time scaling then ignores the GARCH mean reversion
        # that the multi-step recursion applies over the next ten days.
        scale = 3.0 if index > N_OBS - 15 else 1.0
        shock = float(np.sqrt(variance) * rng.normal() * scale)
        values[index] = shock
    index = pd.date_range("2024-01-02", periods=N_OBS, freq="B", tz="UTC")
    return pd.Series(values, index=index, name="return", dtype="float64")


def pitfall_results() -> dict[str, float]:
    """Return the quoted one-day, naive ten-day, and FHS ten-day figures."""
    if not risk_extra_installed():
        raise RiskExtraError(
            "examples/pitfalls/naive_sqrt_t_var.py requires the optional 'risk' extra"
        )
    from quantplex.risk.stress import expected_shortfall, value_at_risk

    returns = synthetic_garch_returns()
    as_of = pd.Timestamp(returns.index[-1]) + pd.Timedelta(days=1)
    common = {
        "confidence": CONFIDENCE,
        "model": "garch",
        "seed": SEED,
        "as_of": as_of,
        "timestamp": AS_OF_TIMESTAMP,
        "window_policy": "expanding",
        "min_obs": 80,
        "n_simulations": N_SIMULATIONS,
        "mean": "zero",
        "dist": "normal",
    }
    one_day = value_at_risk(returns, horizon=1, **common)
    ten_day = value_at_risk(returns, horizon=HORIZON, **common)
    ten_day_es = expected_shortfall(returns, horizon=HORIZON, **common)
    naive_var = float(one_day.var) * float(np.sqrt(HORIZON))
    naive_es = float(one_day.es) * float(np.sqrt(HORIZON))
    return {
        "one_day_var": float(one_day.var),
        "one_day_es": float(one_day.es),
        "naive_sqrt_t_var": naive_var,
        "naive_sqrt_t_es": naive_es,
        "fhs_ten_day_var": float(ten_day.var),
        "fhs_ten_day_es": float(ten_day_es.es),
        "var_gap": float(ten_day.var) - naive_var,
        "es_gap": float(ten_day_es.es) - naive_es,
    }


def main() -> None:
    results = pitfall_results()
    print(f"one-day 99% VaR {results['one_day_var']:.6f}")
    print(f"one-day 99% ES {results['one_day_es']:.6f}")
    print(f"naive sqrt(10) VaR {results['naive_sqrt_t_var']:.6f}")
    print(f"naive sqrt(10) ES {results['naive_sqrt_t_es']:.6f}")
    print(f"ten-day FHS VaR {results['fhs_ten_day_var']:.6f}")
    print(f"ten-day FHS ES {results['fhs_ten_day_es']:.6f}")
    print(f"VaR gap (FHS minus naive) {results['var_gap']:.6f}")
    print(f"ES gap (FHS minus naive) {results['es_gap']:.6f}")


if __name__ == "__main__":
    main()
