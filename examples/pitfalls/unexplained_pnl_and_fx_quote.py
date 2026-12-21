"""Unexplained P&L is never absorbed, and FX is quoted base-per-local.

The figures are QuantPlex tracking results on a synthetic book.

    python examples/pitfalls/unexplained_pnl_and_fx_quote.py

FX rates are base currency units per 1 unit of local currency. A EUR
price of 50 with fx 1.25 is 62.5 USD. Quoting the inverse, 0.80, is the
wrong direction and understates the translated amount.
"""

from __future__ import annotations

from datetime import UTC, date, datetime

import pandas as pd

from quantplex.risk._optional import RiskExtraError, risk_extra_installed

AS_OF = date(2026, 12, 18)
TIMESTAMP = datetime(2026, 12, 18, 21, 0, tzinfo=UTC)
ISIN = "QSQPLX000013"
ISIN_B = "QSQPLX000021"


def _holdings() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "identifier_kind": ["ISIN", "ISIN"],
            "quantity": [10.0, 4.0],
            "currency": ["USD", "EUR"],
        },
        index=pd.Index([ISIN, ISIN_B], name="identifier"),
    )


def _prices(*, fx_end: float = 1.25) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "identifier_kind": ["ISIN", "ISIN"],
            "currency": ["USD", "EUR"],
            "price_start": [100.0, 50.0],
            "price_end": [110.0, 55.0],
            "fx_start": [1.0, 1.20],
            "fx_end": [1.0, fx_end],
        },
        index=pd.Index([ISIN, ISIN_B], name="identifier"),
    )


def _empty_trades() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "identifier": pd.Series(dtype="string"),
            "identifier_kind": pd.Series(dtype="string"),
            "quantity": pd.Series(dtype="float64"),
            "exec_price": pd.Series(dtype="float64"),
            "currency": pd.Series(dtype="string"),
            "fx_exec": pd.Series(dtype="float64"),
        },
        index=pd.Index([], name="trade_id", dtype="string"),
    )


def _cashflows() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "kind": ["income", "fee"],
            "amount": [8.0, 3.0],
            "currency": ["USD", "USD"],
            "fx_rate": [1.0, 1.0],
        },
        index=pd.Index(["C1", "C2"], name="cashflow_id"),
    )


def pitfall_results() -> dict[str, float | str]:
    """Return the quoted unexplained-P&L and FX-direction figures."""
    from quantplex.risk.tracking import pnl_attribution

    holdings = _holdings()
    prices = _prices()
    trades = _empty_trades()
    cashflows = _cashflows()
    report = pnl_attribution(
        holdings,
        prices,
        trades,
        cashflows,
        holdings,
        prices,
        trades,
        cashflows,
        holdings,
        prices,
        trades,
        cashflows,
        {"nav_start": 1000.0, "nav_end": 1141.0, "net_flows": 0.0, "currency": "USD"},
        base_currency="USD",
        tolerance=0.01,
        simulation_assumptions={
            "fill_price": "end_of_day_close",
            "costs": "explicit_fee_rows",
            "timing": "same_day_close",
        },
        as_of=AS_OF,
        timestamp=TIMESTAMP,
    )
    correct_fx_value = 50.0 * 1.25
    inverted_fx_value = 50.0 * 0.80
    return {
        "live_pnl": float(report.live_pnl),
        "target_pnl": float(report.target_pnl),
        "simulation_friction": float(report.simulation_friction),
        "live_slippage": float(report.live_slippage),
        "ledger_pnl": float(report.ledger_pnl),
        "unexplained": float(report.unexplained),
        "status": report.status,
        "correct_fx_value": correct_fx_value,
        "inverted_fx_value": inverted_fx_value,
    }


def main() -> None:
    if not risk_extra_installed():
        raise RiskExtraError(
            "examples/pitfalls/unexplained_pnl_and_fx_quote.py requires "
            'quantplex[risk]. Install it with: pip install "quantplex[risk]".'
        )
    results = pitfall_results()
    print(f"live P&L {results['live_pnl']}")
    print(f"target P&L {results['target_pnl']}")
    print(f"simulation friction {results['simulation_friction']}")
    print(f"live slippage {results['live_slippage']}")
    print(f"ledger P&L {results['ledger_pnl']}")
    print(f"unexplained {results['unexplained']}")
    print(f"status {results['status']}")
    print(f"EUR 50 at fx 1.25 is {results['correct_fx_value']} USD")
    print(f"EUR 50 at inverted fx 0.80 is {results['inverted_fx_value']} USD")


if __name__ == "__main__":
    main()
