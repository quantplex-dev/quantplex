"""Synthetic tracking fixtures. Identifiers are fictional and have valid check digits."""

from __future__ import annotations

from datetime import UTC, datetime

from schema_fixtures import SYNTHETIC_ISIN, SYNTHETIC_ISIN_B

BASE_CURRENCY = "USD"
TOLERANCE = 1e-9
SIMULATION_ASSUMPTIONS = {
    "fill_price": "end_of_day_close",
    "costs": "explicit_fee_rows",
    "timing": "same_day_close",
}

# Hand-computed base-currency P&L.
# Target mark: 10*(110-100) + 4*(55*1.25 - 50*1.20) = 100 + 35 = 135
# Target cash: +8 - 3 = 5 → P&L_T = 140
# Simulated trade: 2*(110-108) = 4, extra fee 1 → P&L_S = 143
# Live trade: 2*(110-109) = 2, fee 4.5 → P&L_L = 140.5
TARGET_PNL = 140.0
SIMULATED_PNL = 143.0
LIVE_PNL = 140.5
SIMULATION_FRICTION = SIMULATED_PNL - TARGET_PNL
LIVE_SLIPPAGE = LIVE_PNL - SIMULATED_PNL
LEDGER_NAV_START = 1000.0
LEDGER_NAV_END = 1140.5
LEDGER_NET_FLOWS = 0.0
LEDGER_PNL = LEDGER_NAV_END - LEDGER_NAV_START - LEDGER_NET_FLOWS


def holdings_frame(*, reverse: bool = False):
    import pandas as pd

    identifiers = [SYNTHETIC_ISIN, SYNTHETIC_ISIN_B]
    kinds = ["ISIN", "ISIN"]
    quantity = [10.0, 4.0]
    currency = ["USD", "EUR"]
    if reverse:
        identifiers = list(reversed(identifiers))
        kinds = list(reversed(kinds))
        quantity = list(reversed(quantity))
        currency = list(reversed(currency))
    return pd.DataFrame(
        {
            "identifier_kind": kinds,
            "quantity": quantity,
            "currency": currency,
        },
        index=pd.Index(identifiers, name="identifier"),
    )


def prices_frame(*, reverse: bool = False):
    import pandas as pd

    identifiers = [SYNTHETIC_ISIN, SYNTHETIC_ISIN_B]
    kinds = ["ISIN", "ISIN"]
    currency = ["USD", "EUR"]
    price_start = [100.0, 50.0]
    price_end = [110.0, 55.0]
    fx_start = [1.0, 1.20]
    fx_end = [1.0, 1.25]
    if reverse:
        identifiers = list(reversed(identifiers))
        kinds = list(reversed(kinds))
        currency = list(reversed(currency))
        price_start = list(reversed(price_start))
        price_end = list(reversed(price_end))
        fx_start = list(reversed(fx_start))
        fx_end = list(reversed(fx_end))
    return pd.DataFrame(
        {
            "identifier_kind": kinds,
            "currency": currency,
            "price_start": price_start,
            "price_end": price_end,
            "fx_start": fx_start,
            "fx_end": fx_end,
        },
        index=pd.Index(identifiers, name="identifier"),
    )


def empty_trades_frame():
    import pandas as pd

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


def trades_frame(*, exec_price: float, reverse: bool = False):
    import pandas as pd

    trade_ids = ["T1"]
    identifier = [SYNTHETIC_ISIN]
    if reverse:
        trade_ids = list(reversed(trade_ids))
        identifier = list(reversed(identifier))
    return pd.DataFrame(
        {
            "identifier": identifier,
            "identifier_kind": ["ISIN"],
            "quantity": [2.0],
            "exec_price": [exec_price],
            "currency": ["USD"],
            "fx_exec": [1.0],
        },
        index=pd.Index(trade_ids, name="trade_id"),
    )


def empty_cashflows_frame():
    import pandas as pd

    return pd.DataFrame(
        {
            "kind": pd.Series(dtype="string"),
            "amount": pd.Series(dtype="float64"),
            "currency": pd.Series(dtype="string"),
            "fx_rate": pd.Series(dtype="float64"),
        },
        index=pd.Index([], name="cashflow_id", dtype="string"),
    )


def empty_holdings_frame():
    import pandas as pd

    return pd.DataFrame(
        {
            "identifier_kind": pd.Series(dtype="string"),
            "quantity": pd.Series(dtype="float64"),
            "currency": pd.Series(dtype="string"),
        },
        index=pd.Index([], name="identifier", dtype="string"),
    )


def cashflows_frame(*, fee: float, reverse: bool = False):
    import pandas as pd

    ids = ["C1", "C2"]
    kinds = ["income", "fee"]
    amounts = [8.0, fee]
    if reverse:
        ids = list(reversed(ids))
        kinds = list(reversed(kinds))
        amounts = list(reversed(amounts))
    return pd.DataFrame(
        {
            "kind": kinds,
            "amount": amounts,
            "currency": ["USD", "USD"],
            "fx_rate": [1.0, 1.0],
        },
        index=pd.Index(ids, name="cashflow_id"),
    )


def ledger_mapping(*, nav_end: float = LEDGER_NAV_END) -> dict[str, object]:
    return {
        "nav_start": LEDGER_NAV_START,
        "nav_end": nav_end,
        "net_flows": LEDGER_NET_FLOWS,
        "currency": BASE_CURRENCY,
    }


def returns_frame(*, reverse: bool = False, unit: str = "decimal"):
    import pandas as pd

    stamps = [
        datetime(2026, 12, 14, 21, 0, tzinfo=UTC),
        datetime(2026, 12, 15, 21, 0, tzinfo=UTC),
        datetime(2026, 12, 16, 21, 0, tzinfo=UTC),
        datetime(2026, 12, 17, 21, 0, tzinfo=UTC),
        datetime(2026, 12, 18, 21, 0, tzinfo=UTC),
    ]
    live = [0.010, 0.020, -0.010, 0.000, 0.030]
    target = [0.000, 0.010, -0.020, 0.010, 0.020]
    simulated = [0.005, 0.015, -0.015, 0.005, 0.025]
    if unit == "percent":
        live = [value * 100.0 for value in live]
        target = [value * 100.0 for value in target]
        simulated = [value * 100.0 for value in simulated]
    if reverse:
        stamps = list(reversed(stamps))
        live = list(reversed(live))
        target = list(reversed(target))
        simulated = list(reversed(simulated))
    index = pd.DatetimeIndex(stamps, name="timestamp")
    return pd.DataFrame(
        {"live": live, "target": target, "simulated": simulated},
        index=index,
    )


def local_returns_frame():
    frame = returns_frame()
    frame["fx_start"] = [1.20, 1.21, 1.22, 1.23, 1.24]
    frame["fx_end"] = [1.21, 1.22, 1.23, 1.24, 1.25]
    return frame
