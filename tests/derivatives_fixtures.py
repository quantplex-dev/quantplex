"""Synthetic option-contract fixtures. Identifiers are fictional."""

from __future__ import annotations

from datetime import date

from schema_fixtures import SYNTHETIC_ISIN, SYNTHETIC_ISIN_B, SYNTHETIC_TICKER

VALUATION_DATE = date(2026, 1, 15)
EXPIRY_1Y = "2027-01-15"
EXPIRY_SHORT = "2026-02-16"
PARAMETERS = {"conventions": "quantplex.risk.derivatives.v1", "seed": 7}


def option_contracts_frame():
    import pandas as pd

    return pd.DataFrame(
        {
            "identifier_kind": ["ISIN", "ISIN", "TICKER"],
            "option_type": ["call", "put", "call"],
            "exercise_style": ["european", "european", "european"],
            "spot": [100.0, 100.0, 50.0],
            "strike": [100.0, 110.0, 55.0],
            "volatility": [0.20, 0.25, 0.30],
            "expiry": [EXPIRY_1Y, EXPIRY_SHORT, EXPIRY_1Y],
            "contract_multiplier": [1.0, 100.0, 10.0],
        },
        index=pd.Index([SYNTHETIC_ISIN, SYNTHETIC_ISIN_B, SYNTHETIC_TICKER], name="identifier"),
    )


def option_iv_frame(prices: list[float]):
    frame = option_contracts_frame().drop(columns=["volatility"])
    frame.insert(5, "market_price", prices)
    return frame


def option_book_frame():
    frame = option_contracts_frame()
    frame["quantity"] = [10.0, -2.0, 2.0]
    return frame


def market_frame(*, reverse: bool = False):
    import pandas as pd

    identifiers = [SYNTHETIC_ISIN, SYNTHETIC_ISIN_B, SYNTHETIC_TICKER]
    spots = [100.0, 100.0, 50.0]
    vols = [0.20, 0.25, 0.30]
    kinds = ["ISIN", "ISIN", "TICKER"]
    if reverse:
        identifiers = list(reversed(identifiers))
        spots = list(reversed(spots))
        vols = list(reversed(vols))
        kinds = list(reversed(kinds))
    return pd.DataFrame(
        {"identifier_kind": kinds, "spot": spots, "volatility": vols},
        index=pd.Index(identifiers, name="identifier"),
    )
