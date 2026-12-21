"""Synthetic schema fixtures. Identifiers are fictional and have valid check digits."""

from __future__ import annotations

from datetime import UTC, date, datetime

# Fictional labels. Not real securities and not vendor master data.
SYNTHETIC_ISIN = "QSQPLX000013"
SYNTHETIC_ISIN_B = "QSQPLX000021"
SYNTHETIC_CUSIP = "QPLX00010"
SYNTHETIC_SEDOL = "BQPLX11"
SYNTHETIC_FIGI = "QSGQPLX00017"
SYNTHETIC_FIGI_ETF = "QSGQPLXFND11"
SYNTHETIC_TICKER = "QPXA"
SYNTHETIC_TICKER_B = "QPXB"

AS_OF = date(2026, 12, 18)
TIMESTAMP = datetime(2026, 12, 18, 21, 0, tzinfo=UTC)
PARAMETERS = {"conventions": "quantplex.risk.schema.v1", "seed": 7}
INPUT_HASH = "a" * 64


def positions_frame():
    import pandas as pd

    return pd.DataFrame(
        {
            "identifier_kind": ["ISIN", "ISIN"],
            "quantity": [10.0, 4.0],
            "market_value": [1000.0, 400.0],
            "weight": [0.7, 0.3],
            "currency": ["USD", "USD"],
        },
        index=pd.Index([SYNTHETIC_ISIN, SYNTHETIC_ISIN_B], name="identifier"),
    )


def constituents_frame():
    import pandas as pd

    return pd.DataFrame(
        {
            "identifier_kind": ["ISIN", "CUSIP"],
            "weight": [0.6, 0.4],
            "shares": [12.0, 8.0],
            "market_value": [600.0, 400.0],
            "currency": ["USD", "USD"],
        },
        index=pd.Index([SYNTHETIC_ISIN, SYNTHETIC_CUSIP], name="identifier"),
    )


def ticker_positions_frame(labels: list[str]):
    import pandas as pd

    count = len(labels)
    return pd.DataFrame(
        {
            "identifier_kind": ["TICKER"] * count,
            "quantity": [1.0] * count,
            "market_value": [10.0] * count,
            "weight": [1.0 / count] * count,
            "currency": ["USD"] * count,
        },
        index=pd.Index(labels, name="identifier"),
    )
