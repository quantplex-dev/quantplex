"""Synthetic schema fixtures. Identifiers are fictional and have valid check digits."""

from __future__ import annotations

from datetime import UTC, date, datetime

import pandas as pd

# Fictional labels. Not real securities and not vendor master data.
SYNTHETIC_ISIN = "QSQPLX000013"
SYNTHETIC_ISIN_B = "QSQPLX000021"
SYNTHETIC_CUSIP = "QPLX00010"
SYNTHETIC_SEDOL = "BQPLX11"
SYNTHETIC_FIGI = "QSGQPLX00017"
SYNTHETIC_FIGI_ETF = "BSGSYNTH0013"
SYNTHETIC_TICKER = "QPXA"
SYNTHETIC_TICKER_B = "QPXB"

AS_OF = date(2026, 12, 18)
TIMESTAMP = datetime(2026, 12, 18, 21, 0, tzinfo=UTC)
PARAMETERS = {"conventions": "quantplex.risk.schema.v1", "seed": 7}


def positions_frame() -> pd.DataFrame:
    frame = pd.DataFrame(
        {
            "identifier_kind": ["ISIN", "ISIN"],
            "quantity": [10.0, 4.0],
            "market_value": [1000.0, 400.0],
            "weight": [0.7, 0.3],
            "currency": ["USD", "USD"],
        },
        index=pd.Index([SYNTHETIC_ISIN, SYNTHETIC_ISIN_B], name="identifier"),
    )
    return frame


def constituents_frame() -> pd.DataFrame:
    frame = pd.DataFrame(
        {
            "identifier_kind": ["ISIN", "CUSIP"],
            "weight": [0.6, 0.4],
            "shares": [12.0, 8.0],
            "market_value": [600.0, 400.0],
            "currency": ["USD", "USD"],
        },
        index=pd.Index([SYNTHETIC_ISIN, SYNTHETIC_CUSIP], name="identifier"),
    )
    return frame
