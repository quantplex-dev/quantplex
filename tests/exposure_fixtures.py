"""Synthetic exposure fixtures. Identifiers are fictional and have valid check digits."""

from __future__ import annotations

from datetime import date

import pandas as pd

from schema_fixtures import (
    AS_OF,
    PARAMETERS,
    SYNTHETIC_FIGI_ETF,
    SYNTHETIC_ISIN,
    SYNTHETIC_ISIN_B,
    TIMESTAMP,
)

# Additional fictional labels with valid check digits. Not real securities.
SYNTHETIC_ISIN_C = "QSQPLX000039"
SYNTHETIC_ISIN_D = "QSQPLX000047"
SYNTHETIC_FIGI_ETF_B = "QSGQPLXFND20"
SYNTHETIC_FIGI_LEV = "QSGSYNTH0017"
SYNTHETIC_CASH = "CASH"

BASE_CURRENCY = "USD"
FX_RATES = {"USD": 1.0, "EUR": 1.25}
STALE_AS_OF = date(2026, 12, 10)


def long_short_positions_frame() -> pd.DataFrame:
    """Hand-computed book: 800 USD, 400 EUR, and a 300 USD short."""
    return pd.DataFrame(
        {
            "identifier_kind": ["ISIN", "ISIN", "ISIN"],
            "quantity": [8.0, 4.0, -3.0],
            "market_value": [800.0, 400.0, -300.0],
            "weight": [0.8, 0.4, -0.3],
            "currency": ["USD", "EUR", "USD"],
        },
        index=pd.Index([SYNTHETIC_ISIN, SYNTHETIC_ISIN_B, SYNTHETIC_ISIN_C], name="identifier"),
    )


def lookthrough_positions_frame() -> pd.DataFrame:
    """Direct name plus an ETF that also holds that name."""
    return pd.DataFrame(
        {
            "identifier_kind": ["ISIN", "FIGI"],
            "quantity": [4.0, 6.0],
            "market_value": [400.0, 600.0],
            "weight": [0.4, 0.6],
            "currency": ["USD", "USD"],
        },
        index=pd.Index([SYNTHETIC_ISIN, SYNTHETIC_FIGI_ETF], name="identifier"),
    )


def etf_constituents_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "identifier_kind": ["ISIN", "ISIN"],
            "weight": [0.5, 0.5],
            "shares": [10.0, 10.0],
            "market_value": [300.0, 300.0],
            "currency": ["USD", "USD"],
        },
        index=pd.Index([SYNTHETIC_ISIN, SYNTHETIC_ISIN_B], name="identifier"),
    )


def residual_constituents_frame() -> pd.DataFrame:
    """Weights sum to 0.97; cash is an explicit residual identifier."""
    return pd.DataFrame(
        {
            "identifier_kind": ["ISIN", "ISIN", "TICKER"],
            "weight": [0.50, 0.45, 0.02],
            "shares": [10.0, 9.0, 1.0],
            "market_value": [300.0, 270.0, 12.0],
            "currency": ["USD", "USD", "USD"],
        },
        index=pd.Index(
            [SYNTHETIC_ISIN, SYNTHETIC_ISIN_B, SYNTHETIC_CASH],
            name="identifier",
        ),
    )


def leveraged_positions_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "identifier_kind": ["FIGI"],
            "quantity": [2.0],
            "market_value": [200.0],
            "weight": [1.0],
            "currency": ["USD"],
        },
        index=pd.Index([SYNTHETIC_FIGI_LEV], name="identifier"),
    )


def inverse_constituents_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "identifier_kind": ["ISIN"],
            "weight": [1.0],
            "shares": [5.0],
            "market_value": [200.0],
            "currency": ["USD"],
        },
        index=pd.Index([SYNTHETIC_ISIN], name="identifier"),
    )


def make_positions(frame: pd.DataFrame, *, as_of: object = AS_OF):
    from quantplex.risk.schema import Positions

    return Positions.from_table(
        frame,
        as_of=as_of,
        timestamp=TIMESTAMP,
        parameters=PARAMETERS,
    )


def make_constituents(
    frame: pd.DataFrame,
    *,
    etf: str,
    as_of: object = AS_OF,
):
    from quantplex.risk.schema import Constituents

    return Constituents.from_table(
        frame,
        etf=etf,
        etf_kind="FIGI",
        as_of=as_of,
        timestamp=TIMESTAMP,
        parameters=PARAMETERS,
    )
