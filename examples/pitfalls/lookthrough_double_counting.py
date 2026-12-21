"""Holding an ETF and its constituent without look-through hides concentration.

A book that holds 400 of a name and 600 of an ETF that is half that name
shows a 40 percent direct weight. After look-through the same name is 70
percent of NAV. Adding the ETF market value on top of its constituents
double-counts NAV: 400 + 600 + 300 + 300 = 1600 instead of 1000.

    python examples/pitfalls/lookthrough_double_counting.py

The figures are the ones quoted in docs/chapters/exposure.md. The naive
arithmetic uses NumPy only. ``quantplex.risk.exposure`` reconciles to NAV
when the ``risk`` extra is installed.
"""

from __future__ import annotations

from datetime import UTC, date, datetime

import numpy as np

DIRECT = 400.0
ETF = 600.0
CONSTITUENT_WEIGHT = 0.5
NAV = DIRECT + ETF
LOOKED_THROUGH_NAME = DIRECT + ETF * CONSTITUENT_WEIGHT
LOOKED_THROUGH_OTHER = ETF * CONSTITUENT_WEIGHT
NAIVE_DIRECT_WEIGHT = DIRECT / NAV
TRUE_NAME_WEIGHT = LOOKED_THROUGH_NAME / NAV
DOUBLE_COUNTED_NAV = DIRECT + ETF + ETF * CONSTITUENT_WEIGHT + ETF * CONSTITUENT_WEIGHT

AS_OF = date(2026, 12, 18)
TIMESTAMP = datetime(2026, 12, 18, 21, 0, tzinfo=UTC)
PARAMETERS = {"conventions": "quantplex.risk.exposure.v1", "seed": 7}
NAME = "QSQPLX000013"
OTHER = "QSQPLX000021"
FUND = "QSGQPLXFND11"


def naive_results() -> dict[str, object]:
    """Return the naive concentration and double-counting figures."""
    extra = _risk_extra_available()
    reconciled = False
    looked_through_name = float("nan")
    looked_through_nav = float("nan")
    gap = float("nan")
    if extra:
        reconciled, looked_through_name, looked_through_nav, gap = _library_look_through()
    return {
        "direct": DIRECT,
        "etf": ETF,
        "nav": NAV,
        "naive_direct_weight": NAIVE_DIRECT_WEIGHT,
        "true_name_weight": TRUE_NAME_WEIGHT,
        "looked_through_name": LOOKED_THROUGH_NAME,
        "looked_through_other": LOOKED_THROUGH_OTHER,
        "double_counted_nav": DOUBLE_COUNTED_NAV,
        "risk_extra": extra,
        "library_reconciled": reconciled,
        "library_name_market_value": looked_through_name,
        "library_nav": looked_through_nav,
        "library_gap": gap,
    }


def _risk_extra_available() -> bool:
    try:
        from quantplex.risk._optional import risk_extra_installed
    except ImportError:
        return False
    return bool(risk_extra_installed())


def _library_look_through() -> tuple[bool, float, float, float]:
    import pandas as pd

    from quantplex.risk.exposure import look_through
    from quantplex.risk.schema import Constituents, Positions

    positions = Positions.from_table(
        pd.DataFrame(
            {
                "identifier_kind": ["ISIN", "FIGI"],
                "quantity": [4.0, 6.0],
                "market_value": [DIRECT, ETF],
                "weight": [0.4, 0.6],
                "currency": ["USD", "USD"],
            },
            index=pd.Index([NAME, FUND], name="identifier"),
        ),
        as_of=AS_OF,
        timestamp=TIMESTAMP,
        parameters=PARAMETERS,
    )
    constituents = Constituents.from_table(
        pd.DataFrame(
            {
                "identifier_kind": ["ISIN", "ISIN"],
                "weight": [CONSTITUENT_WEIGHT, CONSTITUENT_WEIGHT],
                "shares": [10.0, 10.0],
                "market_value": [300.0, 300.0],
                "currency": ["USD", "USD"],
            },
            index=pd.Index([NAME, OTHER], name="identifier"),
        ),
        etf=FUND,
        etf_kind="FIGI",
        as_of=AS_OF,
        timestamp=TIMESTAMP,
        parameters=PARAMETERS,
    )
    report = look_through(
        positions,
        {FUND: constituents},
        etfs={FUND},
        base_currency="USD",
        fx_rates={"USD": 1.0},
        timestamp=TIMESTAMP,
        parameters=PARAMETERS,
        nav=NAV,
    )
    name_mv = float(report.holdings.loc[NAME, "market_value"])
    return (
        bool(np.isclose(report.gap, 0.0) and np.isclose(report.looked_through_market_value, NAV)),
        name_mv,
        float(report.nav),
        float(report.gap),
    )


def main() -> None:
    results = naive_results()
    assert np.isclose(float(results["naive_direct_weight"]), 0.4)
    assert np.isclose(float(results["true_name_weight"]), 0.7)
    assert np.isclose(float(results["double_counted_nav"]), 1600.0)
    assert np.isclose(float(results["nav"]), 1000.0)
    if results["risk_extra"]:
        assert results["library_reconciled"]
        assert np.isclose(float(results["library_name_market_value"]), 700.0)
        assert np.isclose(float(results["library_gap"]), 0.0)
    print("naive direct weight", results["naive_direct_weight"])
    print("true single-name weight after look-through", results["true_name_weight"])
    print("NAV", results["nav"])
    print(
        "double-counted NAV if ETF is added on top of constituents", results["double_counted_nav"]
    )
    if results["risk_extra"]:
        print("quantplex.risk.exposure reconciled look-through NAV", results["library_nav"])
        print("looked-through name market value", results["library_name_market_value"])
    else:
        print("quantplex[risk] is not installed; library look-through skipped")


if __name__ == "__main__":
    main()
