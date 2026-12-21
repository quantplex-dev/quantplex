"""Mixing percent and decimal units scales variance by 10,000.

A decimal volatility of 0.20 is a 20 percent volatility. Squaring the
percent figure as though it were a decimal variance multiplies variance
by 100 squared, which is 10,000, and multiplies volatility by 100.

    python examples/pitfalls/percent_vs_decimal_units.py

The figures are the ones quoted in docs/chapters/factor-model.md.
``quantplex.risk`` rejects a declared unit mismatch when the ``risk``
extra is installed. It does not infer a unit from the magnitude of a
value. The naive arithmetic uses NumPy only.
"""

from __future__ import annotations

import importlib.util
import math
from datetime import UTC, date, datetime

import numpy as np

DECIMAL_VOL = 0.20
PERCENT_VOL = 20.0
WEIGHT = 1.0
EXPOSURE = 1.0
FACTOR_VARIANCE_DECIMAL = 0.04
SPECIFIC_VARIANCE_DECIMAL = DECIMAL_VOL * DECIMAL_VOL
TOTAL_VARIANCE_DECIMAL = FACTOR_VARIANCE_DECIMAL + SPECIFIC_VARIANCE_DECIMAL
TOTAL_VOL_DECIMAL = float(np.sqrt(TOTAL_VARIANCE_DECIMAL))

NAIVE_PERCENT_VARIANCE = FACTOR_VARIANCE_DECIMAL + PERCENT_VOL * PERCENT_VOL
VARIANCE_RATIO = (PERCENT_VOL * PERCENT_VOL) / SPECIFIC_VARIANCE_DECIMAL
VOL_RATIO = PERCENT_VOL / DECIMAL_VOL


def naive_results() -> dict[str, object]:
    """Return the naive percent-versus-decimal figures."""
    caught = False
    catch_message = ""
    extra = _risk_extra_available()
    if extra:
        caught, catch_message = _schema_rejects_percent_mismatch()
    return {
        "decimal_vol": DECIMAL_VOL,
        "percent_vol": PERCENT_VOL,
        "decimal_specific_variance": SPECIFIC_VARIANCE_DECIMAL,
        "naive_percent_specific_variance": PERCENT_VOL * PERCENT_VOL,
        "decimal_total_variance": TOTAL_VARIANCE_DECIMAL,
        "decimal_total_volatility": TOTAL_VOL_DECIMAL,
        "naive_mixed_variance": NAIVE_PERCENT_VARIANCE,
        "variance_ratio": VARIANCE_RATIO,
        "volatility_ratio": VOL_RATIO,
        "risk_extra": extra,
        "schema_caught_mismatch": caught,
        "schema_message": catch_message,
    }


def _risk_extra_available() -> bool:
    try:
        from quantplex.risk._optional import risk_extra_installed
    except ImportError:
        return False
    return bool(risk_extra_installed())


def _schema_rejects_percent_mismatch() -> tuple[bool, str]:
    import pandas as pd

    from quantplex.risk.schema import FactorModelBundle, ReturnUnitError

    identifier = "QSQPLX000013"
    exposures = pd.DataFrame(
        {"identifier_kind": ["ISIN"], "MKT": [EXPOSURE]},
        index=pd.Index([identifier], name="identifier"),
    )
    returns = pd.DataFrame(
        {"MKT": [0.01]},
        index=pd.DatetimeIndex(["2026-12-18"], name="date"),
    )
    covariance = pd.DataFrame(
        {"MKT": [FACTOR_VARIANCE_DECIMAL]},
        index=pd.Index(["MKT"], name="factor"),
    )
    specific = pd.DataFrame(
        {"identifier_kind": ["ISIN"], "specific_risk": [DECIMAL_VOL]},
        index=pd.Index([identifier], name="identifier"),
    )
    bundle = FactorModelBundle.from_tables(
        exposures=exposures,
        factor_returns=returns,
        factor_covariance=covariance,
        specific_risk=specific,
        as_of=date(2026, 12, 18),
        return_unit="decimal",
        annualisation_factor=1.0,
        timestamp=datetime(2026, 12, 18, 21, 0, tzinfo=UTC),
        parameters={"conventions": "quantplex.risk.schema.v1", "seed": 7},
    )
    holdings = pd.DataFrame(
        {"weight": [WEIGHT]},
        index=pd.Index([identifier], name="identifier"),
    )
    try:
        bundle.total_risk(
            holdings,
            return_unit="percent",
            annualisation_factor=1.0,
            timestamp=datetime(2026, 12, 18, 21, 0, tzinfo=UTC),
            parameters={"conventions": "quantplex.risk.schema.v1", "seed": 7},
        )
    except ReturnUnitError as exc:
        return True, str(exc)
    return False, ""


def _fmt(value: object) -> str:
    return f"{float(value):.2f}"


def main() -> None:
    results = naive_results()
    assert math.isclose(float(results["decimal_specific_variance"]), 0.04)
    assert math.isclose(float(results["naive_percent_specific_variance"]), 400.0)
    assert math.isclose(float(results["naive_mixed_variance"]), 400.04)
    assert math.isclose(float(results["variance_ratio"]), 10_000.0)
    assert math.isclose(float(results["volatility_ratio"]), 100.0)
    assert math.isclose(float(results["decimal_total_variance"]), 0.08)
    if results["risk_extra"]:
        assert results["schema_caught_mismatch"]
        assert "return unit" in str(results["schema_message"])
        assert importlib.util.find_spec("quantplex.risk.schema") is not None
    print("decimal specific variance", _fmt(results["decimal_specific_variance"]))
    print(
        "percent specific variance if units are mixed",
        _fmt(results["naive_percent_specific_variance"]),
    )
    print("naive mixed variance", _fmt(results["naive_mixed_variance"]))
    print("variance ratio", _fmt(results["variance_ratio"]))
    print("volatility ratio", _fmt(results["volatility_ratio"]))
    print("decimal total variance", _fmt(results["decimal_total_variance"]))
    if results["risk_extra"]:
        print("quantplex.risk rejected the declared unit mismatch:", results["schema_message"])
    else:
        print("quantplex[risk] is not installed; schema catch skipped")


if __name__ == "__main__":
    main()
