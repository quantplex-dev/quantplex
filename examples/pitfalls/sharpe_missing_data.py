"""Naive Sharpe ratio when one price is missing.

The figures are pandas and NumPy results. quantplex 0.0.2 has no Sharpe
function; this file does not import one.

    python examples/pitfalls/sharpe_missing_data.py

The series and the rounded ratios are the ones quoted in
docs/chapters/risk-adjusted-performance.md. NumPy 2.5.5 and pandas 3.1.2
are the versions those quotes were measured on.
"""

from __future__ import annotations

import math
import warnings

import numpy as np
import pandas as pd

import quantplex as qpx

# Used only by this naive calculation. Not a library default.
RISK_FREE = 0.04
PERIODS = 252


def _check_stack() -> None:
    if np.__version__ != "2.5.5" or pd.__version__ != "3.1.2":
        raise RuntimeError(
            "sharpe_missing_data.py was measured on NumPy 2.5.5 and pandas 3.1.2; "
            f"this environment has NumPy {np.__version__} and pandas {pd.__version__}"
        )


def pandas_sharpe(returns: pd.Series, *, risk_free: float, periods: int) -> float:
    """Same arithmetic as ``pure_python_sharpe``, via pandas (sample std, skipna)."""
    excess = returns - risk_free / periods
    return float(excess.mean() / excess.std() * np.sqrt(periods))


def pure_python_sharpe(returns: list[float], *, risk_free: float, periods: int) -> float:
    """Annualised Sharpe. ``risk_free`` is an annual rate, subtracted per period."""
    excess = [value - risk_free / periods for value in returns]
    mean = sum(excess) / len(excess)
    variance = sum((value - mean) ** 2 for value in excess) / (len(excess) - 1)
    return mean / math.sqrt(variance) * math.sqrt(periods)


def build_prices() -> pd.Series:
    generator = np.random.default_rng(0)
    index = pd.bdate_range("2024-01-01", periods=252)
    shocks = generator.normal(0.0005, 0.01, 252)
    return pd.Series(100 * (1 + shocks).cumprod(), index=index)


def naive_results() -> dict[str, object]:
    """Compute the naive cases. Does not call quantplex."""
    _check_stack()
    warnings.simplefilter("ignore", RuntimeWarning)
    price = build_prices()
    convention = {"risk_free": RISK_FREE, "periods": PERIODS}

    clean = price.pct_change().dropna()
    gap = price.copy()
    gap.iloc[100] = np.nan
    filled = gap.fillna(0).pct_change()
    filled_body = filled.iloc[1:]
    dropped = filled.replace([np.inf, -np.inf], np.nan).dropna()
    one_nan = price.pct_change().dropna()
    one_nan.iloc[100] = np.nan
    from_gap = gap.pct_change()
    forward = gap.ffill().pct_change().dropna()
    finite = one_nan.dropna()

    return {
        "gap_day": str(price.index[100].date()),
        "clean_sharpe": pandas_sharpe(clean, **convention),
        "clean_n": int(clean.count()),
        "pure_clean_sharpe": pure_python_sharpe([float(value) for value in clean], **convention),
        "filled_min": float(filled.min()),
        "filled_has_posinf": bool(np.isposinf(filled.to_numpy()).any()),
        "sharpe_inf_kept": pandas_sharpe(filled_body, **convention),
        "pure_inf_kept": pure_python_sharpe(
            [float(value) for value in filled_body], **convention
        ),
        "sharpe_inf_dropped": pandas_sharpe(dropped, **convention),
        "skipped_sharpe": pandas_sharpe(one_nan, **convention),
        "skipped_count": int(one_nan.count()),
        "skipped_length": int(len(one_nan)),
        "pure_skipped": pure_python_sharpe([float(value) for value in one_nan], **convention),
        "pct_change_nan_count": int(from_gap.isna().sum()),
        "pct_change_nan_positions": [
            int(index) for index in np.flatnonzero(from_gap.isna().to_numpy())
        ],
        "fillna_return_sharpe": pandas_sharpe(one_nan.fillna(0), **convention),
        "ffill_gap_return": float(forward.iloc[99]),
        "ffill_sharpe": pandas_sharpe(forward, **convention),
        "numpy_mean_is_nan": bool(np.isnan(np.mean(one_nan.to_numpy()))),
        "pandas_mean_is_nan": bool(np.isnan(one_nan.mean())),
        "pandas_std": float(finite.std()),
        "numpy_std_population": float(np.std(finite.to_numpy())),
        "numpy_std_sample": float(np.std(finite.to_numpy(), ddof=1)),
        "quantplex_version": qpx.__version__,
        "quantplex_public_names": [name for name in dir(qpx) if not name.startswith("_")],
    }


def main() -> None:
    results = naive_results()
    assert results["gap_day"] == "2024-05-20"
    assert results["clean_n"] == 251
    assert round(results["clean_sharpe"], 3) == 0.443
    assert math.isclose(results["clean_sharpe"], results["pure_clean_sharpe"])
    assert results["filled_min"] == -1.0
    assert results["filled_has_posinf"]
    assert math.isnan(results["sharpe_inf_kept"])
    assert math.isnan(results["pure_inf_kept"])
    assert round(results["sharpe_inf_dropped"], 3) == -0.936
    assert round(results["skipped_sharpe"], 3) == 0.381
    assert results["skipped_count"] == 250
    assert results["skipped_length"] == 251
    assert math.isnan(results["pure_skipped"])
    assert results["pct_change_nan_count"] == 3
    assert results["pct_change_nan_positions"] == [0, 100, 101]
    assert round(results["fillna_return_sharpe"], 3) == 0.379
    assert results["ffill_gap_return"] == 0.0
    assert round(results["ffill_sharpe"], 3) == 0.442
    assert results["numpy_mean_is_nan"]
    assert not results["pandas_mean_is_nan"]
    assert results["pandas_std"] != results["numpy_std_population"]
    assert math.isclose(results["pandas_std"], results["numpy_std_sample"])
    assert results["quantplex_public_names"] == []
    assert not hasattr(qpx, "sharpe_ratio")
    print("clean Sharpe", round(results["clean_sharpe"], 3), "n", results["clean_n"])
    print("fillna(0) min", results["filled_min"], "inf kept NaN", "dropped", round(results["sharpe_inf_dropped"], 3))
    print("one NaN return", round(results["skipped_sharpe"], 3), "using", results["skipped_count"], "of", results["skipped_length"])
    print("pct_change NaNs", results["pct_change_nan_count"])
    print("fillna(0) on returns", round(results["fillna_return_sharpe"], 3))
    print("ffill gap return", results["ffill_gap_return"], "Sharpe", round(results["ffill_sharpe"], 3))
    print("quantplex", results["quantplex_version"], "has no Sharpe function")


if __name__ == "__main__":
    main()
