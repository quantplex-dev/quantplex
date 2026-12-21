"""Kupiec can miss clustered VaR exceptions that Christoffersen catches.

The figures are QuantPlex VaR backtest results on a synthetic 250-day
99% sequence with four exceptions on four consecutive days.

    python examples/pitfalls/var_exception_clustering.py

Four exceptions over 250 days at 99% sit in the Basel green zone and do
not reject Kupiec's proportion-of-failures test. The same four exceptions
clustered on consecutive days reject Christoffersen independence and
conditional coverage. The quoted figures are the ones asserted by the
test suite.
"""

from __future__ import annotations

from datetime import UTC, datetime

import pandas as pd

from quantplex.risk._optional import RiskExtraError, risk_extra_installed

AS_OF_TIMESTAMP = datetime(2026, 12, 18, 21, 0, tzinfo=UTC)
N_OBS = 250
CONFIDENCE = 0.99
VAR_LEVEL = 0.02
CLUSTER_START = 100
N_CLUSTERED = 4


def clustered_backtest_inputs() -> tuple[pd.Series, pd.Series]:
    """Return decimal returns and a constant 99% VaR with four clustered hits."""
    index = pd.date_range("2024-01-02", periods=N_OBS, freq="B", tz="UTC")
    returns = pd.Series(0.001, index=index, name="return", dtype="float64")
    returns.iloc[CLUSTER_START : CLUSTER_START + N_CLUSTERED] = -0.05
    var = pd.Series(VAR_LEVEL, index=index, name="var", dtype="float64")
    return returns, var


def pitfall_results() -> dict[str, float | int | str | bool]:
    """Return the quoted Kupiec, Christoffersen, and Basel figures."""
    if not risk_extra_installed():
        raise RiskExtraError(
            "examples/pitfalls/var_exception_clustering.py requires the optional 'risk' extra"
        )
    from quantplex.risk.stress import basel_traffic_light, var_backtest

    returns, var = clustered_backtest_inputs()
    as_of = pd.Timestamp(returns.index[-1]) + pd.DateOffset(days=1)
    report = var_backtest(
        returns,
        var,
        confidence=CONFIDENCE,
        as_of=as_of,
        timestamp=AS_OF_TIMESTAMP,
    )
    basel = basel_traffic_light(
        n_exceptions=report.n_exceptions,
        n_obs=report.n_obs,
        confidence=CONFIDENCE,
        as_of=as_of,
        timestamp=AS_OF_TIMESTAMP,
    )
    if report.lr_ind is None or report.lr_cc is None:
        raise RuntimeError("clustered sequence must support Christoffersen")
    if report.ind_pvalue is None or report.cc_pvalue is None:
        raise RuntimeError("clustered sequence must support Christoffersen p-values")
    return {
        "n_obs": report.n_obs,
        "n_exceptions": report.n_exceptions,
        "expected_exceptions": report.expected_exceptions,
        "observed_rate": report.observed_rate,
        "lr_pof": report.lr_pof,
        "pof_pvalue": report.pof_pvalue,
        "n00": report.n00,
        "n01": report.n01,
        "n10": report.n10,
        "n11": report.n11,
        "lr_ind": report.lr_ind,
        "ind_pvalue": report.ind_pvalue,
        "lr_cc": report.lr_cc,
        "cc_pvalue": report.cc_pvalue,
        "basel_zone": basel.zone,
        "kupiec_does_not_reject": report.pof_pvalue > 0.05,
        "christoffersen_rejects": report.ind_pvalue < 0.05 and report.cc_pvalue < 0.05,
        "min_n_warning": report.min_n_warning,
    }


def main() -> None:
    results = pitfall_results()
    print(f"n_obs {results['n_obs']}")
    print(f"n_exceptions {results['n_exceptions']}")
    print(f"expected_exceptions {results['expected_exceptions']:.6f}")
    print(f"observed_rate {results['observed_rate']:.6f}")
    print(f"Kupiec LR_pof {results['lr_pof']:.6f}")
    print(f"Kupiec p-value {results['pof_pvalue']:.6f}")
    print(
        "transitions "
        f"n00={results['n00']} n01={results['n01']} n10={results['n10']} n11={results['n11']}"
    )
    print(f"Christoffersen LR_ind {results['lr_ind']:.6f}")
    print(f"Christoffersen independence p-value {results['ind_pvalue']:.6f}")
    print(f"Christoffersen LR_cc {results['lr_cc']:.6f}")
    print(f"Christoffersen conditional-coverage p-value {results['cc_pvalue']:.6f}")
    print(f"Basel zone {results['basel_zone']}")
    print(f"Kupiec does not reject at 5% {results['kupiec_does_not_reject']}")
    print(f"Christoffersen rejects at 5% {results['christoffersen_rejects']}")
    print(f"min_n_warning {results['min_n_warning']}")


if __name__ == "__main__":
    main()
