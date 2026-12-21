"""Kupiec, Christoffersen, and traffic-light VaR backtest contracts."""

from __future__ import annotations

import math
import time
from datetime import UTC, datetime

import pytest

pytest.importorskip("pandas")
pytest.importorskip("numpy")
pytest.importorskip("scipy")

import numpy as np
import pandas as pd
from scipy.stats import binom, binomtest, chi2

from quantplex.risk._optional import risk_extra_installed

TIMESTAMP = datetime(2026, 12, 18, 21, 0, tzinfo=UTC)
AS_OF = datetime(2025, 1, 2, 0, 0, tzinfo=UTC)

pytestmark = pytest.mark.skipif(
    not risk_extra_installed(),
    reason="quantplex[risk] is not installed",
)


def _backtest():
    import quantplex.risk.stress as stress

    return stress


def _index(n: int) -> pd.DatetimeIndex:
    return pd.date_range("2024-01-02", periods=n, freq="B", tz="UTC")


def _exceptions(flags: list[int]) -> pd.Series:
    return pd.Series(flags, index=_index(len(flags)), name="exception", dtype="int64")


def _xlog_ratio(count: int, numerator: float, denominator: float) -> float:
    if count == 0:
        return 0.0
    return count * math.log(numerator / denominator)


def _kupiec_reference(n_exceptions: int, n_obs: int, confidence: float) -> tuple[float, float]:
    p = 1.0 - confidence
    p_hat = n_exceptions / n_obs
    statistic = -2.0 * (
        _xlog_ratio(n_exceptions, p, p_hat)
        + _xlog_ratio(n_obs - n_exceptions, 1.0 - p, 1.0 - p_hat)
    )
    return statistic, float(chi2.sf(statistic, 1))


def _count_log(count: int, probability: float) -> float:
    if count == 0:
        return 0.0
    return count * math.log(probability)


def _christoffersen_reference(flags: list[int]) -> tuple[int, int, int, int, float, float]:
    n00 = n01 = n10 = n11 = 0
    for previous, current in zip(flags, flags[1:], strict=False):
        if previous == 0 and current == 0:
            n00 += 1
        elif previous == 0 and current == 1:
            n01 += 1
        elif previous == 1 and current == 0:
            n10 += 1
        else:
            n11 += 1
    n_transitions = n00 + n01 + n10 + n11
    pi = (n01 + n11) / n_transitions
    pi0 = n01 / (n00 + n01)
    pi1 = n11 / (n10 + n11)
    log_null = _count_log(n00 + n10, 1.0 - pi) + _count_log(n01 + n11, pi)
    log_alt = (
        _count_log(n00, 1.0 - pi0)
        + _count_log(n01, pi0)
        + _count_log(n10, 1.0 - pi1)
        + _count_log(n11, pi1)
    )
    statistic = -2.0 * (log_null - log_alt)
    if statistic < 0.0 and statistic > -1e-12:
        statistic = 0.0
    return n00, n01, n10, n11, statistic, float(chi2.sf(statistic, 1))


def test_kupiec_matches_reference_values() -> None:
    stress = _backtest()
    report = stress.kupiec_pof(
        n_exceptions=5,
        n_obs=250,
        confidence=0.99,
        as_of=AS_OF,
        timestamp=TIMESTAMP,
    )
    expected_lr, expected_p = _kupiec_reference(5, 250, 0.99)
    assert report.n_exceptions == 5
    assert report.n_obs == 250
    assert report.expected_exceptions == pytest.approx(2.5)
    assert report.observed_rate == pytest.approx(0.02)
    assert report.lr_pof == pytest.approx(expected_lr, rel=1e-12, abs=1e-12)
    assert report.pof_pvalue == pytest.approx(expected_p, rel=1e-12, abs=1e-12)
    assert report.lr_pof == pytest.approx(1.9568097882306779, rel=1e-12)
    assert report.pof_pvalue == pytest.approx(0.16185491719603276, rel=1e-12)
    assert report.min_n_warning is True
    assert report.min_n_warning_message is not None
    assert "low power" in report.min_n_warning_message
    report.verify()
    assert report.run.parameters["confidence"] == 0.99
    assert report.run.parameters["alpha"] == pytest.approx(0.01)
    assert report.run.timestamp == TIMESTAMP


def test_christoffersen_matches_reference_values() -> None:
    stress = _backtest()
    flags = [0] * 100 + [1, 1, 1, 1] + [0] * 146
    report = stress.christoffersen(
        _exceptions(flags),
        confidence=0.99,
        as_of=AS_OF,
        timestamp=TIMESTAMP,
    )
    n00, n01, n10, n11, lr_ind, ind_p = _christoffersen_reference(flags)
    lr_pof, pof_p = _kupiec_reference(4, 250, 0.99)
    assert (report.n00, report.n01, report.n10, report.n11) == (n00, n01, n10, n11)
    assert (report.n00, report.n01, report.n10, report.n11) == (244, 1, 1, 3)
    assert report.christoffersen_status == "ok"
    assert report.lr_ind == pytest.approx(lr_ind, rel=1e-12, abs=1e-12)
    assert report.ind_pvalue == pytest.approx(ind_p, rel=1e-12, abs=1e-12)
    assert report.lr_pof == pytest.approx(lr_pof, rel=1e-12, abs=1e-12)
    assert report.pof_pvalue == pytest.approx(pof_p, rel=1e-12, abs=1e-12)
    assert report.lr_cc == pytest.approx(lr_pof + lr_ind, rel=1e-12, abs=1e-12)
    assert report.cc_pvalue == pytest.approx(float(chi2.sf(lr_pof + lr_ind, 2)), rel=1e-12)
    assert report.lr_ind == pytest.approx(23.48755400276484, rel=1e-12)
    report.verify()


@pytest.mark.parametrize(
    ("n_exceptions", "n_obs", "confidence"),
    [
        (0, 250, 0.99),
        (250, 250, 0.99),
        (0, 10, 0.95),
        (10, 10, 0.95),
        (8, 100, 0.95),
    ],
)
def test_kupiec_zero_and_all_exceptions_are_finite(
    n_exceptions: int, n_obs: int, confidence: float
) -> None:
    stress = _backtest()
    report = stress.kupiec_pof(
        n_exceptions=n_exceptions,
        n_obs=n_obs,
        confidence=confidence,
        as_of=AS_OF,
        timestamp=TIMESTAMP,
    )
    expected_lr, expected_p = _kupiec_reference(n_exceptions, n_obs, confidence)
    assert math.isfinite(report.lr_pof)
    assert math.isfinite(report.pof_pvalue)
    assert report.lr_pof == pytest.approx(expected_lr, rel=1e-12, abs=1e-12)
    assert report.pof_pvalue == pytest.approx(expected_p, rel=1e-12, abs=1e-12)
    assert not math.isnan(report.lr_pof)


def test_zero_consecutive_exceptions_keep_independence_defined() -> None:
    stress = _backtest()
    flags = [0] * 50 + [1] + [0] * 50 + [1] + [0] * 50 + [1] + [0] * 50 + [1] + [0] * 46
    report = stress.var_backtest(
        exceptions=_exceptions(flags),
        confidence=0.99,
        as_of=AS_OF,
        timestamp=TIMESTAMP,
    )
    assert report.n11 == 0
    assert report.n01 > 0
    assert report.christoffersen_status == "ok"
    assert report.lr_ind is not None
    assert report.lr_cc is not None
    assert math.isfinite(report.lr_ind)
    assert math.isfinite(report.lr_cc)
    n00, n01, n10, n11, lr_ind, _ = _christoffersen_reference(flags)
    assert (report.n00, report.n01, report.n10, report.n11) == (n00, n01, n10, n11)
    assert report.lr_ind == pytest.approx(lr_ind, rel=1e-12, abs=1e-12)
    assert report.lr_cc == pytest.approx(report.lr_pof + report.lr_ind, rel=1e-12)


@pytest.mark.parametrize(
    ("flags", "status", "reason_part"),
    [
        ([0] * 20, "undefined", "n10 + n11 == 0"),
        ([1] * 20, "undefined", "n00 + n01 == 0"),
        ([1], "insufficient_data", "at least two"),
        ([0], "insufficient_data", "at least two"),
        ([0] * 19 + [1], "undefined", "n10 + n11 == 0"),
    ],
)
def test_christoffersen_undefined_and_insufficient_status(
    flags: list[int], status: str, reason_part: str
) -> None:
    stress = _backtest()
    report = stress.christoffersen(
        _exceptions(flags),
        confidence=0.99,
        as_of=AS_OF,
        timestamp=TIMESTAMP,
    )
    assert report.christoffersen_status == status
    assert report.christoffersen_reason is not None
    assert reason_part in report.christoffersen_reason
    assert report.lr_ind is None
    assert report.ind_pvalue is None
    assert report.lr_cc is None
    assert report.cc_pvalue is None
    assert report.summary.loc["christoffersen_ind", "status"] == status
    assert math.isfinite(report.lr_pof)


def test_single_exception_at_start_is_defined() -> None:
    stress = _backtest()
    flags = [1] + [0] * 19
    report = stress.christoffersen(
        _exceptions(flags),
        confidence=0.95,
        as_of=AS_OF,
        timestamp=TIMESTAMP,
    )
    assert report.n10 + report.n11 == 1
    assert report.n00 + report.n01 > 0
    assert report.christoffersen_status == "ok"
    assert report.lr_ind is not None
    assert math.isfinite(report.lr_ind)


def test_returns_and_var_align_by_utc_timestamp() -> None:
    stress = _backtest()
    index = _index(8)
    returns = pd.Series(
        [0.001, 0.001, -0.05, 0.001, 0.001, 0.001, 0.001, 0.001],
        index=index,
        dtype="float64",
    )
    var = pd.Series(0.02, index=index.tz_convert("US/Eastern"), dtype="float64")
    report = stress.var_backtest(
        returns,
        var,
        confidence=0.95,
        as_of=AS_OF,
        timestamp=TIMESTAMP,
    )
    assert report.n_exceptions == 1
    assert report.exceptions["exception"].tolist() == [0, 0, 1, 0, 0, 0, 0, 0]
    shuffled = var.copy()
    shuffled.index = index
    aligned = stress.var_backtest(
        returns,
        shuffled,
        confidence=0.95,
        as_of=AS_OF,
        timestamp=TIMESTAMP,
    )
    assert aligned.n_exceptions == 1


def test_rejects_invalid_backtest_inputs() -> None:
    stress = _backtest()
    flags = _exceptions([0, 1, 0, 0])
    with pytest.raises(stress.ConfidenceError):
        stress.var_backtest(exceptions=flags, confidence=1.0, as_of=AS_OF, timestamp=TIMESTAMP)
    naive = flags.copy()
    naive.index = naive.index.tz_localize(None)
    with pytest.raises(stress.ReturnIndexError):
        stress.var_backtest(exceptions=naive, confidence=0.99, as_of=AS_OF, timestamp=TIMESTAMP)
    duplicated = pd.Series([0, 1], index=pd.DatetimeIndex([flags.index[0], flags.index[0]]))
    with pytest.raises(stress.ReturnIndexError):
        stress.var_backtest(
            exceptions=duplicated, confidence=0.99, as_of=AS_OF, timestamp=TIMESTAMP
        )
    returns = pd.Series([0.01, -0.03, 0.0, 0.02], index=_index(4), dtype="float64")
    var = pd.Series([0.02, 0.02, 0.02, 0.02], index=_index(4), dtype="float64")
    with pytest.raises(stress.StressError, match="boolean"):
        stress.var_backtest(
            returns.astype(bool),
            var,
            confidence=0.99,
            as_of=AS_OF,
            timestamp=TIMESTAMP,
        )
    with pytest.raises(stress.StressError, match="float32"):
        stress.var_backtest(
            returns.astype("float32"),
            var,
            confidence=0.99,
            as_of=AS_OF,
            timestamp=TIMESTAMP,
        )
    infinite = returns.copy()
    infinite.iloc[1] = np.inf
    with pytest.raises(stress.StressError, match="finite"):
        stress.var_backtest(infinite, var, confidence=0.99, as_of=AS_OF, timestamp=TIMESTAMP)
    missing = returns.copy()
    missing.iloc[2] = np.nan
    with pytest.raises(Exception, match="missing"):
        stress.var_backtest(missing, var, confidence=0.99, as_of=AS_OF, timestamp=TIMESTAMP)
    with pytest.raises(stress.BacktestError, match="non-negative integer"):
        stress.kupiec_pof(
            n_exceptions=-1,
            n_obs=10,
            confidence=0.99,
            as_of=AS_OF,
            timestamp=TIMESTAMP,
        )
    with pytest.raises(stress.BacktestError, match="non-negative integer"):
        stress.kupiec_pof(
            n_exceptions=True,
            n_obs=10,
            confidence=0.99,
            as_of=AS_OF,
            timestamp=TIMESTAMP,
        )
    mismatched = var.copy()
    mismatched.index = pd.date_range("2024-01-03", periods=4, freq="B", tz="UTC")
    with pytest.raises(stress.ReturnIndexError, match="timestamp"):
        stress.var_backtest(returns, mismatched, confidence=0.99, as_of=AS_OF, timestamp=TIMESTAMP)


def test_library_hashes_and_read_only_tables() -> None:
    stress = _backtest()
    flags = _exceptions([0, 0, 1, 0, 1, 0, 0, 0])
    report = stress.var_backtest(
        exceptions=flags,
        confidence=0.95,
        as_of=AS_OF,
        timestamp=TIMESTAMP,
        parameters={"conventions": "caller", "seed": 99, "note": "kept"},
        input_hashes={"caller": "b" * 64},
    )
    assert report.run.parameters["seed"] == 0
    assert report.run.parameters["conventions"] == "quantplex.risk.stress.backtest.v1"
    assert report.run.parameters["note"] == "kept"
    assert report.run.input_hashes["caller"] == "b" * 64
    with pytest.raises(stress.StressError, match="reserved"):
        stress.var_backtest(
            exceptions=flags,
            confidence=0.95,
            as_of=AS_OF,
            timestamp=TIMESTAMP,
            input_hashes={"exceptions": "a" * 64},
        )
    returned = report.summary
    returned.loc["kupiec", "n_exceptions"] = 0
    assert report.n_exceptions != 0
    assert int(report.summary.loc["kupiec", "n_exceptions"]) == report.n_exceptions


@pytest.mark.parametrize(
    ("n_exceptions", "zone"),
    [(0, "green"), (4, "green"), (5, "yellow"), (9, "yellow"), (10, "red"), (15, "red")],
)
def test_basel_traffic_light_zones(n_exceptions: int, zone: str) -> None:
    stress = _backtest()
    report = stress.basel_traffic_light(
        n_exceptions=n_exceptions,
        n_obs=250,
        confidence=0.99,
        as_of=AS_OF,
        timestamp=TIMESTAMP,
    )
    assert report.zone == zone
    assert report.helper == "basel"
    report.verify()


@pytest.mark.parametrize(
    ("n_obs", "confidence"),
    [(249, 0.99), (251, 0.99), (250, 0.95), (250, 0.975), (100, 0.99)],
)
def test_basel_traffic_light_rejects_other_windows(n_obs: int, confidence: float) -> None:
    stress = _backtest()
    with pytest.raises(stress.TrafficLightError, match="250"):
        stress.basel_traffic_light(
            n_exceptions=4,
            n_obs=n_obs,
            confidence=confidence,
            as_of=AS_OF,
            timestamp=TIMESTAMP,
        )


def test_binomial_traffic_light_reproduces_basel_and_custom_cutoffs() -> None:
    stress = _backtest()
    for n_exceptions in range(0, 16):
        basel = stress.basel_traffic_light(
            n_exceptions=n_exceptions,
            n_obs=250,
            confidence=0.99,
            as_of=AS_OF,
            timestamp=TIMESTAMP,
        )
        binomial = stress.binomial_traffic_light(
            n_exceptions=n_exceptions,
            n_obs=250,
            confidence=0.99,
            as_of=AS_OF,
            timestamp=TIMESTAMP,
        )
        assert binomial.zone == basel.zone
        assert binomial.yellow_start == 5
        assert binomial.red_start == 10
        cdf = float(binom.cdf(n_exceptions, 250, 0.01))
        assert binomial.cdf == pytest.approx(cdf, rel=1e-12)
        upper = 1.0 if n_exceptions == 0 else float(binom.sf(n_exceptions - 1, 250, 0.01))
        two_sided = float(binomtest(n_exceptions, 250, 0.01, alternative="two-sided").pvalue)
        assert binomial.binomial_pvalue_upper == pytest.approx(upper, rel=1e-12)
        assert binomial.binomial_pvalue_two_sided == pytest.approx(two_sided, rel=1e-12)
    custom = stress.binomial_traffic_light(
        n_exceptions=3,
        n_obs=100,
        confidence=0.95,
        as_of=AS_OF,
        timestamp=TIMESTAMP,
        yellow_cutoff=0.90,
        red_cutoff=0.99,
    )
    cdf = float(binom.cdf(3, 100, 0.05))
    if cdf < 0.90:
        expected = "green"
    elif cdf < 0.99:
        expected = "yellow"
    else:
        expected = "red"
    assert custom.zone == expected
    assert custom.yellow_cutoff == 0.90
    assert custom.red_cutoff == 0.99
    custom.verify()


def test_min_n_warning_clears_on_a_large_sample() -> None:
    stress = _backtest()
    report = stress.kupiec_pof(
        n_exceptions=50,
        n_obs=1000,
        confidence=0.95,
        as_of=AS_OF,
        timestamp=TIMESTAMP,
    )
    assert report.expected_exceptions == pytest.approx(50.0)
    assert report.min_n_warning is False
    assert report.min_n_warning_message is None


def test_propagate_keeps_nan_slots_and_does_not_stitch_transitions() -> None:
    stress = _backtest()
    flags = pd.Series(
        [1.0, float("nan"), 1.0, 0.0, 0.0],
        index=_index(5),
        name="exception",
        dtype="float64",
    )
    report = stress.var_backtest(
        exceptions=flags,
        confidence=0.95,
        as_of=AS_OF,
        timestamp=TIMESTAMP,
        on_missing="propagate",
    )
    assert report.n_obs == 5
    assert report.exceptions["exception"].isna().tolist() == [False, True, False, False, False]
    assert report.n11 != 1
    assert report.n11 == 0
    assert math.isnan(report.lr_pof)
    assert math.isnan(report.pof_pvalue)
    assert report.christoffersen_status == "insufficient_data"
    report.verify()


def test_as_of_excludes_future_observations_and_future_invalid_values() -> None:
    stress = _backtest()
    index = pd.date_range("2024-12-30", periods=6, freq="B", tz="UTC")
    returns = pd.Series([0.001, -0.05, 0.001, -0.08, 0.001, 0.001], index=index, dtype="float64")
    var = pd.Series(0.02, index=index, dtype="float64")
    as_of = index[3]
    report = stress.var_backtest(
        returns,
        var,
        confidence=0.95,
        as_of=as_of,
        timestamp=TIMESTAMP,
    )
    assert report.n_obs == 3
    assert report.n_exceptions == 1
    future_bad = returns.copy()
    future_bad.iloc[4] = np.nan
    future_bad.iloc[5] = np.inf
    cleaned = stress.var_backtest(
        future_bad,
        var,
        confidence=0.95,
        as_of=as_of,
        timestamp=TIMESTAMP,
    )
    assert cleaned.n_obs == 3
    assert cleaned.n_exceptions == 1
    future_flags = pd.Series([0, 1, 0, 1, 1, 1], index=index, dtype="int64")
    christ = stress.christoffersen(
        future_flags,
        confidence=0.95,
        as_of=as_of,
        timestamp=TIMESTAMP,
    )
    assert christ.n_obs == 3
    assert christ.n_exceptions == 1


def test_loss_equal_to_var_is_not_an_exception() -> None:
    stress = _backtest()
    returns = pd.Series([0.01, -0.02, -0.0200001], index=_index(3), dtype="float64")
    var = pd.Series(0.02, index=_index(3), dtype="float64")
    report = stress.var_backtest(
        returns,
        var,
        confidence=0.95,
        as_of=AS_OF,
        timestamp=TIMESTAMP,
    )
    assert report.exceptions["exception"].tolist() == [0, 0, 1]


def test_object_series_accepts_numpy_bools_and_rejects_them_as_returns() -> None:
    stress = _backtest()
    flags = pd.Series([np.bool_(False), np.bool_(True), np.bool_(False)], index=_index(3))
    report = stress.var_backtest(
        exceptions=flags,
        confidence=0.95,
        as_of=AS_OF,
        timestamp=TIMESTAMP,
    )
    assert report.n_exceptions == 1
    returns = pd.Series([np.bool_(True), 0.01, -0.03], index=_index(3), dtype=object)
    var = pd.Series(0.02, index=_index(3), dtype="float64")
    with pytest.raises((stress.StressError, stress.BacktestError), match="boolean|real number"):
        stress.var_backtest(returns, var, confidence=0.95, as_of=AS_OF, timestamp=TIMESTAMP)


@pytest.mark.parametrize("n_exceptions", [20, 25])
def test_binomial_upper_tail_matches_scipy_without_cancellation(n_exceptions: int) -> None:
    stress = _backtest()
    report = stress.binomial_traffic_light(
        n_exceptions=n_exceptions,
        n_obs=250,
        confidence=0.99,
        as_of=AS_OF,
        timestamp=TIMESTAMP,
    )
    expected = float(binom.sf(n_exceptions - 1, 250, 0.01))
    assert report.binomial_pvalue_upper > 0.0
    assert report.binomial_pvalue_upper == pytest.approx(expected, rel=1e-12, abs=1e-18)


@pytest.mark.parametrize(
    ("n_obs", "confidence"),
    [(50, 0.999), (5, 0.99), (1, 0.99995)],
)
def test_zero_exceptions_are_never_yellow_or_red(n_obs: int, confidence: float) -> None:
    stress = _backtest()
    report = stress.binomial_traffic_light(
        n_exceptions=0,
        n_obs=n_obs,
        confidence=confidence,
        as_of=AS_OF,
        timestamp=TIMESTAMP,
    )
    assert report.zone == "green"


def test_binomial_zone_switch_points_and_large_window() -> None:
    stress = _backtest()
    for n_exceptions, zone in ((4, "green"), (5, "yellow"), (9, "yellow"), (10, "red")):
        report = stress.binomial_traffic_light(
            n_exceptions=n_exceptions,
            n_obs=250,
            confidence=0.99,
            as_of=AS_OF,
            timestamp=TIMESTAMP,
        )
        cdf = float(binom.cdf(n_exceptions, 250, 0.01))
        assert report.cdf == pytest.approx(cdf, rel=1e-12)
        assert report.zone == zone
    started = time.perf_counter()
    large = stress.binomial_traffic_light(
        n_exceptions=2500,
        n_obs=5000,
        confidence=0.50,
        as_of=AS_OF,
        timestamp=TIMESTAMP,
    )
    elapsed = time.perf_counter() - started
    assert elapsed < 0.5
    cdf = float(binom.cdf(2500, 5000, 0.50))
    assert large.cdf == pytest.approx(cdf, rel=1e-10)
    large.verify()


def test_verify_detects_tampered_backtest_and_traffic_fields() -> None:
    stress = _backtest()
    flags = [0] * 20 + [1, 0, 1, 1] + [0] * 16
    report = stress.var_backtest(
        exceptions=_exceptions(flags),
        confidence=0.95,
        as_of=AS_OF,
        timestamp=TIMESTAMP,
    )
    report.verify()
    original = report._summary
    for column, row, value in (
        ("n_exceptions", "kupiec", 0),
        ("statistic", "kupiec", 0.0),
        ("p_value", "kupiec", 1.0),
        ("status", "christoffersen_ind", "undefined"),
        ("n11", "kupiec", 0),
        ("n_obs", "kupiec", 1),
        ("confidence", "kupiec", 0.5),
    ):
        tampered = original.copy(deep=True)
        tampered.loc[row, column] = value
        object.__setattr__(report, "_summary", tampered)
        with pytest.raises(Exception, match="match|stale|does not match"):
            report.verify()
        object.__setattr__(report, "_summary", original)
    traffic = stress.binomial_traffic_light(
        n_exceptions=5,
        n_obs=250,
        confidence=0.99,
        as_of=AS_OF,
        timestamp=TIMESTAMP,
    )
    traffic.verify()
    original_traffic = traffic._summary
    for field, value in (
        ("zone", "green"),
        ("n_exceptions", 0),
        ("n_obs", 10),
        ("confidence", 0.5),
        ("yellow_start", 1),
        ("red_start", 1),
        ("binomial_pvalue_upper", 1.0),
    ):
        tampered = original_traffic.copy(deep=True)
        tampered.loc[field, "value"] = value
        object.__setattr__(traffic, "_summary", tampered)
        with pytest.raises(Exception, match="match|stale|does not match"):
            traffic.verify()
        object.__setattr__(traffic, "_summary", original_traffic)
