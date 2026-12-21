"""VaR backtests: Kupiec, Christoffersen, and traffic-light zones.

Inputs are decimal returns and positive-loss VaR forecasts, or an explicit
boolean exception-indicator series. Alignment is strictly by UTC timestamp
label, never by row position.

An exception is ``I_t = 1(L_t > VaR_t)`` with the R11 loss-sign convention
``L = -return``. Kupiec's proportion-of-failures statistic and
Christoffersen's independence and conditional-coverage statistics use the
convention ``0 * log(0) = 0``. Christoffersen returns an explicit
``undefined`` or ``insufficient_data`` status when the transition counts
cannot support the test.

The fixed Basel helper is scoped to a 250-observation window at 99% VaR.
The binomial helper derives zones for any window and confidence from
cumulative-probability cut-offs.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal, cast

import numpy as np
import pandas as pd

from quantplex.risk.schema.errors import MissingDataError, SchemaError
from quantplex.risk.schema.provenance import RunRecord, hash_table, verify_run_record
from quantplex.risk.schema.tables import Unit, check_on_missing
from quantplex.risk.stress._common import (
    LOSS_SIGN_CONVENTION,
    as_of_cutoff,
    as_of_value,
    attach_output,
    freeze_copy,
    hash_mapping,
    hash_returns,
    merge_parameters,
    parse_confidence,
    parse_returns_structure,
    require_finite_number,
    require_int,
    require_utc_index,
    snapshot_label,
    stamp_units,
    validate_return_values,
)
from quantplex.risk.stress.errors import (
    BacktestError,
    ConfidenceError,
    ReturnIndexError,
    StressError,
    TrafficLightError,
)

_CONVENTIONS = "quantplex.risk.stress.backtest.v1"
BASEL_N_OBS = 250
BASEL_CONFIDENCE = 0.99
BASEL_GREEN_MAX = 4
BASEL_YELLOW_MAX = 9
DEFAULT_YELLOW_CUTOFF = 0.95
DEFAULT_RED_CUTOFF = 0.9999
MIN_N_OBS = 250
MIN_EXPECTED_EXCEPTIONS = 5.0
_LIBRARY_HASH_KEYS = frozenset({"returns", "var", "exceptions", "conventions"})
_STATUS_OK: Literal["ok"] = "ok"
_STATUS_UNDEFINED: Literal["undefined"] = "undefined"
_STATUS_INSUFFICIENT: Literal["insufficient_data"] = "insufficient_data"


def _xlog_ratio(count: int, numerator: float, denominator: float) -> float:
    """Return ``count * log(numerator / denominator)`` with ``0 * log(0) = 0``."""
    if count == 0:
        return 0.0
    if denominator == 0.0:
        raise BacktestError("log ratio is undefined for a zero denominator with a positive count")
    if numerator == 0.0:
        raise BacktestError("log ratio is undefined for a zero numerator with a positive count")
    return float(count) * math.log(numerator / denominator)


def _count_log(count: int, probability: float) -> float:
    """Return ``count * log(probability)`` with ``0 * log(0) = 0``."""
    if count == 0:
        return 0.0
    if probability <= 0.0:
        raise BacktestError("log probability is undefined for a non-positive value")
    return float(count) * math.log(probability)


def _clean_zero(value: float) -> float:
    """Return ``0.0`` for a signed zero or a tiny negative rounding residue."""
    if value == 0.0 or (value < 0.0 and value > -1e-12):
        return 0.0
    return value


def _chi2_pvalue(statistic: float, *, df: int) -> float:
    """Return the chi-squared survival probability of ``statistic``."""
    statistic = _clean_zero(statistic)
    if statistic < 0.0 or not math.isfinite(statistic):
        raise BacktestError("likelihood-ratio statistic must be finite and non-negative")
    if df == 1:
        pvalue = math.erfc(math.sqrt(statistic / 2.0))
    elif df == 2:
        pvalue = math.exp(-statistic / 2.0)
    else:
        raise BacktestError("chi-squared degrees of freedom must be 1 or 2")
    if not math.isfinite(pvalue):
        raise BacktestError("chi-squared p-value is not finite")
    return pvalue


def _binom_log_pmf(k: int, n: int, probability: float) -> float:
    """Return ``log P(X = k)`` for ``X ~ Binomial(n, probability)``."""
    if k < 0 or k > n:
        return float("-inf")
    if probability <= 0.0:
        return 0.0 if k == 0 else float("-inf")
    if probability >= 1.0:
        return 0.0 if k == n else float("-inf")
    return (
        math.lgamma(n + 1)
        - math.lgamma(k + 1)
        - math.lgamma(n - k + 1)
        + k * math.log(probability)
        + (n - k) * math.log(1.0 - probability)
    )


def _binom_pmf(k: int, n: int, probability: float) -> float:
    """Return the binomial probability mass at ``k``."""
    log_pmf = _binom_log_pmf(k, n, probability)
    if not math.isfinite(log_pmf):
        return 0.0
    return math.exp(log_pmf)


def _logsumexp(values: Sequence[float]) -> float:
    """Return ``log(sum(exp(v) for v in values))`` with a stable shift."""
    finite = [value for value in values if math.isfinite(value)]
    if not finite:
        return float("-inf")
    peak = max(finite)
    total = sum(math.exp(value - peak) for value in finite)
    return peak + math.log(total)


def _binom_cdf(k: int, n: int, probability: float) -> float:
    """Return ``P(X <= k)`` for ``X ~ Binomial(n, probability)``."""
    if k < 0:
        return 0.0
    if k >= n:
        return 1.0
    total = 0.0
    for count in range(k + 1):
        total += _binom_pmf(count, n, probability)
    return min(1.0, total)


def _binom_upper_tail(k: int, n: int, probability: float) -> float:
    """Return ``P(X >= k)`` by a log-sum-exp of the upper masses."""
    if k <= 0:
        return 1.0
    if k > n:
        return 0.0
    log_tail = _logsumexp([_binom_log_pmf(count, n, probability) for count in range(k, n + 1)])
    if not math.isfinite(log_tail):
        return 0.0
    return min(1.0, math.exp(log_tail))


def _binom_two_sided(k: int, n: int, probability: float) -> float:
    """Return the exact two-sided binomial p-value using the small-probability rule."""
    observed = _binom_pmf(k, n, probability)
    threshold = observed * (1.0 + 1e-7)
    total = 0.0
    for count in range(n + 1):
        mass = _binom_pmf(count, n, probability)
        if mass <= threshold:
            total += mass
    return min(1.0, total)


def parse_count(value: object, *, label: str) -> int:
    """Return ``value`` as a non-negative integer count. Booleans are rejected."""
    try:
        count = require_int(value, label=label)
    except TypeError as exc:
        raise BacktestError(f"{label} must be a non-negative integer") from exc
    if count < 0:
        raise BacktestError(f"{label} must be a non-negative integer")
    return count


def parse_n_obs(value: object) -> int:
    """Return ``value`` as a positive observation count."""
    count = parse_count(value, label="n_obs")
    if count < 1:
        raise BacktestError("n_obs must be an integer >= 1")
    return count


def parse_cutoff(value: object, *, label: str) -> float:
    """Return a cumulative-probability cut-off strictly inside ``(0, 1)``."""
    try:
        cutoff = require_finite_number(value, label=label)
    except (TypeError, StressError) as exc:
        raise TrafficLightError(f"{label} must be a finite number in (0, 1)") from exc
    if cutoff <= 0.0 or cutoff >= 1.0:
        raise TrafficLightError(f"{label} must be in the open interval (0, 1)")
    return cutoff


def min_n_warning_message(*, n_obs: int, expected_exceptions: float) -> str | None:
    """Return the documented low-power warning, or ``None`` when the sample is large enough."""
    reasons: list[str] = []
    if expected_exceptions < MIN_EXPECTED_EXCEPTIONS:
        reasons.append(
            f"expected_exceptions={expected_exceptions:g} is below {MIN_EXPECTED_EXCEPTIONS:g}"
        )
    if n_obs < MIN_N_OBS:
        reasons.append(f"n_obs={n_obs} is below {MIN_N_OBS}")
    if not reasons:
        return None
    joined = "; ".join(reasons)
    return (
        "Kupiec and Christoffersen tests have low power at this sample size "
        f"({joined}). A 250-day window at 99% VaR expects 2.5 exceptions."
    )


def kupiec_lr_pof(*, n_exceptions: int, n_obs: int, confidence: float) -> float:
    """Return the exact Kupiec proportion-of-failures likelihood-ratio statistic.

    ``LR_pof = -2 * [x * log(p / p_hat) + (n - x) * log((1 - p) / (1 - p_hat))]``
    with ``p = 1 - confidence`` and ``p_hat = x / n``. The identities
    ``0 * log(0) = 0`` keep ``x = 0`` and ``x = n`` finite.
    """
    if n_obs < 1:
        raise BacktestError("n_obs must be an integer >= 1")
    if n_exceptions < 0 or n_exceptions > n_obs:
        raise BacktestError("n_exceptions must satisfy 0 <= n_exceptions <= n_obs")
    p = 1.0 - confidence
    p_hat = n_exceptions / n_obs
    statistic = -2.0 * (
        _xlog_ratio(n_exceptions, p, p_hat)
        + _xlog_ratio(n_obs - n_exceptions, 1.0 - p, 1.0 - p_hat)
    )
    return _clean_zero(statistic)


def transition_counts(indicators: Sequence[float | int]) -> tuple[int, int, int, int]:
    """Return chronological transition counts ``n00``, ``n01``, ``n10``, ``n11``.

    A missing indicator breaks the chain. Transitions are never counted across
    a NaN slot, so non-adjacent timestamps are not stitched together.
    """
    n00 = n01 = n10 = n11 = 0
    previous: int | None = None
    for value in indicators:
        if _is_missing(value):
            previous = None
            continue
        current = int(value)
        if current not in {0, 1}:
            raise BacktestError("exception indicators must be 0 or 1")
        if previous is not None:
            if previous == 0 and current == 0:
                n00 += 1
            elif previous == 0 and current == 1:
                n01 += 1
            elif previous == 1 and current == 0:
                n10 += 1
            else:
                n11 += 1
        previous = current
    return n00, n01, n10, n11


def christoffersen_independence(
    *,
    n00: int,
    n01: int,
    n10: int,
    n11: int,
    n_obs: int,
) -> tuple[Literal["ok", "undefined", "insufficient_data"], str | None, float | None, float | None]:
    """Return independence status, reason, ``LR_ind``, and the ``chi2(df=1)`` p-value.

    The test is undefined when a previous-state margin is empty, including
    the all-zero and all-one exception sequences, and is insufficient when
    ``n_obs < 2``.
    """
    if n_obs < 2:
        return (
            _STATUS_INSUFFICIENT,
            "Christoffersen independence needs at least two chronological observations",
            None,
            None,
        )
    if n00 + n01 == 0:
        return (
            _STATUS_UNDEFINED,
            "n00 + n01 == 0: every preceding state is an exception, so pi_0 is undefined",
            None,
            None,
        )
    if n10 + n11 == 0:
        return (
            _STATUS_UNDEFINED,
            "n10 + n11 == 0: every preceding state is a non-exception, so pi_1 is undefined",
            None,
            None,
        )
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
    statistic = _clean_zero(-2.0 * (log_null - log_alt))
    return _STATUS_OK, None, statistic, _chi2_pvalue(statistic, df=1)


def _is_bool(value: object) -> bool:
    return isinstance(value, (bool, np.bool_))


def _is_missing(value: object) -> bool:
    if value is None:
        return True
    if isinstance(value, float) and math.isnan(value):
        return True
    try:
        result = pd.isna(value)
    except (TypeError, ValueError):
        return False
    return bool(result) if isinstance(result, (bool, int, np.bool_)) else False


def _slice_before_as_of(
    raw_values: list[object],
    utc_index: pd.DatetimeIndex,
    *,
    as_of: object,
) -> tuple[list[object], pd.DatetimeIndex]:
    """Keep observations with timestamps strictly before ``as_of``."""
    cutoff = as_of_cutoff(as_of)
    mask = utc_index < cutoff
    history_values = [raw_values[position] for position, keep in enumerate(mask) if bool(keep)]
    history_index = utc_index[mask]
    if hasattr(history_index, "as_unit"):
        history_index = history_index.as_unit("ns")
    return history_values, history_index


def _series_values(series: object) -> list[object]:
    if not isinstance(series, pd.Series):
        raise BacktestError("values must be a pandas Series")
    values: list[object] = []
    array = np.asarray(cast(Any, series.to_numpy()), dtype=object)
    for item in array.tolist():
        values.append(item)
    return values


def parse_numeric_structure(
    values: object,
    *,
    label: str,
    column: str,
) -> tuple[list[object], pd.DatetimeIndex]:
    """Validate numeric-series structure and the UTC index without checking values."""
    raw_values: list[object]
    raw_index: pd.Index
    raw_dtype: str
    if isinstance(values, pd.Series):
        raw_values = _series_values(cast(Any, values))
        raw_index = values.index
        raw_dtype = str(values.dtype)
    elif isinstance(values, pd.DataFrame):
        if not bool(values.columns.is_unique):
            raise BacktestError(f"{label} table column labels must be unique")
        if column in values.columns:
            picked = values.loc[:, column]
        elif values.shape[1] == 1:
            picked = values.iloc[:, 0]
        else:
            raise BacktestError(
                f"{label} table must contain a {column!r} column or a single column"
            )
        raw_values = _series_values(cast(Any, picked))
        raw_index = values.index
        raw_dtype = str(picked.dtype)
        for name, dtype in zip(values.columns, values.dtypes, strict=True):
            if str(dtype) == "float32":
                raise BacktestError(f"{label} column {name!r}: dtype must be float64, got float32")
    else:
        raise BacktestError(f"{label} must be a pandas Series or DataFrame")

    if raw_dtype == "float32":
        raise BacktestError(f"{label} dtype must be float64, got float32")
    if raw_dtype in {"bool", "boolean"}:
        raise BacktestError(f"{label} must not be boolean")
    return raw_values, require_utc_index(raw_index, label=label)


def canonical_numeric_series(
    values: object,
    *,
    label: str,
    column: str,
    on_missing: Literal["raise", "propagate"],
    as_of: object,
) -> pd.Series:
    """Return a validated float64 series sliced strictly before ``as_of``."""
    raw_values, utc_index = parse_numeric_structure(values, label=label, column=column)
    raw_values, utc_index = _slice_before_as_of(raw_values, utc_index, as_of=as_of)
    cleaned_values: list[float] = []
    for position, value in enumerate(raw_values):
        item_label = f"{label}[{position}]"
        if _is_bool(value):
            raise BacktestError(f"{item_label} must not be boolean")
        if _is_missing(value):
            if on_missing == "raise":
                raise MissingDataError(column)
            cleaned_values.append(float("nan"))
            continue
        cleaned_values.append(require_finite_number(value, label=item_label))
    cleaned = pd.Series(cleaned_values, index=utc_index, name=column, dtype="float64")
    if on_missing == "raise" and bool(cleaned.isna().any()):
        raise MissingDataError(column)
    return cleaned


def parse_exception_structure(values: object) -> tuple[list[object], pd.DatetimeIndex, str]:
    """Validate exception-series structure and the UTC index without checking values."""
    raw_values: list[object]
    raw_index: pd.Index
    raw_dtype: str
    if isinstance(values, pd.Series):
        raw_values = _series_values(cast(Any, values))
        raw_index = values.index
        raw_dtype = str(values.dtype)
    elif isinstance(values, pd.DataFrame):
        if not bool(values.columns.is_unique):
            raise BacktestError("exceptions table column labels must be unique")
        if "exception" in values.columns:
            picked = values.loc[:, "exception"]
        elif values.shape[1] == 1:
            picked = values.iloc[:, 0]
        else:
            raise BacktestError(
                "exceptions table must contain an 'exception' column or a single column"
            )
        raw_values = _series_values(cast(Any, picked))
        raw_index = values.index
        raw_dtype = str(picked.dtype)
    else:
        raise BacktestError("exceptions must be a pandas Series or DataFrame")
    if raw_dtype == "float32":
        raise BacktestError("exceptions dtype must not be float32")
    return raw_values, require_utc_index(raw_index, label="exceptions"), raw_dtype


def canonical_exceptions(
    values: object,
    *,
    on_missing: Literal["raise", "propagate"],
    as_of: object,
) -> pd.Series:
    """Return a boolean exception-indicator series sliced strictly before ``as_of``."""
    raw_values, utc_index, _raw_dtype = parse_exception_structure(values)
    raw_values, utc_index = _slice_before_as_of(raw_values, utc_index, as_of=as_of)
    flags: list[float] = []
    for position, value in enumerate(raw_values):
        item_label = f"exceptions[{position}]"
        if _is_missing(value):
            if on_missing == "raise":
                raise MissingDataError("exception")
            flags.append(float("nan"))
            continue
        if _is_bool(value):
            flags.append(1.0 if bool(value) else 0.0)
            continue
        if isinstance(value, (int, np.integer)) and not _is_bool(cast(Any, value)):
            number = int(cast(Any, value))
            if number not in {0, 1}:
                raise BacktestError(f"{item_label} must be boolean or 0/1")
            flags.append(float(number))
            continue
        if isinstance(value, (float, np.floating)) and float(cast(Any, value)) in {0.0, 1.0}:
            flags.append(float(cast(Any, value)))
            continue
        raise BacktestError(f"{item_label} must be boolean or 0/1")
    cleaned = pd.Series(flags, index=utc_index, name="exception", dtype="float64")
    if on_missing == "raise" and bool(cleaned.isna().any()):
        raise MissingDataError("exception")
    return cleaned


def align_by_utc(
    left: pd.Series,
    right: pd.Series,
    *,
    left_label: str,
    right_label: str,
) -> tuple[pd.Series, pd.Series]:
    """Align two UTC series by timestamp label. Row position is never used."""
    if not left.index.equals(right.index):
        left_labels = set(left.index.tolist())
        right_labels = set(right.index.tolist())
        if left_labels != right_labels:
            raise ReturnIndexError(
                f"{left_label} and {right_label} must share the same UTC timestamp labels"
            )
        right = right.reindex(left.index)
    return left, right


def exception_indicators(
    returns: pd.Series,
    var: pd.Series,
    *,
    on_missing: Literal["raise", "propagate"],
) -> pd.Series:
    """Return ``I_t = 1(L_t > VaR_t)`` after UTC alignment.

    ``L = -return``. Missing pairs follow ``on_missing``.
    """
    aligned_returns, aligned_var = align_by_utc(
        returns, var, left_label="returns", right_label="var"
    )
    flags: list[float] = []
    index: list[pd.Timestamp] = []
    for stamp, observed, forecast in zip(
        aligned_returns.index.tolist(),
        aligned_returns.tolist(),
        aligned_var.tolist(),
        strict=True,
    ):
        if _is_missing(observed) or _is_missing(forecast):
            if on_missing == "raise":
                raise MissingDataError("return" if _is_missing(observed) else "var")
            flags.append(float("nan"))
            index.append(pd.Timestamp(stamp))
            continue
        loss = -float(observed)
        flags.append(1.0 if loss > float(forecast) else 0.0)
        index.append(pd.Timestamp(stamp))
    if not flags:
        raise BacktestError("aligned backtest sample is empty")
    utc = pd.DatetimeIndex(index, tz="UTC")
    if hasattr(utc, "as_unit"):
        utc = utc.as_unit("ns")
    return pd.Series(flags, index=utc, name="exception", dtype="float64")


def hash_series(series: pd.Series, *, name: str, unit: str) -> str:
    """Hash a series after canonical UTC nanosecond normalisation."""
    frame = series.to_frame(name=name)
    index = frame.index
    if isinstance(index, pd.DatetimeIndex):
        utc = index.tz_convert("UTC") if index.tz is not None else index
        if hasattr(utc, "as_unit"):
            utc = utc.as_unit("ns")
        frame.index = utc
    frame.attrs["quantplex_units"] = {name: unit}
    return hash_table(frame)


def merge_backtest_hashes(
    library_hashes: Mapping[str, str],
    caller_hashes: object,
) -> dict[str, str]:
    """Merge caller hashes. Reserved library keys cannot be supplied."""
    merged: dict[str, str] = {}
    if caller_hashes is not None:
        if not isinstance(caller_hashes, Mapping):
            raise StressError("input_hashes must be a mapping")
        items = list(cast(Mapping[object, object], caller_hashes).items())
        for key, value in items:
            if not isinstance(key, str) or not isinstance(value, str):
                raise StressError("input_hashes keys and values must be strings")
            if key in _LIBRARY_HASH_KEYS:
                raise StressError(f"input_hashes key {key!r} is reserved")
            merged[key] = value
    merged.update(dict(library_hashes))
    return merged


def _require_on_missing(policy: object) -> Literal["raise", "propagate"]:
    try:
        return check_on_missing(policy)
    except (TypeError, ValueError, SchemaError):
        raise


def _owned_parameters(
    *,
    as_of: object,
    on_missing: str,
    confidence: float,
    extra: Mapping[str, Any],
) -> dict[str, Any]:
    owned: dict[str, Any] = {
        "seed": 0,
        "confidence": confidence,
        "alpha": 1.0 - confidence,
        "as_of": snapshot_label(as_of),
        "on_missing": on_missing,
        "loss_sign_convention": LOSS_SIGN_CONVENTION,
        "measure": extra.get("measure", "var_backtest"),
    }
    owned.update(dict(extra))
    owned["seed"] = 0
    owned["confidence"] = confidence
    owned["alpha"] = 1.0 - confidence
    return owned


@dataclass(frozen=True, eq=False)
class BacktestReport:
    """Read-only Kupiec and Christoffersen VaR backtest."""

    _summary: pd.DataFrame
    _exceptions: pd.DataFrame
    _run: RunRecord
    _n_obs: int
    _n_exceptions: int
    _expected_exceptions: float
    _observed_rate: float
    _confidence: float
    _lr_pof: float
    _pof_pvalue: float
    _christoffersen_status: Literal["ok", "undefined", "insufficient_data"]
    _christoffersen_reason: str | None
    _n00: int
    _n01: int
    _n10: int
    _n11: int
    _lr_ind: float | None
    _ind_pvalue: float | None
    _lr_cc: float | None
    _cc_pvalue: float | None
    _min_n_warning: bool
    _min_n_warning_message: str | None
    _on_missing: Literal["raise", "propagate"]

    @property
    def summary(self) -> pd.DataFrame:
        """Defensive copy of the summary table, including the run record."""
        return freeze_copy(self._summary)

    @property
    def exceptions(self) -> pd.DataFrame:
        """Defensive copy of the chronological exception table."""
        return freeze_copy(self._exceptions)

    @property
    def run(self) -> RunRecord:
        """Provenance record for :attr:`summary`."""
        return self._run

    @property
    def n_obs(self) -> int:
        """Sample size."""
        return self._n_obs

    @property
    def n_exceptions(self) -> int:
        """Observed exception count."""
        return self._n_exceptions

    @property
    def expected_exceptions(self) -> float:
        """``n_obs * (1 - confidence)``."""
        return self._expected_exceptions

    @property
    def observed_rate(self) -> float:
        """``n_exceptions / n_obs``."""
        return self._observed_rate

    @property
    def confidence(self) -> float:
        """Declared VaR confidence level."""
        return self._confidence

    @property
    def lr_pof(self) -> float:
        """Kupiec proportion-of-failures likelihood-ratio statistic."""
        return self._lr_pof

    @property
    def pof_pvalue(self) -> float:
        """Kupiec ``chi2(df=1)`` p-value."""
        return self._pof_pvalue

    @property
    def christoffersen_status(self) -> Literal["ok", "undefined", "insufficient_data"]:
        """``ok``, ``undefined``, or ``insufficient_data``."""
        return self._christoffersen_status

    @property
    def christoffersen_reason(self) -> str | None:
        """Reason when Christoffersen is not ``ok``."""
        return self._christoffersen_reason

    @property
    def n00(self) -> int:
        """Transitions from non-exception to non-exception."""
        return self._n00

    @property
    def n01(self) -> int:
        """Transitions from non-exception to exception."""
        return self._n01

    @property
    def n10(self) -> int:
        """Transitions from exception to non-exception."""
        return self._n10

    @property
    def n11(self) -> int:
        """Transitions from exception to exception."""
        return self._n11

    @property
    def lr_ind(self) -> float | None:
        """Christoffersen independence statistic, or ``None`` when not ``ok``."""
        return self._lr_ind

    @property
    def ind_pvalue(self) -> float | None:
        """Independence ``chi2(df=1)`` p-value, or ``None`` when not ``ok``."""
        return self._ind_pvalue

    @property
    def lr_cc(self) -> float | None:
        """Conditional-coverage statistic ``LR_pof + LR_ind``, or ``None``."""
        return self._lr_cc

    @property
    def cc_pvalue(self) -> float | None:
        """Conditional-coverage ``chi2(df=2)`` p-value, or ``None``."""
        return self._cc_pvalue

    @property
    def min_n_warning(self) -> bool:
        """Whether the sample is below the documented minimum-N threshold."""
        return self._min_n_warning

    @property
    def min_n_warning_message(self) -> str | None:
        """Low-power warning text, or ``None`` when the sample is large enough."""
        return self._min_n_warning_message

    @property
    def on_missing(self) -> Literal["raise", "propagate"]:
        """Missing-data policy used by the backtest."""
        return self._on_missing

    def verify(self) -> RunRecord:
        """Check that stored tables still match their run records and scalars."""
        record = verify_run_record(self._summary, self._run)
        verify_run_record(self._exceptions)
        _assert_equal(self._summary.loc["kupiec", "n_obs"], self._n_obs, label="n_obs")
        _assert_equal(
            self._summary.loc["kupiec", "n_exceptions"], self._n_exceptions, label="n_exceptions"
        )
        _assert_equal(
            self._summary.loc["kupiec", "expected_exceptions"],
            self._expected_exceptions,
            label="expected_exceptions",
        )
        _assert_equal(
            self._summary.loc["kupiec", "observed_rate"],
            self._observed_rate,
            label="observed_rate",
        )
        _assert_equal(
            self._summary.loc["kupiec", "confidence"], self._confidence, label="confidence"
        )
        _assert_equal(self._summary.loc["kupiec", "statistic"], self._lr_pof, label="lr_pof")
        _assert_equal(self._summary.loc["kupiec", "p_value"], self._pof_pvalue, label="pof_pvalue")
        _assert_equal(self._summary.loc["kupiec", "df"], 1, label="kupiec_df")
        kupiec_status = _STATUS_INSUFFICIENT if _is_missing(self._lr_pof) else _STATUS_OK
        _assert_equal(self._summary.loc["kupiec", "status"], kupiec_status, label="kupiec_status")
        _assert_equal(
            self._summary.loc["christoffersen_ind", "status"],
            self._christoffersen_status,
            label="christoffersen_status",
        )
        _assert_equal(
            self._summary.loc["christoffersen_cc", "status"],
            self._christoffersen_status,
            label="conditional_coverage_status",
        )
        _assert_equal(
            self._summary.loc["christoffersen_ind", "reason"],
            self._christoffersen_reason or "",
            label="christoffersen_reason",
        )
        _assert_equal(self._summary.loc["kupiec", "n00"], self._n00, label="n00")
        _assert_equal(self._summary.loc["kupiec", "n01"], self._n01, label="n01")
        _assert_equal(self._summary.loc["kupiec", "n10"], self._n10, label="n10")
        _assert_equal(self._summary.loc["kupiec", "n11"], self._n11, label="n11")
        _assert_equal(
            self._summary.loc["christoffersen_ind", "statistic"], self._lr_ind, label="lr_ind"
        )
        _assert_equal(
            self._summary.loc["christoffersen_ind", "p_value"],
            self._ind_pvalue,
            label="ind_pvalue",
        )
        _assert_equal(
            self._summary.loc["christoffersen_cc", "statistic"], self._lr_cc, label="lr_cc"
        )
        _assert_equal(
            self._summary.loc["christoffersen_cc", "p_value"], self._cc_pvalue, label="cc_pvalue"
        )
        _assert_equal(self._summary.loc["christoffersen_cc", "df"], 2, label="cc_df")
        _assert_equal(
            self._summary.loc["kupiec", "min_n_warning"],
            self._min_n_warning,
            label="min_n_warning",
        )
        _assert_equal(
            self._summary.loc["kupiec", "min_n_warning_message"],
            self._min_n_warning_message or "",
            label="min_n_warning_message",
        )
        if "exception" in self._exceptions.columns:
            observed = [
                None if _is_missing(value) else int(value)
                for value in self._exceptions["exception"].tolist()
            ]
            counted = sum(1 for value in observed if value == 1)
            if counted != self._n_exceptions:
                raise BacktestError("stored exceptions do not match n_exceptions")
        return record


@dataclass(frozen=True, eq=False)
class TrafficLightReport:
    """Read-only traffic-light zone for a VaR exception count."""

    _summary: pd.DataFrame
    _run: RunRecord
    _zone: Literal["green", "yellow", "red"]
    _n_exceptions: int
    _n_obs: int
    _confidence: float
    _helper: Literal["basel", "binomial"]
    _yellow_cutoff: float | None
    _red_cutoff: float | None
    _yellow_start: int | None
    _red_start: int | None
    _cdf: float | None
    _binomial_pvalue_upper: float
    _binomial_pvalue_two_sided: float
    _on_missing: Literal["raise", "propagate"]

    @property
    def summary(self) -> pd.DataFrame:
        """Defensive copy of the summary table, including the run record."""
        return freeze_copy(self._summary)

    @property
    def run(self) -> RunRecord:
        """Provenance record for :attr:`summary`."""
        return self._run

    @property
    def zone(self) -> Literal["green", "yellow", "red"]:
        """``green``, ``yellow``, or ``red``."""
        return self._zone

    @property
    def n_exceptions(self) -> int:
        """Observed exception count."""
        return self._n_exceptions

    @property
    def n_obs(self) -> int:
        """Sample size."""
        return self._n_obs

    @property
    def confidence(self) -> float:
        """Declared VaR confidence level."""
        return self._confidence

    @property
    def helper(self) -> Literal["basel", "binomial"]:
        """``basel`` or ``binomial``."""
        return self._helper

    @property
    def yellow_cutoff(self) -> float | None:
        """Binomial yellow cut-off, or ``None`` for the fixed Basel helper."""
        return self._yellow_cutoff

    @property
    def red_cutoff(self) -> float | None:
        """Binomial red cut-off, or ``None`` for the fixed Basel helper."""
        return self._red_cutoff

    @property
    def yellow_start(self) -> int | None:
        """Smallest exception count in the yellow or red zone."""
        return self._yellow_start

    @property
    def red_start(self) -> int | None:
        """Smallest exception count in the red zone."""
        return self._red_start

    @property
    def cdf(self) -> float | None:
        """``P(X <= n_exceptions)`` under the binomial null, when computed."""
        return self._cdf

    @property
    def binomial_pvalue_upper(self) -> float:
        """Exact upper-tail binomial p-value ``P(X >= n_exceptions)``."""
        return self._binomial_pvalue_upper

    @property
    def binomial_pvalue_two_sided(self) -> float:
        """Exact two-sided binomial p-value."""
        return self._binomial_pvalue_two_sided

    @property
    def on_missing(self) -> Literal["raise", "propagate"]:
        """Missing-data policy recorded with the run."""
        return self._on_missing

    def verify(self) -> RunRecord:
        """Check that the stored summary still matches the run record and scalars."""
        record = verify_run_record(self._summary, self._run)
        _assert_equal(self._summary.loc["zone", "value"], self._zone, label="zone")
        _assert_equal(
            self._summary.loc["n_exceptions", "value"], self._n_exceptions, label="n_exceptions"
        )
        _assert_equal(self._summary.loc["n_obs", "value"], self._n_obs, label="n_obs")
        _assert_equal(
            self._summary.loc["confidence", "value"], self._confidence, label="confidence"
        )
        _assert_equal(self._summary.loc["helper", "value"], self._helper, label="helper")
        _assert_equal(
            self._summary.loc["yellow_cutoff", "value"],
            self._yellow_cutoff,
            label="yellow_cutoff",
        )
        _assert_equal(
            self._summary.loc["red_cutoff", "value"], self._red_cutoff, label="red_cutoff"
        )
        _assert_equal(
            self._summary.loc["yellow_start", "value"], self._yellow_start, label="yellow_start"
        )
        _assert_equal(self._summary.loc["red_start", "value"], self._red_start, label="red_start")
        _assert_equal(self._summary.loc["cdf", "value"], self._cdf, label="cdf")
        _assert_equal(
            self._summary.loc["binomial_pvalue_upper", "value"],
            self._binomial_pvalue_upper,
            label="binomial_pvalue_upper",
        )
        _assert_equal(
            self._summary.loc["binomial_pvalue_two_sided", "value"],
            self._binomial_pvalue_two_sided,
            label="binomial_pvalue_two_sided",
        )
        return record


def _assert_equal(actual: object, expected: object, *, label: str) -> None:
    """Raise when a stored table field does not match the report scalar."""
    if expected is None or _is_missing(expected):
        if actual is None or _is_missing(actual):
            return
        raise BacktestError(f"stored {label} does not match the report")
    if isinstance(expected, bool) or _is_bool(cast(Any, expected)):
        if bool(actual) is bool(expected):
            return
        raise BacktestError(f"stored {label} does not match the report")
    if isinstance(expected, (int, np.integer)) and not _is_bool(cast(Any, expected)):
        if int(cast(Any, actual)) == int(cast(Any, expected)) and not _is_missing(actual):
            return
        raise BacktestError(f"stored {label} does not match the report")
    if isinstance(expected, float):
        try:
            number = float(cast(Any, actual))
        except (TypeError, ValueError) as exc:
            raise BacktestError(f"stored {label} does not match the report") from exc
        if math.isnan(expected) and math.isnan(number):
            return
        if number == expected:
            return
        raise BacktestError(f"stored {label} does not match the report")
    if str(cast(Any, actual)) == str(cast(Any, expected)):
        return
    raise BacktestError(f"stored {label} does not match the report")


def _exception_frame(indicators: pd.Series) -> pd.DataFrame:
    values: list[float | int] = []
    for value in indicators.tolist():
        if _is_missing(value):
            values.append(float("nan"))
        else:
            values.append(int(value))
    frame = pd.DataFrame(
        {"exception": values},
        index=indicators.index,
    )
    frame.index.name = "timestamp"
    stamp_units(frame, {"exception": Unit.LABEL.value})
    frame.attrs["loss_sign_convention"] = LOSS_SIGN_CONVENTION
    return frame


def _count_exception_frame(indicators: Sequence[float | int]) -> pd.DataFrame:
    frame = pd.DataFrame(
        {"exception": [int(value) for value in indicators]},
        index=pd.Index(range(len(indicators)), name="position"),
    )
    stamp_units(frame, {"exception": Unit.LABEL.value})
    return frame


def _backtest_summary(
    *,
    n_obs: int,
    n_exceptions: int,
    expected: float,
    observed_rate: float,
    confidence: float,
    lr_pof: float,
    pof_pvalue: float,
    status: Literal["ok", "undefined", "insufficient_data"],
    reason: str | None,
    n00: int,
    n01: int,
    n10: int,
    n11: int,
    lr_ind: float | None,
    ind_pvalue: float | None,
    lr_cc: float | None,
    cc_pvalue: float | None,
    warning: bool,
    warning_message: str | None,
    kupiec_status: Literal["ok", "undefined", "insufficient_data"] = _STATUS_OK,
) -> pd.DataFrame:
    frame = pd.DataFrame(
        {
            "n_obs": [n_obs, n_obs, n_obs],
            "n_exceptions": [n_exceptions, n_exceptions, n_exceptions],
            "expected_exceptions": [expected, expected, expected],
            "observed_rate": [observed_rate, observed_rate, observed_rate],
            "confidence": [confidence, confidence, confidence],
            "statistic": [lr_pof, lr_ind, lr_cc],
            "p_value": [pof_pvalue, ind_pvalue, cc_pvalue],
            "df": [1, 1, 2],
            "status": [kupiec_status, status, status if status != _STATUS_OK else _STATUS_OK],
            "reason": ["", reason or "", reason or ""],
            "n00": [n00, n00, n00],
            "n01": [n01, n01, n01],
            "n10": [n10, n10, n10],
            "n11": [n11, n11, n11],
            "min_n_warning": [warning, warning, warning],
            "min_n_warning_message": [
                warning_message or "",
                warning_message or "",
                warning_message or "",
            ],
        },
        index=pd.Index(["kupiec", "christoffersen_ind", "christoffersen_cc"], name="test"),
    )
    stamp_units(
        frame,
        {
            "n_obs": Unit.LABEL.value,
            "n_exceptions": Unit.LABEL.value,
            "expected_exceptions": Unit.LABEL.value,
            "observed_rate": Unit.LABEL.value,
            "confidence": Unit.LABEL.value,
            "statistic": Unit.LABEL.value,
            "p_value": Unit.LABEL.value,
            "df": Unit.LABEL.value,
            "status": Unit.LABEL.value,
            "reason": Unit.LABEL.value,
            "n00": Unit.LABEL.value,
            "n01": Unit.LABEL.value,
            "n10": Unit.LABEL.value,
            "n11": Unit.LABEL.value,
            "min_n_warning": Unit.LABEL.value,
            "min_n_warning_message": Unit.LABEL.value,
        },
    )
    frame.attrs["loss_sign_convention"] = LOSS_SIGN_CONVENTION
    return frame


def _finalise_backtest(
    *,
    indicators: pd.Series | None,
    indicator_values: Sequence[float | int],
    confidence: float,
    as_of: object,
    timestamp: object,
    parameters: Mapping[str, Any] | None,
    input_hashes: Mapping[str, str] | None,
    on_missing: Literal["raise", "propagate"],
    library_hashes: Mapping[str, str],
    measure: str,
    sequence_available: bool = True,
    n_obs: int | None = None,
    n_exceptions: int | None = None,
) -> BacktestReport:
    as_of_value(as_of)
    missing = any(_is_missing(value) for value in indicator_values)
    if n_obs is None:
        n_obs = len(indicator_values)
    if n_obs < 1:
        raise BacktestError("backtest sample is empty")
    if n_exceptions is None:
        n_exceptions = sum(1 for value in indicator_values if not _is_missing(value) and int(value))
    expected = n_obs * (1.0 - confidence)
    status: Literal["ok", "undefined", "insufficient_data"]
    reason: str | None
    lr_ind: float | None
    ind_pvalue: float | None
    if missing:
        if on_missing == "raise":
            raise MissingDataError("exception")
        observed_rate = float("nan")
        lr_pof = float("nan")
        pof_pvalue = float("nan")
        n00, n01, n10, n11 = transition_counts(indicator_values)
        status = _STATUS_INSUFFICIENT
        reason = "missing observations are preserved; statistics propagate NaN"
        lr_ind = None
        ind_pvalue = None
        lr_cc = None
        cc_pvalue = None
    else:
        observed_rate = n_exceptions / n_obs
        lr_pof = kupiec_lr_pof(n_exceptions=n_exceptions, n_obs=n_obs, confidence=confidence)
        pof_pvalue = _chi2_pvalue(lr_pof, df=1)
        if sequence_available:
            n00, n01, n10, n11 = transition_counts(indicator_values)
            status, reason, lr_ind, ind_pvalue = christoffersen_independence(
                n00=n00, n01=n01, n10=n10, n11=n11, n_obs=n_obs
            )
        else:
            n00 = n01 = n10 = n11 = 0
            status = _STATUS_INSUFFICIENT
            reason = "Christoffersen requires the chronological exception sequence"
            lr_ind = None
            ind_pvalue = None
        if status == _STATUS_OK and lr_ind is not None:
            lr_cc = _clean_zero(lr_pof + lr_ind)
            cc_pvalue = _chi2_pvalue(lr_cc, df=2)
        else:
            lr_cc = None
            cc_pvalue = None
    warning_message = min_n_warning_message(n_obs=n_obs, expected_exceptions=expected)
    warning = warning_message is not None
    summary = _backtest_summary(
        n_obs=n_obs,
        n_exceptions=n_exceptions,
        expected=expected,
        observed_rate=observed_rate,
        confidence=confidence,
        lr_pof=lr_pof,
        pof_pvalue=pof_pvalue,
        status=status,
        reason=reason,
        n00=n00,
        n01=n01,
        n10=n10,
        n11=n11,
        lr_ind=lr_ind,
        ind_pvalue=ind_pvalue,
        lr_cc=lr_cc,
        cc_pvalue=cc_pvalue,
        warning=warning,
        warning_message=warning_message,
        kupiec_status=_STATUS_INSUFFICIENT if missing else _STATUS_OK,
    )
    if indicators is not None:
        exceptions = _exception_frame(indicators)
    elif sequence_available:
        exceptions = _count_exception_frame(indicator_values)
    else:
        exceptions = pd.DataFrame(
            {"n_exceptions": [n_exceptions], "n_obs": [n_obs]},
            index=pd.Index(["counts"], name="sample"),
        )
        stamp_units(
            exceptions,
            {"n_exceptions": Unit.LABEL.value, "n_obs": Unit.LABEL.value},
        )
    owned = _owned_parameters(
        as_of=as_of,
        on_missing=on_missing,
        confidence=confidence,
        extra={
            "measure": measure,
            "n_obs": n_obs,
            "n_exceptions": n_exceptions,
            "expected_exceptions": expected,
            "christoffersen_status": status,
        },
    )
    params = merge_parameters(parameters, conventions=_CONVENTIONS, owned=owned)
    hashes = merge_backtest_hashes(
        {
            **dict(library_hashes),
            "conventions": hash_mapping(
                {
                    "confidence": confidence,
                    "alpha": 1.0 - confidence,
                    "measure": measure,
                    "n_obs": n_obs,
                }
            ),
        },
        input_hashes,
    )
    attached_summary, record = attach_output(
        summary,
        timestamp=timestamp,
        parameters=params,
        input_hashes=hashes,
        as_of=as_of,
        on_missing=on_missing,
    )
    attached_exceptions, _ = attach_output(
        exceptions,
        timestamp=timestamp,
        parameters=params,
        input_hashes=hashes,
        as_of=as_of,
        on_missing=on_missing,
    )
    return BacktestReport(
        _summary=attached_summary,
        _exceptions=attached_exceptions,
        _run=record,
        _n_obs=n_obs,
        _n_exceptions=n_exceptions,
        _expected_exceptions=expected,
        _observed_rate=observed_rate,
        _confidence=confidence,
        _lr_pof=lr_pof,
        _pof_pvalue=pof_pvalue,
        _christoffersen_status=status,
        _christoffersen_reason=reason,
        _n00=n00,
        _n01=n01,
        _n10=n10,
        _n11=n11,
        _lr_ind=lr_ind,
        _ind_pvalue=ind_pvalue,
        _lr_cc=lr_cc,
        _cc_pvalue=cc_pvalue,
        _min_n_warning=warning,
        _min_n_warning_message=warning_message,
        _on_missing=on_missing,
    )


def _indicators_from_inputs(
    *,
    returns: object,
    var: object,
    exceptions: object,
    as_of: object,
    on_missing: Literal["raise", "propagate"],
) -> tuple[pd.Series, dict[str, str]]:
    if exceptions is not None and (returns is not None or var is not None):
        raise BacktestError("pass exceptions or returns and var, not both")
    if exceptions is not None:
        series = canonical_exceptions(exceptions, on_missing=on_missing, as_of=as_of)
        if int(len(series)) < 1:
            raise BacktestError("backtest sample is empty")
        hashes = {"exceptions": hash_series(series, name="exception", unit=Unit.LABEL.value)}
        return series, hashes
    if returns is None or var is None:
        raise BacktestError("returns and var are required when exceptions is omitted")
    raw_values, utc_index = parse_returns_structure(returns)
    raw_values, utc_index = _slice_before_as_of(raw_values, utc_index, as_of=as_of)
    for position, value in enumerate(raw_values):
        if _is_bool(value):
            raise BacktestError(f"returns[{position}] must not be boolean")
    cleaned_returns = validate_return_values(raw_values, utc_index, on_missing=on_missing)
    cleaned_var = canonical_numeric_series(
        var, label="var", column="var", on_missing=on_missing, as_of=as_of
    )
    indicators = exception_indicators(cleaned_returns, cleaned_var, on_missing=on_missing)
    hashes = {
        "returns": hash_returns(cleaned_returns),
        "var": hash_series(cleaned_var, name="var", unit=Unit.DECIMAL_RETURN.value),
        "exceptions": hash_series(indicators, name="exception", unit=Unit.LABEL.value),
    }
    return indicators, hashes


def var_backtest(
    returns: object = None,
    var: object = None,
    *,
    exceptions: object = None,
    confidence: object,
    as_of: object,
    timestamp: object,
    parameters: Mapping[str, Any] | None = None,
    input_hashes: Mapping[str, str] | None = None,
    on_missing: str = "raise",
) -> BacktestReport:
    """Run Kupiec and Christoffersen VaR backtests.

    Parameters
    ----------
    returns :
        Decimal returns aligned to ``var`` by UTC timestamp. Omit when
        ``exceptions`` is supplied.
    var :
        Positive-loss VaR forecasts. An exception is ``-return > VaR``.
    exceptions :
        Optional boolean or 0/1 exception-indicator series.
    confidence :
        VaR confidence strictly inside ``(0, 1)``.
    as_of :
        Snapshot date or timezone-aware timestamp.
    timestamp :
        Caller-supplied timezone-aware UTC timestamp for the run record.
    parameters :
        Optional extra run-record parameters. Library-owned keys win.
    input_hashes :
        Optional extra input hashes. Library-owned keys win.
    on_missing :
        ``raise`` or ``propagate``.
    """
    policy = _require_on_missing(on_missing)
    parsed_confidence = parse_confidence(confidence)
    as_of_value(as_of)
    indicators, hashes = _indicators_from_inputs(
        returns=returns, var=var, exceptions=exceptions, as_of=as_of, on_missing=policy
    )
    values = [
        float(value) if not _is_missing(value) else float("nan") for value in indicators.tolist()
    ]
    return _finalise_backtest(
        indicators=indicators,
        indicator_values=values,
        confidence=parsed_confidence,
        as_of=as_of,
        timestamp=timestamp,
        parameters=parameters,
        input_hashes=input_hashes,
        on_missing=policy,
        library_hashes=hashes,
        measure="var_backtest",
    )


def kupiec_pof(
    *,
    n_exceptions: object,
    n_obs: object,
    confidence: object,
    as_of: object,
    timestamp: object,
    parameters: Mapping[str, Any] | None = None,
    input_hashes: Mapping[str, str] | None = None,
    on_missing: str = "raise",
) -> BacktestReport:
    """Run the Kupiec proportion-of-failures test from exception counts.

    Christoffersen statistics on the returned report are ``insufficient_data``
    because counts alone do not identify the chronological sequence.
    """
    policy = _require_on_missing(on_missing)
    parsed_confidence = parse_confidence(confidence)
    parsed_n = parse_n_obs(n_obs)
    parsed_x = parse_count(n_exceptions, label="n_exceptions")
    if parsed_x > parsed_n:
        raise BacktestError("n_exceptions must satisfy 0 <= n_exceptions <= n_obs")
    hashes = {
        "exceptions": hash_mapping({"n_exceptions": parsed_x, "n_obs": parsed_n}),
    }
    return _finalise_backtest(
        indicators=None,
        indicator_values=(),
        confidence=parsed_confidence,
        as_of=as_of,
        timestamp=timestamp,
        parameters=parameters,
        input_hashes=input_hashes,
        on_missing=policy,
        library_hashes=hashes,
        measure="kupiec_pof",
        sequence_available=False,
        n_obs=parsed_n,
        n_exceptions=parsed_x,
    )


def christoffersen(
    exceptions: object,
    *,
    confidence: object,
    as_of: object,
    timestamp: object,
    parameters: Mapping[str, Any] | None = None,
    input_hashes: Mapping[str, str] | None = None,
    on_missing: str = "raise",
) -> BacktestReport:
    """Run Christoffersen independence and conditional-coverage tests.

    ``exceptions`` is a chronological boolean or 0/1 series. Kupiec's
    statistic is included because conditional coverage is ``LR_pof + LR_ind``.
    """
    return var_backtest(
        exceptions=exceptions,
        confidence=confidence,
        as_of=as_of,
        timestamp=timestamp,
        parameters=parameters,
        input_hashes=input_hashes,
        on_missing=on_missing,
    )


def _binomial_pvalues(*, n_exceptions: int, n_obs: int, probability: float) -> tuple[float, float]:
    upper = _binom_upper_tail(n_exceptions, n_obs, probability)
    two_sided = _binom_two_sided(n_exceptions, n_obs, probability)
    return upper, two_sided


def _binomial_zone(
    *,
    n_exceptions: int,
    n_obs: int,
    probability: float,
    yellow_cutoff: float,
    red_cutoff: float,
) -> tuple[Literal["green", "yellow", "red"], int, int, float]:
    cdf = 0.0
    observed_cdf = 1.0
    yellow_start = n_obs + 1
    red_start = n_obs + 1
    for count in range(n_obs + 1):
        cdf = min(1.0, cdf + _binom_pmf(count, n_obs, probability))
        if count == n_exceptions:
            observed_cdf = cdf
        if count >= 1 and yellow_start == n_obs + 1 and cdf >= yellow_cutoff:
            yellow_start = count
        if count >= 1 and red_start == n_obs + 1 and cdf >= red_cutoff:
            red_start = count
    if n_exceptions == 0 or observed_cdf < yellow_cutoff:
        zone: Literal["green", "yellow", "red"] = "green"
    elif observed_cdf < red_cutoff:
        zone = "yellow"
    else:
        zone = "red"
    return zone, yellow_start, red_start, observed_cdf


def _basel_zone(n_exceptions: int) -> Literal["green", "yellow", "red"]:
    if n_exceptions <= BASEL_GREEN_MAX:
        return "green"
    if n_exceptions <= BASEL_YELLOW_MAX:
        return "yellow"
    return "red"


def _traffic_summary(
    *,
    zone: Literal["green", "yellow", "red"],
    n_exceptions: int,
    n_obs: int,
    confidence: float,
    helper: str,
    yellow_cutoff: float | None,
    red_cutoff: float | None,
    yellow_start: int | None,
    red_start: int | None,
    cdf: float | None,
    upper: float,
    two_sided: float,
) -> pd.DataFrame:
    frame = pd.DataFrame(
        {
            "value": [
                zone,
                n_exceptions,
                n_obs,
                confidence,
                helper,
                yellow_cutoff,
                red_cutoff,
                yellow_start,
                red_start,
                cdf,
                upper,
                two_sided,
            ]
        },
        index=pd.Index(
            [
                "zone",
                "n_exceptions",
                "n_obs",
                "confidence",
                "helper",
                "yellow_cutoff",
                "red_cutoff",
                "yellow_start",
                "red_start",
                "cdf",
                "binomial_pvalue_upper",
                "binomial_pvalue_two_sided",
            ],
            name="field",
        ),
    )
    stamp_units(frame, {"value": Unit.LABEL.value})
    return frame


def _finalise_traffic(
    *,
    zone: Literal["green", "yellow", "red"],
    n_exceptions: int,
    n_obs: int,
    confidence: float,
    helper: Literal["basel", "binomial"],
    yellow_cutoff: float | None,
    red_cutoff: float | None,
    yellow_start: int | None,
    red_start: int | None,
    cdf: float | None,
    as_of: object,
    timestamp: object,
    parameters: Mapping[str, Any] | None,
    input_hashes: Mapping[str, str] | None,
    on_missing: Literal["raise", "propagate"],
) -> TrafficLightReport:
    as_of_value(as_of)
    probability = 1.0 - confidence
    upper, two_sided = _binomial_pvalues(
        n_exceptions=n_exceptions, n_obs=n_obs, probability=probability
    )
    summary = _traffic_summary(
        zone=zone,
        n_exceptions=n_exceptions,
        n_obs=n_obs,
        confidence=confidence,
        helper=helper,
        yellow_cutoff=yellow_cutoff,
        red_cutoff=red_cutoff,
        yellow_start=yellow_start,
        red_start=red_start,
        cdf=cdf,
        upper=upper,
        two_sided=two_sided,
    )
    owned = _owned_parameters(
        as_of=as_of,
        on_missing=on_missing,
        confidence=confidence,
        extra={
            "measure": f"{helper}_traffic_light",
            "n_obs": n_obs,
            "n_exceptions": n_exceptions,
            "yellow_cutoff": yellow_cutoff,
            "red_cutoff": red_cutoff,
            "zone": zone,
        },
    )
    params = merge_parameters(parameters, conventions=_CONVENTIONS, owned=owned)
    hashes = merge_backtest_hashes(
        {
            "exceptions": hash_mapping({"n_exceptions": n_exceptions, "n_obs": n_obs}),
            "conventions": hash_mapping(
                {
                    "confidence": confidence,
                    "alpha": 1.0 - confidence,
                    "helper": helper,
                    "yellow_cutoff": yellow_cutoff,
                    "red_cutoff": red_cutoff,
                    "n_obs": n_obs,
                }
            ),
        },
        input_hashes,
    )
    attached, record = attach_output(
        summary,
        timestamp=timestamp,
        parameters=params,
        input_hashes=hashes,
        as_of=as_of,
        on_missing=on_missing,
    )
    return TrafficLightReport(
        _summary=attached,
        _run=record,
        _zone=zone,
        _n_exceptions=n_exceptions,
        _n_obs=n_obs,
        _confidence=confidence,
        _helper=helper,
        _yellow_cutoff=yellow_cutoff,
        _red_cutoff=red_cutoff,
        _yellow_start=yellow_start,
        _red_start=red_start,
        _cdf=cdf,
        _binomial_pvalue_upper=upper,
        _binomial_pvalue_two_sided=two_sided,
        _on_missing=on_missing,
    )


def basel_traffic_light(
    *,
    n_exceptions: object,
    n_obs: object,
    confidence: object,
    as_of: object,
    timestamp: object,
    parameters: Mapping[str, Any] | None = None,
    input_hashes: Mapping[str, str] | None = None,
    on_missing: str = "raise",
) -> TrafficLightReport:
    """Return the Basel traffic-light zone for a 250-day 99% VaR window.

    Green is 0–4 exceptions, yellow is 5–9, and red is 10 or more. Any other
    ``n_obs`` or ``confidence`` raises :class:`TrafficLightError`.
    """
    policy = _require_on_missing(on_missing)
    try:
        parsed_confidence = parse_confidence(confidence)
    except ConfidenceError as exc:
        raise TrafficLightError(
            "basel_traffic_light requires confidence == 0.99 and n_obs == 250"
        ) from exc
    parsed_n = parse_n_obs(n_obs)
    parsed_x = parse_count(n_exceptions, label="n_exceptions")
    if parsed_x > parsed_n:
        raise BacktestError("n_exceptions must satisfy 0 <= n_exceptions <= n_obs")
    if parsed_n != BASEL_N_OBS or parsed_confidence != BASEL_CONFIDENCE:
        raise TrafficLightError(
            "basel_traffic_light is scoped to n_obs == 250 and confidence == 0.99; "
            f"got n_obs={parsed_n} and confidence={parsed_confidence}"
        )
    zone = _basel_zone(parsed_x)
    cdf = _binom_cdf(parsed_x, parsed_n, 1.0 - parsed_confidence)
    return _finalise_traffic(
        zone=zone,
        n_exceptions=parsed_x,
        n_obs=parsed_n,
        confidence=parsed_confidence,
        helper="basel",
        yellow_cutoff=None,
        red_cutoff=None,
        yellow_start=BASEL_GREEN_MAX + 1,
        red_start=BASEL_YELLOW_MAX + 1,
        cdf=cdf,
        as_of=as_of,
        timestamp=timestamp,
        parameters=parameters,
        input_hashes=input_hashes,
        on_missing=policy,
    )


def binomial_traffic_light(
    *,
    n_exceptions: object,
    n_obs: object,
    confidence: object,
    as_of: object,
    timestamp: object,
    yellow_cutoff: object = DEFAULT_YELLOW_CUTOFF,
    red_cutoff: object = DEFAULT_RED_CUTOFF,
    parameters: Mapping[str, Any] | None = None,
    input_hashes: Mapping[str, str] | None = None,
    on_missing: str = "raise",
) -> TrafficLightReport:
    """Return a traffic-light zone from binomial cumulative-probability cut-offs.

    Defaults follow the Basel construction: yellow at ``0.95`` and red at
    ``0.9999``. With ``n_obs=250`` and ``confidence=0.99`` the zones match
    the fixed Basel helper: green 0–4, yellow 5–9, red 10 or more.
    """
    policy = _require_on_missing(on_missing)
    parsed_confidence = parse_confidence(confidence)
    parsed_n = parse_n_obs(n_obs)
    parsed_x = parse_count(n_exceptions, label="n_exceptions")
    if parsed_x > parsed_n:
        raise BacktestError("n_exceptions must satisfy 0 <= n_exceptions <= n_obs")
    parsed_yellow = parse_cutoff(yellow_cutoff, label="yellow_cutoff")
    parsed_red = parse_cutoff(red_cutoff, label="red_cutoff")
    if parsed_yellow >= parsed_red:
        raise TrafficLightError("yellow_cutoff must be strictly less than red_cutoff")
    zone, yellow_start, red_start, cdf = _binomial_zone(
        n_exceptions=parsed_x,
        n_obs=parsed_n,
        probability=1.0 - parsed_confidence,
        yellow_cutoff=parsed_yellow,
        red_cutoff=parsed_red,
    )
    return _finalise_traffic(
        zone=zone,
        n_exceptions=parsed_x,
        n_obs=parsed_n,
        confidence=parsed_confidence,
        helper="binomial",
        yellow_cutoff=parsed_yellow,
        red_cutoff=parsed_red,
        yellow_start=yellow_start,
        red_start=red_start,
        cdf=cdf,
        as_of=as_of,
        timestamp=timestamp,
        parameters=parameters,
        input_hashes=input_hashes,
        on_missing=policy,
    )


__all__ = [
    "BASEL_CONFIDENCE",
    "BASEL_GREEN_MAX",
    "BASEL_N_OBS",
    "BASEL_YELLOW_MAX",
    "DEFAULT_RED_CUTOFF",
    "DEFAULT_YELLOW_CUTOFF",
    "MIN_EXPECTED_EXCEPTIONS",
    "MIN_N_OBS",
    "BacktestReport",
    "TrafficLightReport",
    "basel_traffic_light",
    "binomial_traffic_light",
    "christoffersen",
    "kupiec_pof",
    "var_backtest",
]
