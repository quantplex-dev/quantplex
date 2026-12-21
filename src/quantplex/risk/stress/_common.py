"""Shared helpers for read-only filtered historical simulation."""

from __future__ import annotations

import math
import numbers
from collections.abc import Mapping
from datetime import date
from typing import Any, Literal, cast

import numpy as np
import pandas as pd

from quantplex.risk.schema.errors import MissingDataError, SchemaError
from quantplex.risk.schema.provenance import (
    RunRecord,
    attach_run_record,
    hash_table,
    snapshot_as_of,
)
from quantplex.risk.schema.tables import (
    UNIT_ATTR,
    check_on_missing,
    copy_frame,
    mark_read_only,
    normalize_as_of,
)
from quantplex.risk.stress.errors import (
    ConfidenceError,
    HorizonError,
    ModelError,
    ReturnIndexError,
    StressError,
    WindowError,
)

LOSS_SIGN_CONVENTION = (
    "VaR and ES are positive numbers measuring losses in the right tail of "
    "L = -return (decimal, over the stated horizon). VaR_alpha is the "
    "alpha-quantile of L. ES_alpha is the Acerbi-Tasche coherent tail "
    "expectation of L at tail mass 1 - alpha, which equals E[L | L >= VaR_alpha] "
    "when the VaR quantile has no ties. A 99% VaR of 0.025 means a 2.5% loss. "
    "If the quantile is a gain the value is negative and is returned as-is. "
    "Inputs are returns, never losses."
)
PERCENT_PER_DECIMAL = 100.0
VARIANCE_PERCENT_PER_DECIMAL = 10000.0
_MODELS = frozenset({"ewma", "garch"})
_WINDOW_POLICIES = frozenset({"rolling", "expanding"})
_MEANS = frozenset({"zero", "constant"})
_DISTS = frozenset({"normal", "t"})
_LIBRARY_PARAMETER_KEYS = frozenset(
    {
        "conventions",
        "seed",
        "model",
        "confidence",
        "horizon",
        "n_simulations",
        "window_policy",
        "window",
        "min_obs",
        "decay",
        "mean",
        "dist",
        "as_of",
        "on_missing",
        "loss_sign_convention",
        "maxiter",
        "measure",
    }
)
_LIBRARY_HASH_KEYS = frozenset({"returns", "estimation_sample", "conventions"})


def require_finite_number(value: object, *, label: str) -> float:
    """Return ``value`` as a finite float. Booleans and strings are rejected."""
    if isinstance(value, bool) or isinstance(value, str):
        raise TypeError(f"{label} must be a real number")
    if isinstance(value, numbers.Integral):
        number = float(int(value))
    elif isinstance(value, numbers.Real):
        number = float(value)
    else:
        raise TypeError(f"{label} must be a real number")
    if not math.isfinite(number):
        raise StressError(f"{label} must be finite")
    return number


def require_int(value: object, *, label: str) -> int:
    """Return ``value`` as an integer. Booleans and strings are rejected."""
    if isinstance(value, bool) or isinstance(value, str) or not isinstance(value, numbers.Integral):
        raise TypeError(f"{label} must be an integer")
    return int(value)


def parse_confidence(value: object) -> float:
    """Return ``value`` as a confidence level strictly inside ``(0, 1)``."""
    try:
        confidence = require_finite_number(value, label="confidence")
    except (TypeError, StressError) as exc:
        raise ConfidenceError("confidence must be a finite number in (0, 1)") from exc
    if confidence <= 0.0 or confidence >= 1.0:
        raise ConfidenceError("confidence must be in the open interval (0, 1)")
    return confidence


def parse_horizon(value: object) -> int:
    """Return ``value`` as an integer horizon of at least 1."""
    try:
        horizon = require_int(value, label="horizon")
    except TypeError as exc:
        raise HorizonError("horizon must be an integer >= 1") from exc
    if horizon < 1:
        raise HorizonError("horizon must be an integer >= 1")
    return horizon


def parse_seed(value: object) -> int:
    """Return ``value`` as a non-negative integer seed."""
    seed = require_int(value, label="seed")
    if seed < 0:
        raise StressError("seed must be a non-negative integer")
    return seed


def parse_n_simulations(value: object) -> int:
    """Return ``value`` as a positive simulation count."""
    count = require_int(value, label="n_simulations")
    if count < 1:
        raise StressError("n_simulations must be an integer >= 1")
    return count


def parse_min_obs(value: object) -> int:
    """Return ``value`` as a minimum sample size of at least 2."""
    minimum = require_int(value, label="min_obs")
    if minimum < 2:
        raise WindowError("min_obs must be an integer >= 2")
    return minimum


def parse_window_policy(value: object) -> Literal["rolling", "expanding"]:
    """Return ``rolling`` or ``expanding``."""
    if not isinstance(value, str) or value not in _WINDOW_POLICIES:
        raise WindowError("window_policy must be 'rolling' or 'expanding'")
    if value == "rolling":
        return "rolling"
    return "expanding"


def parse_window(
    value: object, *, policy: Literal["rolling", "expanding"], min_obs: int
) -> int | None:
    """Return the rolling window length, or ``None`` for an expanding window."""
    if policy == "expanding":
        if value is not None:
            raise WindowError("window must be None when window_policy is 'expanding'")
        return None
    if value is None:
        raise WindowError("window is required when window_policy is 'rolling'")
    window = require_int(value, label="window")
    if window < min_obs:
        raise WindowError("window must be an integer >= min_obs")
    return window


def parse_model(value: object) -> Literal["ewma", "garch"]:
    """Return ``ewma`` or ``garch``."""
    if not isinstance(value, str) or value not in _MODELS:
        raise ModelError("model must be 'ewma' or 'garch'")
    if value == "ewma":
        return "ewma"
    return "garch"


def parse_decay(value: object, *, model: Literal["ewma", "garch"]) -> float | None:
    """Return the EWMA decay, strictly inside ``(0, 1)``."""
    if model == "garch":
        if value is not None:
            raise ModelError("decay is only used when model is 'ewma'")
        return None
    if value is None:
        raise ModelError("decay is required when model is 'ewma'")
    decay = require_finite_number(value, label="decay")
    if decay <= 0.0 or decay >= 1.0:
        raise ModelError("decay must be in the open interval (0, 1)")
    return decay


def parse_mean(value: object) -> Literal["zero", "constant"]:
    """Return ``zero`` or ``constant``."""
    if not isinstance(value, str) or value not in _MEANS:
        raise ModelError("mean must be 'zero' or 'constant'")
    if value == "zero":
        return "zero"
    return "constant"


def parse_dist(value: object) -> Literal["normal", "t"]:
    """Return ``normal`` or ``t``."""
    if value is None:
        return "normal"
    if not isinstance(value, str) or value not in _DISTS:
        raise ModelError("dist must be 'normal' or 't'")
    if value == "normal":
        return "normal"
    return "t"


def parse_maxiter(value: object) -> int | None:
    """Return an optional iteration cap for the GARCH fit.

    ``maxiter`` must be an integer ``>= 1`` when it is supplied.
    """
    if value is None:
        return None
    maxiter = require_int(value, label="maxiter")
    if maxiter < 1:
        raise ModelError("maxiter must be an integer >= 1 or None")
    return maxiter


def parse_garch_options(
    *,
    model: Literal["ewma", "garch"],
    dist: object,
    maxiter: object,
) -> tuple[Literal["normal", "t"] | None, int | None]:
    """Return GARCH ``dist`` and ``maxiter``, rejecting them for EWMA."""
    if model == "ewma":
        if dist is not None:
            raise ModelError("dist is only used when model is 'garch'")
        if maxiter is not None:
            raise ModelError("maxiter is only used when model is 'garch'")
        return None, None
    return parse_dist(dist), parse_maxiter(maxiter)


def garch_parameter_count(
    *,
    mean: Literal["zero", "constant"],
    dist: Literal["normal", "t"],
) -> int:
    """Return the GARCH(1,1) parameter count for ``mean`` and ``dist``."""
    count = 3
    if mean == "constant":
        count += 1
    if dist == "t":
        count += 1
    return count


def require_utc_index(index: pd.Index, *, label: str) -> pd.DatetimeIndex:
    """Return ``index`` as a unique, sorted, timezone-aware UTC datetime index."""
    if not isinstance(index, pd.DatetimeIndex):
        raise ReturnIndexError(f"{label} index must be a UTC datetime index")
    if index.tz is None:
        raise ReturnIndexError(f"{label} index must be timezone-aware UTC")
    utc = index.tz_convert("UTC")
    if hasattr(utc, "as_unit"):
        utc = utc.as_unit("ns")
    if not bool(utc.is_unique):
        raise ReturnIndexError(f"{label} index labels must be unique")
    if not bool(utc.is_monotonic_increasing):
        raise ReturnIndexError(f"{label} index labels must be sorted")
    return utc


def _series_values(series: object) -> list[object]:
    """Return series values as plain Python objects."""
    if not isinstance(series, pd.Series):
        raise StressError("returns must be a pandas Series or DataFrame")
    values: list[object] = []
    array = np.asarray(cast(Any, series.to_numpy()), dtype=object)
    for item in array.tolist():
        values.append(cast(object, item))
    return values


def _is_missing(value: object) -> bool:
    if value is None:
        return True
    if isinstance(value, float) and math.isnan(value):
        return True
    try:
        result = pd.isna(value)
    except (TypeError, ValueError):
        return False
    return bool(result) if isinstance(result, (bool, int)) else False


def parse_returns_structure(returns: object) -> tuple[list[object], pd.DatetimeIndex]:
    """Validate return-series structure and the UTC index.

    Missing and non-finite values are not checked here. Callers slice
    ``< as_of`` first, then validate values on that estimation history.
    """
    raw_values: list[object]
    raw_index: pd.Index
    raw_dtype: str
    if isinstance(returns, pd.Series):
        raw_values = _series_values(cast(object, returns))
        raw_index = returns.index
        raw_dtype = str(returns.dtype)
    elif isinstance(returns, pd.DataFrame):
        if not bool(returns.columns.is_unique):
            raise StressError("returns table column labels must be unique")
        if "return" in returns.columns:
            picked = returns.loc[:, "return"]
        elif returns.shape[1] == 1:
            picked = returns.iloc[:, 0]
        else:
            raise StressError("returns table must contain a 'return' column or a single column")
        raw_values = _series_values(cast(object, picked))
        raw_index = returns.index
        raw_dtype = str(picked.dtype)
        for name, dtype in zip(returns.columns, returns.dtypes, strict=True):
            if str(dtype) == "float32":
                raise StressError(f"returns column {name!r}: dtype must be float64, got float32")
    else:
        raise StressError("returns must be a pandas Series or DataFrame")

    if raw_dtype == "float32":
        raise StressError("returns dtype must be float64, got float32")
    if raw_dtype in {"bool", "boolean"}:
        raise StressError("returns must not be boolean")
    utc_index = require_utc_index(raw_index, label="returns")
    return raw_values, utc_index


def validate_return_values(
    raw_values: list[object],
    index: pd.DatetimeIndex,
    *,
    on_missing: Literal["raise", "propagate"],
) -> pd.Series:
    """Validate decimal-return values on one already-sliced history."""
    values: list[float] = []
    for position, value in enumerate(raw_values):
        label = f"returns[{position}]"
        if isinstance(value, bool):
            raise StressError(f"{label} must not be boolean")
        if _is_missing(value):
            if on_missing == "raise":
                raise MissingDataError("return")
            values.append(float("nan"))
            continue
        values.append(require_finite_number(value, label=label))
    cleaned = pd.Series(values, index=index, name="return", dtype="float64")
    if on_missing == "raise" and bool(cleaned.isna().any()):
        raise MissingDataError("return")
    return cleaned


def canonical_returns(
    returns: object,
    *,
    on_missing: Literal["raise", "propagate"],
) -> pd.Series:
    """Return a validated decimal-return series with a UTC index.

    Inputs are returns, never losses. ``float32``, booleans, infinities, and
    non-numeric values are rejected. Missing values follow ``on_missing``.
    Prefer slicing ``< as_of`` before calling this on a full input series.
    """
    raw_values, utc_index = parse_returns_structure(returns)
    return validate_return_values(raw_values, utc_index, on_missing=on_missing)


def as_of_cutoff(as_of: object) -> pd.Timestamp:
    """Return the UTC cutoff. Estimation uses timestamps strictly before it."""
    normalised = normalize_as_of(as_of)
    if isinstance(normalised, pd.Timestamp):
        stamp = normalised.tz_convert("UTC")
        if hasattr(stamp, "as_unit"):
            stamp = stamp.as_unit("ns")
        return stamp
    return pd.Timestamp(normalised.isoformat(), tz="UTC")


def estimation_sample(
    returns: pd.Series,
    *,
    as_of: object,
    window_policy: Literal["rolling", "expanding"],
    window: int | None,
    min_obs: int,
    on_missing: Literal["raise", "propagate"],
) -> pd.Series:
    """Return observations strictly before ``as_of``, then apply the window.

    The forecast date ``t`` never sees ``r_t`` or any later observation.
    """
    cutoff = as_of_cutoff(as_of)
    history = returns.loc[returns.index < cutoff]
    if on_missing == "raise" and bool(history.isna().any()):
        raise MissingDataError("return")
    if window_policy == "rolling":
        if window is None:
            raise WindowError("window is required when window_policy is 'rolling'")
        history = history.iloc[-window:]
    if int(len(history)) < min_obs:
        raise WindowError(
            f"estimation sample has {len(history)} observations; min_obs is {min_obs}"
        )
    return history


def hash_returns(returns: pd.Series) -> str:
    """Hash a return series after canonical UTC nanosecond normalisation."""
    frame = returns.to_frame(name="return")
    index = frame.index
    if isinstance(index, pd.DatetimeIndex):
        utc = index.tz_convert("UTC") if index.tz is not None else index
        if hasattr(utc, "as_unit"):
            utc = utc.as_unit("ns")
        frame.index = utc
    frame.attrs[UNIT_ATTR] = {"return": "decimal_return"}
    return hash_table(frame)


def hash_mapping(values: Mapping[str, object]) -> str:
    """Return a stable hash of a mapping by hashing a one-column table."""
    keys = sorted(str(key) for key in values)
    frame = pd.DataFrame(
        {"value": [str(values[key]) for key in keys]},
        index=pd.Index(keys, name="key"),
    )
    return hash_table(frame)


def stamp_units(frame: pd.DataFrame, units: Mapping[str, str]) -> pd.DataFrame:
    """Declare column units on ``frame.attrs``."""
    frame.attrs[UNIT_ATTR] = dict(units)
    return frame


def merge_input_hashes(
    library_hashes: Mapping[str, str],
    caller_hashes: object,
) -> dict[str, str]:
    """Merge caller hashes. Caller-supplied reserved keys raise an error."""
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


def merge_parameters(
    caller: object,
    *,
    conventions: str,
    owned: Mapping[str, Any],
) -> dict[str, Any]:
    """Return run-record parameters. Library-owned keys always win."""
    payload: dict[str, Any] = {}
    if caller is not None:
        if not isinstance(caller, Mapping):
            raise StressError("parameters must be a mapping")
        items = list(cast(Mapping[object, object], caller).items())
        for key, value in items:
            if not isinstance(key, str):
                raise StressError("parameters keys must be strings")
            if key in _LIBRARY_PARAMETER_KEYS:
                continue
            payload[key] = value
    payload.update(dict(owned))
    payload["conventions"] = conventions
    if "seed" not in payload or payload["seed"] is None:
        raise StressError("parameters must include seed")
    return payload


def attach_output(
    table: pd.DataFrame,
    *,
    timestamp: object,
    parameters: Mapping[str, Any],
    input_hashes: Mapping[str, str],
    as_of: object,
    on_missing: str,
) -> tuple[pd.DataFrame, RunRecord]:
    """Hash ``table`` and attach a caller-timestamped run record.

    The returned frame is re-frozen after the record is attached.
    """
    policy = check_on_missing(on_missing)
    record = RunRecord.build(
        table,
        timestamp=timestamp,
        parameters=parameters,
        input_hashes=input_hashes,
        as_of=snapshot_as_of(normalize_as_of(as_of)),
        contract="table",
        on_missing=policy,
    )
    attached = attach_run_record(table, record)
    mark_read_only(attached)
    return attached, record


def freeze_copy(frame: pd.DataFrame) -> pd.DataFrame:
    """Return a defensive copy of ``frame``."""
    return copy_frame(frame)


def snapshot_label(as_of: object) -> str:
    """Return canonical ``as_of`` text."""
    return snapshot_as_of(normalize_as_of(as_of))


def as_of_value(as_of: object) -> date | pd.Timestamp:
    """Return a normalised ``as_of`` value."""
    return normalize_as_of(as_of)


def decimal_from_percent(value: float) -> float:
    """Convert a percent return or volatility into a decimal."""
    return value / PERCENT_PER_DECIMAL


def decimal_variance_from_percent(value: float) -> float:
    """Convert a percent-squared variance or omega into decimal units."""
    return value / VARIANCE_PERCENT_PER_DECIMAL


def percent_from_decimal(values: pd.Series | np.ndarray) -> np.ndarray:
    """Convert decimal returns into percent for the ``arch`` optimiser."""
    array = np.asarray(values, dtype="float64")
    return array * PERCENT_PER_DECIMAL


def residual_draws(
    residuals: np.ndarray,
    *,
    seed: int,
    n_simulations: int,
    horizon: int,
) -> np.ndarray:
    """Draw standardised residuals with replacement from a seeded generator.

    ``seed`` controls only this resampling. The GARCH and EWMA fits themselves
    are deterministic and do not consume the seed.
    """
    if residuals.size == 0:
        raise StressError("standardised residual pool is empty")
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, residuals.size, size=(n_simulations, horizon))
    return residuals[indices]


def quantile_and_es(losses: np.ndarray, *, confidence: float) -> tuple[float, float]:
    """Return VaR and Acerbi-Tasche ES of the loss sample.

    ``VaR`` is the ``confidence`` quantile of ``L``. ``ES`` is the coherent
    Acerbi-Tasche (2002) discrete tail expectation at tail mass
    ``alpha = 1 - confidence``. When the VaR quantile has no ties this
    matches ``E[L | L >= VaR]``. Negative values are kept.
    """
    if losses.size == 0:
        raise StressError("simulated loss sample is empty")
    var = _linear_quantile(losses, confidence)
    es = acerbi_tasche_es(losses, confidence=confidence)
    return var, es


def acerbi_tasche_es(losses: np.ndarray, *, confidence: float) -> float:
    """Return the Acerbi-Tasche discrete expected shortfall of ``losses``.

    Losses are sorted ascending. With tail mass ``alpha = 1 - confidence``
    and ``k = floor(n * alpha)``, the estimator sums the ``k`` worst losses
    and applies the fractional weight ``n * alpha - k`` to the boundary
    order statistic so the tail mass equals ``alpha`` exactly.
    """
    values = np.asarray(losses, dtype="float64")
    count = int(values.size)
    if count == 0:
        raise StressError("simulated loss sample is empty")
    ordered = sorted(float(value) for value in values.tolist())
    alpha = 1.0 - confidence
    tail_mass = count * alpha
    if tail_mass <= 0.0:
        return ordered[-1]
    whole = int(math.floor(tail_mass))
    fraction = tail_mass - whole
    if whole == 0:
        return ordered[-1]
    total = sum(ordered[-whole:])
    if fraction > 0.0:
        total += fraction * ordered[-(whole + 1)]
        return total / tail_mass
    return total / whole


def _linear_quantile(values: np.ndarray, confidence: float) -> float:
    """Return the linear quantile used by NumPy's default ``quantile`` method."""
    ordered = sorted(float(value) for value in values.tolist())
    count = len(ordered)
    if count == 1:
        return ordered[0]
    position = confidence * (count - 1)
    lower = int(position)
    upper = min(lower + 1, count - 1)
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def require_on_missing(policy: object) -> Literal["raise", "propagate"]:
    """Return a framework missing-data policy."""
    try:
        return check_on_missing(policy)
    except (TypeError, ValueError, SchemaError):
        raise
