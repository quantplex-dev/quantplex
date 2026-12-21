"""Annualised tracking error for live, target, and simulated books.

Tracking error is the annualised standard deviation of active returns for
``L − T``, ``L − S``, and ``S − T`` over a stated window:

``TE = sqrt(annualisation_factor) × std(active_returns, ddof=ddof)``

``annualisation_factor`` is the number of periods in a year: ``252`` for
daily observations, ``12`` for monthly, and ``1`` when the series is
already annual. ``return_unit`` is ``decimal`` or ``percent``. The library
does not infer a unit from value magnitudes. ``ddof`` is the divisor
convention: ``1`` is the sample standard deviation and ``0`` is the
population standard deviation. At least two aligned observations are
required.

``active_returns`` is stored in decimal. Summary ``tracking_error``,
``active_return_mean``, and ``active_return_ann`` follow the declared
``return_unit``.

Local returns translate into the base currency with explicit start and end
FX rates quoted as base currency units per 1 unit of local currency
(``base_per_local``):

``r_base = (1 + r_local) × fx_end / fx_start − 1``

A local series is never mixed with a base-currency series. Series align by
UTC timestamp label. Row position is never used.

This module measures. It does not choose holdings or emit orders.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Literal, cast

import numpy as np
import pandas as pd

from quantplex.risk.schema.errors import MissingDataError
from quantplex.risk.schema.provenance import RunRecord, hash_table, verify_run_record
from quantplex.risk.schema.tables import UNIT_ATTR, Unit, check_on_missing
from quantplex.risk.tracking._common import (
    as_of_value,
    attach_output,
    decimal_return,
    freeze_copy,
    hash_mapping,
    is_missing,
    parse_annualisation_factor,
    parse_currency_basis,
    parse_ddof,
    parse_return_unit,
    parse_window,
    reject_float32,
    reported_return,
    require_currency_code,
    require_fx_present,
    require_numeric_cell,
    require_parameters,
    require_unique_columns,
    require_utc_index,
    snapshot_label,
    stamp_units,
)
from quantplex.risk.tracking.errors import CurrencyError, ReturnUnitError, TrackingError

_ACTIVE_UNITS = {
    "live_minus_target": Unit.DECIMAL_RETURN.value,
    "live_minus_simulated": Unit.DECIMAL_RETURN.value,
    "simulated_minus_target": Unit.DECIMAL_RETURN.value,
}
_REQUIRED_COLUMNS = ("live", "target", "simulated")
_CONVENTIONS = "quantplex.risk.tracking.error.v1"
_PAIRS = (
    ("L-T", "live_minus_target"),
    ("L-S", "live_minus_simulated"),
    ("S-T", "simulated_minus_target"),
)


@dataclass(frozen=True, eq=False)
class TrackingErrorReport:
    """Read-only tracking-error measurement for the three book pairs."""

    _live_target: float
    _live_simulated: float
    _simulated_target: float
    _summary: pd.DataFrame
    _active_returns: pd.DataFrame
    _run: RunRecord
    _annualisation_factor: float
    _return_unit: Literal["decimal", "percent"]
    _ddof: int
    _window: int | None
    _n_obs: int
    _currency_basis: Literal["local", "base"]
    _base_currency: str
    _on_missing: Literal["raise", "propagate"]

    @property
    def live_target(self) -> float:
        """Annualised tracking error of live versus target, ``L − T``."""
        return self._live_target

    @property
    def live_simulated(self) -> float:
        """Annualised tracking error of live versus simulated, ``L − S``."""
        return self._live_simulated

    @property
    def simulated_target(self) -> float:
        """Annualised tracking error of simulated versus target, ``S − T``."""
        return self._simulated_target

    @property
    def summary(self) -> pd.DataFrame:
        """Defensive copy of the summary table, including the run record."""
        return freeze_copy(self._summary)

    @property
    def active_returns(self) -> pd.DataFrame:
        """Defensive copy of the aligned active-return table, stored in decimal."""
        return freeze_copy(self._active_returns)

    @property
    def run(self) -> RunRecord:
        """Provenance record for :attr:`summary`."""
        return self._run

    @property
    def annualisation_factor(self) -> float:
        """Declared periods per year."""
        return self._annualisation_factor

    @property
    def return_unit(self) -> Literal["decimal", "percent"]:
        """Declared return unit of the inputs and of the reported tracking error."""
        return self._return_unit

    @property
    def ddof(self) -> int:
        """Standard-deviation divisor convention."""
        return self._ddof

    @property
    def window(self) -> int | None:
        """Declared window length, or ``None`` for the full aligned sample."""
        return self._window

    @property
    def n_obs(self) -> int:
        """Number of aligned observations used."""
        return self._n_obs

    @property
    def currency_basis(self) -> Literal["local", "base"]:
        """Whether input returns were local or already in the base currency."""
        return self._currency_basis

    @property
    def base_currency(self) -> str:
        """Base currency of the measurement."""
        return self._base_currency

    @property
    def on_missing(self) -> Literal["raise", "propagate"]:
        """Missing-data policy used by the measurement."""
        return self._on_missing

    def verify(self) -> RunRecord:
        """Check that stored tables still match their run records and scalars."""
        record = verify_run_record(self._summary, self._run)
        verify_run_record(self._active_returns)
        checks = {
            "L-T": self._live_target,
            "L-S": self._live_simulated,
            "S-T": self._simulated_target,
        }
        for pair, stored in checks.items():
            table_value = _as_float(self._summary.loc[pair, "tracking_error"], label=pair)
            if not _same_number(table_value, stored):
                raise TrackingError(
                    f"stored {pair} tracking error does not match the summary table"
                )
        return record


def tracking_error(
    returns: object,
    *,
    annualisation_factor: object,
    return_unit: object,
    currency_basis: object,
    return_currency: object,
    base_currency: object,
    ddof: object,
    window: object,
    as_of: object,
    timestamp: object,
    parameters: Mapping[str, Any] | None = None,
    on_missing: str = "raise",
) -> TrackingErrorReport:
    """Compute annualised tracking error for ``L−T``, ``L−S``, and ``S−T``.

    FX rates, when present, are quoted as ``base_per_local``.
    ``active_returns`` is stored in decimal.

    Parameters
    ----------
    returns :
        pandas DataFrame with a UTC datetime index and columns ``live``,
        ``target``, and ``simulated``. When ``currency_basis`` is
        ``local``, the table must also carry ``fx_start`` and ``fx_end``.
    annualisation_factor :
        Periods per year. ``252`` for daily, ``12`` for monthly, ``1``
        for annual.
    return_unit :
        ``decimal`` or ``percent``.
    currency_basis :
        ``local`` or ``base``. Local returns are translated with the FX
        columns. Base returns must already be in ``base_currency``.
    return_currency :
        Currency of the supplied returns.
    base_currency :
        Reporting currency.
    ddof :
        ``0`` or ``1``.
    window :
        Number of most recent aligned observations, or ``None`` for the
        full aligned sample.
    as_of :
        Snapshot date or timezone-aware timestamp.
    timestamp :
        Caller-supplied timezone-aware UTC timestamp for the run record.
    parameters :
        Optional run-record parameters. ``conventions`` is library-owned.
    on_missing :
        ``raise`` or ``propagate``.
    """
    policy = check_on_missing(on_missing)
    factor = parse_annualisation_factor(annualisation_factor)
    unit = parse_return_unit(return_unit)
    basis = parse_currency_basis(currency_basis)
    local_currency = require_currency_code(return_currency, label="return_currency")
    base = require_currency_code(base_currency, label="base_currency")
    divisor = parse_ddof(ddof)
    declared_window = parse_window(window)
    as_of_norm = as_of_value(as_of)
    if not isinstance(returns, pd.DataFrame):
        raise TrackingError("returns must be a pandas DataFrame")
    require_unique_columns(returns, table="returns")
    reject_float32(returns, table="returns")
    _check_declared_units(returns, return_unit=unit)
    aligned = _canonical_returns(
        returns,
        currency_basis=basis,
        return_currency=local_currency,
        base_currency=base,
        return_unit=unit,
        on_missing=policy,
    )
    hashable = aligned.copy(deep=True)
    if declared_window is not None:
        if declared_window > len(aligned):
            raise TrackingError("window is longer than the aligned sample")
        aligned = aligned.iloc[-declared_window:]
    n_obs = int(len(aligned))
    if n_obs < 2:
        raise TrackingError("aligned sample must contain at least two observations")
    active = pd.DataFrame(
        {
            "live_minus_target": aligned["live"] - aligned["target"],
            "live_minus_simulated": aligned["live"] - aligned["simulated"],
            "simulated_minus_target": aligned["simulated"] - aligned["target"],
        },
        index=aligned.index,
    )
    active.index.name = "timestamp"
    values = {
        "L-T": _annualised_std(active["live_minus_target"], ddof=divisor, factor=factor, unit=unit),
        "L-S": _annualised_std(
            active["live_minus_simulated"], ddof=divisor, factor=factor, unit=unit
        ),
        "S-T": _annualised_std(
            active["simulated_minus_target"], ddof=divisor, factor=factor, unit=unit
        ),
    }
    means = {
        "L-T": _reported_mean(active["live_minus_target"], unit=unit),
        "L-S": _reported_mean(active["live_minus_simulated"], unit=unit),
        "S-T": _reported_mean(active["simulated_minus_target"], unit=unit),
    }
    pair_n = {
        "L-T": _valid_count(active["live_minus_target"]),
        "L-S": _valid_count(active["live_minus_simulated"]),
        "S-T": _valid_count(active["simulated_minus_target"]),
    }
    if policy == "raise" and any(is_missing(value) for value in values.values()):
        raise MissingDataError("tracking_error")
    if policy == "raise" and any(count < 2 for count in pair_n.values()):
        raise TrackingError("each pair must contain at least two valid observations")
    window_label = "full" if declared_window is None else str(declared_window)
    summary = pd.DataFrame(
        {
            "pair": [pair for pair, _ in _PAIRS],
            "tracking_error": [values[pair] for pair, _ in _PAIRS],
            "active_return_mean": [means[pair] for pair, _ in _PAIRS],
            "active_return_ann": [means[pair] * factor for pair, _ in _PAIRS],
            "n_obs": [pair_n[pair] for pair, _ in _PAIRS],
            "window": [window_label, window_label, window_label],
            "annualisation_factor": [factor, factor, factor],
            "return_unit": [unit, unit, unit],
            "ddof": [divisor, divisor, divisor],
            "currency_basis": [basis, basis, basis],
            "base_currency": [base, base, base],
        },
        index=pd.Index([pair for pair, _ in _PAIRS], name="pair"),
    )
    stamp_units(summary, _summary_units(unit))
    stamp_units(active, _ACTIVE_UNITS)
    params = require_parameters(parameters, conventions=_CONVENTIONS)
    params.update(
        {
            "annualisation_factor": factor,
            "return_unit": unit,
            "ddof": divisor,
            "window": declared_window,
            "currency_basis": basis,
            "return_currency": local_currency,
            "base_currency": base,
            "as_of": snapshot_label(as_of_norm),
            "on_missing": policy,
            "tolerance": None,
        }
    )
    input_hashes = {
        "returns": hash_table(_hashable_returns(hashable)),
        "conventions": hash_mapping(
            {
                "annualisation_factor": factor,
                "return_unit": unit,
                "ddof": divisor,
                "window": declared_window,
                "currency_basis": basis,
                "base_currency": base,
            }
        ),
    }
    attached_active, _ = attach_output(
        active,
        timestamp=timestamp,
        parameters=params,
        input_hashes=input_hashes,
        as_of=as_of_norm,
        on_missing=policy,
    )
    attached_summary, record = attach_output(
        summary,
        timestamp=timestamp,
        parameters=params,
        input_hashes=input_hashes,
        as_of=as_of_norm,
        on_missing=policy,
    )
    return TrackingErrorReport(
        _live_target=values["L-T"],
        _live_simulated=values["L-S"],
        _simulated_target=values["S-T"],
        _summary=attached_summary,
        _active_returns=attached_active,
        _run=record,
        _annualisation_factor=factor,
        _return_unit=unit,
        _ddof=divisor,
        _window=declared_window,
        _n_obs=n_obs,
        _currency_basis=basis,
        _base_currency=base,
        _on_missing=policy,
    )


def _summary_units(return_unit: Literal["decimal", "percent"]) -> dict[str, str]:
    tracking_unit = (
        Unit.PERCENT_RETURN.value if return_unit == "percent" else Unit.DECIMAL_RETURN.value
    )
    return {
        "pair": Unit.LABEL.value,
        "tracking_error": tracking_unit,
        "active_return_mean": tracking_unit,
        "active_return_ann": tracking_unit,
        "n_obs": Unit.LABEL.value,
        "window": Unit.LABEL.value,
        "annualisation_factor": Unit.LABEL.value,
        "return_unit": Unit.LABEL.value,
        "ddof": Unit.LABEL.value,
        "currency_basis": Unit.LABEL.value,
        "base_currency": Unit.CURRENCY_CODE.value,
    }


def _check_declared_units(
    returns: pd.DataFrame, *, return_unit: Literal["decimal", "percent"]
) -> None:
    declared = returns.attrs.get(UNIT_ATTR)
    if declared is None:
        return
    if not isinstance(declared, Mapping):
        raise ReturnUnitError("returns attrs units must be a mapping")
    expected = Unit.PERCENT_RETURN.value if return_unit == "percent" else Unit.DECIMAL_RETURN.value
    mapping = cast(Mapping[object, object], declared)
    items = list(mapping.items())
    units: dict[str, object] = {}
    for key, value in items:
        units[str(key)] = value
    for column in _REQUIRED_COLUMNS:
        if column not in units:
            continue
        actual = units[column]
        if actual != expected:
            raise ReturnUnitError(
                f"returns column {column!r} unit {actual!r} does not match return_unit {return_unit!r}"
            )


def _canonical_returns(
    returns: pd.DataFrame,
    *,
    currency_basis: Literal["local", "base"],
    return_currency: str,
    base_currency: str,
    return_unit: Literal["decimal", "percent"],
    on_missing: Literal["raise", "propagate"],
) -> pd.DataFrame:
    utc_index = require_utc_index(returns.index, label="returns")
    frame = returns.copy(deep=True)
    frame.index = utc_index
    frame = frame.sort_index()
    for column in _REQUIRED_COLUMNS:
        if column not in frame.columns:
            raise TrackingError(f"returns must include column {column!r}")
    if currency_basis == "base":
        if return_currency != base_currency:
            raise CurrencyError(
                "base-currency returns require return_currency to equal base_currency"
            )
        if "fx_start" in frame.columns or "fx_end" in frame.columns:
            raise CurrencyError("base-currency returns must not carry FX columns")
    else:
        if "fx_start" not in frame.columns or "fx_end" not in frame.columns:
            raise CurrencyError("local-currency returns require fx_start and fx_end columns")
    live = _decimal_column(frame["live"], label="live", unit=return_unit, on_missing=on_missing)
    target = _decimal_column(
        frame["target"], label="target", unit=return_unit, on_missing=on_missing
    )
    simulated = _decimal_column(
        frame["simulated"], label="simulated", unit=return_unit, on_missing=on_missing
    )
    if currency_basis == "local":
        fx_start = _fx_column(
            frame["fx_start"],
            label="fx_start",
            currency=return_currency,
            base_currency=base_currency,
            on_missing=on_missing,
        )
        fx_end = _fx_column(
            frame["fx_end"],
            label="fx_end",
            currency=return_currency,
            base_currency=base_currency,
            on_missing=on_missing,
        )
        if return_currency == base_currency:
            for stamp, start_rate, end_rate in zip(
                frame.index, fx_start.tolist(), fx_end.tolist(), strict=True
            ):
                if not is_missing(start_rate) and start_rate != 1.0:
                    raise CurrencyError(
                        f"fx_start must be 1.0 when return_currency equals the base currency "
                        f"at {stamp}"
                    )
                if not is_missing(end_rate) and end_rate != 1.0:
                    raise CurrencyError(
                        f"fx_end must be 1.0 when return_currency equals the base currency "
                        f"at {stamp}"
                    )
        live = _translate_returns(live, fx_start, fx_end)
        target = _translate_returns(target, fx_start, fx_end)
        simulated = _translate_returns(simulated, fx_start, fx_end)
    aligned = pd.DataFrame(
        {"live": live, "target": target, "simulated": simulated},
        index=frame.index,
    )
    aligned.index.name = "timestamp"
    return aligned


def _decimal_column(
    series: pd.Series,
    *,
    label: str,
    unit: Literal["decimal", "percent"],
    on_missing: Literal["raise", "propagate"],
) -> pd.Series:
    values: list[float] = []
    for stamp, value in series.items():
        number = require_numeric_cell(value, label=f"{label}[{stamp}]", on_missing=on_missing)
        if is_missing(number):
            values.append(float("nan"))
        else:
            values.append(decimal_return(number, return_unit=unit))
    return pd.Series(values, index=series.index, name=label)


def _fx_column(
    series: pd.Series,
    *,
    label: str,
    currency: str,
    base_currency: str,
    on_missing: Literal["raise", "propagate"],
) -> pd.Series:
    values: list[float] = []
    for stamp, value in series.items():
        rate = require_fx_present(
            value,
            currency=currency,
            base_currency=base_currency,
            label=f"{label}[{stamp}]",
            on_missing=on_missing,
        )
        values.append(rate)
    return pd.Series(values, index=series.index, name=label)


def _translate_returns(local: pd.Series, fx_start: pd.Series, fx_end: pd.Series) -> pd.Series:
    translated: list[float] = []
    for local_return, start_rate, end_rate in zip(
        local.tolist(), fx_start.tolist(), fx_end.tolist(), strict=True
    ):
        if any(is_missing(value) for value in (local_return, start_rate, end_rate)):
            translated.append(float("nan"))
            continue
        translated.append((1.0 + float(local_return)) * float(end_rate) / float(start_rate) - 1.0)
    return pd.Series(translated, index=local.index, name=local.name)


def _annualised_std(
    series: pd.Series,
    *,
    ddof: int,
    factor: float,
    unit: Literal["decimal", "percent"],
) -> float:
    if bool(series.isna().any()) or int(len(series)) < 2 or int(len(series)) <= ddof:
        return float("nan")
    std = float(series.std(ddof=ddof, skipna=False))
    annualised = std * float(np.sqrt(factor))
    return reported_return(annualised, return_unit=unit)


def _reported_mean(series: pd.Series, *, unit: Literal["decimal", "percent"]) -> float:
    valid = series.dropna()
    if int(len(valid)) == 0:
        return float("nan")
    return reported_return(float(valid.mean()), return_unit=unit)


def _valid_count(series: pd.Series) -> int:
    return int(series.notna().sum())


def _hashable_returns(returns: pd.DataFrame) -> pd.DataFrame:
    frame = returns.loc[:, ["live", "target", "simulated"]].copy(deep=True)
    if isinstance(frame.index, pd.DatetimeIndex):
        index = frame.index
        if index.tz is not None:
            index = index.tz_convert("UTC")
        if hasattr(index, "as_unit"):
            index = index.as_unit("ns")
        frame.index = index
    frame.index.name = "timestamp"
    return frame.sort_index()


def _as_float(value: object, *, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TrackingError(f"{label} must be numeric")
    return float(value)


def _same_number(left: float, right: float) -> bool:
    if is_missing(left) and is_missing(right):
        return True
    if is_missing(left) or is_missing(right):
        return False
    return left == right
