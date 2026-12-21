"""Filtered historical simulation engine.

Returns are decimal at every public boundary. GARCH is fitted on percent
returns (``decimal * 100``) so the ``arch`` optimiser is well scaled.
Fitted omega, volatility, VaR, and ES are converted back to decimal before
they leave this module.

The volatility forecast and the standardised residual pool for date ``t``
are estimated only on observations strictly before ``t``.
"""

from __future__ import annotations

import warnings
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import pandas as pd

from quantplex.risk.schema.provenance import RunRecord, verify_run_record
from quantplex.risk.schema.tables import Unit, check_on_missing
from quantplex.risk.stress._common import (
    LOSS_SIGN_CONVENTION,
    as_of_cutoff,
    as_of_value,
    attach_output,
    decimal_from_percent,
    decimal_variance_from_percent,
    estimation_sample,
    freeze_copy,
    garch_parameter_count,
    hash_mapping,
    hash_returns,
    merge_input_hashes,
    merge_parameters,
    parse_confidence,
    parse_decay,
    parse_garch_options,
    parse_horizon,
    parse_mean,
    parse_min_obs,
    parse_model,
    parse_n_simulations,
    parse_returns_structure,
    parse_seed,
    parse_window,
    parse_window_policy,
    percent_from_decimal,
    quantile_and_es,
    residual_draws,
    snapshot_label,
    stamp_units,
    validate_return_values,
)
from quantplex.risk.stress.errors import ModelError, StressError, WindowError

_CONVENTIONS = "quantplex.risk.stress.fhs.v1"
_BOUNDARY = 1e-8
_OMEGA_FLOOR = 1e-16


@dataclass(frozen=True)
class VolatilityFit:
    """Deterministic volatility fit on one estimation window."""

    model: Literal["ewma", "garch"]
    mean: float
    forecast_variance: float
    forecast_volatility: float
    residuals: np.ndarray
    residual_index: pd.DatetimeIndex
    filtered_volatility: np.ndarray
    converged: bool
    decay: float | None
    omega: float | None
    alpha: float | None
    beta: float | None
    persistence: float | None
    warnings: tuple[str, ...]
    n_obs: int
    dropped_residuals: int


@dataclass(frozen=True, eq=False)
class VolatilityForecast:
    """One-step volatility forecast and the residual pool used for date ``t``."""

    _forecast_volatility: float
    _forecast_variance: float
    _mean: float
    _residuals: pd.Series
    _residuals_hash: str
    _diagnostics: pd.DataFrame
    _run: RunRecord
    _model: Literal["ewma", "garch"]
    _window_policy: Literal["rolling", "expanding"]
    _window: int | None
    _min_obs: int
    _n_obs: int
    _converged: bool
    _warnings: tuple[str, ...]
    _decay: float | None
    _omega: float | None
    _alpha: float | None
    _beta: float | None
    _persistence: float | None

    @property
    def forecast_volatility(self) -> float:
        """One-step decimal volatility forecast for the ``as_of`` date."""
        return self._forecast_volatility

    @property
    def forecast_variance(self) -> float:
        """One-step decimal variance forecast for the ``as_of`` date."""
        return self._forecast_variance

    @property
    def mean(self) -> float:
        """Estimated decimal mean used to centre residuals."""
        return self._mean

    @property
    def residuals(self) -> pd.Series:
        """Defensive copy of the standardised residual pool."""
        copied = self._residuals.copy(deep=True)
        return copied

    @property
    def diagnostics(self) -> pd.DataFrame:
        """Defensive copy of the diagnostics table, including the run record."""
        return freeze_copy(self._diagnostics)

    @property
    def run(self) -> RunRecord:
        """Provenance record for :attr:`diagnostics`."""
        return self._run

    @property
    def model(self) -> Literal["ewma", "garch"]:
        """Volatility model used for the forecast."""
        return self._model

    @property
    def window_policy(self) -> Literal["rolling", "expanding"]:
        """Estimation window policy."""
        return self._window_policy

    @property
    def window(self) -> int | None:
        """Rolling window length, or ``None`` when the window expands."""
        return self._window

    @property
    def min_obs(self) -> int:
        """Minimum estimation sample size."""
        return self._min_obs

    @property
    def n_obs(self) -> int:
        """Number of observations used to estimate the forecast."""
        return self._n_obs

    @property
    def converged(self) -> bool:
        """Whether the volatility fit reported convergence."""
        return self._converged

    @property
    def warnings(self) -> tuple[str, ...]:
        """Boundary, stationarity, and convergence warnings."""
        return self._warnings

    @property
    def decay(self) -> float | None:
        """EWMA decay, or ``None`` for GARCH."""
        return self._decay

    @property
    def omega(self) -> float | None:
        """GARCH omega in decimal variance units, or ``None`` for EWMA."""
        return self._omega

    @property
    def alpha(self) -> float | None:
        """GARCH alpha, or ``None`` for EWMA."""
        return self._alpha

    @property
    def beta(self) -> float | None:
        """GARCH beta, or ``None`` for EWMA."""
        return self._beta

    @property
    def persistence(self) -> float | None:
        """GARCH persistence ``alpha + beta``, or ``None`` for EWMA."""
        return self._persistence

    def verify(self) -> RunRecord:
        """Check diagnostics, forecast scalars, mean, and residuals."""
        record = verify_run_record(self._diagnostics, self._run)
        table_vol = _as_float(
            self._diagnostics.loc["fit", "forecast_volatility"], label="forecast_volatility"
        )
        table_variance = _as_float(
            self._diagnostics.loc["fit", "forecast_variance"], label="forecast_variance"
        )
        table_mean = _as_float(self._diagnostics.loc["fit", "mean"], label="mean")
        if not _same_number(table_vol, self._forecast_volatility):
            raise StressError("stored forecast volatility does not match the diagnostics table")
        if not _same_number(table_variance, self._forecast_variance):
            raise StressError("stored forecast variance does not match the diagnostics table")
        both_missing = math_isnan(self._forecast_variance) and math_isnan(self._forecast_volatility)
        if not both_missing and not _same_number(
            math_sqrt(self._forecast_variance), self._forecast_volatility
        ):
            raise StressError("stored forecast volatility does not match the forecast variance")
        if not _same_number(table_mean, self._mean):
            raise StressError("stored mean does not match the diagnostics table")
        if hash_returns(self._residuals.rename("return")) != self._residuals_hash:
            raise StressError("stored residuals do not match the residual hash")
        return record


@dataclass(frozen=True, eq=False)
class StressReport:
    """Read-only VaR or ES measurement from filtered historical simulation."""

    _measure: Literal["var", "es"]
    _value: float
    _var: float
    _es: float
    _summary: pd.DataFrame
    _diagnostics: pd.DataFrame
    _run: RunRecord
    _confidence: float
    _horizon: int
    _model: Literal["ewma", "garch"]
    _seed: int
    _n_simulations: int
    _window_policy: Literal["rolling", "expanding"]
    _window: int | None
    _min_obs: int
    _forecast_volatility: float
    _converged: bool
    _warnings: tuple[str, ...]
    _on_missing: Literal["raise", "propagate"]

    @property
    def measure(self) -> Literal["var", "es"]:
        """``var`` or ``es``."""
        return self._measure

    @property
    def value(self) -> float:
        """Primary reported measure, in decimal loss units."""
        return self._value

    @property
    def var(self) -> float:
        """Value-at-risk under the declared loss-sign convention."""
        return self._var

    @property
    def es(self) -> float:
        """Expected shortfall under the declared loss-sign convention."""
        return self._es

    @property
    def summary(self) -> pd.DataFrame:
        """Defensive copy of the summary table, including the run record."""
        return freeze_copy(self._summary)

    @property
    def diagnostics(self) -> pd.DataFrame:
        """Defensive copy of the diagnostics table, including the run record."""
        return freeze_copy(self._diagnostics)

    @property
    def run(self) -> RunRecord:
        """Provenance record for :attr:`summary`."""
        return self._run

    @property
    def confidence(self) -> float:
        """Declared confidence level."""
        return self._confidence

    @property
    def horizon(self) -> int:
        """Declared horizon in return periods."""
        return self._horizon

    @property
    def model(self) -> Literal["ewma", "garch"]:
        """Volatility model."""
        return self._model

    @property
    def seed(self) -> int:
        """Seed that controls residual resampling."""
        return self._seed

    @property
    def n_simulations(self) -> int:
        """Number of simulated horizon paths."""
        return self._n_simulations

    @property
    def window_policy(self) -> Literal["rolling", "expanding"]:
        """Estimation window policy."""
        return self._window_policy

    @property
    def window(self) -> int | None:
        """Rolling window length, or ``None`` when the window expands."""
        return self._window

    @property
    def min_obs(self) -> int:
        """Minimum estimation sample size."""
        return self._min_obs

    @property
    def forecast_volatility(self) -> float:
        """One-step decimal volatility forecast used to start the simulation."""
        return self._forecast_volatility

    @property
    def converged(self) -> bool:
        """Whether the volatility fit reported convergence."""
        return self._converged

    @property
    def warnings(self) -> tuple[str, ...]:
        """Boundary, stationarity, and convergence warnings."""
        return self._warnings

    @property
    def on_missing(self) -> Literal["raise", "propagate"]:
        """Missing-data policy used by the measurement."""
        return self._on_missing

    def verify(self) -> RunRecord:
        """Check that stored tables still match their run records and scalars."""
        record = verify_run_record(self._summary, self._run)
        verify_run_record(self._diagnostics)
        table_var = _as_float(self._summary.loc["var", "value"], label="var")
        table_es = _as_float(self._summary.loc["es", "value"], label="es")
        if not _same_number(table_var, self._var) or not _same_number(table_es, self._es):
            raise StressError("stored VaR or ES does not match the summary table")
        expected = self._var if self._measure == "var" else self._es
        if not _same_number(self._value, expected):
            raise StressError("stored value does not match the reported VaR or ES")
        return record


def fit_ewma(
    sample: pd.Series,
    *,
    decay: float,
    mean: Literal["zero", "constant"],
    min_obs: int,
) -> VolatilityFit:
    """Filter an EWMA variance path and forecast one step ahead.

    The recursion is RiskMetrics EWMA:

    ``σ²_t = decay × σ²_{t-1} + (1 − decay) × (r_{t-1} − μ)²``

    The initial variance is the sample variance of the first ``min_obs``
    observations in the estimation window. The fit is deterministic.
    """
    values = sample.to_numpy(dtype="float64")
    if bool(np.isnan(values).any()):
        return _nan_fit(sample, model="ewma", decay=decay)
    mu = 0.0 if mean == "zero" else _mean(values)
    seed_n = min(min_obs, int(values.size))
    seed_var = _sample_variance(values[:seed_n])
    if not np.isfinite(seed_var) or seed_var <= 0.0:
        seed_var = _mean_square(values[:seed_n], mu)
    if not np.isfinite(seed_var) or seed_var <= 0.0:
        raise StressError("EWMA initial variance is not positive")
    variance = np.empty(values.size + 1, dtype="float64")
    variance[0] = seed_var
    residuals = np.empty(values.size, dtype="float64")
    warnings_out: list[str] = []
    for index, observed in enumerate(values):
        sigma = math_sqrt(variance[index])
        residuals[index] = (observed - mu) / sigma
        shock = observed - mu
        variance[index + 1] = decay * variance[index] + (1.0 - decay) * shock * shock
    forecast_variance = float(variance[-1])
    if forecast_variance <= 0.0 or not np.isfinite(forecast_variance):
        raise StressError("EWMA forecast variance is not positive")
    if decay >= 1.0 - _BOUNDARY:
        warnings_out.append("EWMA decay is on the unit boundary")
    return VolatilityFit(
        model="ewma",
        mean=mu,
        forecast_variance=forecast_variance,
        forecast_volatility=math_sqrt(forecast_variance),
        residuals=residuals,
        residual_index=pd.DatetimeIndex(sample.index),
        filtered_volatility=np.sqrt(variance[:-1]),
        converged=True,
        decay=decay,
        omega=None,
        alpha=None,
        beta=None,
        persistence=decay,
        warnings=tuple(warnings_out),
        n_obs=int(values.size),
        dropped_residuals=0,
    )


def fit_garch(
    sample: pd.Series,
    *,
    mean: Literal["zero", "constant"],
    dist: Literal["normal", "t"],
    maxiter: int | None,
) -> VolatilityFit:
    """Fit GARCH(1,1) with ``arch`` on percent returns and rescale to decimal.

    ``arch_model(..., vol="Garch", p=1, q=1, mean=..., dist=...)`` is the
    estimator. The fit is deterministic and does not consume ``seed``.
    """
    from arch import arch_model

    values = sample.to_numpy(dtype="float64")
    if bool(np.isnan(values).any()):
        return _nan_fit(sample, model="garch", decay=None)
    n_params = garch_parameter_count(mean=mean, dist=dist)
    if int(sample.shape[0]) < n_params:
        raise ModelError(
            f"GARCH estimation sample has {sample.shape[0]} observations; "
            f"{n_params} parameters require at least {n_params} observations"
        )

    percent = pd.Series(
        percent_from_decimal(sample.to_numpy(dtype="float64")),
        index=sample.index,
        name="return",
    )
    # ``arch`` accepts ``vol="Garch"`` at runtime. Some stub releases list
    # only the lowercase spelling, so the volatility name is widened here.
    vol_name: Any = "Garch"
    mean_name: Any = mean
    dist_name: Any = dist
    model = arch_model(
        percent,
        vol=vol_name,
        p=1,
        q=1,
        mean=mean_name,
        dist=dist_name,
        rescale=False,
    )
    fit_kwargs: dict[str, Any] = {"disp": "off", "show_warning": False}
    if maxiter is not None:
        fit_kwargs["options"] = {"maxiter": maxiter}
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = model.fit(**fit_kwargs)
    except ValueError as exc:
        raise ModelError(f"GARCH fit failed: {exc}") from exc
    params = result.params
    omega_pct = float(params["omega"])
    alpha = float(params["alpha[1]"])
    beta = float(params["beta[1]"])
    mu_pct = float(params["mu"]) if "mu" in params.index else 0.0
    omega = decimal_variance_from_percent(omega_pct)
    mu = decimal_from_percent(mu_pct)
    forecast = result.forecast(horizon=1, reindex=False)
    variance_obj = forecast.variance
    forecast_var_pct = float(np.asarray(variance_obj, dtype="float64").reshape(-1)[-1])
    forecast_variance = decimal_variance_from_percent(forecast_var_pct)
    std_resid = np.asarray(result.std_resid, dtype="float64")
    finite = np.isfinite(std_resid)
    residuals = std_resid[finite]
    residual_index = pd.DatetimeIndex(sample.index[finite])
    dropped = int((~finite).sum())
    cond_vol = np.asarray(result.conditional_volatility, dtype="float64") / 100.0
    converged = int(result.convergence_flag) == 0
    persistence = alpha + beta
    notes = _garch_warnings(
        converged=converged,
        omega=omega,
        alpha=alpha,
        beta=beta,
        persistence=persistence,
        flag=int(result.convergence_flag),
    )
    if forecast_variance <= 0.0 or not np.isfinite(forecast_variance):
        raise StressError("GARCH forecast variance is not positive")
    if residuals.size == 0:
        raise StressError("GARCH standardised residual pool is empty")
    if dropped:
        notes.append(f"dropped {dropped} non-finite GARCH standardised residuals")
    return VolatilityFit(
        model="garch",
        mean=mu,
        forecast_variance=forecast_variance,
        forecast_volatility=math_sqrt(forecast_variance),
        residuals=residuals,
        residual_index=residual_index,
        filtered_volatility=cond_vol,
        converged=converged,
        decay=None,
        omega=omega,
        alpha=alpha,
        beta=beta,
        persistence=persistence,
        warnings=tuple(notes),
        n_obs=int(sample.shape[0]),
        dropped_residuals=dropped,
    )


def simulate_horizon_returns(
    fit: VolatilityFit,
    *,
    seed: int,
    n_simulations: int,
    horizon: int,
) -> np.ndarray:
    """Simulate compounded horizon returns by iterating the variance recursion.

    Each path draws ``horizon`` standardised residuals with the seeded
    generator, rebuilds decimal returns, updates EWMA or GARCH variance, and
    compounds. This is multi-step filtered historical simulation, not
    square-root-of-time scaling.
    """
    draws = residual_draws(
        np.asarray(fit.residuals, dtype="float64"),
        seed=seed,
        n_simulations=n_simulations,
        horizon=horizon,
    )
    variance = np.full(n_simulations, fit.forecast_variance, dtype="float64")
    wealth = np.ones(n_simulations, dtype="float64")
    for step in range(horizon):
        sigma = np.sqrt(variance)
        simulated = fit.mean + sigma * draws[:, step]
        wealth = np.maximum(0.0, wealth * (1.0 + simulated))
        shock = simulated - fit.mean
        if fit.model == "ewma":
            decay = fit.decay
            if decay is None:
                raise StressError("EWMA decay is missing")
            variance = decay * variance + (1.0 - decay) * shock * shock
        else:
            omega = fit.omega
            alpha = fit.alpha
            beta = fit.beta
            if omega is None or alpha is None or beta is None:
                raise StressError("GARCH parameters are missing")
            variance = omega + alpha * shock * shock + beta * variance
    return wealth - 1.0


def prepare_fit(
    returns: object,
    *,
    model: object,
    as_of: object,
    window_policy: object,
    window: object,
    min_obs: object,
    decay: object,
    mean: object,
    dist: object,
    maxiter: object,
    on_missing: object,
) -> tuple[pd.Series, pd.Series, VolatilityFit, dict[str, Any]]:
    """Validate inputs, apply the no-look-ahead window, and fit volatility."""
    policy = check_on_missing(on_missing)
    parsed_model = parse_model(model)
    parsed_policy = parse_window_policy(window_policy)
    parsed_min = parse_min_obs(min_obs)
    parsed_window = parse_window(window, policy=parsed_policy, min_obs=parsed_min)
    parsed_decay = parse_decay(decay, model=parsed_model)
    parsed_mean = parse_mean(mean)
    parsed_dist, parsed_maxiter = parse_garch_options(
        model=parsed_model, dist=dist, maxiter=maxiter
    )
    as_of_value(as_of)
    raw_values, utc_index = parse_returns_structure(returns)
    cutoff = as_of_cutoff(as_of)
    history_mask = utc_index < cutoff
    history_values = [raw_values[position] for position, keep in enumerate(history_mask) if keep]
    history_index = utc_index[history_mask]
    history = validate_return_values(history_values, history_index, on_missing=policy)
    series = history
    sample = estimation_sample(
        history,
        as_of=as_of,
        window_policy=parsed_policy,
        window=parsed_window,
        min_obs=parsed_min,
        on_missing=policy,
    )
    if parsed_model == "garch":
        if parsed_dist is None:
            raise ModelError("dist is required when model is 'garch'")
        n_params = garch_parameter_count(mean=parsed_mean, dist=parsed_dist)
        if parsed_min < n_params:
            raise WindowError(
                f"min_obs must be at least {n_params} for GARCH with mean={parsed_mean!r} "
                f"and dist={parsed_dist!r}"
            )
        if int(sample.shape[0]) < n_params:
            raise WindowError(
                f"GARCH estimation sample has {sample.shape[0]} observations; "
                f"{n_params} parameters require at least {n_params} observations"
            )
    if parsed_model == "ewma":
        if parsed_decay is None:
            raise ModelError("decay is required when model is 'ewma'")
        fit = fit_ewma(sample, decay=parsed_decay, mean=parsed_mean, min_obs=parsed_min)
    else:
        if parsed_dist is None:
            raise ModelError("dist is required when model is 'garch'")
        fit = fit_garch(sample, mean=parsed_mean, dist=parsed_dist, maxiter=parsed_maxiter)
    meta = {
        "model": parsed_model,
        "window_policy": parsed_policy,
        "window": parsed_window,
        "min_obs": parsed_min,
        "decay": parsed_decay,
        "mean": parsed_mean,
        "dist": parsed_dist,
        "maxiter": parsed_maxiter,
        "on_missing": policy,
        "as_of": as_of,
    }
    return series, sample, fit, meta


def volatility_forecast(
    returns: object,
    *,
    model: object,
    as_of: object,
    timestamp: object,
    window_policy: object,
    min_obs: object,
    window: object = None,
    decay: object = None,
    mean: object = "zero",
    dist: object = None,
    maxiter: object = None,
    parameters: Mapping[str, Any] | None = None,
    input_hashes: Mapping[str, str] | None = None,
    on_missing: str = "raise",
) -> VolatilityForecast:
    """Forecast one-step decimal volatility for ``as_of``.

    Estimation uses observations strictly before ``as_of``. ``seed`` is not
    used: the EWMA filter and the GARCH fit are deterministic. The run
    record still stores ``seed`` as ``0`` because the schema requires it.
    """
    series, sample, fit, meta = prepare_fit(
        returns,
        model=model,
        as_of=as_of,
        window_policy=window_policy,
        window=window,
        min_obs=min_obs,
        decay=decay,
        mean=mean,
        dist=dist,
        maxiter=maxiter,
        on_missing=on_missing,
    )
    diagnostics = _diagnostics_frame(fit, meta)
    owned = {
        "seed": 0,
        "model": meta["model"],
        "window_policy": meta["window_policy"],
        "window": meta["window"],
        "min_obs": meta["min_obs"],
        "decay": meta["decay"],
        "mean": meta["mean"],
        "dist": meta["dist"],
        "maxiter": meta["maxiter"],
        "as_of": snapshot_label(as_of),
        "on_missing": meta["on_missing"],
        "loss_sign_convention": LOSS_SIGN_CONVENTION,
        "measure": "volatility_forecast",
        "confidence": None,
        "horizon": 1,
        "n_simulations": 0,
    }
    params = merge_parameters(parameters, conventions=_CONVENTIONS, owned=owned)
    hashes = merge_input_hashes(
        {
            "returns": hash_returns(series),
            "estimation_sample": hash_returns(sample),
            "conventions": hash_mapping(
                {
                    "model": meta["model"],
                    "window_policy": meta["window_policy"],
                    "window": meta["window"],
                    "min_obs": meta["min_obs"],
                    "decay": meta["decay"],
                    "mean": meta["mean"],
                    "dist": meta["dist"],
                }
            ),
        },
        input_hashes,
    )
    attached, record = attach_output(
        diagnostics,
        timestamp=timestamp,
        parameters=params,
        input_hashes=hashes,
        as_of=as_of,
        on_missing=meta["on_missing"],
    )
    residuals = pd.Series(fit.residuals, index=fit.residual_index, name="std_resid")
    return VolatilityForecast(
        _forecast_volatility=fit.forecast_volatility,
        _forecast_variance=fit.forecast_variance,
        _mean=fit.mean,
        _residuals=residuals,
        _residuals_hash=hash_returns(residuals.rename("return")),
        _diagnostics=attached,
        _run=record,
        _model=fit.model,
        _window_policy=meta["window_policy"],
        _window=meta["window"],
        _min_obs=meta["min_obs"],
        _n_obs=fit.n_obs,
        _converged=fit.converged,
        _warnings=fit.warnings,
        _decay=fit.decay,
        _omega=fit.omega,
        _alpha=fit.alpha,
        _beta=fit.beta,
        _persistence=fit.persistence,
    )


def measure_stress(
    returns: object,
    *,
    measure: Literal["var", "es"],
    confidence: object,
    horizon: object,
    model: object,
    seed: object,
    as_of: object,
    timestamp: object,
    window_policy: object,
    min_obs: object,
    n_simulations: object,
    window: object = None,
    decay: object = None,
    mean: object = "zero",
    dist: object = None,
    maxiter: object = None,
    parameters: Mapping[str, Any] | None = None,
    input_hashes: Mapping[str, str] | None = None,
    on_missing: str = "raise",
) -> StressReport:
    """Run filtered historical simulation and report VaR or ES."""
    parsed_confidence = parse_confidence(confidence)
    parsed_horizon = parse_horizon(horizon)
    parsed_seed = parse_seed(seed)
    parsed_sims = parse_n_simulations(n_simulations)
    series, sample, fit, meta = prepare_fit(
        returns,
        model=model,
        as_of=as_of,
        window_policy=window_policy,
        window=window,
        min_obs=min_obs,
        decay=decay,
        mean=mean,
        dist=dist,
        maxiter=maxiter,
        on_missing=on_missing,
    )
    if _fit_has_missing(fit):
        var = float("nan")
        es = float("nan")
    else:
        simulated = simulate_horizon_returns(
            fit,
            seed=parsed_seed,
            n_simulations=parsed_sims,
            horizon=parsed_horizon,
        )
        losses = -simulated
        var, es = quantile_and_es(losses, confidence=parsed_confidence)
    value = var if measure == "var" else es
    summary = pd.DataFrame(
        {
            "measure": ["var", "es"],
            "value": [var, es],
            "confidence": [parsed_confidence, parsed_confidence],
            "horizon": [parsed_horizon, parsed_horizon],
            "model": [fit.model, fit.model],
            "forecast_volatility": [fit.forecast_volatility, fit.forecast_volatility],
            "n_simulations": [parsed_sims, parsed_sims],
            "seed": [parsed_seed, parsed_seed],
        },
        index=pd.Index(["var", "es"], name="measure"),
    )
    stamp_units(
        summary,
        {
            "measure": Unit.LABEL.value,
            "value": Unit.DECIMAL_RETURN.value,
            "confidence": Unit.LABEL.value,
            "horizon": Unit.LABEL.value,
            "model": Unit.LABEL.value,
            "forecast_volatility": Unit.DECIMAL_RETURN.value,
            "n_simulations": Unit.LABEL.value,
            "seed": Unit.LABEL.value,
        },
    )
    summary.attrs["loss_sign_convention"] = LOSS_SIGN_CONVENTION
    summary.attrs["return_unit"] = "decimal"
    summary.attrs["inputs_are"] = "returns"
    diagnostics = _diagnostics_frame(fit, meta)
    owned = {
        "seed": parsed_seed,
        "model": meta["model"],
        "confidence": parsed_confidence,
        "horizon": parsed_horizon,
        "n_simulations": parsed_sims,
        "window_policy": meta["window_policy"],
        "window": meta["window"],
        "min_obs": meta["min_obs"],
        "decay": meta["decay"],
        "mean": meta["mean"],
        "dist": meta["dist"],
        "maxiter": meta["maxiter"],
        "as_of": snapshot_label(as_of),
        "on_missing": meta["on_missing"],
        "loss_sign_convention": LOSS_SIGN_CONVENTION,
        "measure": measure,
    }
    params = merge_parameters(parameters, conventions=_CONVENTIONS, owned=owned)
    hashes = merge_input_hashes(
        {
            "returns": hash_returns(series),
            "estimation_sample": hash_returns(sample),
            "conventions": hash_mapping(
                {
                    "model": meta["model"],
                    "confidence": parsed_confidence,
                    "horizon": parsed_horizon,
                    "seed": parsed_seed,
                    "n_simulations": parsed_sims,
                    "window_policy": meta["window_policy"],
                    "window": meta["window"],
                    "min_obs": meta["min_obs"],
                    "decay": meta["decay"],
                    "mean": meta["mean"],
                    "dist": meta["dist"],
                    "maxiter": meta["maxiter"],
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
        on_missing=meta["on_missing"],
    )
    attached_diagnostics, _ = attach_output(
        diagnostics,
        timestamp=timestamp,
        parameters=params,
        input_hashes=hashes,
        as_of=as_of,
        on_missing=meta["on_missing"],
    )
    return StressReport(
        _measure=measure,
        _value=value,
        _var=var,
        _es=es,
        _summary=attached_summary,
        _diagnostics=attached_diagnostics,
        _run=record,
        _confidence=parsed_confidence,
        _horizon=parsed_horizon,
        _model=fit.model,
        _seed=parsed_seed,
        _n_simulations=parsed_sims,
        _window_policy=meta["window_policy"],
        _window=meta["window"],
        _min_obs=meta["min_obs"],
        _forecast_volatility=fit.forecast_volatility,
        _converged=fit.converged,
        _warnings=fit.warnings,
        _on_missing=meta["on_missing"],
    )


def _diagnostics_frame(fit: VolatilityFit, meta: Mapping[str, Any]) -> pd.DataFrame:
    frame = pd.DataFrame(
        {
            "model": [fit.model],
            "converged": [fit.converged],
            "n_obs": [fit.n_obs],
            "forecast_volatility": [fit.forecast_volatility],
            "forecast_variance": [fit.forecast_variance],
            "mean": [fit.mean],
            "decay": [fit.decay],
            "omega": [fit.omega],
            "alpha": [fit.alpha],
            "beta": [fit.beta],
            "persistence": [fit.persistence],
            "warnings": ["; ".join(fit.warnings)],
            "dropped_residuals": [fit.dropped_residuals],
            "window_policy": [meta["window_policy"]],
            "window": [meta["window"]],
            "min_obs": [meta["min_obs"]],
        },
        index=pd.Index(["fit"], name="diagnostic"),
    )
    stamp_units(
        frame,
        {
            "model": Unit.LABEL.value,
            "converged": Unit.LABEL.value,
            "n_obs": Unit.LABEL.value,
            "forecast_volatility": Unit.DECIMAL_RETURN.value,
            "forecast_variance": "decimal_variance",
            "mean": Unit.DECIMAL_RETURN.value,
            "decay": Unit.LABEL.value,
            "omega": "decimal_variance",
            "alpha": Unit.LABEL.value,
            "beta": Unit.LABEL.value,
            "persistence": Unit.LABEL.value,
            "warnings": Unit.LABEL.value,
            "dropped_residuals": Unit.LABEL.value,
            "window_policy": Unit.LABEL.value,
            "window": Unit.LABEL.value,
            "min_obs": Unit.LABEL.value,
        },
    )
    frame.attrs["loss_sign_convention"] = LOSS_SIGN_CONVENTION
    frame.attrs["return_unit"] = "decimal"
    return frame


def _garch_warnings(
    *,
    converged: bool,
    omega: float,
    alpha: float,
    beta: float,
    persistence: float,
    flag: int,
) -> list[str]:
    notes: list[str] = []
    if not converged:
        notes.append(f"GARCH fit did not converge (convergence_flag={flag})")
    if persistence >= 1.0:
        notes.append("GARCH persistence alpha + beta >= 1")
    if omega <= _OMEGA_FLOOR:
        notes.append("GARCH omega hit the lower boundary")
    if alpha <= _BOUNDARY:
        notes.append("GARCH alpha hit the lower boundary")
    if beta <= _BOUNDARY:
        notes.append("GARCH beta hit the lower boundary")
    if beta >= 1.0 - _BOUNDARY:
        notes.append("GARCH beta hit the unit boundary")
    return notes


def _mean(values: np.ndarray) -> float:
    items = [float(value) for value in values.tolist()]
    return sum(items) / len(items)


def _sample_variance(values: np.ndarray) -> float:
    items = [float(value) for value in values.tolist()]
    if len(items) < 2:
        return 0.0
    mean = sum(items) / len(items)
    return sum((value - mean) ** 2 for value in items) / (len(items) - 1)


def _mean_square(values: np.ndarray, mu: float) -> float:
    items = [float(value) for value in values.tolist()]
    return sum((value - mu) ** 2 for value in items) / len(items)


def _as_float(value: object, *, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        number = float(np.asarray(value, dtype="float64").reshape(-1)[0])
        if not np.isfinite(number):
            raise StressError(f"{label} must be numeric")
        return number
    return float(value)


def _nan_fit(
    sample: pd.Series,
    *,
    model: Literal["ewma", "garch"],
    decay: float | None,
) -> VolatilityFit:
    """Return a missing fit when the estimation window contains NaN."""
    missing = np.full(int(sample.shape[0]), np.nan, dtype="float64")
    return VolatilityFit(
        model=model,
        mean=float("nan"),
        forecast_variance=float("nan"),
        forecast_volatility=float("nan"),
        residuals=missing,
        residual_index=pd.DatetimeIndex(sample.index),
        filtered_volatility=missing,
        converged=False,
        decay=decay,
        omega=None,
        alpha=None,
        beta=None,
        persistence=decay,
        warnings=("estimation window contains missing values",),
        n_obs=int(sample.shape[0]),
        dropped_residuals=int(sample.shape[0]),
    )


def _fit_has_missing(fit: VolatilityFit) -> bool:
    return bool(np.isnan(fit.forecast_volatility) or np.isnan(fit.residuals).any())


def _same_number(left: float, right: float) -> bool:
    if math_isnan(left) and math_isnan(right):
        return True
    return left == right


def math_isnan(value: float) -> bool:
    """Return whether ``value`` is NaN."""
    return bool(np.isnan(value))


def math_sqrt(value: float) -> float:
    """Return the square root of a positive finite variance."""
    if value <= 0.0 or not np.isfinite(value):
        raise StressError("variance must be positive and finite")
    return float(np.sqrt(value))
