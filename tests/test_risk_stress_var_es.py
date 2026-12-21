"""Filtered historical simulation VaR and ES contracts."""

from __future__ import annotations

import ast
from datetime import UTC, datetime
from pathlib import Path

import pytest

pytest.importorskip("pandas")
pytest.importorskip("numpy")

import numpy as np
import pandas as pd

from quantplex.risk._optional import risk_extra_installed

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src" / "quantplex" / "risk" / "stress"
TIMESTAMP = datetime(2026, 12, 18, 21, 0, tzinfo=UTC)

pytestmark = pytest.mark.skipif(
    not risk_extra_installed(),
    reason="quantplex[risk] is not installed",
)


def _stress():
    import quantplex.risk.stress as stress

    return stress


def _returns(
    *, n: int = 260, seed: int = 11, loc: float = 0.0002, scale: float = 0.012
) -> pd.Series:
    rng = np.random.default_rng(seed)
    values = rng.normal(loc, scale, n)
    index = pd.date_range("2024-01-02", periods=n, freq="B", tz="UTC")
    return pd.Series(values, index=index, name="return", dtype="float64")


def _as_of(returns: pd.Series) -> pd.Timestamp:
    return pd.Timestamp(returns.index[-1]) + pd.Timedelta(days=1)


def _kwargs(returns: pd.Series, **overrides: object) -> dict[str, object]:
    payload: dict[str, object] = {
        "confidence": 0.99,
        "horizon": 1,
        "model": "ewma",
        "seed": 7,
        "as_of": _as_of(returns),
        "timestamp": TIMESTAMP,
        "window_policy": "expanding",
        "min_obs": 40,
        "n_simulations": 1500,
        "decay": 0.94,
    }
    payload.update(overrides)
    return payload


def test_fixed_seed_is_bit_reproducible_and_other_seeds_differ() -> None:
    stress = _stress()
    returns = _returns()
    first = stress.value_at_risk(returns, **_kwargs(returns, seed=7))
    second = stress.value_at_risk(returns, **_kwargs(returns, seed=7))
    other = stress.value_at_risk(returns, **_kwargs(returns, seed=8))
    assert first.var == second.var
    assert first.es == second.es
    assert first.summary["value"].tolist() == second.summary["value"].tolist()
    assert first.var != other.var
    first.verify()


def test_loss_sign_convention_on_known_distributions() -> None:
    stress = _stress()
    mixed = _returns(loc=-0.001, scale=0.015)
    report = stress.expected_shortfall(mixed, **_kwargs(mixed))
    assert report.var > 0.0
    assert report.es > 0.0
    assert report.es >= report.var
    assert report.summary.attrs["loss_sign_convention"] == stress.LOSS_SIGN_CONVENTION
    assert report.run.parameters["loss_sign_convention"] == stress.LOSS_SIGN_CONVENTION
    assert "L = -return" in stress.LOSS_SIGN_CONVENTION

    gains = pd.Series(
        np.full(180, 0.01),
        index=pd.date_range("2024-01-02", periods=180, freq="B", tz="UTC"),
        name="return",
        dtype="float64",
    )
    gain_report = stress.value_at_risk(gains, **_kwargs(gains, n_simulations=400))
    assert gain_report.var < 0.0
    assert gain_report.es < 0.0
    assert gain_report.var == pytest.approx(-0.01)
    assert gain_report.es == pytest.approx(-0.01)


def test_garch_runtime_and_percent_rescaling_round_trip() -> None:
    from arch import arch_model

    stress = _stress()
    returns = _returns(n=320, seed=3, scale=0.01)
    as_of = _as_of(returns)
    forecast = stress.volatility_forecast(
        returns,
        model="garch",
        as_of=as_of,
        timestamp=TIMESTAMP,
        window_policy="expanding",
        min_obs=50,
        mean="zero",
        dist="normal",
    )
    percent = returns * 100.0
    fitted = arch_model(
        percent, vol="Garch", p=1, q=1, mean="zero", dist="normal", rescale=False
    ).fit(disp="off", show_warning=False)
    omega_pct = float(fitted.params["omega"])
    alpha = float(fitted.params["alpha[1]"])
    beta = float(fitted.params["beta[1]"])
    variance_pct = float(fitted.forecast(horizon=1, reindex=False).variance.iloc[-1, 0])
    assert forecast.omega == pytest.approx(omega_pct / 10000.0, rel=1e-12, abs=1e-15)
    assert forecast.alpha == pytest.approx(alpha, rel=1e-12, abs=1e-15)
    assert forecast.beta == pytest.approx(beta, rel=1e-12, abs=1e-15)
    assert forecast.forecast_volatility == pytest.approx((variance_pct**0.5) / 100.0, rel=1e-12)
    recovered_omega_pct = forecast.omega * 10000.0
    recovered_vol_pct = forecast.forecast_volatility * 100.0
    assert recovered_omega_pct == pytest.approx(omega_pct, rel=1e-12)
    assert recovered_vol_pct == pytest.approx(variance_pct**0.5, rel=1e-12)
    report = stress.value_at_risk(
        returns,
        **_kwargs(returns, model="garch", decay=None, n_simulations=800),
    )
    assert report.model == "garch"
    assert report.converged in {True, False}
    report.verify()


def test_no_look_ahead_forecast_ignores_returns_at_and_after_t() -> None:
    stress = _stress()
    returns = _returns(n=220, seed=5)
    forecast_date = returns.index[180]
    baseline = stress.volatility_forecast(
        returns,
        model="ewma",
        as_of=forecast_date,
        timestamp=TIMESTAMP,
        window_policy="expanding",
        min_obs=40,
        decay=0.94,
    )
    mutated = returns.copy(deep=True)
    mutated.iloc[180:] = mutated.iloc[180:] + 0.25
    mutated.iloc[180] = -0.40
    after = stress.volatility_forecast(
        mutated,
        model="ewma",
        as_of=forecast_date,
        timestamp=TIMESTAMP,
        window_policy="expanding",
        min_obs=40,
        decay=0.94,
    )
    assert after.forecast_volatility == baseline.forecast_volatility
    assert after.forecast_variance == baseline.forecast_variance
    pd.testing.assert_series_equal(after.residuals, baseline.residuals, check_exact=True)

    garch_base = stress.volatility_forecast(
        returns,
        model="garch",
        as_of=forecast_date,
        timestamp=TIMESTAMP,
        window_policy="rolling",
        window=120,
        min_obs=40,
    )
    garch_after = stress.volatility_forecast(
        mutated,
        model="garch",
        as_of=forecast_date,
        timestamp=TIMESTAMP,
        window_policy="rolling",
        window=120,
        min_obs=40,
    )
    assert garch_after.forecast_volatility == garch_base.forecast_volatility
    assert garch_after.omega == garch_base.omega
    assert garch_after.alpha == garch_base.alpha
    assert garch_after.beta == garch_base.beta


def test_diagnostics_include_non_converging_garch_fit() -> None:
    stress = _stress()
    returns = _returns(n=240, seed=9)
    fitted = stress.volatility_forecast(
        returns,
        model="garch",
        as_of=_as_of(returns),
        timestamp=TIMESTAMP,
        window_policy="expanding",
        min_obs=50,
    )
    assert fitted.converged is True
    assert fitted.omega is not None
    assert fitted.alpha is not None
    assert fitted.beta is not None
    assert fitted.persistence == pytest.approx(fitted.alpha + fitted.beta)
    diagnostics = fitted.diagnostics
    assert bool(diagnostics.loc["fit", "converged"]) is True
    assert float(diagnostics.loc["fit", "persistence"]) == pytest.approx(fitted.persistence)

    failed = stress.volatility_forecast(
        returns,
        model="garch",
        as_of=_as_of(returns),
        timestamp=TIMESTAMP,
        window_policy="expanding",
        min_obs=50,
        maxiter=1,
    )
    assert failed.converged is False
    assert any("did not converge" in note for note in failed.warnings)
    assert "did not converge" in str(failed.diagnostics.loc["fit", "warnings"])

    ewma = stress.volatility_forecast(
        returns,
        model="ewma",
        as_of=_as_of(returns),
        timestamp=TIMESTAMP,
        window_policy="expanding",
        min_obs=50,
        decay=0.94,
    )
    assert ewma.decay == 0.94
    assert ewma.converged is True
    assert ewma.omega is None


def test_rejects_invalid_inputs_and_keeps_library_hashes() -> None:
    stress = _stress()
    returns = _returns()
    kwargs = _kwargs(returns)
    with pytest.raises(stress.ConfidenceError):
        stress.value_at_risk(returns, **{**kwargs, "confidence": 1.0})
    with pytest.raises(stress.HorizonError):
        stress.value_at_risk(returns, **{**kwargs, "horizon": 0})
    naive = returns.copy()
    naive.index = naive.index.tz_localize(None)
    with pytest.raises(stress.ReturnIndexError):
        stress.value_at_risk(naive, **kwargs)
    with pytest.raises(stress.StressError, match="boolean"):
        stress.value_at_risk(returns.astype(bool), **kwargs)
    with pytest.raises(stress.StressError, match="float32"):
        stress.value_at_risk(returns.astype("float32"), **kwargs)
    infinite = returns.copy()
    infinite.iloc[3] = np.inf
    with pytest.raises(stress.StressError, match="finite"):
        stress.value_at_risk(infinite, **kwargs)
    missing = returns.copy()
    missing.iloc[4] = np.nan
    with pytest.raises(Exception, match="missing"):
        stress.value_at_risk(missing, **kwargs)

    report = stress.value_at_risk(
        returns,
        **kwargs,
        parameters={"conventions": "caller", "seed": 99, "note": "kept"},
        input_hashes={"caller": "b" * 64},
    )
    assert report.run.parameters["seed"] == 7
    assert report.run.parameters["conventions"] == "quantplex.risk.stress.fhs.v1"
    assert report.run.parameters["note"] == "kept"
    assert report.run.input_hashes["caller"] == "b" * 64
    assert "estimation_sample" in report.run.input_hashes
    with pytest.raises(stress.StressError, match="reserved"):
        stress.value_at_risk(returns, **kwargs, input_hashes={"returns": "a" * 64})
    returned = report.summary
    returned.loc["var", "value"] = 0.0
    assert report.var != 0.0
    assert float(report.summary.loc["var", "value"]) == report.var


def test_multi_day_horizon_is_not_sqrt_time_scaling() -> None:
    stress = _stress()
    returns = _returns(n=280, seed=21, scale=0.01)
    one = stress.value_at_risk(returns, **_kwargs(returns, horizon=1, n_simulations=2000, seed=4))
    ten = stress.value_at_risk(returns, **_kwargs(returns, horizon=10, n_simulations=2000, seed=4))
    naive = one.var * (10.0**0.5)
    assert ten.horizon == 10
    assert ten.var != pytest.approx(naive, rel=1e-6, abs=1e-8)


def test_propagate_keeps_nan_spacing_and_rolling_window() -> None:
    stress = _stress()
    returns = _returns(n=120, seed=4)
    returns.iloc[100] = np.nan
    as_of = _as_of(returns)
    with pytest.raises(Exception, match="missing"):
        stress.volatility_forecast(
            returns,
            model="ewma",
            as_of=as_of,
            timestamp=TIMESTAMP,
            window_policy="rolling",
            window=30,
            min_obs=20,
            decay=0.94,
            on_missing="raise",
        )
    forecast = stress.volatility_forecast(
        returns,
        model="ewma",
        as_of=as_of,
        timestamp=TIMESTAMP,
        window_policy="rolling",
        window=30,
        min_obs=20,
        decay=0.94,
        on_missing="propagate",
    )
    assert forecast.n_obs == 30
    assert list(forecast.residuals.index) == list(returns.index[-30:])
    assert np.isnan(forecast.forecast_volatility)
    report = stress.value_at_risk(
        returns,
        **_kwargs(
            returns,
            window_policy="rolling",
            window=30,
            min_obs=20,
            on_missing="propagate",
        ),
    )
    assert np.isnan(report.var)
    assert np.isnan(report.es)


def test_values_on_and_after_as_of_are_not_validated() -> None:
    stress = _stress()
    returns = _returns(n=80, seed=6)
    forecast_date = returns.index[60]
    baseline = stress.volatility_forecast(
        returns,
        model="ewma",
        as_of=forecast_date,
        timestamp=TIMESTAMP,
        window_policy="expanding",
        min_obs=20,
        decay=0.94,
    )
    tainted = returns.copy(deep=True)
    tainted.iloc[60] = np.nan
    tainted.iloc[61] = np.inf
    tainted.iloc[70] = -np.inf
    after = stress.volatility_forecast(
        tainted,
        model="ewma",
        as_of=forecast_date,
        timestamp=TIMESTAMP,
        window_policy="expanding",
        min_obs=20,
        decay=0.94,
    )
    assert after.forecast_volatility == baseline.forecast_volatility


def test_garch_rejects_samples_smaller_than_parameter_count() -> None:
    stress = _stress()
    returns = _returns(n=40, seed=2)
    as_of = _as_of(returns)
    combos = (
        ("zero", "normal", 3),
        ("constant", "normal", 4),
        ("zero", "t", 4),
        ("constant", "t", 5),
    )
    for mean, dist, n_params in combos:
        with pytest.raises(stress.WindowError, match="min_obs"):
            stress.volatility_forecast(
                returns,
                model="garch",
                as_of=as_of,
                timestamp=TIMESTAMP,
                window_policy="expanding",
                min_obs=n_params - 1,
                mean=mean,
                dist=dist,
            )
        short = returns.iloc[: n_params - 1]
        with pytest.raises(stress.WindowError):
            stress.volatility_forecast(
                short,
                model="garch",
                as_of=_as_of(short),
                timestamp=TIMESTAMP,
                window_policy="expanding",
                min_obs=n_params,
                mean=mean,
                dist=dist,
            )


def test_acerbi_tasche_es_handles_ties_at_var() -> None:
    from quantplex.risk.stress._common import acerbi_tasche_es, quantile_and_es

    losses = np.array([0.0, 1.0, 2.0, 5.0, 5.0, 5.0, 5.0, 9.0], dtype="float64")
    var, es = quantile_and_es(losses, confidence=0.75)
    naive = float(np.mean(losses[losses >= var]))
    coherent = acerbi_tasche_es(losses, confidence=0.75)
    assert coherent == pytest.approx(7.0)
    assert es == pytest.approx(coherent)
    assert naive < coherent
    assert es >= var


def test_multi_step_wealth_floors_at_zero() -> None:
    from quantplex.risk.stress._fhs import VolatilityFit, simulate_horizon_returns

    index = pd.date_range("2024-01-02", periods=4, freq="B", tz="UTC")
    fit = VolatilityFit(
        model="ewma",
        mean=0.0,
        forecast_variance=1.0,
        forecast_volatility=1.0,
        residuals=np.array([-2.0], dtype="float64"),
        residual_index=index[:1],
        filtered_volatility=np.array([1.0], dtype="float64"),
        converged=True,
        decay=0.94,
        omega=None,
        alpha=None,
        beta=None,
        persistence=0.94,
        warnings=(),
        n_obs=1,
        dropped_residuals=0,
    )
    compounded = simulate_horizon_returns(fit, seed=1, n_simulations=3, horizon=2)
    assert np.all(compounded == -1.0)
    wealth = 1.0 + compounded
    assert np.all(wealth == 0.0)


def test_volatility_forecast_verify_detects_tampering() -> None:
    stress = _stress()
    returns = _returns(n=90, seed=8)
    forecast = stress.volatility_forecast(
        returns,
        model="ewma",
        as_of=_as_of(returns),
        timestamp=TIMESTAMP,
        window_policy="expanding",
        min_obs=20,
        decay=0.94,
    )
    forecast.verify()
    object.__setattr__(forecast, "_forecast_volatility", forecast.forecast_volatility + 0.01)
    with pytest.raises(stress.StressError, match="forecast volatility"):
        forecast.verify()
    object.__setattr__(
        forecast, "_forecast_volatility", forecast.diagnostics.loc["fit", "forecast_volatility"]
    )
    object.__setattr__(forecast, "_forecast_variance", forecast.forecast_variance + 0.01)
    with pytest.raises(stress.StressError, match="forecast variance"):
        forecast.verify()
    object.__setattr__(
        forecast, "_forecast_variance", forecast.diagnostics.loc["fit", "forecast_variance"]
    )
    object.__setattr__(forecast, "_mean", forecast.mean + 0.01)
    with pytest.raises(stress.StressError, match="mean"):
        forecast.verify()
    object.__setattr__(forecast, "_mean", float(forecast.diagnostics.loc["fit", "mean"]))
    tampered = forecast.residuals.copy(deep=True)
    tampered.iloc[0] = tampered.iloc[0] + 1.0
    object.__setattr__(forecast, "_residuals", tampered)
    with pytest.raises(stress.StressError, match="residuals"):
        forecast.verify()


def test_volatility_forecast_verify_survives_fifty_untampered_fits() -> None:
    stress = _stress()
    for seed in range(50):
        returns = _returns(n=80, seed=seed)
        as_of = _as_of(returns)
        ewma = stress.volatility_forecast(
            returns,
            model="ewma",
            as_of=as_of,
            timestamp=TIMESTAMP,
            window_policy="expanding",
            min_obs=20,
            decay=0.94,
        )
        ewma.verify()
        garch = stress.volatility_forecast(
            returns,
            model="garch",
            as_of=as_of,
            timestamp=TIMESTAMP,
            window_policy="expanding",
            min_obs=20,
        )
        garch.verify()
        object.__setattr__(ewma, "_forecast_variance", ewma.forecast_variance + 1e-6)
        with pytest.raises(stress.StressError, match="forecast variance"):
            ewma.verify()
        object.__setattr__(
            ewma, "_forecast_variance", ewma.diagnostics.loc["fit", "forecast_variance"]
        )
        object.__setattr__(garch, "_forecast_volatility", garch.forecast_volatility + 1e-6)
        with pytest.raises(stress.StressError, match="forecast volatility"):
            garch.verify()


def test_stress_report_verify_detects_tampered_value() -> None:
    stress = _stress()
    returns = _returns(n=90, seed=12)
    report = stress.value_at_risk(returns, **_kwargs(returns, n_simulations=400))
    report.verify()
    object.__setattr__(report, "_value", report.value + 0.01)
    with pytest.raises(stress.StressError, match="reported VaR or ES"):
        report.verify()


def test_ewma_rejects_garch_only_options_and_nonpositive_maxiter() -> None:
    stress = _stress()
    returns = _returns(n=80, seed=1)
    as_of = _as_of(returns)
    with pytest.raises(stress.ModelError, match="dist"):
        stress.volatility_forecast(
            returns,
            model="ewma",
            as_of=as_of,
            timestamp=TIMESTAMP,
            window_policy="expanding",
            min_obs=20,
            decay=0.94,
            dist="normal",
        )
    with pytest.raises(stress.ModelError, match="maxiter"):
        stress.volatility_forecast(
            returns,
            model="ewma",
            as_of=as_of,
            timestamp=TIMESTAMP,
            window_policy="expanding",
            min_obs=20,
            decay=0.94,
            maxiter=10,
        )
    with pytest.raises(stress.ModelError, match="maxiter"):
        stress.volatility_forecast(
            returns,
            model="garch",
            as_of=as_of,
            timestamp=TIMESTAMP,
            window_policy="expanding",
            min_obs=20,
            maxiter=0,
        )


def test_stress_sources_do_not_read_the_clock() -> None:
    forbidden_attrs = {"now", "utcnow", "today"}
    offenders: list[str] = []
    for path in SRC.rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and node.attr in forbidden_attrs:
                offenders.append(f"{path.name}: {node.attr}")
    assert offenders == []
