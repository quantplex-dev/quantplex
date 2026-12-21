(stress)=
# Stress, VaR, and expected shortfall

```python
import quantplex as qpx
```

(stress-status)=
## Status

`quantplex.risk.stress` measures ex-ante value-at-risk and expected shortfall by filtered historical simulation. Importing that subpackage requires the `risk` extra. `import quantplex` and `import quantplex.risk` stay dependency-free.

The functions report. They do not choose holdings or emit orders.

(stress-inputs)=
## Returns, windows, and no look-ahead

Inputs are **decimal returns**, never losses. The index must be a unique, sorted, timezone-aware UTC datetime index. `float32`, booleans, infinities, and non-finite values are rejected. Under `on_missing="raise"`, a NaN is rejected.

`as_of` is the forecast date \(t\). The volatility forecast and the standardised residual pool used for that date are estimated only on observations with timestamps **strictly before** `as_of`. The return on date \(t\), and every later return, is excluded.

`window_policy` is `rolling` or `expanding`. A rolling window keeps the last `window` observations of that history. `min_obs` is the minimum sample size. A shorter sample raises.

(stress-models)=
## EWMA and GARCH filters

`model="ewma"` is a RiskMetrics EWMA filter. `decay` is required and must lie strictly inside `(0, 1)`. A typical daily value is `0.94`. The recursion is

\[
\sigma_t^2 = \lambda \sigma_{t-1}^2 + (1-\lambda)(r_{t-1}-\mu)^2.
\]

The filter is deterministic.

`model="garch"` is the `arch` GARCH(1,1) model:

```python
arch_model(returns_percent, vol="Garch", p=1, q=1, mean=mean, dist=dist)
```

Public returns stay decimal. Before the fit, the library multiplies those returns by `100`. Fitted `omega`, the volatility forecast, VaR, and ES are converted back to decimal. `omega` is a variance, so the reverse scale is `10000`. `alpha` and `beta` are unchanged. The GARCH fit is deterministic and does not consume `seed`.

(stress-seed)=
## Seed semantics

`seed` is a required non-negative integer. It controls **only** the resampling of standardised residuals used to build filtered historical simulation paths, including every multi-day path. The same returns, parameters, and seed produce bit-identical VaR and ES. A different seed draws a different residual path.

(stress-loss-sign)=
## Loss-sign convention

VaR and ES are reported as numbers measuring losses in the right tail of the loss variable \(L = -\text{return}\), in decimal, over the stated `horizon`:

* \(\mathrm{VaR}_\alpha\) is the \(\alpha\)-quantile of \(L\)
* \(\mathrm{ES}_\alpha = E[L \mid L \ge \mathrm{VaR}_\alpha]\)
* \(\mathrm{ES} \ge \mathrm{VaR}\)

A 99% VaR of `0.025` means a 2.5% loss. If the quantile is a gain, the value is negative and is returned as-is. The same convention is stored on the output `attrs` and on the run record.

(stress-horizon)=
## Multi-day horizon

`horizon` is an integer `>= 1`. A multi-day figure is a multi-step filtered historical simulation: each path draws `horizon` standardised residuals, iterates the EWMA or GARCH variance recursion, rebuilds decimal returns, and compounds them. The library does not scale a one-day VaR or ES by the square root of the horizon.

(stress-diagnostics)=
## Diagnostics

Every result carries a convergence flag, parameter estimates, persistence, and boundary or stationarity warnings. For GARCH those parameters are decimal `omega`, `alpha`, `beta`, and persistence `alpha + beta`. For EWMA the recorded parameter is `decay`. Warnings include a failed GARCH convergence flag, persistence at or above 1, and a parameter that hits a boundary.

Every output table carries a `RunRecord` with the caller-supplied UTC timestamp, `as_of`, model, confidence, horizon, seed, simulation count, window policy, minimum sample size, and the loss-sign convention. Input hashes use a canonical UTC nanosecond index. Caller hashes cannot overwrite the library-owned keys.

(stress-sqrt-pitfall)=
## Pitfall: naive square-root-of-time scaling

A synthetic GARCH path ends in a volatility burst. The one-day 99% VaR is 0.192566. Scaling that figure by \(\sqrt{10}\) reports a ten-day VaR of 0.608946. The ten-day filtered historical simulation, which iterates the GARCH recursion and compounds the simulated returns, reports 0.481522. The naive figure overstates the ten-day VaR by 0.127424. The same comparison for expected shortfall is 0.746431 against 0.580455. The figures on this page come from `examples/pitfalls/naive_sqrt_t_var.py`. The test suite runs that script.

(stress-sqrt-pitfall-reproduce)=
### Reproduce

```bash
python examples/pitfalls/naive_sqrt_t_var.py
```

```{doctest}
>>> naive_ten_day = 0.608946
>>> fhs_ten_day = 0.481522
>>> round(naive_ten_day - fhs_ten_day, 6)
0.127424
```

(stress-api)=
## API

```{eval-rst}
.. autosummary::

   quantplex.risk.stress.value_at_risk
   quantplex.risk.stress.expected_shortfall
   quantplex.risk.stress.volatility_forecast
   quantplex.risk.stress.StressReport
   quantplex.risk.stress.VolatilityForecast
```
