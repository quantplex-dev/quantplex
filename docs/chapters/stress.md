(stress)=
# Stress, VaR, and expected shortfall

```python
import quantplex as qpx
```

(stress-status)=
## Status

`quantplex.risk.stress` measures ex-ante value-at-risk and expected shortfall by filtered historical simulation, and it backtests those VaR forecasts with Kupiec and Christoffersen tests. Importing that subpackage requires the `risk` extra. `import quantplex` and `import quantplex.risk` stay dependency-free.

The functions report. They do not choose holdings or emit orders.

(stress-inputs)=
## Returns, windows, and no look-ahead

Inputs are **decimal returns**, never losses. The index must be a unique, sorted, timezone-aware UTC datetime index. `float32` and booleans are rejected. Missing and non-finite values are validated only on observations strictly before `as_of`. Under `on_missing="raise"`, a NaN in that history is rejected. Under `on_missing="propagate"`, NaN observations stay in place: rows are not dropped, lag spacing is not compressed, and a rolling window is not extended earlier to replace a gap. If the estimation window contains NaN, the forecast, VaR, and ES are NaN.

`as_of` is the forecast date \(t\). The volatility forecast and the standardised residual pool used for that date are estimated only on observations with timestamps **strictly before** `as_of`. The return on date \(t\), and every later return, is excluded. A NaN or infinity on or after `as_of` is not part of the estimation slice and is not rejected.

`window_policy` is `rolling` or `expanding`. A rolling window keeps the last `window` observations of that history, including any NaN slots. `min_obs` is the minimum sample size. A shorter sample raises.

(stress-models)=
## EWMA and GARCH filters

`model="ewma"` is a RiskMetrics EWMA filter. `decay` is required and must lie strictly inside `(0, 1)`. A typical daily value is `0.94`. The recursion is

\[
\sigma_t^2 = \lambda \sigma_{t-1}^2 + (1-\lambda)(r_{t-1}-\mu)^2.
\]

The filter is deterministic. The warm-up variance is the sample variance of the first `min_obs` observations in the estimation window. The recursion then runs forward from that seed. `dist` and `maxiter` are GARCH-only and are rejected for EWMA.

`model="garch"` is the `arch` GARCH(1,1) model:

```python
arch_model(returns_percent, vol="Garch", p=1, q=1, mean=mean, dist=dist)
```

Public returns stay decimal. Before the fit, the library multiplies those returns by `100`. Fitted `omega`, the volatility forecast, VaR, and ES are converted back to decimal. `omega` is a decimal variance, so the reverse scale is `10000`. `alpha` and `beta` are unchanged. The GARCH fit is deterministic and does not consume `seed`. The estimation sample must contain at least as many observations as the GARCH parameter count: 3 for `mean="zero"` and `dist="normal"`, 4 for one extra mean or Student-t degree of freedom, and 5 when both are present. `maxiter`, when supplied, must be an integer `>= 1`.

(stress-seed)=
## Seed semantics

`seed` is a required non-negative integer. It controls **only** the resampling of standardised residuals used to build filtered historical simulation paths, including every multi-day path. The same returns, parameters, and seed produce bit-identical VaR and ES. A different seed draws a different residual path.

(stress-loss-sign)=
## Loss-sign convention

VaR and ES are reported as numbers measuring losses in the right tail of the loss variable \(L = -\text{return}\), in decimal, over the stated `horizon`:

* \(\mathrm{VaR}_\alpha\) is the \(\alpha\)-quantile of \(L\)
* \(\mathrm{ES}_\alpha\) is the Acerbi-Tasche coherent tail expectation of \(L\) at tail mass \(1-\alpha\)
* when the VaR quantile has no ties, that ES equals \(E[L \mid L \ge \mathrm{VaR}_\alpha]\)
* \(\mathrm{ES} \ge \mathrm{VaR}\)

A 99% VaR of `0.025` means a 2.5% loss. If the quantile is a gain, the value is negative and is returned as-is. The same convention is stored on the output `attrs` and on the run record.

(stress-horizon)=
## Multi-day horizon

`horizon` is an integer `>= 1`. A multi-day figure is a multi-step filtered historical simulation: each path draws `horizon` standardised residuals, iterates the EWMA or GARCH variance recursion, rebuilds decimal returns, and compounds them. Wealth is floored at `0.0` after every step, so a simple return below `-1` is a total loss and stays a total loss. The library does not scale a one-day VaR or ES by the square root of the horizon.

(stress-diagnostics)=
## Diagnostics

Every result carries a convergence flag, parameter estimates, persistence, and boundary or stationarity warnings. For GARCH those parameters are decimal-variance `omega`, `alpha`, `beta`, and persistence `alpha + beta`. For EWMA the recorded parameter is `decay`. Warnings include a failed GARCH convergence flag, persistence at or above 1, a parameter that hits a boundary, and any dropped non-finite GARCH residuals.

Every output table carries a `RunRecord` with the caller-supplied UTC timestamp, `as_of`, model, confidence, horizon, seed, simulation count, window policy, minimum sample size, and the loss-sign convention. Input hashes use a canonical UTC nanosecond index and include both the pre-`as_of` return history and the estimation sample. Caller hashes cannot use the reserved library keys.

(stress-sqrt-pitfall)=
## Pitfall: naive square-root-of-time scaling

A synthetic GARCH path ends in a volatility burst. The one-day 99% VaR is 0.192566. Scaling that figure by \(\sqrt{10}\) reports a ten-day VaR of 0.608946. The ten-day filtered historical simulation, which iterates the GARCH recursion and compounds the simulated returns, reports 0.481522. The naive figure overstates the ten-day VaR by 0.127424. The same comparison for expected shortfall is 0.763617 against 0.580455. The figures on this page come from `examples/pitfalls/naive_sqrt_t_var.py`. The test suite runs that script.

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

(stress-backtest)=
## VaR backtests

`var_backtest` aligns decimal returns and positive-loss VaR forecasts by UTC timestamp label. An exception is \(I_t = 1(L_t > \mathrm{VaR}_t)\) with \(L = -\text{return}\). A boolean or 0/1 exception series can be supplied instead. Observations with timestamps strictly before `as_of` are kept, matching the R11 estimation cutoff. Missing and non-finite values are validated only on that pre-`as_of` window. Naive timestamps, duplicate labels, booleans where a number is required, `float32`, infinities, and NaN under `on_missing="raise"` are rejected. Under `on_missing="propagate"`, NaN slots stay in place: rows are not dropped, and Christoffersen does not count a transition across a missing timestamp. Statistics then propagate NaN.

Kupiec's proportion-of-failures statistic is

\[
\mathrm{LR}_{\mathrm{pof}} = -2 \left[ x \log(p / \hat{p}) + (n - x) \log((1-p)/(1-\hat{p})) \right]
\]

with \(p = 1 - \text{confidence}\) and \(\hat{p} = x / n\). The identity \(0 \cdot \log 0 = 0\) keeps the zero-exception and all-exception cases finite. The p-value is the `chi2(df=1)` survival probability.

Christoffersen independence uses the chronological transition counts \(n_{00}\), \(n_{01}\), \(n_{10}\), and \(n_{11}\) from the \(T-1\) adjacent pairs in a sample of \(T\) observations. The same \(0 \cdot \log 0 = 0\) identity keeps a sample with no consecutive exceptions finite. Conditional coverage combines Kupiec on all \(T\) observations with Christoffersen independence on those \(T-1\) transitions: \(\mathrm{LR}_{\mathrm{cc}} = \mathrm{LR}_{\mathrm{pof}} + \mathrm{LR}_{\mathrm{ind}}\), with a `chi2(df=2)` p-value. When \(n < 2\), the status is `insufficient_data`. When \(n_{00}+n_{01}=0\) or \(n_{10}+n_{11}=0\), including a sample with zero exceptions or with every observation an exception, the status is `undefined` and the reason is reported. Those cases do not return NaN with status `ok`.

Every backtest reports `n_exceptions`, `expected_exceptions = n * (1 - confidence)`, `n_obs`, and `observed_rate`. `min_n_warning` is set when `expected_exceptions < 5` or `n_obs < 250`. Kupiec and Christoffersen have low power at those sample sizes. A 250-day window at 99% VaR expects 2.5 exceptions, so a non-rejection is weak evidence that the VaR forecast is calibrated.

(stress-traffic-light)=
## Traffic-light zones

`basel_traffic_light` is scoped to `n_obs == 250` and `confidence == 0.99`. Green is 0–4 exceptions, yellow is 5–9, and red is 10 or more. Any other window length or confidence raises `TrafficLightError`.

`binomial_traffic_light` derives zones for any `(n_obs, confidence)` from binomial cumulative probabilities. The default cut-offs follow the Basel construction: yellow at 0.95 and red at 0.9999, both caller-overridable. Called with `(250, 0.99)` it reproduces the Basel zones. Zero exceptions never enter the yellow or red zone. The report also carries the exact upper-tail \(P(X \ge k)\) and two-sided binomial p-values.

(stress-clustering-pitfall)=
## Pitfall: exception clustering

A synthetic 250-day 99% VaR sequence has four exceptions on four consecutive days. Kupiec LR_pof is 0.769138 with p-value 0.380484, so Kupiec does not reject at 5%. Four exceptions also sit in the Basel green zone. The same sequence has transition counts \(n_{00}=244\), \(n_{01}=1\), \(n_{10}=1\), \(n_{11}=3\). Christoffersen LR_ind is 23.487554 with independence p-value 0.000001, and LR_cc is 24.256692. Christoffersen rejects the clustered exceptions that Kupiec and the Basel green zone both miss. The sample still carries the minimum-N warning. The figures on this page come from `examples/pitfalls/var_exception_clustering.py`. The test suite runs that script.

(stress-clustering-pitfall-reproduce)=
### Reproduce

```bash
python examples/pitfalls/var_exception_clustering.py
```

```{doctest}
>>> kupiec_p = 0.380484
>>> independence_p = 0.000001
>>> kupiec_p > 0.05
True
>>> independence_p < 0.05
True
```

(stress-api)=
## API

```{eval-rst}
.. autosummary::

   quantplex.risk.stress.value_at_risk
   quantplex.risk.stress.expected_shortfall
   quantplex.risk.stress.volatility_forecast
   quantplex.risk.stress.var_backtest
   quantplex.risk.stress.kupiec_pof
   quantplex.risk.stress.christoffersen
   quantplex.risk.stress.basel_traffic_light
   quantplex.risk.stress.binomial_traffic_light
   quantplex.risk.stress.StressReport
   quantplex.risk.stress.VolatilityForecast
   quantplex.risk.stress.BacktestReport
   quantplex.risk.stress.TrafficLightReport
```
