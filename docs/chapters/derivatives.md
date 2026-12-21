(derivatives)=
# European options

```python
import quantplex as qpx
```

(derivatives-status)=
## Status

`quantplex.risk.derivatives` prices European options, reports analytic Greeks, and solves implied volatility. Importing that subpackage requires the `risk` extra. `import quantplex` and `import quantplex.risk` stay dependency-free.

The functions report. They do not construct hedges or emit orders.

(derivatives-exercise)=
## Exercise style

An option contract table requires an `exercise_style` column. Phase 1 supports `european` only. `american` and `bermudan` raise `NotImplementedError`. The library does not return a European price for a non-European contract.

(derivatives-inputs)=
## Explicit inputs

Every market input is keyword-only.

Time to expiry is either:

* `valuation_date`, `expiry`, `day_count`, and `calendar`, with the year fraction from {py:func}`quantplex.dates.year_fraction`; or
* an explicit `time_to_expiry`.

The two forms are mutually exclusive. The library never reads the clock. `day_count` has no default. Pass `calendar=None` when the day count does not use a calendar.

`risk_free_rate` is a flat continuously compounded rate. A rate curve is outside this module. `dividend_yield` is a continuous yield. Discrete dividends are outside this module. `borrow_cost` is a continuous borrow cost. The cost of carry is

\[
b = r - q - \text{borrow\_cost}.
\]

`contract_multiplier` scales the per-unit model price to a contract price.

`sigma = 0` is rejected on purpose. A zero volatility makes the Black-Scholes density vanish. Use `time_to_expiry = 0` when the required value is intrinsic value.

(derivatives-greeks)=
## Greek units

Delta and gamma are per 1 unit of underlying price. Vega and rho are either per `1.00` absolute change in volatility or rate, or per `0.01` (one percent). Theta is per year, per calendar day, or per trading day.

When valuation and expiry dates are used, a calendar-day theta divides annual theta by the day-count year length: `360` for `ACT/360` and `30/360`, `365` for `ACT/365` and `ACT/365F`, and `365.25` for `ACT/365.25` and `ACT/ACT`. `BUS/252` with `theta_period="calendar_day"` raises `DerivativesError`. A trading-day theta always divides by `252`. When only `time_to_expiry` is supplied, a calendar-day theta divides by `365`. The divisor used is recorded in `RunRecord.parameters`.

At `T = 0` and `S = K`, call delta is `0.5` and put delta is `-0.5`, the continuous limit as `T` approaches 0 from above.

`vega_scale`, `rho_scale`, and `theta_period` are required keyword-only arguments with no default. Omitting one raises `TypeError`. Output columns record the selected unit on `TableSpec`, in `quantplex_units`, and in `RunRecord.parameters`.

Theta is the calendar-time derivative: the change in value as time passes.

(derivatives-iv)=
## Implied volatility

The solver is safeguarded Newton with a Brent fallback. The upper volatility bracket expands geometrically until the root is bracketed or `sigma * sqrt(T)` reaches `40`. The solver normalises spot, strike, and price by spot. Convergence accepts a root when the normalised price residual is within a ULP-safe tolerance, or when that residual divided by vega is within `1e-10 * max(sigma, 1e-4)`. If normalised vega is below `price_tol / sigma_tol`, the solver returns `near_zero_vega` rather than a volatility that cannot be resolved to that tolerance. Those limits are recorded in `RunRecord.parameters`. Failure modes are explicit:

* `price_outside_bounds` — the price is outside the European no-arbitrage bounds;
* `near_zero_vega` — vega is too small to invert the price;
* `non_convergence` — neither Newton nor Brent converged.

`on_failure="raise"` raises `ImpliedVolatilityError` with that status. `on_failure="record"` returns the status and leaves implied volatility missing. The solver never returns NaN in silence.

(derivatives-convention-map)=
## Convention map

Cross-checks against QuantLib and vollib are test-only. Those packages are not dependencies of `quantplex` or of `quantplex[risk]`.

| Quantity | QuantPlex unit choices | QuantLib | vollib |
| --- | --- | --- | --- |
| Time | `dates.year_fraction` with explicit `day_count` | derives \(T\) from dates | caller supplies \(T\) |
| Vega | per 1.00 or per 0.01 | vega and rho per 1.00 | vega and rho per 1% |
| Rho | per 1.00 or per 0.01 | vega and rho per 1.00 | vega and rho per 1% |
| Theta | per year, calendar day, or trading day | `theta()` per year | theta per calendar day |

vollib is scalar-only, so the tests wrap scalar calls over the grid and compare element-wise. The 1e-10 criterion applies only after aligning \(T\), day count, and units. QuantLib tests use `Actual365Fixed` and the same valuation and expiry dates as `ACT/365`, so \(T\) matches. Residual tolerance after that alignment is `1e-10` for price, delta, gamma, vega, rho, and theta.

Borrow cost is mapped onto QuantLib by adding `borrow_cost` to the continuous dividend yield, which is the same carry \(b = r - q - \text{borrow\_cost}\).

(derivatives-pitfall)=
## Pitfall: Greek units

A vega quoted per 1% is one hundredth of a vega quoted per 1.00. A theta quoted per calendar day is the annual theta divided by the day-count year length, which is 365 when only `time_to_expiry` is supplied. Mixing those units changes a reported Greek by 100 or by about 365, and a library that silently picks a default hides the mix-up.

The figures below are from `examples/pitfalls/options_greek_units.py`. The test suite runs that script.

```text
price 9.826297782739
vega per 1.00 37.759294329065
vega per 0.01 0.377592943291
rho per 1.00 51.350012298249
rho per 0.01 0.513500122982
theta per year -5.731666947009
theta per calendar day -0.015703197115
vega ratio 100.0
rho ratio 100.0
theta ratio 365.0
omitted vega_scale: european_greeks() missing 1 required keyword-only argument: 'vega_scale'
```

The contract is an at-the-money European call with spot 100, strike 100, volatility 0.20, rate 0.05, dividend yield 0.01, borrow cost 0, multiplier 1, and one year to expiry. The per-1.00 vega is 37.759294329065. The per-0.01 vega is 0.377592943291. Their ratio is 100.0. The annual theta is -5.731666947009. The calendar-day theta is -0.015703197115. Their ratio is 365.0. Omitting `vega_scale` raises `TypeError`.

(derivatives-api)=
## API

```{eval-rst}
.. autosummary::

   quantplex.risk.derivatives.european_price
   quantplex.risk.derivatives.european_greeks
   quantplex.risk.derivatives.implied_volatility
   quantplex.risk.derivatives.bump_and_reprice_greeks
   quantplex.risk.derivatives.price_option_contracts
   quantplex.risk.derivatives.greeks_option_contracts
   quantplex.risk.derivatives.implied_volatility_option_contracts
   quantplex.risk.derivatives.EuropeanGreeks
   quantplex.risk.derivatives.ImpliedVolatilityResult
   quantplex.dates.year_fraction
```
