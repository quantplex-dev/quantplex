(derivatives)=
# European options

```python
import quantplex as qpx
```

(derivatives-status)=
## Status

`quantplex.risk.derivatives` prices European options, reports analytic Greeks, solves implied volatility, revalues a spot-by-vol grid, diagnoses SVI volatility surfaces, reports expiry ladders, and measures rates and FX sensitivities. Importing that subpackage requires the `risk` extra. `import quantplex` and `import quantplex.risk` stay dependency-free.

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

`risk_free_rate` is a flat continuously compounded rate in the pricing, Greeks, implied-volatility, and revaluation functions. Rate-curve measurement lives in the rates and FX section below. `dividend_yield` is a continuous yield. Discrete dividends are outside this module. `borrow_cost` is a continuous borrow cost. The cost of carry is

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

(derivatives-revaluation)=
## Spot-by-vol revaluation

`revaluation_grid` and `revaluation_grid_option_contracts` reprice each European contract on an explicit spot-shock and vol-shock grid. Each shocked price is the Black-Scholes-Merton price at the shocked spot and volatility. The grid therefore reproduces direct repricing.

`spot_shock_mode` and `vol_shock_mode` are required. `relative` applies `level * (1 + shock)`. `absolute` applies `level + shock`. There is no default mode.

The same table reports full-revaluation P&L, delta-only P&L `delta * dS`, and delta-gamma P&L `delta * dS + 0.5 * gamma * dS^2`. Those approximations are diagnostics. They are not a substitute for the full revaluation. Phase 1 revalues `european` exercise only. Any other `exercise_style` raises `NotImplementedError`.

Every output table carries a `RunRecord` with the shock modes, the shock grids, and the input hashes.

(derivatives-revaluation-pitfall)=
## Pitfall: delta versus full revaluation

A delta-only P&L is linear in the spot move and ignores volatility. A delta-gamma P&L still ignores volatility. On a large spot move, and on any volatility move, those approximations misstate the full-revaluation P&L.

The figures below are from `examples/pitfalls/delta_vs_full_revaluation.py`. The test suite runs that script. The contract is the same at-the-money European call as the Greek-units pitfall. The spot shock is `-0.20` relative. The volatility shock is `+0.10` absolute.

```text
base price 9.826297782739
spot -20 percent full pnl -8.137695143025
spot -20 percent delta pnl -12.235262016198
spot -20 percent delta-gamma pnl -8.459332583291
vol +0.10 full pnl 3.790119594773
vol +0.10 delta pnl 0.000000000000
vol +0.10 delta-gamma pnl 0.000000000000
combined full pnl -5.534653803733
combined delta pnl -12.235262016198
combined delta-gamma pnl -8.459332583291
combined delta residual 6.700608212465
combined delta-gamma residual 2.924678779559
```

On the 20 percent spot decline with unchanged volatility, full revaluation loses 8.137695143025. Delta-only reports a loss of 12.235262016198. Delta-gamma reports a loss of 8.459332583291. On a volatility rise of 0.10 with unchanged spot, full revaluation gains 3.790119594773. Both approximations report 0. On the combined move, full revaluation loses 5.534653803733. The delta residual is 6.700608212465. The delta-gamma residual is 2.924678779559.

(derivatives-surface)=
## SVI volatility surface

The default surface API is validate-only. `validate_svi_slice` and `validate_svi_surface` take raw SVI parameters `(a, b, rho, m, sigma)` and an explicit log-moneyness `k` grid, and return diagnostic flags. They do not fit quotes.

Raw parameter bounds are reported separately:

* `b >= 0`
* `|rho| < 1`
* `sigma > 0`
* `a + b * abs(sigma) * sqrt(1 - rho^2) >= 0` when `b >= 0` and `|rho| <= 1`

Those bounds are necessary and not sufficient. When `b < 0` or `|rho| > 1`, total variance is unbounded below, so the minimum-variance flag is false.

Butterfly arbitrage uses Durrleman's condition. With total variance `w(k)` and the analytical derivatives `w'(k)` and `w''(k)`,

\[
g(k) = \left(1 - \frac{k w'(k)}{2 w(k)}\right)^2 - \frac{w'(k)^2}{4}\left(\frac{1}{w(k)} + \frac{1}{4}\right) + \frac{w''(k)}{2}.
\]

The slice passes when `g(k) >= 0` on every point of the explicit `k` grid. If `w(k) <= 0` or the derivatives are undefined, that grid point fails and `min_g` is missing. The offending `k` is recorded only when the butterfly check fails. A slice can pass the raw bounds and still fail this check.

Calendar arbitrage requires total variance `w(k, T)` to be non-decreasing in `T` at each `k` across maturity slices sorted by `time_to_expiry`. The report includes the minimum cross-slice `dw`. The offending `(k, T_short, T_long)` triple is recorded only when the calendar check fails. Each slice can pass the raw bounds and the butterfly check while the surface still fails the calendar check.

(derivatives-calibration)=
## Diagnostic SVI calibration

`calibrate_svi` is optional and diagnostic. `seed` and `n_starts` are required. The fit is multi-start least squares with a seeded generator and no unseeded randomness. The result reports fit residuals, per-start convergence flags, and the best-of-starts parameters. The fitted surface then goes through the same raw-bound, butterfly, and calendar checks as the validate-only API.

The calibration module is the measurement use of `scipy.optimize` named by the read-only boundary. It does not return target weights, hedges, or orders.

(derivatives-expiry)=
## Expiry ladder, pin risk, and gamma profile

`expiry_ladder`, `pin_risk_diagnostics`, and `gamma_profile` report a European option book. Phase 1 supports `european` only. Any other `exercise_style` raises `NotImplementedError`.

The book table requires `quantity` in addition to the option-contract columns. Rows align by identifier. `group_by` is required: `expiry_date` groups by the contract expiry, and `day_count_bucket` groups by `dates.year_fraction` against required strictly increasing `bucket_edges`.

Each ladder row reports notional `quantity * contract_multiplier * spot`, row count, delta, gamma, vega, and theta. `contract_count` is the signed net quantity. `pin_contract_count` is the unsigned gross quantity `abs(quantity)` of contracts inside the pin band. `vega_scale` and `theta_period` are required. Pin-risk proximity uses `pin_distance = abs(spot - strike)` against a required `pin_band`. Gamma concentration near expiry uses a required `near_expiry_year_fraction`. `gamma_concentration` is the near-expiry gross `abs(gamma)` share of total gross `abs(gamma)`, in `[0, 1]` when total gross gamma is positive, and `0` when total gross gamma is `0`.

`gamma_profile` evaluates signed share gamma, dollar gamma (`share_gamma * evaluated spot`), and local convexity on an explicit `spot_levels` grid. `spot_level_mode` is `absolute` or `relative_to_contract`. Local convexity is the central second difference of book value over a required `local_spot_step`. Every output table carries a `RunRecord` with those conventions and the input hashes.

These functions report. They do not return hedge ratios, target hedges, or orders.

(derivatives-rates-fx)=
## Yield curve, DV01, and FX delta

`YieldCurve` is a frozen contract. It stores:

* `as_of`, a calendar date or a timezone-aware UTC timestamp. The clock is never read;
* strictly increasing positive pillar tenors, or pillar dates converted with {py:func}`quantplex.dates.year_fraction`;
* finite zero rates;
* `compounding`: `continuous`, `annual`, `semiannual`, or `simple`;
* `interpolation`: `linear_zero` or `log_linear_df`;
* `day_count` and `calendar`, reused from `quantplex.risk.schema.dates.year_fraction`.

Unsorted or duplicate pillars, booleans, NaN, infinities, negative maturities, unknown conventions, and pillar zeros that do not produce a finite positive discount factor raise typed errors. Beyond the first or last pillar the curve uses flat-zero extrapolation. The curve returns a zero rate and a discount factor, and it prices cashflow schedules, zero-coupon bonds, coupon bonds, and European options. An option uses the continuously compounded rate equivalent to the curve zero at the option tenor.

DV01 is the P&L of a +1bp move:

\[
\mathrm{DV01} = \frac{\mathrm{PV}(\mathrm{curve} + \mathrm{bump\_bp}) - \mathrm{PV}(\mathrm{curve})}{\mathrm{bump\_bp}}.
\]

`bump_bp` is required and strictly positive. A long bond therefore reports a negative DV01 when rates rise. Key-rate DV01 uses triangular hat weights on required `key_tenors`. Missing key tenors are inserted on the curve at the interpolated base zero before each key-rate bump, so a cashflow at a key tenor that is not a curve pillar still receives a non-zero key-rate DV01. The hat weights sum to 1 at every tenor, so the sum of key-rate DV01s reconciles with parallel DV01 up to second-order convexity, about `1e-6` at a 1bp bump. `bump_and_reprice_dv01` and `bump_and_reprice_key_rate_dv01` recompute the same figures by direct bump-and-reprice.

FX quotes use ISO-4217 alphabetic codes, a declared `base_currency`, and quote direction `base_per_foreign`: units of base currency per one unit of foreign currency. FX delta is base-currency P&L for a required `move_pct`. `move_pct=1.0` means a +1% foreign-currency appreciation. A foreign position without a supplied rate raises `FxRateError`. A supplied same-currency rate must be `1.0`. `bump_and_reprice_fx_delta` recomputes the same P&L.

These functions report. They do not construct hedges or emit orders.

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
   quantplex.risk.derivatives.revaluation_grid
   quantplex.risk.derivatives.revaluation_grid_option_contracts
   quantplex.risk.derivatives.validate_svi_slice
   quantplex.risk.derivatives.validate_svi_surface
   quantplex.risk.derivatives.calibrate_svi
   quantplex.risk.derivatives.expiry_ladder
   quantplex.risk.derivatives.pin_risk_diagnostics
   quantplex.risk.derivatives.gamma_profile
   quantplex.risk.derivatives.YieldCurve
   quantplex.risk.derivatives.present_value_cashflows
   quantplex.risk.derivatives.parallel_dv01
   quantplex.risk.derivatives.key_rate_dv01
   quantplex.risk.derivatives.option_rate_dv01
   quantplex.risk.derivatives.fx_delta
   quantplex.risk.derivatives.bump_and_reprice_dv01
   quantplex.risk.derivatives.bump_and_reprice_key_rate_dv01
   quantplex.risk.derivatives.bump_and_reprice_fx_delta
   quantplex.risk.derivatives.EuropeanGreeks
   quantplex.risk.derivatives.ImpliedVolatilityResult
   quantplex.risk.derivatives.SviSliceDiagnostics
   quantplex.risk.derivatives.SviSurfaceDiagnostics
   quantplex.risk.derivatives.SviCalibrationResult
   quantplex.dates.year_fraction
```
