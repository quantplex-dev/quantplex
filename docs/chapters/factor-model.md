(factor-model)=
# Factor-model bundle

```python
import quantplex as qpx
```

(factor-model-status)=
## Status

`quantplex.risk.schema` holds a frozen `FactorModelBundle`: exposures, factor returns, factor covariance, and specific risk. Importing that subpackage requires the `risk` extra. `import quantplex` and `import quantplex.risk` stay dependency-free.

Each table column declares a unit. The bundle declares its return unit (`decimal` or `percent`) and the annualisation factor of the covariance. A conversion is an explicit method. A mismatch of declared units or horizons raises. The library does not guess a unit from the magnitude of a value. `total_risk` and `decompose` report variance and volatility. They do not choose holdings.

`specific_risk` stores volatility, not variance. Specific variance is `specific_risk ** 2`.

`annualisation_factor` is the number of periods in a year for the stored covariance. `1` means the covariance is already annual. `252` means the covariance is a daily matrix.

`decompose` reports variance contributions \(x_k (Fx)_k\), which sum to systematic variance. Those figures are not Euler volatility contributions \(x_k (Fx)_k / \sigma_{\text{total}}\).

When holdings are a `Positions` snapshot, `as_of` must match the bundle. A plain weights table has no `as_of` and is not checked against the bundle date. Plain DataFrame weights must be finite `float64` or `Float64` decimal fractions; a magnitude above 5 is rejected as a percent-scale value. Identifier labels on that table are canonicalised before the uniqueness check.

Bundle tables are non-nullable, so a missing exposure, return, covariance, or specific-risk value is rejected at construction for both `on_missing="raise"` and `on_missing="propagate"`. Measurement applies `on_missing` to holdings weights: `raise` rejects a missing weight, and `propagate` returns NaN totals.

`quantplex.risk.adapters` freezes the positions and factor-model protocols and a vendor-neutral `FlatFileAdapter` that reads CSV files. Other feeds stay undefined until a module needs them. `@runtime_checkable` on those protocols checks method names only.

(percent-vs-decimal-units)=
## Pitfall: percent and decimal units

A decimal volatility of 0.20 is 20 percent. Squaring 20 as though it were a decimal volatility produces a specific variance of 400 instead of a specific variance of 0.04. Variance is then wrong by 10,000, and volatility is wrong by 100. The figures on this page come from `examples/pitfalls/percent_vs_decimal_units.py`. The test suite runs that script.

The one-asset fixture uses weight 1, factor exposure 1, factor variance 0.04, and specific volatility 0.20, all in decimal units. Total variance is 0.08.

If the same specific risk is written as 20 and squared without converting the factor variance, the mixed variance is 400.04. `quantplex.risk` does not convert in silence and does not infer a unit from that magnitude. Asking a bundle declared as decimal for a percent report raises `ReturnUnitError`: `return unit must be decimal, got percent`. A table whose declared column unit is `percent_variance` is likewise rejected by a decimal bundle.

(percent-vs-decimal-units-reproduce)=
### Reproduce

```bash
python examples/pitfalls/percent_vs_decimal_units.py
```

```{doctest}
>>> decimal_vol = 0.20
>>> percent_vol = 20.0
>>> round(decimal_vol ** 2, 2)
0.04
>>> percent_vol ** 2
400.0
>>> round((percent_vol ** 2) / (decimal_vol ** 2))
10000
>>> percent_vol / decimal_vol
100.0
>>> 0.04 + percent_vol ** 2
400.04
```

(factor-model-adapters)=
## Flat files

`FlatFileAdapter` reads `positions.csv`, `exposures.csv`, `factor_returns.csv`, `factor_covariance.csv`, `specific_risk.csv`, and `factor_model.json`. That layout is this package's own design. Field names follow the table contracts. Identifier and factor labels are read as strings. Factor-return dates must be ISO-8601 calendar dates. The adapter does not ship vendor files.

QuantPlex adapters are vendor-neutral. This package does not claim compatibility with any commercial risk system. If a note names Axioma by SimCorp, that name identifies the product only. QuantPlex is not affiliated with SimCorp. Public class, module, and schema names stay vendor-neutral.

(factor-model-api)=
## API

```{eval-rst}
.. autosummary::

   quantplex.risk.schema.FactorModelBundle
   quantplex.risk.schema.FactorRiskReport
   quantplex.risk.schema.ReturnUnit
   quantplex.risk.adapters.FlatFileAdapter
   quantplex.risk.adapters.PositionsAdapter
   quantplex.risk.adapters.FactorModelAdapter
```
