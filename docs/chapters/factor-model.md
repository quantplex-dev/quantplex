(factor-model)=
# Factor-model bundle

```python
import quantplex as qpx
```

(factor-model-status)=
## Status

`quantplex.risk.schema` holds a frozen `FactorModelBundle`: exposures, factor returns, factor covariance, and specific risk. Importing that subpackage requires the `risk` extra. `import quantplex` and `import quantplex.risk` stay dependency-free.

Each table column declares a unit. The bundle declares its return unit (`decimal` or `percent`) and the annualisation factor of the covariance. A conversion is an explicit method. A mismatch raises. `total_risk` and `decompose` report variance and volatility. They do not choose holdings.

`quantplex.risk.adapters` freezes the positions and factor-model protocols and a vendor-neutral `FlatFileAdapter` that reads CSV files. Other feeds stay undefined until a module needs them.

(percent-vs-decimal-units)=
## Pitfall: percent and decimal units

A decimal volatility of 0.20 is 20 percent. Squaring 20 as though it were a decimal volatility produces a specific variance of 400 instead of a specific variance of 0.04. Variance is then wrong by 10,000, and volatility is wrong by 100. The figures on this page come from `examples/pitfalls/percent_vs_decimal_units.py`. The test suite runs that script.

The one-asset fixture uses weight 1, factor exposure 1, factor variance 0.04, and specific volatility 0.20, all in decimal units. Total variance is 0.08.

If the same specific risk is written as 20 and squared without converting the factor variance, the mixed variance is 400.04. `quantplex.risk` does not convert in silence. Asking a decimal bundle for a percent report raises `ReturnUnitError`: `return unit must be decimal, got percent`.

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
```

(factor-model-adapters)=
## Flat files

`FlatFileAdapter` reads `positions.csv`, `exposures.csv`, `factor_returns.csv`, `factor_covariance.csv`, `specific_risk.csv`, and `factor_model.json`. That layout is this package's own design. Field names follow the table contracts. The adapter does not ship vendor files.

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
