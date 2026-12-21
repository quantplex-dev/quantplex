(conventions)=
# Conventions

```python
import quantplex as qpx
```

(conventions-status)=
## Status

quantplex 0.0.2 does not apply the calculation rules on this page. There is no function to apply them to. They are written down so the first working release has one place to point at, and so other pages can link here instead of repeating them.

`import quantplex.risk` loads a namespace and does not import NumPy. Framework subpackages load on access. They do not calculate anything in this release.

(conventions-layers)=
## Two layers

:::{admonition} Planned for 0.1.0 and 0.2.0
:class: attention

QuantPlex has two layers.

The book core uses plain Python lists and floats. A missing observation is `None`. It has no runtime dependencies. `pip install quantplex` stays dependency-free.

The risk framework uses pandas tables. Missing data follows an explicit `on_missing` policy. A gap is NaN or pandas `NA`, not `None`. The framework requires the `risk` extra: `pip install "quantplex[risk]"`. That extra's direct dependencies are NumPy, pandas, SciPy, PyYAML, arch, and statsmodels.

Framework types live in their subpackages. A drawdown-limit type is planned for `quantplex.risk.policy`, not as a flat name on `quantplex.risk`. The flat names reserved for the book core on `quantplex.risk` are `annualised_vol`, `downside_deviation`, `rolling_vol`, `sharpe_ratio`, `max_drawdown`, `recovery_date`, `longest_losing_streak`, and `tail_quantile`. `simple_returns` and `log_returns` belong to `quantplex.returns`, not `quantplex.risk`. Those functions are not in this release. This page does not give their signatures.

The conventional import is `import quantplex as qpx`.
:::

(conventions-inputs)=
## Inputs

:::{admonition} Planned for 0.1.0
:class: attention

Book-core prices and returns are planned to be ordinary Python lists of numbers. The book core is not planned to depend on pandas or NumPy. The risk framework is a separate layer and requires the `risk` extra ({ref}`conventions-layers`). These pages use pandas and NumPy only to show naive results.
:::

(conventions-nan)=
## NaN and gaps

:::{admonition} Planned for 0.1.0 and 0.2.0
:class: attention

Missing data is planned to stay missing. Nothing is filled in silence. A gap is not a return of zero and not a return of −100%.

In the book core, an empty field becomes `None`. In the risk framework, a gap stays NaN or pandas `NA`, and the caller passes an explicit `on_missing` policy ({ref}`conventions-layers`). This page does not give a signature for that policy.
:::

The effect of filling or skipping a gap, measured with pandas and NumPy, is {ref}`sharpe-missing-data`.

(conventions-keyword)=
## Keyword-only assumptions

:::{admonition} Planned for 0.1.0
:class: attention

A parameter that states an assumption about the market or about a risk policy is planned to be keyword-only and to have no default. That includes a risk-free rate, the number of periods in a year, a day-count basis, a quantile level, and a tolerance. Leaving one out is planned to raise `TypeError` before the function body runs. A switch that only selects a stricter or a looser presentation may have a default, and the planned default is the strict choice.
:::

(conventions-prices)=
## Bad prices

:::{admonition} Planned for 0.1.0
:class: attention

A price that is zero, negative, or not finite is planned to be rejected with `ValueError` by the first function that receives it. The package does not do this today: it has no price function.
:::
