(conventions)=
# Conventions

```python
import quantplex as qpx
```

(conventions-status)=
## Status

quantplex 0.0.2 implements none of the rules on this page. There is no function to apply them to. They are written down so the first working release has one place to point at, and so other pages can link here instead of repeating them.

(conventions-inputs)=
## Inputs

:::{admonition} Planned for 0.1.0
:class: attention

Prices and returns are planned to be ordinary Python lists of numbers. pandas and NumPy are not planned as dependencies of the library. These pages use them only to show naive results.
:::

(conventions-nan)=
## NaN and gaps

:::{admonition} Planned for 0.1.0
:class: attention

Missing data is planned to stay missing. An empty field becomes `None`, not zero. Nothing is filled in silence. A gap is not a return of zero and not a return of −100%.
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
