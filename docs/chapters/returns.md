(returns)=
# Returns

```python
import quantplex as qpx
```

(returns-status)=
## Status

quantplex 0.0.2 has no function that computes a return.

(returns-planned)=
## Planned for 0.1.0

:::{admonition} Planned for 0.1.0
:class: attention

Simple returns and log returns of a price series are planned, together with aggregation such as compounding by month. A price that is zero, negative, or not finite is planned to raise `ValueError`, as in {ref}`conventions-prices`. This page does not give a signature: there is no function to call.
:::

How a missing price becomes a return of −100% under pandas is measured in {ref}`sharpe-missing-data`.

(returns-api)=
## API

No returns function is implemented. The generated reference for the package that is installed today:

```{eval-rst}
.. autosummary::

   quantplex
   quantplex.__version__
```

{ref}`api-quantplex` is the module page. No returns function is a public name in this release.
