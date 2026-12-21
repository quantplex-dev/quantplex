(volatility)=
# Volatility

```python
import quantplex as qpx
```

(volatility-status)=
## Status

quantplex 0.0.2 has no volatility function.

(volatility-planned)=
## Planned for 0.1.0

:::{admonition} Planned for 0.1.0
:class: attention

Annualised volatility of log returns is planned. The standard deviation is planned to be the sample estimator, divisor ``n − 1``, and the number of periods in a year is planned to be an explicit keyword argument with no default ({ref}`conventions-keyword`). This page does not give a signature.
:::

pandas and NumPy do not use the same divisor unless NumPy is asked to. That disagreement is asserted on the return series in {ref}`sharpe-missing-data`, not by a QuantPlex function.

(volatility-api)=
## API

No volatility function is implemented. The generated reference for the package that is installed today:

```{eval-rst}
.. autosummary::

   quantplex
   quantplex.__version__
```

{ref}`api-quantplex` is the module page. No volatility function is a public name in this release.
