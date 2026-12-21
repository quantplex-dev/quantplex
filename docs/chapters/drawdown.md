(drawdown)=
# Drawdown

```python
import quantplex as qpx
```

(drawdown-status)=
## Status

quantplex 0.0.2 has no book-core drawdown function. Policy monitoring in `quantplex.risk.policy` reports the signed drawdown `(nav - hwm) / hwm` from a NAV history. That monitoring path is not a book-core `max_drawdown` function.

(drawdown-planned)=
## Planned for 0.1.0

:::{admonition} Planned for 0.1.0
:class: attention

A drawdown is planned to be the decline from a peak that has already happened, together with when that peak and the later trough occurred. A price that is zero, negative, or not finite is planned to raise `ValueError` ({ref}`conventions-prices`). This page does not give a signature.
:::

(drawdown-api)=
## API

No drawdown function is implemented. The generated reference for the package that is installed today:

```{eval-rst}
.. autosummary::

   quantplex
   quantplex.__version__
```

{ref}`api-quantplex` is the module page. No drawdown function is a public name in this release.
