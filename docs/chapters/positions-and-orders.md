(positions-and-orders)=
# Positions and orders

```python
import quantplex as qpx
```

(positions-and-orders-status)=
## Status

quantplex 0.0.2 has no position, order, pre-trade, or option-symbol function.

(positions-and-orders-planned)=
## Planned for 0.1.0

:::{admonition} Planned for 0.1.0
:class: attention

Valuing holdings, checking orders, enforcing a pre-trade limit, and reading or building an option symbol are planned. A holding with no price is planned to be an error rather than a value of zero. A limit that the caller must name is planned to be keyword-only ({ref}`conventions-keyword`). This page does not give a signature.
:::

(positions-and-orders-api)=
## API

None of those functions are implemented. The generated reference for the package that is installed today:

```{eval-rst}
.. autosummary::

   quantplex
   quantplex.__version__
```

{ref}`api-quantplex` is the module page. No position or order function is a public name in this release.
