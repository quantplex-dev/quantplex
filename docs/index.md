(quantplex-docs)=
# QuantPlex

```python
import quantplex as qpx
```

QuantPlex is a Python library for quantitative finance. The distribution and the import name are `quantplex`. The conventional import, used throughout these pages, is `import quantplex as qpx`.

Release 0.0.2 publishes the package, `qpx.__version__`, and the `quantplex.risk` namespace. That namespace does not calculate book-core risk measures in this release. `quantplex.risk.schema` defines table contracts. `quantplex.risk.stress` measures ex-ante VaR and expected shortfall by filtered historical simulation and backtests VaR forecasts with Kupiec and Christoffersen tests. Chapters below describe work planned for 0.1.0. A number on these pages is either a QuantPlex stress result or a pandas or NumPy result from an example that the test suite runs, and the page says which.

The library is developed with the book *Quantplex: Python for Professional Quants*. Install it with `pip install quantplex`. It requires Python 3.11 or later and declares no runtime dependencies.

```{toctree}
:maxdepth: 2
:caption: Guide

getting-started/installation
conventions
changelog
```

```{toctree}
:maxdepth: 2
:caption: Chapters

chapters/returns
chapters/volatility
chapters/drawdown
chapters/risk-adjusted-performance
chapters/positions-and-orders
chapters/calendars
chapters/stress
```

```{toctree}
:maxdepth: 2
:caption: Reference

api/index
```
