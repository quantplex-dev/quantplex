# Quantplex

**Quantplex** is a Python library for quantitative finance: a small, strict layer of conventions and checks, developed together with the book *Quantplex: Python for Professional Quants*. Its conventional import alias is `qpx`.

```bash
pip install quantplex
```

```python
import quantplex as qpx

print(qpx.__version__)
```

## Status

This is an early placeholder release, published while the library is prepared for its first public version. It contains the package, its version number, and the `quantplex.risk` namespace. Importing that namespace does not require NumPy. It does not calculate anything yet. Do not build on it yet.

The first working release will cover the topics of the book's opening chapters: returns, volatility, drawdown, the Sharpe ratio, positions, orders, pre-trade checks, option symbols and calendars.

## Links

- Project and book: <https://quantplex.org>
- Documentation: <https://docs.quantplex.org> (source in `docs/`)
- Source: <https://github.com/quantplex-dev/quantplex>

## Licence

Apache License 2.0. The name Quantplex and the project's artwork are not licensed for reuse. The book's text and figures are under a different licence, CC BY-NC-ND 4.0, and are not part of this package.

## A note on the alias `qpx`

Here `qpx` is only the conventional import alias of `quantplex`. This project is not related to the `qpx` package on PyPI, a toolkit for quantitative proteomics data.
