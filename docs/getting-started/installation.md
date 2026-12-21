(installation)=
# Installation

```{doctest}
>>> import quantplex as qpx
>>> qpx.__version__
'0.0.2'
>>> [name for name in dir(qpx) if not name.startswith("_")]
[]
>>> import quantplex.risk as risk
>>> risk.__name__
'quantplex.risk'
```

(installation-package)=
## Package

```bash
pip install quantplex
```

QuantPlex requires Python 3.11 or later. The package declares no runtime dependencies. pandas and NumPy are not required to import it, or to import `quantplex.risk`.

The read-only risk framework is the `risk` extra. Table contracts and the factor-model bundle live in `quantplex.risk.schema` and require that extra ({ref}`conventions-schema`). Flat-file adapters live in `quantplex.risk.adapters`. Declarative YAML limits live in `quantplex.risk.policy`. Gross, net, and beta exposure and ETF look-through live in `quantplex.risk.exposure`. Tracking and stress calculations are not in this release ({ref}`conventions-layers`).

```bash
pip install "quantplex[risk]"
```

```python
import quantplex as qpx

qpx.__version__
```

(installation-docs)=
## Building these pages

The `docs` extra installs Sphinx and the libraries the pitfall example measures. It is not needed to use the package.

```bash
pip install -e ".[docs,risk]"
sphinx-build -W docs docs/_build/html
sphinx-build -W -b doctest docs docs/_build/doctest
```

The `risk` extra is installed for the build so Sphinx can import the lazy risk subpackages. It is not a dependency of `pip install quantplex`.

(installation-status)=
## This release

0.0.2 is a placeholder. A fresh `import quantplex as qpx` lists no public names in `dir` until `qpx.risk` is used. The namespace imports, and it has no book-core calculation functions. Schema contracts are documented in {ref}`conventions-schema`. The conventional import above is the form these pages and the test suite use. See {ref}`conventions` for rules that are planned and not yet code, and {ref}`api` for what autodoc generates from the package.
