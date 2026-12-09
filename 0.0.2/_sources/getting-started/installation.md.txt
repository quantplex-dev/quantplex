(installation)=
# Installation

```{doctest}
>>> import quantplex as qpx
>>> qpx.__version__
'0.0.2'
>>> [name for name in dir(qpx) if not name.startswith("_")]
[]
```

(installation-package)=
## Package

```bash
pip install quantplex
```

QuantPlex requires Python 3.11 or later. The package declares no runtime dependencies. pandas and NumPy are not required to import it.

```python
import quantplex as qpx

qpx.__version__
```

(installation-docs)=
## Building these pages

The `docs` extra installs Sphinx and the libraries the pitfall example measures. It is not needed to use the package.

```bash
pip install -e ".[docs]"
sphinx-build -W docs docs/_build/html
sphinx-build -W -b doctest docs docs/_build/doctest
```

(installation-status)=
## This release

0.0.2 is a placeholder. The only public name is `qpx.__version__`. The conventional import above is the form these pages and the test suite use. See {ref}`conventions` for rules that are planned and not yet code, and {ref}`api` for what autodoc generates from the package.
