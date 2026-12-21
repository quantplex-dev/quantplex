"""Python for Professional Quants.

Conventional import::

    import quantplex as qpx

Release 0.0.2 is still a placeholder. It carries the package name, the version
number, and the :mod:`quantplex.risk` namespace. That namespace does not
calculate anything in this release. The library's calculations are published
from version 0.1.0.
"""

from __future__ import annotations

import importlib as _importlib
from types import ModuleType as _ModuleType
from typing import TYPE_CHECKING as _TYPE_CHECKING

# The future import binds this name. A fresh ``dir`` stays limited to __version__.
del annotations

__all__ = ["__version__"]

__version__ = "0.0.2"
"""Package version string."""

if _TYPE_CHECKING:
    from quantplex import dates as dates
    from quantplex import risk as risk


def __getattr__(name: str) -> _ModuleType:
    """Load ``quantplex.risk`` or ``quantplex.dates`` on first access.

    ``import quantplex`` itself does not import the risk namespace and does
    not import NumPy. ``quantplex.dates`` uses the standard library only.
    """
    if name in {"risk", "dates"}:
        module = _importlib.import_module(f"quantplex.{name}")
        globals()[name] = module
        return module
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
