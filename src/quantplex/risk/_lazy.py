"""Lazy loading of framework subpackages.

Subpackages are imported on attribute access. Their modules call
:func:`quantplex.risk._optional.require_risk_extra`, so a direct import raises
the same error when the extra is missing.
"""

from __future__ import annotations

import importlib
from types import ModuleType

import quantplex.risk._optional as _optional

# Framework code lives in these subpackages, not as flat names.
LAZY_SUBPACKAGES: tuple[str, ...] = (
    "adapters",
    "derivatives",
    "exposure",
    "policy",
    "schema",
    "stress",
    "tracking",
)


def load_subpackage(name: str) -> ModuleType:
    """Import ``quantplex.risk.<name>`` after checking the ``risk`` extra."""
    if name not in LAZY_SUBPACKAGES:
        raise AttributeError(f"module 'quantplex.risk' has no attribute {name!r}")
    _optional.require_risk_extra(f"quantplex.risk.{name}")
    return importlib.import_module(f"{__package__}.{name}")
