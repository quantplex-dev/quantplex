"""Detect the optional ``risk`` extra.

Importing :mod:`quantplex.risk` does not import NumPy or any other optional
dependency. Framework subpackages call :func:`require_risk_extra` before they
load.
"""

from __future__ import annotations

import importlib.util

# Distribution name on the extra, then the module a caller imports.
_RISK_MODULES: tuple[tuple[str, str], ...] = (
    ("numpy", "numpy"),
    ("pandas", "pandas"),
    ("scipy", "scipy"),
    ("pyyaml", "yaml"),
    ("arch", "arch"),
    ("statsmodels", "statsmodels"),
)


class RiskExtraError(ImportError):
    """A framework feature was used without the ``risk`` extra."""


def require_risk_extra(feature: str) -> None:
    """Raise :class:`RiskExtraError` when ``quantplex[risk]`` is not installed.

    ``feature`` is the public name that was requested, such as
    ``quantplex.risk.schema``. The core install stays dependency-free; this
    function does not add a dependency of :mod:`quantplex`.
    """
    missing = [distribution for distribution, module in _RISK_MODULES if not _installed(module)]
    if not missing:
        return
    joined = ", ".join(missing)
    raise RiskExtraError(
        f"{feature} requires the optional 'risk' extra, which is not installed "
        f'(missing: {joined}). Install it with: pip install "quantplex[risk]". '
        "pip install quantplex stays free of runtime dependencies."
    )


def risk_extra_installed() -> bool:
    """Return whether every direct module of the ``risk`` extra imports."""
    return all(_installed(module) for _, module in _RISK_MODULES)


def _installed(module: str) -> bool:
    try:
        return importlib.util.find_spec(module) is not None
    except (ImportError, ValueError):
        return False
