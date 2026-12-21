"""Detect the optional ``risk`` extra.

Importing :mod:`quantplex.risk` does not import NumPy or any other optional
dependency, and it does not call the checks below.

A framework subpackage calls :func:`require_risk_extra` before it loads.
``find_spec`` decides that a module is absent without importing it. When a
spec exists, the module is imported so a broken install is not treated as
present. That import happens only while a subpackage is loading, not during
``import quantplex.risk``.
"""

from __future__ import annotations

import importlib
import importlib.util

# Distribution name on the extra, then the module a caller imports.
_RISK_MODULES: tuple[tuple[str, str], ...] = (
    ("numpy", "numpy"),
    ("pandas", "pandas"),
    ("scipy", "scipy"),
    ("pyyaml", "yaml"),
    ("jsonschema", "jsonschema"),
    ("arch", "arch"),
    ("statsmodels", "statsmodels"),
)


class RiskExtraError(ImportError):
    """A framework feature was used without a working ``risk`` extra."""


def require_risk_extra(feature: str) -> None:
    """Raise :class:`RiskExtraError` when ``quantplex[risk]`` cannot be imported.

    ``feature`` is the public name that was requested, such as
    ``quantplex.risk.schema``. The core install stays dependency-free; this
    function does not add a dependency of :mod:`quantplex`.
    """
    missing: list[str] = []
    broken: list[str] = []
    for distribution, module in _RISK_MODULES:
        status = _status(module)
        if status == "missing":
            missing.append(distribution)
        elif status == "broken":
            broken.append(distribution)
    if not missing and not broken:
        return
    parts: list[str] = []
    if missing:
        parts.append("missing: " + ", ".join(missing))
    if broken:
        parts.append("failed to import: " + ", ".join(broken))
    detail = "; ".join(parts)
    raise RiskExtraError(
        f"{feature} requires the optional 'risk' extra, which is not usable "
        f'({detail}). Install it with: pip install "quantplex[risk]". '
        "pip install quantplex stays free of runtime dependencies."
    )


def risk_extra_installed() -> bool:
    """Return whether every direct module of the ``risk`` extra imports."""
    return all(_status(module) == "ok" for _, module in _RISK_MODULES)


def _status(module: str) -> str:
    """Return ``ok``, ``missing``, or ``broken`` for one optional module.

    A missing spec is reported without importing the module. A spec that
    exists is imported, because a broken install can still have a spec.
    """
    try:
        spec = importlib.util.find_spec(module)
    except (ImportError, ValueError):
        return "missing"
    if spec is None:
        return "missing"
    try:
        importlib.import_module(module)
    except Exception:
        # A present but unloadable dependency is not a usable extra.
        # ImportError covers a missing transitive module. Other failures
        # (a broken extension, for example) are treated the same way.
        return "broken"
    return "ok"
