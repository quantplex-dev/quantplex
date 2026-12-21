"""Risk namespace.

``import quantplex.risk`` uses the standard library only. It does not import
NumPy, pandas, or the rest of the ``risk`` extra.

Book-core functions live in this module and are implemented in ``_basic``.
This release has none. Framework subpackages load on first access through
``__getattr__`` and raise ``RiskExtraError`` when the extra is missing.

The conventional import of the library is ``import quantplex as qpx``.
"""

from __future__ import annotations

from types import ModuleType as _ModuleType
from typing import TYPE_CHECKING as _TYPE_CHECKING
from typing import Any as _Any

from quantplex.risk import _basic, _optional
from quantplex.risk._lazy import LAZY_SUBPACKAGES as _LAZY_SUBPACKAGES
from quantplex.risk._lazy import load_subpackage as _load_subpackage
from quantplex.risk._optional import RiskExtraError as RiskExtraError

# The future import binds this name. Keep it out of ``dir``.
del annotations

if _TYPE_CHECKING:
    from quantplex.risk import adapters as adapters
    from quantplex.risk import derivatives as derivatives
    from quantplex.risk import exposure as exposure
    from quantplex.risk import policy as policy
    from quantplex.risk import schema as schema
    from quantplex.risk import stress as stress
    from quantplex.risk import tracking as tracking


def _export_book_core() -> list[str]:
    """Bind implemented book-core functions as attributes of this module."""
    exported: list[str] = []
    for name in _basic.BOOK_CORE_NAMES:
        value: _Any = getattr(_basic, name, None)
        if value is None:
            continue
        if not callable(value):
            raise TypeError(f"book-core name {name!r} must be a function")
        globals()[name] = value
        exported.append(name)
    return exported


_BOOK_EXPORTS = _export_book_core()
_overlap = set(_basic.BOOK_CORE_NAMES) & set(_LAZY_SUBPACKAGES)
if _overlap:
    joined = ", ".join(sorted(_overlap))
    raise RuntimeError(f"book-core names collide with framework subpackages: {joined}")

__all__ = [
    "RiskExtraError",
    "adapters",
    "derivatives",
    "exposure",
    "policy",
    "schema",
    "stress",
    "tracking",
]
if _BOOK_EXPORTS:
    __all__.extend(_BOOK_EXPORTS)  # pyright: ignore[reportUnsupportedDunderAll]


def __getattr__(name: str) -> _ModuleType:
    """Return the framework subpackage ``name``.

    A book-core function is bound at import, so this is not called for that
    name. The same name is never a function or a module.
    """
    module = _load_subpackage(name)
    globals()[name] = module
    return module


def __dir__() -> list[str]:
    """List public names that can be read without raising.

    Lazy subpackages stay in ``__all__``. They are omitted from ``dir`` when
    the ``risk`` extra cannot be imported, so ``help`` and ``inspect`` can
    read the module without loading those subpackages. Attribute access still
    raises ``RiskExtraError`` in that case.
    """
    names = set(__all__) | {name for name in globals() if name.startswith("__")}
    if not _optional.risk_extra_installed():
        names.difference_update(_LAZY_SUBPACKAGES)
    return sorted(names)
