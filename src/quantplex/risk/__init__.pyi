"""Type stub for :mod:`quantplex.risk`.

Lazy subpackages are attributes here so checkers see them without importing
the ``risk`` extra. Book-core functions are not listed: this release does not
define them.
"""

from __future__ import annotations

from types import ModuleType

from quantplex.risk._optional import RiskExtraError as RiskExtraError

adapters: ModuleType
derivatives: ModuleType
exposure: ModuleType
policy: ModuleType
schema: ModuleType
stress: ModuleType
tracking: ModuleType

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
