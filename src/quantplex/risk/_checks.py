"""Validation shared by the book core and the risk framework.

These helpers use the standard library only, so the book core can call them
without the ``risk`` extra.

The book core stores a gap as ``None``. The framework stores a gap as NaN or
as a pandas missing value and selects behaviour with an explicit ``on_missing``
policy. This release accepts only the strict policy ``raise``.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Literal

_STRICT_ON_MISSING = "raise"


def check_on_missing(policy: object) -> Literal["raise"]:
    """Return ``policy`` when it is the strict framework policy.

    Parameters
    ----------
    policy :
        Missing-data policy. Only ``raise`` is accepted.

    Raises
    ------
    TypeError
        ``policy`` is not a string.
    ValueError
        ``policy`` is not ``raise``.
    """
    if not isinstance(policy, str):
        raise TypeError("on_missing must be a string")
    if policy != _STRICT_ON_MISSING:
        raise ValueError("on_missing must be 'raise'")
    return "raise"


def book_missing(value: object) -> bool:
    """Return whether ``value`` is a book-core gap.

    A gap is ``None``. A NaN float is not a book-core gap.
    """
    return value is None


def framework_missing(value: object) -> bool:
    """Return whether ``value`` is a framework gap.

    ``None``, a NaN float, and a pandas ``NA`` or ``NaT`` scalar count. Other
    values, including a non-NaN float, do not. This does not import pandas.
    """
    if value is None:
        return True
    if isinstance(value, float) and math.isnan(value):
        return True
    return type(value).__name__ in {"NAType", "NaTType"}


def book_number(value: object, *, label: str) -> float:
    """Return ``value`` as a finite float.

    A book-core return may be negative or zero. ``None``, a boolean, a
    non-numeric value, and a non-finite number are rejected.
    """
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{label} must be a real number")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{label} must be finite")
    return number


def positive_price(value: object, *, label: str = "price") -> float:
    """Return ``value`` as a finite price strictly greater than zero.

    Zero, a negative number, and a non-finite number raise ``ValueError``.
    ``None`` and a non-numeric value raise ``TypeError``.
    """
    number = book_number(value, label=label)
    if number <= 0.0:
        raise ValueError(f"{label} must be positive")
    return number


def book_series(values: Sequence[object], *, label: str = "values") -> list[float | None]:
    """Copy a book-core series of finite floats and ``None`` gaps.

    ``None`` is preserved. A boolean, a non-numeric entry, and a non-finite
    number are rejected. Strings are not treated as sequences of characters.
    """
    if isinstance(values, (str, bytes)):
        raise TypeError(f"{label} must be a sequence of floats or None")
    copied: list[float | None] = []
    for index, value in enumerate(values):
        item = f"{label}[{index}]"
        if book_missing(value):
            copied.append(None)
            continue
        copied.append(book_number(value, label=item))
    return copied
