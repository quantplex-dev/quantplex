"""Shared validators for the book core and the risk framework."""

from __future__ import annotations

import math

import pytest

from quantplex.risk._checks import (
    book_missing,
    book_number,
    book_series,
    check_on_missing,
    framework_missing,
    positive_price,
)


def test_book_gap_is_none_and_not_nan() -> None:
    assert book_missing(None)
    assert not book_missing(0.0)
    assert not book_missing(float("nan"))
    assert not book_missing(1.0)


def test_framework_gap_includes_nan_and_pandas_missing_scalars() -> None:
    assert framework_missing(None)
    assert framework_missing(float("nan"))
    assert not framework_missing(0.0)
    assert not framework_missing(1)

    class NAType:
        pass

    class NaTType:
        pass

    assert framework_missing(NAType())
    assert framework_missing(NaTType())
    assert not framework_missing(object())


def test_on_missing_accepts_only_raise() -> None:
    assert check_on_missing("raise") == "raise"
    with pytest.raises(ValueError, match="on_missing must be 'raise'"):
        check_on_missing("skip")
    with pytest.raises(TypeError, match="on_missing must be a string"):
        check_on_missing(None)


def test_book_number_rejects_missing_bools_and_non_finite() -> None:
    assert book_number(1, label="return") == 1.0
    assert book_number(-0.2, label="return") == -0.2
    assert book_number(0, label="return") == 0.0
    with pytest.raises(TypeError, match="return must be a real number"):
        book_number(None, label="return")
    with pytest.raises(TypeError, match="return must be a real number"):
        book_number(True, label="return")
    with pytest.raises(ValueError, match="return must be finite"):
        book_number(math.nan, label="return")
    with pytest.raises(ValueError, match="return must be finite"):
        book_number(math.inf, label="return")


def test_positive_price_rejects_zero_and_negative() -> None:
    assert positive_price(10) == 10.0
    with pytest.raises(ValueError, match="price must be positive"):
        positive_price(0)
    with pytest.raises(ValueError, match="price must be positive"):
        positive_price(-1)
    with pytest.raises(TypeError, match="price must be a real number"):
        positive_price(None)


def test_book_series_preserves_none_and_rejects_a_string() -> None:
    assert book_series([1, None, 2.5]) == [1.0, None, 2.5]
    with pytest.raises(TypeError, match="values must be a sequence"):
        book_series("10")
    with pytest.raises(ValueError, match=r"values\[1\] must be finite"):
        book_series([1.0, math.nan])
