"""Year fractions use an explicit day count and never read the clock."""

from __future__ import annotations

from datetime import date

import pytest

from quantplex.dates import year_fraction


def test_act_365_one_year() -> None:
    tenor = year_fraction(
        date(2026, 1, 15),
        date(2027, 1, 15),
        day_count="ACT/365",
        calendar=None,
    )
    assert tenor == 1.0


def test_act_365_short_window() -> None:
    tenor = year_fraction(
        date(2026, 1, 15),
        date(2026, 7, 16),
        day_count="ACT/365F",
        calendar=None,
    )
    assert tenor == 182 / 365


def test_day_count_is_required() -> None:
    with pytest.raises(TypeError):
        year_fraction(date(2026, 1, 15), date(2027, 1, 15), calendar=None)  # type: ignore[call-arg]


def test_calendar_is_required() -> None:
    with pytest.raises(TypeError):
        year_fraction(date(2026, 1, 15), date(2027, 1, 15), day_count="ACT/365")  # type: ignore[call-arg]


def test_bus_252_requires_weekend_calendar() -> None:
    with pytest.raises(ValueError, match="BUS/252"):
        year_fraction(
            date(2026, 1, 15),
            date(2026, 1, 22),
            day_count="BUS/252",
            calendar=None,
        )
    tenor = year_fraction(
        date(2026, 1, 15),
        date(2026, 1, 22),
        day_count="BUS/252",
        calendar="WEEKEND",
    )
    assert tenor == 5 / 252


def test_act_360_and_act_365_25() -> None:
    start = date(2026, 1, 15)
    end = date(2027, 1, 15)
    assert year_fraction(start, end, day_count="ACT/360", calendar=None) == 365 / 360
    assert year_fraction(start, end, day_count="ACT/365.25", calendar=None) == 365 / 365.25


def test_thirty_360_bond_basis_and_act_act() -> None:
    assert (
        year_fraction(
            date(2026, 1, 15),
            date(2026, 7, 15),
            day_count="30/360",
            calendar=None,
        )
        == 180 / 360
    )
    assert (
        year_fraction(
            date(2026, 1, 31),
            date(2026, 3, 31),
            day_count="30/360",
            calendar=None,
        )
        == 60 / 360
    )
    assert (
        year_fraction(
            date(2026, 1, 15),
            date(2027, 1, 15),
            day_count="ACT/ACT",
            calendar=None,
        )
        == 1.0
    )
