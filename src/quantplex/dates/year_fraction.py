"""Year fractions with an explicit day-count basis.

``day_count`` is keyword-only and has no default. ``calendar`` is
keyword-only and has no default. Pass ``calendar=None`` when the day count
does not use a calendar. ``BUS/252`` requires a calendar name.
"""

from __future__ import annotations

from datetime import date, datetime

DAY_COUNTS: tuple[str, ...] = (
    "ACT/365",
    "ACT/365F",
    "ACT/365.25",
    "ACT/360",
    "30/360",
    "ACT/ACT",
    "BUS/252",
)

_CALENDARS = frozenset({"WEEKEND"})
_ACT_COUNTS = frozenset({"ACT/365", "ACT/365F", "ACT/365.25", "ACT/360", "30/360", "ACT/ACT"})


def year_fraction(
    start: date | datetime,
    end: date | datetime,
    *,
    day_count: str,
    calendar: str | None,
) -> float:
    """Return the year fraction from ``start`` to ``end``.

    Parameters
    ----------
    start :
        Start date. A timezone-naive or timezone-aware ``datetime`` uses its
        calendar date. The clock is never read.
    end :
        End date.
    day_count :
        Day-count basis. One of :data:`DAY_COUNTS`. ``30/360`` is 30/360
        Bond Basis.
    calendar :
        Calendar name, or ``None`` when the day count does not use a
        calendar. ``BUS/252`` requires ``\"WEEKEND\"``, which treats Saturday
        and Sunday as non-business days.

    Returns
    -------
    float
        Year fraction. Equal dates return ``0.0``. ``end`` before ``start``
        returns a negative fraction.
    """
    start_date = _as_date(start, label="start")
    end_date = _as_date(end, label="end")
    basis = _day_count(day_count)
    calendar_name = _calendar(calendar, day_count=basis)
    if basis in {"ACT/365", "ACT/365F"}:
        _reject_calendar(calendar_name, day_count=basis)
        return (end_date - start_date).days / 365.0
    if basis == "ACT/365.25":
        _reject_calendar(calendar_name, day_count=basis)
        return (end_date - start_date).days / 365.25
    if basis == "ACT/360":
        _reject_calendar(calendar_name, day_count=basis)
        return (end_date - start_date).days / 360.0
    if basis == "30/360":
        _reject_calendar(calendar_name, day_count=basis)
        return _thirty_360(start_date, end_date) / 360.0
    if basis == "ACT/ACT":
        _reject_calendar(calendar_name, day_count=basis)
        return _act_act_isda(start_date, end_date)
    if basis == "BUS/252":
        if calendar_name is None:
            raise ValueError("BUS/252 requires calendar='WEEKEND'")
        return _business_days(start_date, end_date) / 252.0
    raise ValueError(f"unknown day_count {day_count!r}")


def _as_date(value: object, *, label: str) -> date:
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    raise TypeError(f"{label} must be a datetime.date or datetime.datetime")


def _day_count(value: object) -> str:
    if not isinstance(value, str) or not value:
        raise TypeError("day_count must be a non-empty string")
    if value not in DAY_COUNTS:
        known = ", ".join(DAY_COUNTS)
        raise ValueError(f"day_count must be one of {known}, got {value!r}")
    return value


def _calendar(value: object, *, day_count: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or not value:
        raise TypeError("calendar must be a calendar name or None")
    if value not in _CALENDARS:
        known = ", ".join(sorted(_CALENDARS))
        raise ValueError(f"calendar must be one of {known} or None, got {value!r}")
    if day_count in _ACT_COUNTS:
        raise ValueError(f"day_count {day_count!r} does not use a calendar; pass calendar=None")
    return value


def _reject_calendar(calendar: str | None, *, day_count: str) -> None:
    if calendar is not None:
        raise ValueError(f"day_count {day_count!r} does not use a calendar; pass calendar=None")


def _thirty_360(start: date, end: date) -> int:
    """Return the 30/360 Bond Basis day count from ``start`` to ``end``."""
    y1, m1, d1 = start.year, start.month, start.day
    y2, m2, d2 = end.year, end.month, end.day
    if d1 == 31:
        d1 = 30
    if d2 == 31 and d1 >= 30:
        d2 = 30
    return 360 * (y2 - y1) + 30 * (m2 - m1) + (d2 - d1)


def _act_act_isda(start: date, end: date) -> float:
    """Return the ISDA Actual/Actual year fraction."""
    if start == end:
        return 0.0
    sign = 1.0
    first, last = start, end
    if last < first:
        first, last = last, first
        sign = -1.0
    if first.year == last.year:
        return sign * (last - first).days / _days_in_year(first.year)
    total = (date(first.year + 1, 1, 1) - first).days / _days_in_year(first.year)
    total += float(max(last.year - first.year - 1, 0))
    total += (last - date(last.year, 1, 1)).days / _days_in_year(last.year)
    return sign * total


def _days_in_year(year: int) -> float:
    leap = year % 4 == 0 and (year % 100 != 0 or year % 400 == 0)
    return 366.0 if leap else 365.0


def _business_days(start: date, end: date) -> int:
    sign = 1
    first, last = start, end
    if last < first:
        first, last = last, first
        sign = -1
    days = 0
    cursor = first
    while cursor < last:
        if cursor.weekday() < 5:
            days += 1
        cursor = date.fromordinal(cursor.toordinal() + 1)
    return sign * days
