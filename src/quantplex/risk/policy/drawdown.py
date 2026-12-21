"""High-water mark, signed drawdown, and tiered drawdown-limit evaluation.

The high-water mark (HWM) at ``as_of`` is the cumulative peak of the
NAV/equity curve from the first history date through ``as_of``. An
optional ``initial_hwm`` seeds that peak with a value observed before the
window.

Current drawdown uses the signed convention

    drawdown = (nav - hwm) / hwm

The value is ``0.0`` at a peak and negative below the peak. The recorded
unit is :attr:`~quantplex.risk.schema.tables.Unit.DECIMAL_RETURN`.

Policy drawdown limits are stored as positive magnitudes, matching the
R5 textbook schema (``metric: drawdown``, ``unit: decimal``). A tier is
reached when the decline from the peak, ``-drawdown``, is greater than
or equal to the limit. Boundary equality counts as reaching the tier.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import pandas as pd

from quantplex.risk.policy._support import (
    DRAWDOWN_METRICS,
    as_of_date,
    canonical_nav_history,
    history_dates,
    limits_for,
    ratio_limit,
    require_finite_positive,
    require_policy,
)
from quantplex.risk.policy.errors import PolicyMonitorError
from quantplex.risk.schema.policy import Policy, PolicyLimit
from quantplex.risk.schema.tables import Unit

DRAWDOWN_UNIT = Unit.DECIMAL_RETURN
DRAWDOWN_CONVENTION = "(nav - hwm) / hwm"


@dataclass(frozen=True)
class DrawdownSnapshot:
    """Drawdown state at one ``as_of`` date.

    ``drawdown`` is ``(nav - hwm) / hwm`` and uses :data:`DRAWDOWN_UNIT`.
    ``decline`` is the non-negative magnitude ``-drawdown``. ``active_tier``
    is ``0`` when no drawdown tier has been reached.
    """

    as_of: date
    nav: float
    hwm: float
    drawdown: float
    decline: float
    unit: Unit
    active_tier: int
    reached_limits: tuple[str, ...]


def high_water_mark(
    history: pd.DataFrame,
    *,
    as_of: object,
    initial_hwm: float | None = None,
) -> float:
    """Return the high-water mark of ``history`` through ``as_of``.

    Parameters
    ----------
    history :
        NAV history with a ``nav`` column.
    as_of :
        Evaluation date or timezone-aware timestamp. Required.
    initial_hwm :
        Optional peak observed before the history window. Must be positive
        and finite when supplied.
    """
    window = canonical_nav_history(history, as_of=as_of)
    return _hwm_from_window(window, initial_hwm=initial_hwm)


def current_drawdown(
    history: pd.DataFrame,
    *,
    as_of: object,
    initial_hwm: float | None = None,
) -> float:
    """Return signed drawdown ``(nav - hwm) / hwm`` at ``as_of``.

    The unit is :data:`DRAWDOWN_UNIT`. The value is ``0.0`` at the peak
    and negative when NAV is below the high-water mark.
    """
    window = canonical_nav_history(history, as_of=as_of)
    nav = float(window["nav"].iloc[-1])
    hwm = _hwm_from_window(window, initial_hwm=initial_hwm)
    return (nav - hwm) / hwm


def drawdown_path(
    history: pd.DataFrame,
    *,
    as_of: object,
    initial_hwm: float | None = None,
) -> pd.DataFrame:
    """Return NAV, HWM, signed drawdown, and decline for each date through ``as_of``."""
    window = canonical_nav_history(history, as_of=as_of)
    seed = (
        None if initial_hwm is None else require_finite_positive(initial_hwm, label="initial_hwm")
    )
    peak = seed
    rows: list[dict[str, float | date]] = []
    dates = history_dates(window)
    for stamp, nav in zip(dates, window["nav"].tolist(), strict=True):
        value = float(nav)
        peak = value if peak is None else max(peak, value)
        drawdown = (value - peak) / peak
        rows.append(
            {
                "date": stamp,
                "nav": value,
                "hwm": peak,
                "drawdown": drawdown,
                "decline": -drawdown,
            }
        )
    frame = pd.DataFrame(rows)
    frame = frame.set_index("date")
    frame.index.name = "date"
    return frame


def evaluate_drawdown_tiers(
    history: pd.DataFrame,
    policy: Policy,
    *,
    as_of: object,
    initial_hwm: float | None = None,
) -> DrawdownSnapshot:
    """Evaluate the active drawdown tier against the validated policy."""
    checked = require_policy(policy)
    path = drawdown_path(history, as_of=as_of, initial_hwm=initial_hwm)
    last = path.iloc[-1]
    decline = float(last["decline"])
    reached: list[str] = []
    active_tier = 0
    for limit in _drawdown_limits(checked):
        threshold = _positive_ratio(limit)
        if decline >= threshold:
            reached.append(limit.name)
            tier = 1 if limit.tier is None else int(limit.tier)
            if tier > active_tier:
                active_tier = tier
    return DrawdownSnapshot(
        as_of=path.index[-1] if isinstance(path.index[-1], date) else as_of_date(as_of),
        nav=float(last["nav"]),
        hwm=float(last["hwm"]),
        drawdown=float(last["drawdown"]),
        decline=decline,
        unit=DRAWDOWN_UNIT,
        active_tier=active_tier,
        reached_limits=tuple(reached),
    )


def drawdown_limit_rows(policy: Policy, snapshot: DrawdownSnapshot) -> list[dict[str, object]]:
    """Return one monitoring row per drawdown limit."""
    rows: list[dict[str, object]] = []
    for limit in _drawdown_limits(policy):
        threshold = _positive_ratio(limit)
        breached = snapshot.decline >= threshold
        rows.append(
            {
                "limit_name": limit.name,
                "metric": limit.metric,
                "subject": "",
                "observed": snapshot.drawdown,
                "threshold": -threshold,
                "decline": snapshot.decline,
                "limit_value": float(limit.value),
                "limit_unit": limit.unit,
                "tier": 0 if limit.tier is None else int(limit.tier),
                "direction": "upper" if limit.direction is None else limit.direction,
                "breached": breached,
            }
        )
    return rows


def _hwm_from_window(window: pd.DataFrame, *, initial_hwm: float | None) -> float:
    peak = float(window["nav"].max())
    if initial_hwm is None:
        return peak
    seed = require_finite_positive(initial_hwm, label="initial_hwm")
    return max(seed, peak)


def _drawdown_limits(policy: Policy) -> tuple[PolicyLimit, ...]:
    limits = limits_for(policy, DRAWDOWN_METRICS)
    for limit in limits:
        _positive_ratio(limit)
        if limit.direction not in {None, "upper", "abs"}:
            raise PolicyMonitorError(
                f"limit {limit.name!r}: drawdown direction must be 'upper' or 'abs'"
            )
    return limits


def _positive_ratio(limit: PolicyLimit) -> float:
    threshold = ratio_limit(limit)
    if threshold <= 0.0:
        raise PolicyMonitorError(f"limit {limit.name!r}: drawdown limit must be positive")
    return threshold
