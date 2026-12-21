"""Deterministic re-entry status from drawdown tiers and R5 recovery rules.

The state machine uses these statuses:

* ``active`` — no drawdown tier is in force and no halt is outstanding.
* ``restricted`` — the soft drawdown tier is reached and no halt is outstanding.
* ``halted`` — a hard drawdown tier or a stop-loss has fired, on the halt date.
* ``cooldown`` — a halt has fired and cooldown or recovery is still incomplete.
* ``eligible_for_reentry`` — cooldown has elapsed, the book is no longer in a
  hard breach, and drawdown has recovered through the hysteresis band, but
  the book is not yet fully back inside the soft tier.

Re-entry rules come from R5 limits:

* ``metric: reentry_cooldown``, ``unit: days`` — calendar days after the
  halt date before re-entry can be considered.
* ``metric: reentry_recovery``, ratio unit — decline must be less than or
  equal to this magnitude. The recovery band is tighter than the halt
  trigger, which is the hysteresis that prevents whipsaw.

Fixed ``stop_loss`` alerts are evaluated against ``reference_nav``. They
are not treated as high-water-mark drawdown tiers. Trailing stops and
drawdown tiers use the high-water mark.

When cooldown and recovery limits are absent, status follows the current
drawdown tier with no cooldown. That naive rule is the one the re-entry
pitfall example compares against.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import pandas as pd

from quantplex.risk.policy._support import (
    REENTRY_METRICS,
    canonical_nav_history,
    days_limit,
    history_dates,
    limits_for,
    positive_ratio,
    ratio_limit,
    require_policy,
)
from quantplex.risk.policy.drawdown import drawdown_path
from quantplex.risk.policy.errors import PolicyMonitorError
from quantplex.risk.policy.stops import evaluate_stop_losses
from quantplex.risk.schema.policy import Policy

REENTRY_STATUSES = (
    "active",
    "restricted",
    "halted",
    "cooldown",
    "eligible_for_reentry",
)


@dataclass(frozen=True)
class ReentrySnapshot:
    """Re-entry status at ``as_of``, with the halt date when one exists."""

    status: str
    halt_date: date | None
    cooldown_days: int | None
    recovery_limit: float | None
    days_since_halt: int | None


def evaluate_reentry_status(
    history: pd.DataFrame,
    policy: Policy,
    *,
    as_of: object,
    initial_hwm: float | None = None,
    reference_nav: float | None = None,
    position_history: pd.DataFrame | None = None,
) -> ReentrySnapshot:
    """Replay history through ``as_of`` and return the re-entry status."""
    checked = require_policy(policy)
    window = canonical_nav_history(history, as_of=as_of)
    path = drawdown_path(history, as_of=as_of, initial_hwm=initial_hwm)
    dates = history_dates(window)
    labels = list(window.index)
    cooldown_days, recovery_limit = _reentry_rules(checked)
    soft_limit, hard_limit = _tier_bounds(checked)
    hysteresis = cooldown_days is not None or recovery_limit is not None
    status = "active"
    halt_date: date | None = None
    last_decline = 0.0
    for stamp, label, decline in zip(dates, labels, path["decline"].tolist(), strict=True):
        last_decline = float(decline)
        stop_fired = _stop_fired_on(
            history,
            checked,
            as_of=label,
            initial_hwm=initial_hwm,
            reference_nav=reference_nav,
            position_history=position_history,
        )
        hard = (hard_limit is not None and last_decline >= hard_limit) or stop_fired
        soft = soft_limit is not None and last_decline >= soft_limit
        recovered = recovery_limit is None or last_decline <= recovery_limit
        if not hysteresis:
            if hard:
                status = "halted"
                halt_date = stamp
            elif soft:
                status = "restricted"
                halt_date = None
            else:
                status = "active"
                halt_date = None
            continue
        status, halt_date = _step_hysteresis(
            status=status,
            halt_date=halt_date,
            stamp=stamp,
            hard=hard,
            soft=soft,
            recovered=recovered,
            decline=last_decline,
            cooldown_days=0 if cooldown_days is None else cooldown_days,
            recovery_limit=recovery_limit,
            soft_limit=soft_limit,
        )
    days_since = None if halt_date is None else (dates[-1] - halt_date).days
    return ReentrySnapshot(
        status=status,
        halt_date=halt_date,
        cooldown_days=cooldown_days,
        recovery_limit=recovery_limit,
        days_since_halt=days_since,
    )


def _step_hysteresis(
    *,
    status: str,
    halt_date: date | None,
    stamp: date,
    hard: bool,
    soft: bool,
    recovered: bool,
    decline: float,
    cooldown_days: int,
    recovery_limit: float | None,
    soft_limit: float | None,
) -> tuple[str, date | None]:
    if status in {"active", "restricted"}:
        if hard:
            return "halted", stamp
        if soft:
            return "restricted", None
        return "active", None
    if halt_date is None:
        halt_date = stamp
    if hard:
        return ("halted" if stamp == halt_date else "cooldown"), stamp
    elapsed = (stamp - halt_date).days
    cooled = elapsed >= cooldown_days
    if status in {"halted", "cooldown"}:
        if cooled and recovered and not hard:
            return "eligible_for_reentry", halt_date
        if elapsed == 0:
            return "halted", halt_date
        return "cooldown", halt_date
    if recovery_limit is not None and decline > recovery_limit:
        return "cooldown", halt_date
    if soft_limit is not None and decline < soft_limit and recovered:
        return "active", None
    if not soft and recovered and cooled:
        return "active" if soft_limit is None else "eligible_for_reentry", (
            None if soft_limit is None else halt_date
        )
    return "eligible_for_reentry", halt_date


def _reentry_rules(policy: Policy) -> tuple[int | None, float | None]:
    cooldown: int | None = None
    recovery: float | None = None
    for limit in limits_for(policy, REENTRY_METRICS):
        if limit.metric == "reentry_cooldown":
            if cooldown is not None:
                raise PolicyMonitorError("policy has more than one reentry_cooldown limit")
            cooldown = days_limit(limit)
        elif limit.metric == "reentry_recovery":
            if recovery is not None:
                raise PolicyMonitorError("policy has more than one reentry_recovery limit")
            recovery = positive_ratio(limit, kind="recovery")
    return cooldown, recovery


def _tier_bounds(policy: Policy) -> tuple[float | None, float | None]:
    """Return soft and hard high-water-mark decline bounds.

    Fixed ``stop_loss`` limits are excluded. Those alerts are measured
    against ``reference_nav``, not against the high-water mark.
    """
    drawdowns = [limit for limit in policy.limits if limit.metric == "drawdown"]
    trailing = [ratio_limit(limit) for limit in policy.limits if limit.metric == "trailing_stop"]
    if not drawdowns:
        trailing_hard = min(trailing) if trailing else None
        return None, trailing_hard
    ranked = sorted(
        drawdowns,
        key=lambda item: (1 if item.tier is None else int(item.tier), ratio_limit(item)),
    )
    soft: float | None = ratio_limit(ranked[0])
    hard: float | None = ratio_limit(ranked[-1]) if len(ranked) > 1 else None
    if hard is None:
        if trailing:
            hard = min(trailing)
        else:
            hard = soft
            soft = None
    elif trailing:
        hard = min(hard, min(trailing))
    return soft, hard


def _stop_fired_on(
    history: pd.DataFrame,
    policy: Policy,
    *,
    as_of: object,
    initial_hwm: float | None,
    reference_nav: float | None,
    position_history: pd.DataFrame | None,
) -> bool:
    alerts = evaluate_stop_losses(
        history,
        policy,
        as_of=as_of,
        initial_hwm=initial_hwm,
        reference_nav=reference_nav,
        position_history=position_history,
        allow_missing_positions=True,
    )
    return any(alert.triggered for alert in alerts)
