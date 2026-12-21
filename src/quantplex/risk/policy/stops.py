"""Stop-loss alert evaluation against R5 policy limits.

Recognised metrics, all using the existing ``PolicyLimit`` fields
``name``, ``metric``, ``value``, ``unit``, ``tier``, and ``direction``:

* ``stop_loss`` — portfolio fixed stop. Decline is measured from the
  first NAV in the evaluation window, or from ``reference_nav`` when
  supplied: ``(reference - nav) / reference``.
* ``trailing_stop`` — portfolio trailing stop from the high-water mark.
  The decline is ``-drawdown`` with drawdown ``(nav - hwm) / hwm``.
* ``position_stop_loss`` — same fixed-stop rule per identifier.
* ``position_trailing_stop`` — same trailing-stop rule per identifier.

Limits are positive magnitudes. An alert fires when the decline is
greater than or equal to the converted decimal limit. Boundary equality
counts as a trigger. This module reports alerts. It does not emit orders.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from quantplex.risk.policy._support import (
    STOP_METRICS,
    canonical_nav_history,
    canonical_position_history,
    limits_for,
    ratio_limit,
    require_finite_positive,
    require_policy,
)
from quantplex.risk.policy.drawdown import DRAWDOWN_UNIT, drawdown_path
from quantplex.risk.policy.errors import PolicyMonitorError
from quantplex.risk.schema.policy import Policy, PolicyLimit
from quantplex.risk.schema.tables import Unit


@dataclass(frozen=True)
class StopAlert:
    """One stop-loss alert, triggered or not."""

    limit_name: str
    metric: str
    subject: str
    observed: float
    decline: float
    threshold: float
    unit: Unit
    triggered: bool


def evaluate_stop_losses(
    history: pd.DataFrame,
    policy: Policy,
    *,
    as_of: object,
    initial_hwm: float | None = None,
    reference_nav: float | None = None,
    position_history: pd.DataFrame | None = None,
) -> tuple[StopAlert, ...]:
    """Return stop-loss alerts for every matching policy limit."""
    checked = require_policy(policy)
    limits = _stop_limits(checked)
    if not limits:
        return ()
    alerts: list[StopAlert] = []
    nav_window = canonical_nav_history(history, as_of=as_of)
    path = drawdown_path(history, as_of=as_of, initial_hwm=initial_hwm)
    nav = float(path["nav"].iloc[-1])
    trail_decline = float(path["decline"].iloc[-1])
    reference = _fixed_reference(nav_window, reference_nav=reference_nav)
    fixed_decline = (reference - nav) / reference
    position_window = None
    if any(limit.metric.startswith("position_") for limit in limits):
        if position_history is None:
            raise PolicyMonitorError("position_history is required for position stop-loss limits")
        position_window = canonical_position_history(position_history, as_of=as_of)
    for limit in limits:
        threshold = _positive_ratio(limit)
        if limit.metric == "stop_loss":
            alerts.append(_alert(limit, subject="", decline=fixed_decline, threshold=threshold))
        elif limit.metric == "trailing_stop":
            alerts.append(_alert(limit, subject="", decline=trail_decline, threshold=threshold))
        elif position_window is not None:
            alerts.extend(
                _position_alerts(
                    limit,
                    position_window,
                    threshold=threshold,
                    trailing=limit.metric == "position_trailing_stop",
                )
            )
    return tuple(alerts)


def stop_limit_rows(alerts: tuple[StopAlert, ...], policy: Policy) -> list[dict[str, object]]:
    """Return monitoring rows for stop-loss alerts."""
    by_name = {limit.name: limit for limit in policy.limits}
    rows: list[dict[str, object]] = []
    for alert in alerts:
        limit = by_name[alert.limit_name]
        rows.append(
            {
                "limit_name": alert.limit_name,
                "metric": alert.metric,
                "subject": alert.subject,
                "observed": alert.observed,
                "threshold": -alert.threshold,
                "decline": alert.decline,
                "limit_value": float(limit.value),
                "limit_unit": limit.unit,
                "tier": 0 if limit.tier is None else int(limit.tier),
                "direction": "upper" if limit.direction is None else limit.direction,
                "breached": alert.triggered,
            }
        )
    return rows


def _stop_limits(policy: Policy) -> tuple[PolicyLimit, ...]:
    limits = limits_for(policy, STOP_METRICS)
    for limit in limits:
        _positive_ratio(limit)
        if limit.direction not in {None, "upper", "abs"}:
            raise PolicyMonitorError(
                f"limit {limit.name!r}: stop-loss direction must be 'upper' or 'abs'"
            )
    return limits


def _positive_ratio(limit: PolicyLimit) -> float:
    threshold = ratio_limit(limit)
    if threshold <= 0.0:
        raise PolicyMonitorError(f"limit {limit.name!r}: stop-loss limit must be positive")
    return threshold


def _fixed_reference(window: pd.DataFrame, *, reference_nav: float | None) -> float:
    if reference_nav is None:
        return float(window["nav"].iloc[0])
    return require_finite_positive(reference_nav, label="reference_nav")


def _alert(limit: PolicyLimit, *, subject: str, decline: float, threshold: float) -> StopAlert:
    signed = -decline
    return StopAlert(
        limit_name=limit.name,
        metric=limit.metric,
        subject=subject,
        observed=signed,
        decline=decline,
        threshold=threshold,
        unit=DRAWDOWN_UNIT,
        triggered=decline >= threshold,
    )


def _position_alerts(
    limit: PolicyLimit,
    window: pd.DataFrame,
    *,
    threshold: float,
    trailing: bool,
) -> list[StopAlert]:
    alerts: list[StopAlert] = []
    for identifier in window.columns:
        series = [float(value) for value in window[identifier].tolist()]
        if trailing:
            peak = float(series[0])
            for value in series:
                peak = max(peak, value)
            decline = (peak - series[-1]) / peak
        else:
            reference = float(series[0])
            decline = (reference - series[-1]) / reference
        alerts.append(_alert(limit, subject=str(identifier), decline=decline, threshold=threshold))
    return alerts
