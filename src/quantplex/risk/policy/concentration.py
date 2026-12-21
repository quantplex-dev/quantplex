"""Counterparty, issuer, and single-name concentration monitoring.

Recognised R5 metrics:

* ``single_name_weight`` — absolute decimal weight of one identifier.
* ``issuer_weight`` — sum of absolute weights that share an ``issuer``.
* ``counterparty_weight`` and ``counterparty_exposure`` — sum of absolute
  weights that share a ``counterparty``.

A limit is breached when the exposure share is greater than or equal to
the converted decimal cap. Boundary equality counts as a breach: the
comparison is the floating-point test ``exposure >= threshold``. The
report lists every subject, not only the names that breach, so the
evidence table shows the data behind each comparison.

When holdings supply ``market_value`` and omit ``weight``, the weight of
each row is ``market_value / sum(abs(market_value))``. Issuer and
counterparty shares sum ``abs(weight)``.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from quantplex.risk.policy._support import (
    CONCENTRATION_METRICS,
    canonical_holdings,
    limits_for,
    positive_ratio,
    require_policy,
)
from quantplex.risk.policy.errors import PolicyMonitorError
from quantplex.risk.schema.policy import Policy, PolicyLimit
from quantplex.risk.schema.tables import Unit

CONCENTRATION_UNIT = Unit.WEIGHT


@dataclass(frozen=True)
class ConcentrationRow:
    """One exposure share compared with a concentration limit."""

    limit_name: str
    metric: str
    subject: str
    exposure: float
    threshold: float
    unit: Unit
    breached: bool


def evaluate_concentration(
    holdings: pd.DataFrame,
    policy: Policy,
    *,
    as_of: object,
) -> tuple[ConcentrationRow, ...]:
    """Return concentration rows for every matching policy limit.

    ``as_of`` is required so the evaluation stays aligned with the rest of
    the monitoring contract. Holdings are a point-in-time snapshot.
    """
    if as_of is None:
        raise PolicyMonitorError("as_of is required")
    from quantplex.risk.schema.tables import normalize_as_of

    normalize_as_of(as_of)
    checked = require_policy(policy)
    limits = _concentration_limits(checked)
    if not limits:
        return ()
    table = canonical_holdings(holdings)
    rows: list[ConcentrationRow] = []
    for limit in limits:
        threshold = positive_ratio(limit, kind="concentration")
        shares = _shares_for(limit, table)
        for subject, exposure in shares:
            rows.append(
                ConcentrationRow(
                    limit_name=limit.name,
                    metric=limit.metric,
                    subject=subject,
                    exposure=exposure,
                    threshold=threshold,
                    unit=CONCENTRATION_UNIT,
                    breached=_breached(exposure, threshold, limit),
                )
            )
    return tuple(rows)


def concentration_limit_rows(
    rows: tuple[ConcentrationRow, ...], policy: Policy
) -> list[dict[str, object]]:
    """Return monitoring rows for concentration comparisons."""
    by_name = {limit.name: limit for limit in policy.limits}
    payload: list[dict[str, object]] = []
    for row in rows:
        limit = by_name[row.limit_name]
        payload.append(
            {
                "limit_name": row.limit_name,
                "metric": row.metric,
                "subject": row.subject,
                "observed": row.exposure,
                "threshold": row.threshold,
                "decline": 0.0,
                "limit_value": float(limit.value),
                "limit_unit": limit.unit,
                "tier": None if limit.tier is None else int(limit.tier),
                "observed_unit": CONCENTRATION_UNIT.value,
                "direction": "upper" if limit.direction is None else limit.direction,
                "breached": row.breached,
            }
        )
    return payload


def _concentration_limits(policy: Policy) -> tuple[PolicyLimit, ...]:
    limits = limits_for(policy, CONCENTRATION_METRICS)
    for limit in limits:
        positive_ratio(limit, kind="concentration")
        if limit.direction not in {None, "upper", "abs"}:
            raise PolicyMonitorError(
                f"limit {limit.name!r}: concentration direction must be 'upper' or 'abs'"
            )
    return limits


def _shares_for(limit: PolicyLimit, table: pd.DataFrame) -> list[tuple[str, float]]:
    if limit.metric == "single_name_weight":
        pairs = [
            (str(identifier), abs(float(weight)))
            for identifier, weight in zip(table.index, table["weight"].tolist(), strict=True)
        ]
        return sorted(pairs, key=lambda item: item[0])
    column = "issuer" if limit.metric == "issuer_weight" else "counterparty"
    if column not in table.columns:
        raise PolicyMonitorError(
            f"holdings must include {column!r} labels for metric {limit.metric!r}"
        )
    grouped: dict[str, float] = {}
    for identifier, weight, label in zip(
        table.index, table["weight"].tolist(), table[column].tolist(), strict=True
    ):
        if label is None or not str(label).strip():
            raise PolicyMonitorError(
                f"holdings must include {column!r} labels for metric {limit.metric!r}"
            )
        subject = str(label)
        grouped[subject] = grouped.get(subject, 0.0) + abs(float(weight))
        del identifier
    return sorted(grouped.items(), key=lambda item: item[0])


def _breached(exposure: float, threshold: float, limit: PolicyLimit) -> bool:
    direction = "upper" if limit.direction is None else limit.direction
    if direction == "abs":
        return abs(exposure) >= threshold
    return exposure >= threshold
