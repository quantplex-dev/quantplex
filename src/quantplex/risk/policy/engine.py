"""Pure top-level policy evaluator.

``evaluate_policy(history, policy, as_of, ...)`` is a deterministic
function of its inputs. It never reads the clock. Re-running from the
same history, policy, and ``as_of`` reproduces the same state, breach
rows, evidence rows, table hashes, and ``RunRecord`` hashes.

The evaluator is read-only. It reports state, alerts, and breaches. It
does not generate orders, trades, or target weights.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date, datetime
from typing import Any, cast

import pandas as pd

from quantplex.risk.policy._support import (
    CONCENTRATION_METRICS,
    as_of_date,
    attach_monitor_record,
    canonical_holdings,
    canonical_nav_history,
    canonical_position_history,
    empty_table,
    hash_monitor_table,
    limits_for,
    merge_input_hashes,
    require_policy,
)
from quantplex.risk.policy.concentration import (
    concentration_limit_rows,
    evaluate_concentration,
)
from quantplex.risk.policy.drawdown import (
    DRAWDOWN_CONVENTION,
    DRAWDOWN_UNIT,
    DrawdownSnapshot,
    drawdown_limit_rows,
    evaluate_drawdown_tiers,
)
from quantplex.risk.policy.errors import PolicyMonitorError
from quantplex.risk.policy.status import ReentrySnapshot, evaluate_reentry_status
from quantplex.risk.policy.stops import (
    evaluate_stop_losses,
    fixed_reference_nav,
    stop_limit_rows,
)
from quantplex.risk.schema.errors import MixedTimezoneError
from quantplex.risk.schema.policy import Policy
from quantplex.risk.schema.provenance import RunRecord, hash_table
from quantplex.risk.schema.tables import copy_frame, normalize_as_of

BREACH_COLUMNS = (
    "limit_name",
    "metric",
    "subject",
    "observed",
    "threshold",
    "decline",
    "limit_value",
    "limit_unit",
    "tier",
    "direction",
    "observed_unit",
    "breached",
)
EVIDENCE_COLUMNS = (
    "kind",
    "limit_name",
    "metric",
    "subject",
    "as_of",
    "nav",
    "hwm",
    "drawdown",
    "observed",
    "threshold",
    "detail",
)
_BREACH_DTYPES = {
    "limit_name": "string",
    "metric": "string",
    "subject": "string",
    "observed": "float64",
    "threshold": "float64",
    "decline": "float64",
    "limit_value": "float64",
    "limit_unit": "string",
    "tier": "Int64",
    "direction": "string",
    "observed_unit": "string",
    "breached": "bool",
}
_EVIDENCE_DTYPES = {
    "kind": "string",
    "limit_name": "string",
    "metric": "string",
    "subject": "string",
    "as_of": "string",
    "nav": "float64",
    "hwm": "float64",
    "drawdown": "float64",
    "observed": "float64",
    "threshold": "float64",
    "detail": "string",
}
_BREACH_UNITS = {
    "limit_name": "label",
    "metric": "label",
    "subject": "label",
    "limit_unit": "label",
    "observed_unit": "label",
    "direction": "label",
}
_EVIDENCE_UNITS = {
    "kind": "label",
    "limit_name": "label",
    "metric": "label",
    "subject": "label",
    "as_of": "label",
    "nav": "currency_amount",
    "hwm": "currency_amount",
    "drawdown": "decimal_return",
    "detail": "label",
}


@dataclass(frozen=True)
class PolicyState:
    """Deterministic monitoring state at ``as_of``.

    ``drawdown`` is ``(nav - hwm) / hwm`` with unit
    :data:`~quantplex.risk.policy.drawdown.DRAWDOWN_UNIT`.
    """

    as_of: date
    nav: float
    hwm: float
    drawdown: float
    drawdown_unit: str
    drawdown_convention: str
    active_tier: int
    reentry_status: str
    halt_date: date | None


@dataclass(frozen=True, eq=False)
class PolicyEvaluation:
    """Immutable result of one policy evaluation.

    ``breaches`` and ``evidence`` carry ``quantplex_units`` and a
    :class:`~quantplex.risk.schema.provenance.RunRecord`. ``policy_version``
    and ``policy_checksum`` are the R5 policy fields.
    """

    _state: PolicyState
    _breaches: pd.DataFrame
    _evidence: pd.DataFrame
    _policy_version: str
    _policy_checksum: str
    _run: RunRecord

    @property
    def state(self) -> PolicyState:
        """Monitoring state at the evaluation ``as_of``."""
        return self._state

    @property
    def breaches(self) -> pd.DataFrame:
        """Defensive copy of breached-limit rows, including the run record."""
        return copy_frame(self._breaches)

    @property
    def evidence(self) -> pd.DataFrame:
        """Defensive copy of evidence rows, including the run record."""
        return copy_frame(self._evidence)

    @property
    def policy_version(self) -> str:
        """R5 ``policy_version`` of the evaluated policy."""
        return self._policy_version

    @property
    def policy_checksum(self) -> str:
        """Canonical checksum of the evaluated policy."""
        return self._policy_checksum

    @property
    def run(self) -> RunRecord:
        """Provenance record for :attr:`breaches`."""
        return self._run

    def verify(self) -> RunRecord:
        """Check that stored tables still match their run records."""
        from quantplex.risk.schema.provenance import verify_run_record

        record = verify_run_record(self._breaches, self._run)
        verify_run_record(self._evidence)
        return record

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, PolicyEvaluation):
            return NotImplemented
        return (
            self._state == other._state
            and self._policy_version == other._policy_version
            and self._policy_checksum == other._policy_checksum
            and hash_table(self._breaches) == hash_table(other._breaches)
            and hash_table(self._evidence) == hash_table(other._evidence)
            and self._run == other._run
        )


def evaluate_policy(
    history: pd.DataFrame,
    policy: Policy,
    as_of: object,
    *,
    timestamp: object,
    parameters: Mapping[str, Any],
    holdings: object | None = None,
    position_history: pd.DataFrame | None = None,
    initial_hwm: float | None = None,
    reference_nav: float | None = None,
    input_hashes: Mapping[str, str] | None = None,
) -> PolicyEvaluation:
    """Evaluate ``policy`` against ``history`` at explicit ``as_of``.

    Parameters
    ----------
    history :
        NAV/equity history with a ``nav`` column.
    policy :
        Validated R5 :class:`~quantplex.risk.schema.policy.Policy`.
    as_of :
        Evaluation date or timezone-aware timestamp. Required.
    timestamp :
        Caller-supplied timezone-aware UTC timestamp for the run record.
    parameters :
        Must include ``conventions`` and ``seed``.
    holdings :
        Optional holdings snapshot for concentration limits.
    position_history :
        Optional wide position-value history for position stop-loss limits.
    initial_hwm :
        Optional high-water mark observed before the history window.
    reference_nav :
        Optional fixed-stop reference. Defaults to the first NAV in the window.
    input_hashes :
        Optional extra input checksums. Reserved keys are rejected.
    """
    checked = require_policy(policy)
    _require_effective(checked, as_of)
    window = canonical_nav_history(history, as_of=as_of)
    resolved_reference = fixed_reference_nav(history, as_of=as_of, reference_nav=reference_nav)
    snapshot = evaluate_drawdown_tiers(history, checked, as_of=as_of, initial_hwm=initial_hwm)
    stops = evaluate_stop_losses(
        history,
        checked,
        as_of=as_of,
        initial_hwm=initial_hwm,
        reference_nav=reference_nav,
        position_history=position_history,
    )
    concentration_limits = limits_for(checked, CONCENTRATION_METRICS)
    holdings_table = None
    concentration_rows: tuple[Any, ...] = ()
    if concentration_limits:
        if holdings is None:
            raise PolicyMonitorError("holdings are required for concentration limits")
        holdings_table = canonical_holdings(holdings)
        concentration_rows = evaluate_concentration(holdings_table, checked, as_of=as_of)
    elif holdings is not None:
        holdings_table = canonical_holdings(holdings)
    position_table = None
    if position_history is not None:
        position_table = canonical_position_history(
            position_history,
            as_of=as_of,
            allow_before_start=True,
        )
        if position_table is None:
            position_table = canonical_position_history(
                position_history,
                as_of=position_history.index[-1],
            )
    reentry = evaluate_reentry_status(
        history,
        checked,
        as_of=as_of,
        initial_hwm=initial_hwm,
        reference_nav=reference_nav,
        position_history=position_history,
    )
    monitor_rows = [
        *drawdown_limit_rows(checked, snapshot),
        *stop_limit_rows(stops, checked),
        *concentration_limit_rows(concentration_rows, checked),
    ]
    breaches = _rows_to_table(
        [row for row in monitor_rows if bool(row["breached"])],
        columns=BREACH_COLUMNS,
        dtypes=_BREACH_DTYPES,
    )
    evidence = _evidence_table(
        snapshot=snapshot,
        reentry=reentry,
        monitor_rows=monitor_rows,
        as_of_text=_as_of_text(snapshot.as_of),
    )
    computed = {"history": hash_monitor_table(window), "policy": checked.checksum}
    if holdings_table is not None:
        computed["holdings"] = hash_monitor_table(holdings_table)
    if position_table is not None:
        computed["position_history"] = hash_monitor_table(position_table)
    hashes = merge_input_hashes(computed, input_hashes)
    attached_breaches, record = attach_monitor_record(
        breaches,
        units=_BREACH_UNITS,
        timestamp=timestamp,
        parameters=parameters,
        input_hashes=hashes,
        as_of=as_of,
        policy=checked,
        initial_hwm=initial_hwm,
        reference_nav=resolved_reference,
    )
    attached_evidence, _ = attach_monitor_record(
        evidence,
        units=_EVIDENCE_UNITS,
        timestamp=timestamp,
        parameters=parameters,
        input_hashes=hashes,
        as_of=as_of,
        policy=checked,
        initial_hwm=initial_hwm,
        reference_nav=resolved_reference,
    )
    state = PolicyState(
        as_of=as_of_date(as_of),
        nav=snapshot.nav,
        hwm=snapshot.hwm,
        drawdown=snapshot.drawdown,
        drawdown_unit=DRAWDOWN_UNIT.value,
        drawdown_convention=DRAWDOWN_CONVENTION,
        active_tier=snapshot.active_tier,
        reentry_status=reentry.status,
        halt_date=reentry.halt_date,
    )
    return PolicyEvaluation(
        _state=state,
        _breaches=attached_breaches,
        _evidence=attached_evidence,
        _policy_version=checked.policy_version,
        _policy_checksum=checked.checksum,
        _run=record,
    )


def _require_effective(policy: Policy, as_of: object) -> None:
    as_of_value = normalize_as_of(as_of)
    effective = policy.effective_date
    as_of_aware = isinstance(as_of_value, pd.Timestamp)
    effective_aware = isinstance(effective, datetime)
    if as_of_aware != effective_aware:
        raise MixedTimezoneError(
            "cannot mix a calendar date with a timezone-aware policy effective_date"
        )
    if as_of_aware:
        right = pd.Timestamp(effective).tz_convert("UTC")
        if as_of_value < right:
            raise PolicyMonitorError("as_of is before the policy effective_date")
        return
    if as_of_value < effective:
        raise PolicyMonitorError("as_of is before the policy effective_date")


def _rows_to_table(
    rows: list[dict[str, object]],
    *,
    columns: tuple[str, ...],
    dtypes: Mapping[str, str],
) -> pd.DataFrame:
    if not rows:
        table = empty_table(columns, dtypes)
        table.index = pd.RangeIndex(0)
        return table
    table = pd.DataFrame(rows, columns=list(columns))
    for name, dtype in dtypes.items():
        if dtype == "Int64":
            table[name] = pd.array(table[name].tolist(), dtype="Int64")
        else:
            table[name] = table[name].astype(cast(Any, dtype))
    table.index = pd.RangeIndex(len(table))
    return table


def _evidence_table(
    *,
    snapshot: DrawdownSnapshot,
    reentry: ReentrySnapshot,
    monitor_rows: list[dict[str, object]],
    as_of_text: str,
) -> pd.DataFrame:
    rows: list[dict[str, object]] = [
        {
            "kind": "state",
            "limit_name": "",
            "metric": "drawdown",
            "subject": "",
            "as_of": as_of_text,
            "nav": snapshot.nav,
            "hwm": snapshot.hwm,
            "drawdown": snapshot.drawdown,
            "observed": snapshot.drawdown,
            "threshold": 0.0,
            "detail": (
                f"hwm={snapshot.hwm}; tier={snapshot.active_tier}; "
                f"status={reentry.status}; convention={DRAWDOWN_CONVENTION}"
            ),
        }
    ]
    for row in monitor_rows:
        rows.append(
            {
                "kind": "limit",
                "limit_name": row["limit_name"],
                "metric": row["metric"],
                "subject": row["subject"],
                "as_of": as_of_text,
                "nav": snapshot.nav,
                "hwm": snapshot.hwm,
                "drawdown": snapshot.drawdown,
                "observed": row["observed"],
                "threshold": row["threshold"],
                "detail": (
                    f"breached={row['breached']}; unit={row['limit_unit']}; "
                    f"observed_unit={row['observed_unit']}; tier={row['tier']}"
                ),
            }
        )
    return _rows_to_table(rows, columns=EVIDENCE_COLUMNS, dtypes=_EVIDENCE_DTYPES)


def _as_of_text(value: date) -> str:
    return value.isoformat()
