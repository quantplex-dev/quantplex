"""Read-only policy monitoring: drawdown tiers, stops, re-entry, concentration."""

from __future__ import annotations

from datetime import date, timedelta

import pytest

from policy_fixtures import TEXTBOOK_POLICY
from quantplex.risk._optional import risk_extra_installed
from schema_fixtures import PARAMETERS, TIMESTAMP

pytestmark = pytest.mark.skipif(
    not risk_extra_installed(),
    reason="quantplex[risk] is not installed",
)

AS_OF = date(2026, 2, 10)
HYSTERESIS_POLICY = """\
schema_version: 1
policy_version: "2026-01-15"
effective_date: 2026-01-15
limits:
  - name: drawdown_soft
    metric: drawdown
    value: 0.05
    unit: decimal
    tier: 1
  - name: drawdown_hard
    metric: drawdown
    value: 0.10
    unit: decimal
    tier: 2
  - name: trailing_stop
    metric: trailing_stop
    value: 0.10
    unit: decimal
  - name: stop_loss
    metric: stop_loss
    value: 0.12
    unit: decimal
  - name: position_trailing_stop
    metric: position_trailing_stop
    value: 0.08
    unit: decimal
  - name: single_name_cap
    metric: single_name_weight
    value: 0.10
    unit: decimal
  - name: issuer_cap
    metric: issuer_weight
    value: 0.25
    unit: decimal
  - name: counterparty_cap
    metric: counterparty_weight
    value: 0.30
    unit: decimal
  - name: reentry_recovery
    metric: reentry_recovery
    value: 0.03
    unit: decimal
  - name: reentry_cooldown
    metric: reentry_cooldown
    value: 3
    unit: days
"""


def _policy():
    import quantplex.risk.policy as policy

    return policy


def _history(navs: list[float], *, start: date = date(2026, 2, 1)):
    import pandas as pd

    index = pd.Index([start + timedelta(days=offset) for offset in range(len(navs))], name="date")
    return pd.DataFrame({"nav": navs}, index=index)


def _holdings(*, name_a: float = 0.12, issuer_a: float | None = None):
    import pandas as pd

    first = name_a if issuer_a is None else issuer_a
    return pd.DataFrame(
        {
            "weight": [first, 0.08, 0.07],
            "issuer": ["ISS-A", "ISS-A", "ISS-B"],
            "counterparty": ["CP-A", "CP-B", "CP-B"],
        },
        index=pd.Index(["NAME-A", "NAME-B", "NAME-C"], name="identifier"),
    )


def _evaluate(history, policy, *, as_of=None, holdings=None, **kwargs):
    monitor = _policy()
    stamp = history.index[-1] if as_of is None else as_of
    return monitor.evaluate_policy(
        history,
        policy,
        stamp,
        timestamp=TIMESTAMP,
        parameters=PARAMETERS,
        holdings=holdings,
        **kwargs,
    )


@pytest.mark.parametrize(
    ("navs", "tier", "status", "drawdown"),
    [
        ([100.0, 100.0], 0, "active", 0.0),
        ([100.0, 96.0], 0, "active", -0.04),
        ([100.0, 95.0], 1, "restricted", -0.05),
        ([100.0, 94.0], 1, "restricted", -0.06),
        ([100.0, 90.0], 2, "halted", -0.10),
        ([100.0, 88.0], 2, "halted", -0.12),
        ([100.0, 110.0, 104.5], 1, "restricted", -0.05),
    ],
)
def test_drawdown_tiers_and_boundary_equality(
    navs: list[float], tier: int, status: str, drawdown: float
) -> None:
    policy = _policy().load_policy_yaml(TEXTBOOK_POLICY)
    history = _history(navs)
    snapshot = _policy().evaluate_drawdown_tiers(history, policy, as_of=history.index[-1])
    assert snapshot.active_tier == tier
    assert snapshot.drawdown == pytest.approx(drawdown)
    assert snapshot.unit.value == "decimal_return"
    result = _evaluate(history, policy, holdings=_holdings(name_a=0.09))
    assert result.state.active_tier == tier
    assert result.state.reentry_status == status
    assert result.state.drawdown == pytest.approx(drawdown)
    assert result.state.drawdown_convention == "(nav - hwm) / hwm"


def test_high_water_mark_uses_explicit_initial_peak() -> None:
    history = _history([100.0, 101.0, 99.0])
    plain = _policy().high_water_mark(history, as_of=history.index[-1])
    seeded = _policy().high_water_mark(history, as_of=history.index[-1], initial_hwm=120.0)
    assert plain == pytest.approx(101.0)
    assert seeded == pytest.approx(120.0)
    drawdown = _policy().current_drawdown(history, as_of=history.index[-1], initial_hwm=120.0)
    assert drawdown == pytest.approx((99.0 - 120.0) / 120.0)


def test_percent_and_bps_drawdown_limits_match_decimal() -> None:
    monitor = _policy()
    history = _history([100.0, 95.0])
    decimal = monitor.load_policy_yaml(TEXTBOOK_POLICY)
    percent = monitor.load_policy_yaml(
        TEXTBOOK_POLICY.replace("value: 0.05", "value: 5.0").replace(
            "unit: decimal\n    tier: 1", "unit: percent\n    tier: 1"
        )
    )
    bps = monitor.load_policy_yaml(
        TEXTBOOK_POLICY.replace("value: 0.05", "value: 500.0").replace(
            "unit: decimal\n    tier: 1", "unit: bps\n    tier: 1"
        )
    )
    as_of = history.index[-1]
    assert monitor.evaluate_drawdown_tiers(history, decimal, as_of=as_of).active_tier == 1
    assert monitor.evaluate_drawdown_tiers(history, percent, as_of=as_of).active_tier == 1
    assert monitor.evaluate_drawdown_tiers(history, bps, as_of=as_of).active_tier == 1


def test_stop_loss_alerts_include_boundary_and_positions() -> None:
    import pandas as pd

    monitor = _policy()
    policy = monitor.load_policy_yaml(HYSTERESIS_POLICY)
    history = _history([100.0, 90.0])
    positions = pd.DataFrame(
        {"NAME-A": [50.0, 45.0], "NAME-B": [50.0, 49.0]},
        index=history.index,
    )
    alerts = monitor.evaluate_stop_losses(
        history,
        policy,
        as_of=history.index[-1],
        position_history=positions,
    )
    by_key = {(alert.metric, alert.subject): alert for alert in alerts}
    assert by_key[("trailing_stop", "")].triggered
    assert by_key[("trailing_stop", "")].decline == pytest.approx(0.10)
    assert not by_key[("stop_loss", "")].triggered
    assert by_key[("position_trailing_stop", "NAME-A")].triggered
    assert not by_key[("position_trailing_stop", "NAME-B")].triggered
    fixed = monitor.evaluate_stop_losses(
        _history([100.0, 88.0]),
        policy,
        as_of=date(2026, 2, 2),
        position_history=pd.DataFrame(
            {"NAME-A": [50.0, 46.0], "NAME-B": [50.0, 49.0]},
            index=_history([100.0, 88.0]).index,
        ),
    )
    assert any(alert.metric == "stop_loss" and alert.triggered for alert in fixed)


def test_reentry_cooldown_and_recovery_prevent_immediate_reactivation() -> None:
    monitor = _policy()
    policy = monitor.load_policy_yaml(HYSTERESIS_POLICY)
    history = _history([100.0, 89.0, 96.0, 97.0, 97.0, 96.0])
    expected = [
        "active",
        "halted",
        "cooldown",
        "cooldown",
        "eligible_for_reentry",
        "cooldown",
    ]
    holdings = _holdings(name_a=0.09)
    positions = __import__("pandas").DataFrame(
        {
            "NAME-A": [50.0, 49.0, 49.5, 49.6, 49.6, 49.5],
            "NAME-B": [40.0, 40.0, 40.0, 40.0, 40.0, 40.0],
        },
        index=history.index,
    )
    for offset, status in enumerate(expected):
        window = history.iloc[: offset + 1]
        result = _evaluate(
            window,
            policy,
            holdings=holdings,
            position_history=positions.iloc[: offset + 1],
        )
        assert result.state.reentry_status == status, (offset, result.state)


def test_naive_threshold_without_hysteresis_follows_the_current_tier() -> None:
    policy = _policy().load_policy_yaml(TEXTBOOK_POLICY)
    history = _history([100.0, 95.0, 95.1, 94.9])
    holdings = _holdings(name_a=0.09)
    statuses = [
        _evaluate(history.iloc[: offset + 1], policy, holdings=holdings).state.reentry_status
        for offset in range(len(history))
    ]
    assert statuses == ["active", "restricted", "active", "restricted"]


def test_concentration_reports_shares_and_boundary_breaches() -> None:
    monitor = _policy()
    policy = monitor.load_policy_yaml(HYSTERESIS_POLICY)
    holdings = _holdings(name_a=0.10)
    rows = monitor.evaluate_concentration(holdings, policy, as_of=AS_OF)
    by_key = {(row.metric, row.subject): row for row in rows}
    assert by_key[("single_name_weight", "NAME-A")].exposure == pytest.approx(0.10)
    assert by_key[("single_name_weight", "NAME-A")].breached
    assert by_key[("issuer_weight", "ISS-A")].exposure == pytest.approx(0.18)
    assert not by_key[("issuer_weight", "ISS-A")].breached
    breached = monitor.evaluate_concentration(
        _holdings(name_a=0.20),
        policy,
        as_of=AS_OF,
    )
    issuer = next(
        row for row in breached if row.metric == "issuer_weight" and row.subject == "ISS-A"
    )
    assert issuer.exposure == pytest.approx(0.28)
    assert issuer.breached
    result = _evaluate(
        _history([100.0, 99.0]),
        policy,
        holdings=_holdings(name_a=0.20),
        position_history=__import__("pandas").DataFrame(
            {"NAME-A": [10.0, 10.0], "NAME-B": [10.0, 10.0], "NAME-C": [10.0, 10.0]},
            index=_history([100.0, 99.0]).index,
        ),
    )
    names = set(result.breaches["limit_name"].tolist())
    assert "single_name_cap" in names
    assert "issuer_cap" in names
    assert result.policy_version == policy.policy_version
    assert result.policy_checksum == policy.checksum
    assert result.run.policy_checksum == policy.checksum
    assert "quantplex_run_record" in result.breaches.attrs
    assert "quantplex_units" in result.breaches.attrs
    assert result.evidence.shape[0] >= 1
    result.verify()


@pytest.mark.parametrize(
    ("builder", "match"),
    [
        (lambda: _history([]), "at least one row"),
        (
            lambda: __import__("pandas").DataFrame(
                {"nav": [100.0, 99.0]},
                index=__import__("pandas").Index([date(2026, 2, 2), date(2026, 2, 1)], name="date"),
            ),
            "strictly increasing",
        ),
        (
            lambda: __import__("pandas").DataFrame(
                {"nav": [100.0, 99.0]},
                index=__import__("pandas").Index([date(2026, 2, 1), date(2026, 2, 1)], name="date"),
            ),
            "unique",
        ),
        (lambda: _history([100.0, 0.0]), "positive finite"),
        (lambda: _history([100.0, -1.0]), "positive finite"),
        (lambda: _history([100.0, float("nan")]), "finite"),
        (lambda: _history([100.0, float("inf")]), "finite"),
    ],
)
def test_invalid_histories_are_rejected(builder, match: str) -> None:
    policy = _policy().load_policy_yaml(TEXTBOOK_POLICY)
    history = builder()
    as_of = date(2026, 2, 2) if history.shape[0] == 0 else history.index[-1]
    with pytest.raises(_policy().PolicyMonitorError, match=match):
        _policy().evaluate_policy(
            history,
            policy,
            as_of,
            timestamp=TIMESTAMP,
            parameters=PARAMETERS,
            holdings=_holdings(name_a=0.09),
        )


def test_as_of_before_history_and_invalid_policy_are_rejected() -> None:
    monitor = _policy()
    history = _history([100.0, 99.0])
    with pytest.raises(monitor.PolicyMonitorError, match="before the history start"):
        monitor.high_water_mark(history, as_of=date(2026, 1, 31))
    with pytest.raises(monitor.PolicyMonitorError, match="validated Policy"):
        monitor.evaluate_policy(
            history,
            {"schema_version": 1},
            history.index[-1],
            timestamp=TIMESTAMP,
            parameters=PARAMETERS,
            holdings=_holdings(name_a=0.09),
        )
    with pytest.raises(monitor.PolicyMonitorError, match="as_of is required"):
        monitor.high_water_mark(history, as_of=None)


def test_reserved_input_hashes_are_rejected() -> None:
    policy = _policy().load_policy_yaml(TEXTBOOK_POLICY)
    history = _history([100.0, 99.0])
    with pytest.raises(_policy().PolicyMonitorError, match="reserved"):
        _evaluate(
            history,
            policy,
            holdings=_holdings(name_a=0.09),
            input_hashes={"history": "a" * 64},
        )


def test_replay_is_bit_identical() -> None:
    from quantplex.risk.schema.provenance import hash_table

    policy = _policy().load_policy_yaml(TEXTBOOK_POLICY)
    history = _history([100.0, 97.0, 94.0])
    holdings = _holdings(name_a=0.09)
    first = _evaluate(history, policy, holdings=holdings)
    second = _evaluate(history, policy, holdings=holdings)
    assert first.state == second.state
    assert hash_table(first.breaches) == hash_table(second.breaches)
    assert hash_table(first.evidence) == hash_table(second.evidence)
    assert first.run.table_hash == second.run.table_hash
    assert first.run.record_hash == second.run.record_hash
    assert first.breaches.attrs["quantplex_run_record"].record_hash == first.run.record_hash
    assert first == second


def test_evaluation_records_policy_identity_on_every_output() -> None:
    policy = _policy().load_policy_yaml(TEXTBOOK_POLICY)
    result = _evaluate(_history([100.0, 94.0]), policy, holdings=_holdings(name_a=0.09))
    assert result.policy_version == "2026-01-15"
    assert result.run.parameters["policy_version"] == policy.policy_version
    assert result.run.parameters["policy_checksum"] == policy.checksum
    assert result.run.input_hashes["policy"] == policy.checksum
    evidence_record = result.evidence.attrs["quantplex_run_record"]
    assert evidence_record.policy_checksum == policy.checksum


def test_monitor_public_names_stay_read_only() -> None:
    policy = _policy()
    blocked = ("optimize", "rebalance", "allocate", "build_portfolio", "target_weight", "order")
    for name in policy.__all__:
        lowered = name.lower()
        assert not any(token in lowered for token in blocked), name
    assert "evaluate_policy" in policy.__all__
    assert not hasattr(policy, "target_weights")
    assert not hasattr(policy, "generate_orders")
