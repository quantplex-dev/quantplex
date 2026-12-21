"""Naive drawdown thresholds whipsaw; policy re-entry rules do not.

A 5 percent decline from the peak is the textbook trigger. When NAV
oscillates around that level, a naive rule that sets status from the
current drawdown alone flips between ``active`` and ``halted`` on almost
every date. The policy re-entry rules keep the book in ``cooldown`` until
the decline has recovered through a tighter band and the cooldown has
elapsed.

    python examples/pitfalls/policy_reentry_whipsaw.py

The figures are the ones quoted in docs/chapters/policy.md.
"""

from __future__ import annotations

import importlib.util
from datetime import UTC, date, datetime, timedelta

NAVS = (100.0, 95.0, 95.1, 94.9, 95.2, 94.8)
START = date(2026, 2, 1)
TRIGGER = 0.05
TIMESTAMP = datetime(2026, 2, 6, 21, 0, tzinfo=UTC)
PARAMETERS = {"conventions": "quantplex.risk.schema.v1", "seed": 7}

NAIVE_POLICY = """\
schema_version: 1
policy_version: "2026-01-15"
effective_date: 2026-01-15
limits:
  - name: drawdown_hard
    metric: drawdown
    value: 0.05
    unit: decimal
    tier: 1
"""

HYSTERESIS_POLICY = """\
schema_version: 1
policy_version: "2026-01-15"
effective_date: 2026-01-15
limits:
  - name: drawdown_hard
    metric: drawdown
    value: 0.05
    unit: decimal
    tier: 1
  - name: reentry_recovery
    metric: reentry_recovery
    value: 0.03
    unit: decimal
  - name: reentry_cooldown
    metric: reentry_cooldown
    value: 3
    unit: days
"""


def _risk_extra() -> bool:
    try:
        return importlib.util.find_spec("quantplex.risk.policy") is not None and all(
            importlib.util.find_spec(name) is not None for name in ("yaml", "jsonschema", "pandas")
        )
    except (ImportError, ValueError):
        return False


def _history():
    import pandas as pd

    index = pd.Index(
        [START + timedelta(days=offset) for offset in range(len(NAVS))],
        name="date",
    )
    return pd.DataFrame({"nav": list(NAVS)}, index=index)


def naive_statuses(navs: tuple[float, ...] = NAVS, trigger: float = TRIGGER) -> list[str]:
    """Return halt/active flags from a threshold with no cooldown."""
    peak = navs[0]
    statuses: list[str] = []
    for nav in navs:
        peak = max(peak, nav)
        decline = (peak - nav) / peak
        statuses.append("halted" if decline >= trigger else "active")
    return statuses


def _transitions(statuses: list[str]) -> int:
    return sum(left != right for left, right in zip(statuses, statuses[1:], strict=False))


def naive_results() -> dict[str, object]:
    """Return naive and policy status paths for the oscillating NAV series."""
    naive = naive_statuses()
    results: dict[str, object] = {
        "navs": list(NAVS),
        "naive_statuses": naive,
        "naive_transitions": _transitions(naive),
        "risk_extra": _risk_extra(),
    }
    if not results["risk_extra"]:
        return results
    from quantplex.risk.policy import evaluate_policy, load_policy_yaml

    history = _history()
    naive_policy = load_policy_yaml(NAIVE_POLICY)
    hysteresis = load_policy_yaml(HYSTERESIS_POLICY)
    naive_policy_statuses: list[str] = []
    policy_statuses: list[str] = []
    for offset in range(len(history)):
        window = history.iloc[: offset + 1]
        as_of = window.index[-1]
        naive_policy_statuses.append(
            evaluate_policy(
                window,
                naive_policy,
                as_of,
                timestamp=TIMESTAMP,
                parameters=PARAMETERS,
            ).state.reentry_status
        )
        policy_statuses.append(
            evaluate_policy(
                window,
                hysteresis,
                as_of,
                timestamp=TIMESTAMP,
                parameters=PARAMETERS,
            ).state.reentry_status
        )
    results["naive_policy_statuses"] = naive_policy_statuses
    results["policy_statuses"] = policy_statuses
    results["policy_transitions"] = _transitions(policy_statuses)
    return results


def main() -> None:
    results = naive_results()
    print("NAVs:", results["navs"])
    print("naive statuses:", results["naive_statuses"])
    print("naive transitions:", results["naive_transitions"])
    if results["risk_extra"]:
        print("naive policy statuses:", results["naive_policy_statuses"])
        print("policy statuses:", results["policy_statuses"])
        print("policy transitions:", results["policy_transitions"])


if __name__ == "__main__":
    main()
