"""Generic textbook policy fixtures. No private or fund-specific limits."""

from __future__ import annotations

TEXTBOOK_POLICY = """\
# Simple textbook limits: a tiered drawdown ladder and a single-name cap.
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
  - name: single_name_cap
    metric: single_name_weight
    value: 0.10
    unit: decimal
"""

TEXTBOOK_POLICY_REORDERED = """\
limits:
  - unit: decimal
    value: 0.05
    metric: drawdown
    name: drawdown_soft
    tier: 1
  - unit: decimal
    value: 0.10
    metric: drawdown
    name: drawdown_hard
    tier: 2
  - unit: decimal
    value: 0.10
    metric: single_name_weight
    name: single_name_cap
effective_date: 2026-01-15
policy_version: "2026-01-15"
schema_version: 1
"""

TEXTBOOK_POLICY_TIGHTER_CAP = """\
schema_version: 1
policy_version: "2026-02-01"
effective_date: 2026-02-01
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
  - name: single_name_cap
    metric: single_name_weight
    value: 0.08
    unit: decimal
"""
