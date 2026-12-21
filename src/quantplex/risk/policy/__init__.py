"""Read-only policy loading, checksums, diffs, and monitoring.

YAML policies are validated against the packaged JSON Schema. Monitoring
evaluates a validated policy against a NAV history at an explicit
``as_of``. Importing the subpackage requires the ``risk`` extra.

``import quantplex`` and ``import quantplex.risk`` stay dependency-free.
This module loads limits and reports breaches. It does not choose
holdings or emit orders.
"""

from __future__ import annotations

from quantplex.risk import _optional

_optional.require_risk_extra("quantplex.risk.policy")

from quantplex.risk.policy.concentration import CONCENTRATION_UNIT as CONCENTRATION_UNIT
from quantplex.risk.policy.concentration import ConcentrationRow as ConcentrationRow
from quantplex.risk.policy.concentration import evaluate_concentration as evaluate_concentration
from quantplex.risk.policy.drawdown import DRAWDOWN_CONVENTION as DRAWDOWN_CONVENTION
from quantplex.risk.policy.drawdown import DRAWDOWN_UNIT as DRAWDOWN_UNIT
from quantplex.risk.policy.drawdown import DrawdownSnapshot as DrawdownSnapshot
from quantplex.risk.policy.drawdown import current_drawdown as current_drawdown
from quantplex.risk.policy.drawdown import drawdown_path as drawdown_path
from quantplex.risk.policy.drawdown import evaluate_drawdown_tiers as evaluate_drawdown_tiers
from quantplex.risk.policy.drawdown import high_water_mark as high_water_mark
from quantplex.risk.policy.engine import PolicyEvaluation as PolicyEvaluation
from quantplex.risk.policy.engine import PolicyState as PolicyState
from quantplex.risk.policy.engine import evaluate_policy as evaluate_policy
from quantplex.risk.policy.errors import PolicyMonitorError as PolicyMonitorError
from quantplex.risk.policy.policy_io import PolicyChange as PolicyChange
from quantplex.risk.policy.policy_io import diff_policies as diff_policies
from quantplex.risk.policy.policy_io import dump_policy as dump_policy
from quantplex.risk.policy.policy_io import load_policy as load_policy
from quantplex.risk.policy.policy_io import load_policy_yaml as load_policy_yaml
from quantplex.risk.policy.policy_io import policy_checksum as policy_checksum
from quantplex.risk.policy.status import REENTRY_STATUSES as REENTRY_STATUSES
from quantplex.risk.policy.status import ReentrySnapshot as ReentrySnapshot
from quantplex.risk.policy.status import evaluate_reentry_status as evaluate_reentry_status
from quantplex.risk.policy.stops import StopAlert as StopAlert
from quantplex.risk.policy.stops import evaluate_stop_losses as evaluate_stop_losses
from quantplex.risk.schema.policy import Policy as Policy
from quantplex.risk.schema.policy import PolicyError as PolicyError
from quantplex.risk.schema.policy import PolicyLimit as PolicyLimit
from quantplex.risk.schema.policy import load_policy_schema as load_policy_schema

__all__ = [
    "CONCENTRATION_UNIT",
    "DRAWDOWN_CONVENTION",
    "DRAWDOWN_UNIT",
    "REENTRY_STATUSES",
    "ConcentrationRow",
    "DrawdownSnapshot",
    "Policy",
    "PolicyChange",
    "PolicyError",
    "PolicyEvaluation",
    "PolicyLimit",
    "PolicyMonitorError",
    "PolicyState",
    "ReentrySnapshot",
    "StopAlert",
    "current_drawdown",
    "diff_policies",
    "drawdown_path",
    "dump_policy",
    "evaluate_concentration",
    "evaluate_drawdown_tiers",
    "evaluate_policy",
    "evaluate_reentry_status",
    "evaluate_stop_losses",
    "high_water_mark",
    "load_policy",
    "load_policy_schema",
    "load_policy_yaml",
    "policy_checksum",
]
