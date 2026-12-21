"""Read-only policy loading, checksums, and diffs.

YAML policies are validated against the packaged JSON Schema. Importing
the subpackage requires the ``risk`` extra.

``import quantplex`` and ``import quantplex.risk`` stay dependency-free.
This module loads limits. It does not choose holdings or emit orders.
"""

from __future__ import annotations

from quantplex.risk import _optional

_optional.require_risk_extra("quantplex.risk.policy")

from quantplex.risk.policy.policy_io import PolicyChange as PolicyChange
from quantplex.risk.policy.policy_io import diff_policies as diff_policies
from quantplex.risk.policy.policy_io import dump_policy as dump_policy
from quantplex.risk.policy.policy_io import load_policy as load_policy
from quantplex.risk.policy.policy_io import load_policy_yaml as load_policy_yaml
from quantplex.risk.policy.policy_io import policy_checksum as policy_checksum
from quantplex.risk.schema.policy import Policy as Policy
from quantplex.risk.schema.policy import PolicyError as PolicyError
from quantplex.risk.schema.policy import PolicyLimit as PolicyLimit
from quantplex.risk.schema.policy import load_policy_schema as load_policy_schema

__all__ = [
    "Policy",
    "PolicyChange",
    "PolicyError",
    "PolicyLimit",
    "diff_policies",
    "dump_policy",
    "load_policy",
    "load_policy_schema",
    "load_policy_yaml",
    "policy_checksum",
]
