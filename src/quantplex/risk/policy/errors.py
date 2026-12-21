"""Errors for YAML policy loading and read-only policy monitoring."""

from __future__ import annotations

from quantplex.risk.schema.errors import SchemaError
from quantplex.risk.schema.policy import PolicyError as PolicyError


class PolicyMonitorError(SchemaError):
    """A policy evaluation input or monitoring rule failed validation."""


__all__ = ["PolicyError", "PolicyMonitorError"]
