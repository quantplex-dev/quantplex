"""Packaged schema resources for the read-only risk framework.

``policy.schema.json`` is the source of truth for YAML policy files. The
JSON document is shipped inside the wheel. Importing this package does not
load the schema; callers that need it use :mod:`quantplex.risk.schema.policy`.
"""
