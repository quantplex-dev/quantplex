(policy-schema)=
# Policy and limits

```python
import quantplex as qpx
```

(policy-status)=
## Status

`quantplex.risk.policy` loads a declarative YAML policy. Importing that subpackage requires the `risk` extra. `import quantplex` and `import quantplex.risk` stay dependency-free.

The packaged `policy.schema.json` document is the source of truth. Validation uses a JSON Schema validator. Python also checks unique limit names, finite values, calendar validity, NFC labels, and UTC timestamps. A policy records `schema_version`, `policy_version`, and `effective_date`. `schema_version` is the integer `1`, not `1.0`. `effective_date` is a calendar date or an RFC 3339 timestamp. A timezone-naive timestamp is rejected. An aware timestamp is stored in UTC, so `2026-12-21T10:00:00+01:00` and `2026-12-21T09:00:00Z` are the same instant.

Numeric limits are plain finite numbers. Each limit names an explicit `unit`: `decimal`, `percent`, `bps`, `currency`, or `days`. A unit suffix such as `5%` is rejected. An optional `direction` of `upper`, `lower`, or `abs` is reserved for later monitoring. An optional root `models` object holds calibration settings so those parameters stay out of `limits`. Phase 1 policies that omit `direction`, `days`, and `models` remain valid.

(policy-example)=
## Textbook example

The example below is a simple tiered drawdown limit and a simple single-name concentration cap. It is a teaching fixture, not a live mandate.

```yaml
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
```

`load_policy` reads a filesystem path. `load_policy_yaml` reads YAML text.

(yaml-11-footguns)=
## Pitfall: YAML 1.1 footguns

PyYAML implements YAML 1.1. That dialect reads `1e-2` as a string, `NO` as false, and `1:30` as the integer 90. Duplicate keys overwrite in silence. The figures on this page come from `examples/pitfalls/yaml_11_footguns.py`. The test suite runs that script.

```text
PyYAML safe_load('1e-2') -> '1e-2'
PyYAML safe_load('NO') -> False
PyYAML safe_load('1:30') -> 90
PyYAML safe_load('5%') -> '5%'
PyYAML duplicate keys -> {'a': 2}
```

The policy loader rejects those forms and reports the line number. Only unquoted `true` and `false` are booleans. `yes`, `no`, `on`, `off`, `y`, and `n` are rejected. Scientific notation without a decimal point is rejected; write `1.0e-2` or `0.01`. Anchors, aliases, merge keys, and explicit tags are rejected before any expansion. Schema errors also report the line number, column, and field path.

(policy-yaml)=
## Strict YAML

Only unquoted `true` and `false` are booleans. `yes`, `no`, `on`, `off`, `y`, and `n` are rejected. Scientific notation without a decimal point is rejected; write `1.0e-2` or `0.01`. Schema errors also report the line number and the field path.

(policy-audit)=
## Checksum and diff

The canonical checksum of a policy is the SHA-256 of the canonical mapping, not of the raw YAML text. It ignores YAML whitespace, comments, and key ordering. A `RunRecord` can store that checksum so a later table can be traced to the exact policy mapping. A policy-free run record leaves `policy_checksum` unset. `diff_policies` matches limits by unique name and returns a deterministic list of field-path changes between two policy versions.

(policy-planned)=
## Planned for 0.2.0

:::{admonition} Planned for 0.2.0
:class: attention

Breach evaluation against a loaded policy is planned as a later monitoring step. This page does not give a signature. Loading a policy does not choose holdings and does not emit orders.
:::

(policy-api)=
## API

```{eval-rst}
.. autosummary::

   quantplex.risk.policy.Policy
   quantplex.risk.policy.PolicyLimit
   quantplex.risk.policy.load_policy
   quantplex.risk.policy.load_policy_yaml
   quantplex.risk.policy.dump_policy
   quantplex.risk.policy.diff_policies
   quantplex.risk.policy.policy_checksum
   quantplex.risk.schema.load_policy_schema
```
