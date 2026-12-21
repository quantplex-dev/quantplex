(policy-schema)=
# Policy and limits

```python
import quantplex as qpx
```

(policy-status)=
## Status

`quantplex.risk.policy` loads a declarative YAML policy. Importing that subpackage requires the `risk` extra. `import quantplex` and `import quantplex.risk` stay dependency-free.

The packaged `policy.schema.json` document is the source of truth. Validation uses a JSON Schema validator. A policy records `schema_version`, `policy_version`, and `effective_date`. `effective_date` is a calendar date or a timezone-aware timestamp. A timezone-naive timestamp is rejected.

Numeric limits are plain numbers. Each limit names an explicit `unit`: `decimal`, `percent`, `bps`, or `currency`. A unit suffix such as `5%` is rejected.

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

(policy-yaml)=
## Strict YAML

PyYAML implements YAML 1.1. That dialect reads `1e-2` as a string, `NO` as false, and `1:30` as the integer 90. Duplicate keys overwrite in silence. The policy loader rejects those forms and reports the line number.

Only unquoted `true` and `false` are booleans. `yes`, `no`, `on`, `off`, `y`, and `n` are rejected. Scientific notation without a decimal point is rejected; write `1.0e-2` or `0.01`. Schema errors also report the line number and the field path.

(policy-audit)=
## Checksum and diff

The canonical checksum of a policy ignores YAML whitespace, comments, and key ordering. A `RunRecord` can store that checksum so a later table can be traced to the exact policy mapping. `diff_policies` returns a deterministic list of field-path changes between two policy versions.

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
   quantplex.risk.policy.dump_policy
   quantplex.risk.policy.diff_policies
   quantplex.risk.policy.policy_checksum
   quantplex.risk.schema.load_policy_schema
```
