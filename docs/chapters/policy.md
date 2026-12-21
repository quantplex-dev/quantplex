(policy-schema)=
# Policy and limits

```python
import quantplex as qpx
```

(policy-status)=
## Status

`quantplex.risk.policy` loads a declarative YAML policy and evaluates that policy against a NAV history. Importing that subpackage requires the `risk` extra. `import quantplex` and `import quantplex.risk` stay dependency-free.

The packaged `policy.schema.json` document is the source of truth. Validation uses a JSON Schema validator. Python also checks unique limit names, finite values, calendar validity, NFC labels, and UTC timestamps. A policy records `schema_version`, `policy_version`, and `effective_date`. `schema_version` is the integer `1`, not `1.0`. `effective_date` is a calendar date or an RFC 3339 timestamp. A timezone-naive timestamp is rejected. An aware timestamp is stored in UTC, so `2026-12-21T10:00:00+01:00` and `2026-12-21T09:00:00Z` are the same instant.

Numeric limits are plain finite numbers. Each limit names an explicit `unit`: `decimal`, `percent`, `bps`, `currency`, or `days`. A unit suffix such as `5%` is rejected. An optional `direction` of `upper`, `lower`, or `abs` is reserved for later monitoring. An optional root `models` object holds calibration settings so those parameters stay out of `limits`. Phase 1 policies that omit `direction`, `days`, and `models` remain valid.

Monitoring is read-only. `evaluate_policy` reports state, alerts, and breaches. It does not choose holdings and does not emit orders.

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

(policy-monitoring)=
## Monitoring contract

`evaluate_policy(history, policy, as_of, ...)` is a pure function. `as_of` is required. The library never reads the clock. Re-running from the same history, policy, and `as_of` reproduces the same state, breach rows, evidence rows, table hashes, and `RunRecord` hashes.

The high-water mark at `as_of` is the cumulative peak of the NAV curve from the first history date through `as_of`. An optional `initial_hwm` seeds that peak with a value observed before the window. Current drawdown is `(nav - hwm) / hwm`. The value is `0.0` at a peak and negative below the peak. The recorded unit is `decimal_return`.

Policy drawdown limits are positive magnitudes, matching the textbook schema. A tier is reached when the decline from the peak, `-drawdown`, is greater than or equal to the limit. Boundary equality counts as reaching the tier: the comparison is the floating-point test `decline >= threshold`. The active tier is the highest reached tier, or `0` when none has been reached.

Stop-loss metrics use the same limit fields. `trailing_stop` measures decline from the high-water mark. `stop_loss` measures decline from the first NAV in the window, or from `reference_nav` when supplied. A fixed `stop_loss` is not a high-water-mark drawdown tier. `position_trailing_stop` and `position_stop_loss` apply the same rules per identifier and require `position_history`. Position stops are evaluated only on dates where the position history exists.

Concentration metrics compare absolute decimal weights. `single_name_weight` is one identifier. `issuer_weight` sums names that share an `issuer`. `counterparty_weight` and `counterparty_exposure` sum names that share a `counterparty`. When holdings omit `weight`, each weight is `market_value / sum(abs(market_value))`. Grouped shares sum `abs(weight)`. A grouping column is required only when the policy has a rule for that metric. A cap is breached when the share is greater than or equal to the limit.

Unknown metric names are rejected. Breach tables keep a per-row `limit_unit` and `observed_unit`. Table-level `quantplex_units` omit the heterogeneous value columns `observed`, `threshold`, `decline`, and `limit_value`.

Every output records `policy_version`, `policy_checksum`, `initial_hwm`, and the resolved `reference_nav`. Breach and evidence tables carry `quantplex_units` and a `RunRecord`. Caller-supplied `input_hashes` that collide with the reserved keys `history`, `policy`, `holdings`, or `position_history` are rejected. Holdings hashes are independent of row order.

Empty, unsorted, or duplicate-date histories are rejected. Non-positive NAVs and NaN or infinite values are rejected. `as_of` before the history start is rejected.

(policy-reentry)=
## Re-entry status

Re-entry status is a deterministic state machine: `active`, `restricted`, `halted`, `cooldown`, and `eligible_for_reentry`. Soft drawdown tiers produce `restricted`. Hard drawdown tiers and stop-loss alerts produce `halted`.

Cooldown and recovery limits prevent an immediate return to `active`:

- `metric: reentry_cooldown`, `unit: days` — calendar days after the halt date.
- `metric: reentry_recovery`, ratio unit — decline must recover to this tighter band.

When those limits are absent, status follows the current drawdown tier with no cooldown.

| From | Condition | To |
| --- | --- | --- |
| `active` / `restricted` | hard drawdown tier or stop-loss | `halted` |
| `active` | soft drawdown tier | `restricted` |
| `halted` / `cooldown` | still in a hard breach | `halted` or `cooldown`, and `halt_date` resets |
| `halted` / `cooldown` | cooldown elapsed, recovered, and not in a hard breach | `eligible_for_reentry` |
| `eligible_for_reentry` | recovered through the soft tier | `active` |
| `eligible_for_reentry` | decline back through the recovery band | `cooldown` |

A transition to `eligible_for_reentry` requires that the book is no longer in a hard breach.

(policy-reentry-whipsaw)=
## Pitfall: re-entry whipsaw

A naive rule that sets status from the current drawdown alone flips whenever NAV oscillates around the trigger. The figures on this page come from `examples/pitfalls/policy_reentry_whipsaw.py`. The test suite runs that script.

The NAV path is `100.0`, `95.0`, `95.1`, `94.9`, `95.2`, `94.8`. The high-water mark stays `100.0`. A 5 percent trigger with no cooldown produces:

```text
naive statuses: active, halted, active, halted, active, halted
naive transitions: 5
```

The same path under policy re-entry rules, with recovery at 3 percent and a cooldown of 3 days, produces:

```text
policy statuses: active, halted, cooldown, cooldown, cooldown, cooldown
policy transitions: 2
```

The hysteresis band and the cooldown keep the status from flipping on every print through the trigger.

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
   quantplex.risk.policy.evaluate_policy
   quantplex.risk.policy.high_water_mark
   quantplex.risk.policy.current_drawdown
   quantplex.risk.policy.evaluate_drawdown_tiers
   quantplex.risk.policy.evaluate_stop_losses
   quantplex.risk.policy.evaluate_reentry_status
   quantplex.risk.policy.evaluate_concentration
   quantplex.risk.policy.PolicyEvaluation
   quantplex.risk.schema.load_policy_schema
```
