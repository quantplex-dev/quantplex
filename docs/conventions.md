(conventions)=
# Conventions

```python
import quantplex as qpx
```

(conventions-status)=
## Status

quantplex 0.0.2 does not apply the book-core calculation rules on this page. There is no book-core function to apply them to. They are written down so the first working release has one place to point at, and so other pages can link here instead of repeating them.

`import quantplex.risk` loads a namespace and does not import NumPy. Framework subpackages load on access. `quantplex.risk.schema` defines table contracts, identifier labels, run records, and a factor-model bundle. `quantplex.risk.adapters` defines positions and factor-model protocols. `quantplex.risk.policy` loads declarative YAML limits and evaluates those limits against a NAV history. Exposure, tracking, and stress calculations are not in this release.

(conventions-layers)=
## Two layers

:::{admonition} Planned for 0.1.0 and 0.2.0
:class: attention

QuantPlex has two layers.

The book core uses plain Python lists and floats. A missing observation is `None`. It has no runtime dependencies. `pip install quantplex` stays dependency-free.

The risk framework uses pandas tables. Missing data follows an explicit `on_missing` policy. A gap is NaN or pandas `NA`, not `None`. The framework requires the `risk` extra: `pip install "quantplex[risk]"`. That extra's direct dependencies are NumPy, pandas, SciPy, PyYAML, jsonschema, arch, and statsmodels.

Framework types live in their subpackages. A drawdown-limit type is planned for `quantplex.risk.policy`, not as a flat name on `quantplex.risk`. The flat names reserved for the book core on `quantplex.risk` are `annualised_vol`, `downside_deviation`, `rolling_vol`, `sharpe_ratio`, `max_drawdown`, `recovery_date`, `longest_losing_streak`, and `tail_quantile`. `simple_returns` and `log_returns` belong to `quantplex.returns`, not `quantplex.risk`. Those functions are not in this release. This page does not give their signatures.

The conventional import is `import quantplex as qpx`.
:::

(conventions-inputs)=
## Inputs

:::{admonition} Planned for 0.1.0
:class: attention

Book-core prices and returns are planned to be ordinary Python lists of numbers. The book core is not planned to depend on pandas or NumPy. The risk framework is a separate layer and requires the `risk` extra ({ref}`conventions-layers`). These pages use pandas and NumPy only to show naive results.
:::

(conventions-nan)=
## NaN and gaps

:::{admonition} Planned for 0.1.0 and 0.2.0
:class: attention

Missing data is planned to stay missing. Nothing is filled in silence. A gap is not a return of zero and not a return of −100%.

In the book core, an empty field becomes `None`. In the risk framework, a gap stays NaN or pandas `NA`, and the caller passes an explicit `on_missing` policy ({ref}`conventions-layers`). This page does not give a signature for that policy.
:::

The risk framework schema accepts `on_missing="raise"` and `on_missing="propagate"`. Sums never skip NaN or pandas `NA` in silence. `raise` rejects a missing value. `propagate` returns NaN. Skipping is not a policy.

The effect of filling or skipping a gap, measured with pandas and NumPy, is {ref}`sharpe-missing-data`.

(conventions-schema)=
## Table contracts

`quantplex.risk.schema` holds the read-only table contracts. Importing it requires the `risk` extra.

A `FactorModelBundle` holds exposures, factor returns, factor covariance, and specific risk. `specific_risk` is volatility, not variance. Covariance must be symmetric and positive semi-definite. Identifiers and factor names must align, and `specific_risk` is aligned to exposures by identifier. The bundle declares a return unit and a covariance annualisation factor in periods per year (`1` annual, `252` daily). Mixing declared decimal and percent units, or mixing horizons, raises. The library does not infer a unit from value magnitudes. `total_risk` and `decompose` report systematic plus specific variance and attach a `RunRecord` to the output tables.

`quantplex.risk.adapters` defines the positions and factor-model protocols used by Phase 1 measurement, plus a vendor-neutral flat-file adapter.

`quantplex.risk.policy` loads a declarative YAML policy. The packaged `policy.schema.json` document is the source of truth. Numeric limits are plain numbers with an explicit `unit` of `decimal`, `percent`, `bps`, `currency`, or `days`. The loader rejects YAML 1.1 footguns, including `1e-2`, `5%`, `NO`, and `1:30`, and reports the line number. A canonical checksum of the policy mapping can be stored on a `RunRecord`. Policy-free run records leave that checksum unset.

Policy monitoring is a pure function of a NAV history, a validated policy, and an explicit `as_of`. The high-water mark is the cumulative peak of NAV through `as_of`. Current drawdown is `(nav - hwm) / hwm`, a signed decimal return that is `0.0` at the peak and negative below the peak. Drawdown tiers, stop-loss alerts, re-entry status, and concentration shares are reported with evidence rows. A fixed `stop_loss` is measured against `reference_nav`, not against the high-water mark. The evaluator does not emit orders.

A `TableSpec` declares, for every column, the name, dtype, nullability, and an explicit unit. Units include a currency amount, a decimal return, a percent return, shares, a weight as a decimal fraction, a factor exposure, a decimal variance or volatility, and a percent variance or volatility. Validation also checks index uniqueness and timezone. Errors name the column or the constraint.

`Positions` and `Constituents` are frozen. Construction copies the caller's frame and marks the stored copy read-only, including after the run record is attached. Access returns a fresh copy, so mutating the source frame or a returned frame does not change the contract.

`as_of` is a `datetime.date` or a timezone-aware timestamp. A timezone-naive `datetime` or `Timestamp` is rejected. An aware timestamp is stored in UTC. Mixing a calendar date with a timezone-aware timestamp raises rather than comparing unequal in silence.

Every output table carries a `RunRecord`: the hash of that exact table, input hashes, library and dependency versions, parameters including conventions and seed, snapshot metadata, and a caller-supplied timezone-aware UTC timestamp. Identical inputs produce identical records. The library does not fill the timestamp from the clock. If pandas `attrs` carries a record onto a derived table, verification recomputes the table hash and the record hash and rejects the record as stale.

`series_from_list` and `list_from_series` convert between a book-core list, where a gap is `None`, and a framework series, where a gap is NaN.

(conventions-identifiers)=
## Identifier labels

ISIN, FIGI, CUSIP, SEDOL, and ticker are vendor-neutral labels. The schema checks format and, where the scheme defines one, the check digit. Examples use synthetic labels with valid check digits.

Identifier master data, including CUSIP and SEDOL, is licensed. Obtaining, storing, and using that data is the caller's own licensing responsibility. QuantPlex does not ship identifier master data.

(conventions-keyword)=
## Keyword-only assumptions

:::{admonition} Planned for 0.1.0
:class: attention

A parameter that states an assumption about the market or about a risk policy is planned to be keyword-only and to have no default. That includes a risk-free rate, the number of periods in a year, a day-count basis, a quantile level, and a tolerance. Leaving one out is planned to raise `TypeError` before the function body runs. A switch that only selects a stricter or a looser presentation may have a default, and the planned default is the strict choice.
:::

(conventions-prices)=
## Bad prices

:::{admonition} Planned for 0.1.0
:class: attention

A price that is zero, negative, or not finite is planned to be rejected with `ValueError` by the first function that receives it. The package does not do this today: it has no price function.
:::
