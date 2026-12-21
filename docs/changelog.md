(changelog)=
# Changelog

```python
import quantplex as qpx
```

(changelog-unreleased)=
## Unreleased

The same notes are in the repository file `CHANGELOG.md`.

- `quantplex.risk` imports with the standard library only. Framework subpackages load on access and name the `quantplex[risk]` install when that extra is missing. Book-core calculations are unchanged: this release still has none. The flat names reserved for them are recorded in the conventions.
- `quantplex.risk.schema` defines frozen contracts for positions and ETF constituents, `TableSpec` column units, identifier labels, and `RunRecord` provenance. Importing the subpackage still requires the `risk` extra. Run records are immutable, table hashes are canonical across pandas versions, and identifier labels are stored in canonical form.
- `quantplex.risk.schema.FactorModelBundle` holds exposures, factor returns, factor covariance, and specific risk, with explicit return units and covariance annualisation. `quantplex.risk.adapters` freezes positions and factor-model protocols and a vendor-neutral flat-file adapter.
- `quantplex.risk.policy` loads declarative YAML limits against the packaged `policy.schema.json` document. The loader rejects YAML 1.1 footguns with line-level errors, records a canonical policy checksum on `RunRecord`, and diffs policy versions.
- `quantplex.risk.policy.evaluate_policy` reports tiered drawdown state, stop-loss alerts, re-entry status, and concentration breaches at an explicit `as_of`. Drawdown is `(nav - hwm) / hwm`. Outputs carry the policy version, checksum, evidence rows, and a `RunRecord`. The evaluator does not emit orders. Fixed `stop_loss` alerts use `reference_nav`. Re-entry to `eligible_for_reentry` requires that a hard breach is no longer in force.

(changelog-0-0-2)=
## 0.0.2 - 2026-12-09

- Documentation is built with Sphinx and published at <https://docs.quantplex.org>. The pages use `import quantplex as qpx`.
- Source distributions exclude `docs/`, `examples/`, `_build/` trees, and `.github/`. The wheel still contains only the `quantplex` package.
- The package summary is "Python for Professional Quants". Homepage and Documentation URLs are unchanged, and the source link is named Repository (`https://github.com/quantplex-dev/quantplex`).
- Publishing documentation to `gh-pages` authenticates with HTTP Basic `x-access-token`. A missing `gh-pages` branch (git exit 2) is still created; any other lookup error stops the job.

(changelog-0-0-1)=
## 0.0.1

Placeholder package. The only public name is `__version__`.
