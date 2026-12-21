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
- `quantplex.dates.year_fraction` returns a year fraction for an explicit day count. `quantplex.risk.derivatives` prices European options, reports analytic Greeks with required unit arguments, and solves implied volatility with explicit failure modes. Importing the derivatives subpackage requires the `risk` extra.
- `quantplex.risk.derivatives` revalues European options on an explicit spot-by-vol grid and reports delta-only and delta-gamma diagnostics beside the full-revaluation P&L. Validate-only SVI checks report raw parameter bounds, Durrleman's butterfly condition, and calendar monotonicity of total variance. Optional `calibrate_svi` is a seeded multi-start diagnostic and then runs the same checks.
- `quantplex.risk.derivatives` reports a European expiry ladder, pin-risk proximity, and a gamma-profile diagnostic on an explicit spot grid. `YieldCurve` prices cashflows and bonds under explicit compounding, interpolation, and day-count conventions. DV01 and key-rate DV01 are P&L for a +1bp move. FX delta is base-currency P&L for a stated percentage foreign appreciation.

(changelog-0-0-2)=
## 0.0.2 - 2026-12-09

- Documentation is built with Sphinx and published at <https://docs.quantplex.org>. The pages use `import quantplex as qpx`.
- Source distributions exclude `docs/`, `examples/`, `_build/` trees, and `.github/`. The wheel still contains only the `quantplex` package.
- The package summary is "Python for Professional Quants". Homepage and Documentation URLs are unchanged, and the source link is named Repository (`https://github.com/quantplex-dev/quantplex`).
- Publishing documentation to `gh-pages` authenticates with HTTP Basic `x-access-token`. A missing `gh-pages` branch (git exit 2) is still created; any other lookup error stops the job.

(changelog-0-0-1)=
## 0.0.1

Placeholder package. The only public name is `__version__`.
