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
- `quantplex.risk.stress` measures ex-ante VaR and expected shortfall by filtered historical simulation with an EWMA filter or an `arch` GARCH(1,1) model. Returns are decimal at the public API. GARCH is fitted on percent returns and every output is converted back to decimal. Estimation for date `t` uses observations strictly before `t`. VaR and ES follow the loss-sign convention on `L = -return`.
- `quantplex.risk.stress` backtests VaR forecasts with Kupiec proportion-of-failures and Christoffersen independence and conditional-coverage tests. The identity `0 * log(0) = 0` keeps the zero-exception cases finite. Christoffersen reports `undefined` or `insufficient_data` when transition counts cannot support the test. `basel_traffic_light` is scoped to 250 observations at 99% VaR. `binomial_traffic_light` derives zones for any window from binomial cut-offs.

(changelog-0-0-2)=
## 0.0.2 - 2026-12-09

- Documentation is built with Sphinx and published at <https://docs.quantplex.org>. The pages use `import quantplex as qpx`.
- Source distributions exclude `docs/`, `examples/`, `_build/` trees, and `.github/`. The wheel still contains only the `quantplex` package.
- The package summary is "Python for Professional Quants". Homepage and Documentation URLs are unchanged, and the source link is named Repository (`https://github.com/quantplex-dev/quantplex`).
- Publishing documentation to `gh-pages` authenticates with HTTP Basic `x-access-token`. A missing `gh-pages` branch (git exit 2) is still created; any other lookup error stops the job.

(changelog-0-0-1)=
## 0.0.1

Placeholder package. The only public name is `__version__`.
