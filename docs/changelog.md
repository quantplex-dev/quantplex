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
- `quantplex.risk.tracking` measures independent live, target, and simulated P&L in base currency, the three telescoping attribution effects, an explicit unexplained ledger row, and annualised tracking error for `L-T`, `L-S`, and `S-T`. FX translation, return unit, annualisation factor, and `ddof` are declared. Cross-book marks and target/simulated starting holdings are checked, book-level cash flows stay on a dedicated detail row, and import of the subpackage requires the `risk` extra.

(changelog-0-0-2)=
## 0.0.2 - 2026-12-09

- Documentation is built with Sphinx and published at <https://docs.quantplex.org>. The pages use `import quantplex as qpx`.
- Source distributions exclude `docs/`, `examples/`, `_build/` trees, and `.github/`. The wheel still contains only the `quantplex` package.
- The package summary is "Python for Professional Quants". Homepage and Documentation URLs are unchanged, and the source link is named Repository (`https://github.com/quantplex-dev/quantplex`).
- Publishing documentation to `gh-pages` authenticates with HTTP Basic `x-access-token`. A missing `gh-pages` branch (git exit 2) is still created; any other lookup error stops the job.

(changelog-0-0-1)=
## 0.0.1

Placeholder package. The only public name is `__version__`.
