(changelog)=
# Changelog

```python
import quantplex as qpx
```

(changelog-unreleased)=
## Unreleased

The same notes are in the repository file `CHANGELOG.md`.

(changelog-fixed)=
### Fixed

- Publishing documentation to `gh-pages` authenticates with HTTP Basic `x-access-token`, the header Actions checkout uses. A missing `gh-pages` branch (git exit 2) is still created; any other lookup error stops the job.

- Documentation is built with Sphinx and published at <https://docs.quantplex.org>.
- Packaging excludes `docs/`, `examples/`, `_build/` trees, and `.github/` from the source distribution. The wheel still contains only the `quantplex` package.
- The conventional import `import quantplex as qpx` is documented for the next release after the 0.0.1 placeholder.

(changelog-0-0-1)=
## 0.0.1

Placeholder package. The only public name is `__version__`.
