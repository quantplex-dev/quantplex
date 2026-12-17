"""quantplex[risk] stays a read-only measurement extra.

Portfolio construction and convex or linear allocation solvers are outside
that extra. ``scipy.optimize`` is part of SciPy and is not one of those
packages.
"""

from __future__ import annotations

import ast
import importlib.metadata
import re
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src" / "quantplex"

# Distribution names on PyPI. ``pyportfolioopt`` is the project name of
# PyPortfolioOpt; its import name is ``pypfopt``.
FORBIDDEN_DISTRIBUTIONS = {
    "cvxopt",
    "cvxportfolio",
    "cvxpy",
    "ecos",
    "financepy",
    "pyportfolioopt",
    "riskfolio-lib",
    "skfolio",
}
FORBIDDEN_IMPORTS = {
    "cvxopt",
    "cvxportfolio",
    "cvxpy",
    "ecos",
    "financepy",
    "pypfopt",
    "pyportfolioopt",
    "riskfolio",
    "skfolio",
}


def _normalize(name: str) -> str:
    base = name.split(";", 1)[0].strip()
    base = re.split(r"[<>=!~\s\[]", base, maxsplit=1)[0]
    return re.sub(r"[-_.]+", "-", base).lower()


def _risk_specs() -> list[str]:
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    return project["project"]["optional-dependencies"]["risk"]


def _runtime_closure() -> set[str]:
    requires = importlib.metadata.requires("quantplex") or []
    stack = [
        _normalize(requirement)
        for requirement in requires
        if 'extra == "risk"' in requirement or "extra == 'risk'" in requirement
    ]
    closure: set[str] = set()
    while stack:
        name = stack.pop()
        if name in closure:
            continue
        closure.add(name)
        try:
            dependency_requires = importlib.metadata.requires(name) or []
        except importlib.metadata.PackageNotFoundError:
            continue
        for requirement in dependency_requires:
            if "extra ==" in requirement:
                continue
            stack.append(_normalize(requirement))
    return closure


def test_scipy_optimize_is_not_a_forbidden_solver() -> None:
    assert "scipy" not in FORBIDDEN_DISTRIBUTIONS
    assert "scipy" not in FORBIDDEN_IMPORTS


def test_risk_extra_does_not_name_allocation_solvers() -> None:
    names = {_normalize(spec) for spec in _risk_specs()}
    assert names.isdisjoint(FORBIDDEN_DISTRIBUTIONS)
    assert "statsmodels" in names
    assert "arch" in names


def test_package_source_does_not_import_allocation_solvers() -> None:
    offenders: list[str] = []
    for path in SRC.rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            modules: list[str] = []
            if isinstance(node, ast.Import):
                modules = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                modules = [node.module]
            for module in modules:
                top = module.split(".", 1)[0]
                if top in FORBIDDEN_IMPORTS:
                    offenders.append(f"{path.relative_to(ROOT)} imports {module}")
    assert offenders == []


def test_resolved_risk_tree_has_no_allocation_solvers() -> None:
    closure = _runtime_closure()
    assert closure.isdisjoint(FORBIDDEN_DISTRIBUTIONS)
    try:
        importlib.metadata.version("arch")
    except importlib.metadata.PackageNotFoundError:
        return
    assert "statsmodels" in closure
    assert "scipy" in closure
