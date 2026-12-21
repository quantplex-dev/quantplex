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
    "clarabel",
    "cvxopt",
    "cvxportfolio",
    "cvxpy",
    "ecos",
    "financepy",
    "highspy",
    "ortools",
    "osqp",
    "pulp",
    "pyportfolioopt",
    "qpsolvers",
    "riskfolio-lib",
    "scs",
    "skfolio",
}
FORBIDDEN_IMPORTS = {
    "clarabel",
    "cvxopt",
    "cvxportfolio",
    "cvxpy",
    "ecos",
    "financepy",
    "highspy",
    "ortools",
    "osqp",
    "pulp",
    "pypfopt",
    "pyportfolioopt",
    "qpsolvers",
    "riskfolio",
    "scs",
    "skfolio",
}
SCIPY_SOLVERS = {"linprog", "milp"}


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


def _dotted(node: ast.AST) -> str | None:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        base = _dotted(node.value)
        if base is None:
            return None
        return f"{base}.{node.attr}"
    return None


def _import_string(node: ast.AST) -> str | None:
    if not isinstance(node, ast.Call) or not node.args:
        return None
    func = _dotted(node.func)
    if func not in {"importlib.import_module", "import_module", "__import__"}:
        return None
    argument = node.args[0]
    if isinstance(argument, ast.Constant) and isinstance(argument.value, str):
        return argument.value
    return None


def solver_violations(source: str) -> list[str]:
    """Return blocked imports, solver calls, and dynamic imports in ``source``."""
    tree = ast.parse(source)
    found: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                top = alias.name.split(".", 1)[0]
                if top in FORBIDDEN_IMPORTS:
                    found.append(f"import {alias.name}")
        elif isinstance(node, ast.ImportFrom) and node.module:
            top = node.module.split(".", 1)[0]
            if top in FORBIDDEN_IMPORTS:
                found.append(f"from {node.module} import")
            if node.module == "scipy.optimize":
                for alias in node.names:
                    if alias.name in SCIPY_SOLVERS:
                        found.append(f"from scipy.optimize import {alias.name}")
        dotted = _dotted(node)
        if dotted in {f"scipy.optimize.{name}" for name in SCIPY_SOLVERS}:
            found.append(dotted)
        target = _import_string(node)
        if target is not None:
            top = target.split(".", 1)[0]
            if top in FORBIDDEN_IMPORTS:
                found.append(f"dynamic {target}")
    return found


def test_scipy_optimize_is_not_a_forbidden_solver() -> None:
    assert "scipy" not in FORBIDDEN_DISTRIBUTIONS
    assert "scipy" not in FORBIDDEN_IMPORTS
    assert solver_violations("import scipy.optimize\n") == []


def test_scanner_catches_solvers_and_dynamic_imports() -> None:
    assert solver_violations("import scipy.optimize\nscipy.optimize.linprog(None)\n")
    assert solver_violations("scipy.optimize.milp(None)\n")
    assert solver_violations("from scipy.optimize import linprog\n")
    assert solver_violations("import importlib\nimportlib.import_module('cvxpy')\n")
    assert solver_violations("import importlib\nimportlib.import_module('osqp.interface')\n")
    assert solver_violations("__import__('qpsolvers')\n")
    assert solver_violations("import clarabel\n")
    assert any("linprog" in item for item in solver_violations("scipy.optimize.linprog(c)\n"))


def test_risk_extra_does_not_name_allocation_solvers() -> None:
    names = {_normalize(spec) for spec in _risk_specs()}
    assert names.isdisjoint(FORBIDDEN_DISTRIBUTIONS)
    assert "statsmodels" in names
    assert "arch" in names


def test_package_source_does_not_import_allocation_solvers() -> None:
    offenders: list[str] = []
    for path in SRC.rglob("*.py"):
        for item in solver_violations(path.read_text(encoding="utf-8")):
            offenders.append(f"{path.relative_to(ROOT)}: {item}")
    assert offenders == []


def test_stress_public_names_stay_read_only() -> None:
    from quantplex.risk._optional import risk_extra_installed

    if not risk_extra_installed():
        import pytest

        pytest.skip("quantplex[risk] is not installed")
    import quantplex.risk.stress as stress

    blocked = (
        "optimize",
        "rebalance",
        "allocate",
        "build_portfolio",
        "target_weight",
        "order",
        "hedge",
    )
    for name in stress.__all__:
        lowered = name.lower()
        assert not any(token in lowered for token in blocked), name
        assert lowered not in {"trade", "trades"}
    import quantplex.risk.stress.backtest as backtest

    for name in backtest.__all__:
        lowered = name.lower()
        assert not any(token in lowered for token in blocked), name
        assert lowered not in {"trade", "trades"}
        assert hasattr(backtest, name)
    for name in (
        "var_backtest",
        "kupiec_pof",
        "christoffersen",
        "basel_traffic_light",
        "binomial_traffic_light",
        "BacktestReport",
        "TrafficLightReport",
    ):
        assert name in stress.__all__
        assert name in backtest.__all__


def test_resolved_risk_tree_has_no_allocation_solvers() -> None:
    closure = _runtime_closure()
    assert closure.isdisjoint(FORBIDDEN_DISTRIBUTIONS)
    try:
        importlib.metadata.version("arch")
    except importlib.metadata.PackageNotFoundError:
        return
    assert "statsmodels" in closure
    assert "scipy" in closure
