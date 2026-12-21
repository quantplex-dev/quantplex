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
# R1 permits scipy.optimize only in allow-listed measurement modules.
# Implied-vol root finding lives in iv.py. Diagnostic SVI fitting lives in
# surface.py. Allocation solvers stay forbidden in every module.
SCIPY_OPTIMIZE_ALLOWLIST = {
    SRC / "risk" / "derivatives" / "iv.py",
    SRC / "risk" / "derivatives" / "surface.py",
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


def _uses_scipy_optimize(tree: ast.AST) -> bool:
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "scipy.optimize" or alias.name.startswith("scipy.optimize."):
                    return True
        elif isinstance(node, ast.ImportFrom) and node.module:
            if node.module == "scipy.optimize" or node.module.startswith("scipy.optimize."):
                return True
        dotted = _dotted(node)
        if dotted == "scipy.optimize" or (
            dotted is not None and dotted.startswith("scipy.optimize.")
        ):
            return True
        target = _import_string(node)
        if target == "scipy.optimize" or (
            target is not None and target.startswith("scipy.optimize.")
        ):
            return True
    return False


def solver_violations(source: str, *, path: Path | None = None) -> list[str]:
    """Return blocked imports, solver calls, and dynamic imports in ``source``."""
    tree = ast.parse(source)
    found: list[str] = []
    allowed = path is not None and path.resolve() in {
        item.resolve() for item in SCIPY_OPTIMIZE_ALLOWLIST
    }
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
    if _uses_scipy_optimize(tree) and not allowed:
        found.append("scipy.optimize outside the measurement allow-list")
    return found


def test_scipy_optimize_is_not_a_forbidden_solver() -> None:
    assert "scipy" not in FORBIDDEN_DISTRIBUTIONS
    assert "scipy" not in FORBIDDEN_IMPORTS
    allowed = SRC / "risk" / "derivatives" / "surface.py"
    assert solver_violations("import scipy.optimize\n", path=allowed) == []
    assert solver_violations("from scipy.optimize import least_squares\n", path=allowed) == []
    assert solver_violations("import scipy.optimize\n") == [
        "scipy.optimize outside the measurement allow-list"
    ]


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
        for item in solver_violations(path.read_text(encoding="utf-8"), path=path):
            offenders.append(f"{path.relative_to(ROOT)}: {item}")
    assert offenders == []
    surface = SRC / "risk" / "derivatives" / "surface.py"
    assert surface in SCIPY_OPTIMIZE_ALLOWLIST
    assert "least_squares" in surface.read_text(encoding="utf-8")


def test_resolved_risk_tree_has_no_allocation_solvers() -> None:
    closure = _runtime_closure()
    assert closure.isdisjoint(FORBIDDEN_DISTRIBUTIONS)
    try:
        importlib.metadata.version("arch")
    except importlib.metadata.PackageNotFoundError:
        return
    assert "statsmodels" in closure
    assert "scipy" in closure


EXPIRY_PUBLIC_NAMES = (
    "OPTION_BOOK_SPEC",
    "EXPIRY_LADDER_SPEC",
    "PIN_RISK_SPEC",
    "GAMMA_PROFILE_SPEC",
    "expiry_ladder",
    "pin_risk_diagnostics",
    "gamma_profile",
)
RATES_FX_PUBLIC_NAMES = (
    "YieldCurve",
    "YieldCurveError",
    "CurrencyError",
    "FxRateError",
    "RatesFxError",
    "CASHFLOWS_SPEC",
    "CASHFLOW_PV_SPEC",
    "DV01_SPEC",
    "KEY_RATE_DV01_SPEC",
    "FX_POSITIONS_SPEC",
    "FX_RATES_SPEC",
    "FX_DELTA_SPEC",
    "present_value_cashflows",
    "parallel_dv01",
    "key_rate_dv01",
    "option_rate_dv01",
    "bump_and_reprice_dv01",
    "bump_and_reprice_key_rate_dv01",
    "fx_delta",
    "bump_and_reprice_fx_delta",
    "hat_weights",
    "validate_iso_currency",
)
BLOCKED_PUBLIC_TOKENS = (
    "optimize",
    "rebalance",
    "allocate",
    "build_portfolio",
    "target_weight",
    "hedge",
    "order",
    "trade",
)


def test_expiry_and_rates_fx_modules_exist_and_stay_read_only() -> None:
    expiry = SRC / "risk" / "derivatives" / "expiry.py"
    rates_fx = SRC / "risk" / "derivatives" / "rates_fx.py"
    assert expiry.is_file()
    assert rates_fx.is_file()
    for path in (expiry, rates_fx):
        source = path.read_text(encoding="utf-8")
        assert solver_violations(source, path=path) == []
        lowered = source.lower()
        for token in ("def hedge", "def target_hedge", "def build_order", "target_weight"):
            assert token not in lowered
        tree = ast.parse(source)
        defined = {
            node.name
            for node in ast.walk(tree)
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
        }
        for name in defined:
            lowered_name = name.lower()
            assert not any(token in lowered_name for token in BLOCKED_PUBLIC_TOKENS), name


def test_expiry_and_rates_fx_public_names_are_exported() -> None:
    try:
        importlib.metadata.version("arch")
    except importlib.metadata.PackageNotFoundError:
        return
    import quantplex.risk.derivatives as derivatives

    for name in EXPIRY_PUBLIC_NAMES + RATES_FX_PUBLIC_NAMES:
        assert name in derivatives.__all__
        assert hasattr(derivatives, name)
        lowered = name.lower()
        assert not any(token in lowered for token in BLOCKED_PUBLIC_TOKENS), name
    exported = set(derivatives.__all__)
    assert "hedge" not in exported
    assert "target_weight" not in exported
