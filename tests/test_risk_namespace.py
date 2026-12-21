"""The risk namespace imports without NumPy and loads subpackages lazily."""

from __future__ import annotations

import importlib
import importlib.util
import inspect
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

import quantplex
from quantplex.risk import _basic, _optional
from quantplex.risk._basic import BOOK_CORE_NAMES
from quantplex.risk._lazy import LAZY_SUBPACKAGES

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
OPTIONAL_ROOTS = ("numpy", "pandas", "scipy", "yaml", "arch", "statsmodels")


def _public(module: object) -> list[str]:
    return [name for name in dir(module) if not name.startswith("_")]


def _run_source(source: str, *, block_optional: bool) -> subprocess.CompletedProcess[str]:
    """Run ``source`` in a child interpreter with the repo's src on the path."""
    preamble = "import sys\n"
    if block_optional:
        blocked = ", ".join(repr(name) for name in OPTIONAL_ROOTS)
        preamble += textwrap.dedent(
            f"""\
            _BLOCKED = {{{blocked}}}

            class _BlockOptional:
                def find_spec(self, fullname, path, target=None):
                    root = fullname.split(".", 1)[0]
                    if root in _BLOCKED:
                        raise ModuleNotFoundError(fullname)
                    return None

            sys.meta_path.insert(0, _BlockOptional())
            """
        )
    env = dict(**__import__("os").environ)
    env["PYTHONPATH"] = str(SRC)
    if block_optional:
        # The developer install lives in the user site. Hide it so the child
        # really has no NumPy, pandas, or the rest of the extra.
        env["PYTHONNOUSERSITE"] = "1"
    return subprocess.run(
        [sys.executable, "-c", preamble + source],
        check=False,
        capture_output=True,
        text=True,
        env=env,
        cwd=ROOT,
    )


def test_book_core_names_are_the_eight_risk_functions() -> None:
    assert BOOK_CORE_NAMES == (
        "annualised_vol",
        "downside_deviation",
        "rolling_vol",
        "sharpe_ratio",
        "max_drawdown",
        "recovery_date",
        "longest_losing_streak",
        "tail_quantile",
    )


def test_book_core_reserves_eight_flat_names() -> None:
    assert len(BOOK_CORE_NAMES) == 8
    assert len(set(BOOK_CORE_NAMES)) == 8
    functions = {
        name
        for name, value in vars(_basic).items()
        if inspect.isfunction(value) and not name.startswith("_")
    }
    assert functions <= set(BOOK_CORE_NAMES)
    assert set(BOOK_CORE_NAMES).isdisjoint(LAZY_SUBPACKAGES)
    assert functions.isdisjoint(LAZY_SUBPACKAGES)


def test_lazy_names_are_not_book_functions() -> None:
    import quantplex.risk as risk

    extra = _optional.risk_extra_installed()
    for name in LAZY_SUBPACKAGES:
        assert name not in BOOK_CORE_NAMES
        assert name in risk.__all__
        if extra:
            assert name in dir(risk)
        else:
            assert name not in dir(risk)
    assert "RiskExtraError" in risk.__all__
    assert risk.RiskExtraError is _optional.RiskExtraError
    for name in BOOK_CORE_NAMES:
        value = getattr(_basic, name, None)
        if value is None:
            assert not hasattr(risk, name)
            continue
        assert inspect.isfunction(getattr(risk, name))
        assert not inspect.ismodule(getattr(risk, name))


def test_top_level_dir_stays_empty_until_risk_is_used() -> None:
    quantplex.__dict__.pop("risk", None)
    quantplex.__dict__.pop("dates", None)
    assert _public(quantplex) == []
    assert not hasattr(quantplex, "sharpe_ratio")
    assert quantplex.risk.__name__ == "quantplex.risk"
    assert not hasattr(quantplex, "sharpe_ratio")


def test_import_risk_without_optional_dependencies() -> None:
    completed = _run_source(
        textwrap.dedent(
            """\
            import quantplex as qpx

            public = [name for name in dir(qpx) if not name.startswith("_")]
            assert public == [], public
            assert not hasattr(qpx, "sharpe_ratio")
            import quantplex.risk as risk
            assert risk.__name__ == "quantplex.risk"
            assert qpx.risk is risk
            for blocked in ("numpy", "pandas", "scipy", "yaml", "arch", "statsmodels"):
                assert blocked not in sys.modules, blocked
            print("imported")
            """
        ),
        block_optional=True,
    )
    assert completed.returncode == 0, completed.stderr
    assert "imported" in completed.stdout


def test_missing_extra_names_the_install() -> None:
    names = ", ".join(repr(name) for name in LAZY_SUBPACKAGES)
    completed = _run_source(
        textwrap.dedent(
            f"""\
            import importlib
            import quantplex.risk as risk
            from quantplex.risk import RiskExtraError

            names = ({names})
            for name in names:
                try:
                    getattr(risk, name)
                except RiskExtraError as exc:
                    message = str(exc)
                else:
                    raise SystemExit(f"{{name}} loaded without the extra")
                assert "quantplex[risk]" in message, message
                assert f"quantplex.risk.{{name}}" in message, message
                assert "pip install quantplex stays free of runtime dependencies" in message
                try:
                    importlib.import_module(f"quantplex.risk.{{name}}")
                except RiskExtraError as exc:
                    assert "quantplex[risk]" in str(exc)
                else:
                    raise SystemExit(f"import quantplex.risk.{{name}} succeeded")
                try:
                    exec(f"from quantplex.risk import {{name}}")
                except RiskExtraError as exc:
                    assert "quantplex[risk]" in str(exc)
                else:
                    raise SystemExit(f"from quantplex.risk import {{name}} succeeded")
            print("missing-extra")
            """
        ),
        block_optional=True,
    )
    assert completed.returncode == 0, completed.stderr
    assert "missing-extra" in completed.stdout


def test_every_lazy_name_resolves(monkeypatch: pytest.MonkeyPatch) -> None:
    import quantplex.risk as risk

    if importlib.util.find_spec("pandas") is None:
        pytest.skip("schema contracts import pandas")
    monkeypatch.setattr(_optional, "require_risk_extra", lambda feature: None)
    for name in LAZY_SUBPACKAGES:
        sys.modules.pop(f"quantplex.risk.{name}", None)
        risk.__dict__.pop(name, None)
        module = getattr(risk, name)
        assert inspect.ismodule(module)
        assert module.__name__ == f"quantplex.risk.{name}"
        again = importlib.import_module(f"quantplex.risk.{name}")
        assert again is module
        assert not inspect.isfunction(module)


def test_lazy_name_is_a_module_whichever_way_it_is_imported() -> None:
    """A subpackage is a module whether the attribute or the import runs first."""
    script = textwrap.dedent(
        """\
        import importlib
        import inspect
        import quantplex.risk as risk
        via_attribute = risk.schema
        via_import = importlib.import_module("quantplex.risk.schema")
        assert inspect.ismodule(via_attribute)
        assert via_attribute is via_import
        assert not inspect.isfunction(via_attribute)
        print("attribute-first")
        """
    )
    other = textwrap.dedent(
        """\
        import importlib
        import inspect
        via_import = importlib.import_module("quantplex.risk.schema")
        import quantplex.risk as risk
        via_attribute = risk.schema
        assert inspect.ismodule(via_attribute)
        assert via_attribute is via_import
        assert not inspect.isfunction(via_attribute)
        print("import-first")
        """
    )
    if not _optional.risk_extra_installed():
        pytest.skip("quantplex[risk] is not installed")
    first = _run_source(script, block_optional=False)
    second = _run_source(other, block_optional=False)
    assert first.returncode == 0, first.stderr
    assert second.returncode == 0, second.stderr
    assert "attribute-first" in first.stdout
    assert "import-first" in second.stdout


def test_implemented_book_function_is_not_replaced_by_a_module(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import quantplex.risk as risk

    def sharpe_ratio(values: list[float]) -> list[float]:
        return values

    monkeypatch.setattr(_basic, "sharpe_ratio", sharpe_ratio, raising=False)
    reloaded = importlib.reload(risk)
    try:
        assert reloaded.sharpe_ratio is sharpe_ratio
        assert inspect.isfunction(reloaded.sharpe_ratio)
        assert not inspect.ismodule(reloaded.sharpe_ratio)
        assert "sharpe_ratio" in reloaded.__all__
        assert "schema" in reloaded.__all__
    finally:
        monkeypatch.undo()
        reloaded.__dict__.pop("sharpe_ratio", None)
        importlib.reload(reloaded)
        reloaded.__dict__.pop("sharpe_ratio", None)


def test_unimplemented_reserved_name_collision_fails_at_import(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import quantplex.risk as risk

    reserved = (*BOOK_CORE_NAMES, "schema")
    monkeypatch.setattr(_basic, "BOOK_CORE_NAMES", reserved)
    try:
        with pytest.raises(RuntimeError, match="schema"):
            importlib.reload(risk)
    finally:
        monkeypatch.undo()
        importlib.reload(risk)


def test_help_works_without_the_risk_extra() -> None:
    completed = _run_source(
        textwrap.dedent(
            """\
            import pydoc
            import quantplex.risk as risk
            from quantplex.risk import RiskExtraError

            text = pydoc.render_doc(risk)
            assert "Risk namespace" in text, text
            assert "standard library only" in text, text
            try:
                risk.schema
            except RiskExtraError as exc:
                assert "quantplex[risk]" in str(exc)
            else:
                raise SystemExit("schema loaded without the extra")
            print("help-ok")
            """
        ),
        block_optional=True,
    )
    assert completed.returncode == 0, completed.stderr
    assert "help-ok" in completed.stdout


def test_docs_autosummary_lists_lazy_subpackages() -> None:
    index = (ROOT / "docs" / "api" / "index.rst").read_text(encoding="utf-8")
    template = (ROOT / "docs" / "_templates" / "autosummary" / "module.rst").read_text(
        encoding="utf-8"
    )
    assert ".. autosummary::" in index
    assert ":recursive:" in index
    assert ":recursive:" in template
    assert "for item in modules" in template
    assert "quantplex" in index
    assert "quantplex.risk" in index


def test_pyi_declares_every_lazy_name() -> None:
    stub = (SRC / "quantplex" / "risk" / "__init__.pyi").read_text(encoding="utf-8")
    for name in LAZY_SUBPACKAGES:
        assert f"{name}: ModuleType" in stub
    for name in BOOK_CORE_NAMES:
        assert name not in stub
    assert "RiskExtraError" in stub
    assert "def __getattr__" not in stub
