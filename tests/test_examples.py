"""Run examples and check the naive Sharpe claims they assert."""

from __future__ import annotations

import importlib.util
import math
import runpy
from pathlib import Path

import pytest

import quantplex as qpx

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples"
PITFALL = EXAMPLES / "pitfalls" / "sharpe_missing_data.py"
UNITS_PITFALL = EXAMPLES / "pitfalls" / "percent_vs_decimal_units.py"
YAML_PITFALL = EXAMPLES / "pitfalls" / "yaml_11_footguns.py"
WHIPSAW_PITFALL = EXAMPLES / "pitfalls" / "policy_reentry_whipsaw.py"
PAGE = ROOT / "docs" / "chapters" / "risk-adjusted-performance.md"
UNITS_PAGE = ROOT / "docs" / "chapters" / "factor-model.md"
YAML_PAGE = ROOT / "docs" / "chapters" / "policy.md"


def _eager_public_names() -> None:
    """Drop a lazily loaded risk namespace so ``dir`` sees the fresh package.

    ``qpx.risk`` is filled in on first access. The example asserts that a fresh
    import does not already list public names.
    """
    qpx.__dict__.pop("risk", None)


def _load_example(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _load_sharpe():
    return _load_example(PITFALL, "sharpe_missing_data")


def _require_example_stack() -> None:
    """The pitfall script imports NumPy and pandas. A core-only install has neither."""
    missing: list[str] = []
    for name in ("numpy", "pandas"):
        try:
            found = importlib.util.find_spec(name) is not None
        except (ImportError, ValueError):
            found = False
        if not found:
            missing.append(name)
    if missing:
        pytest.skip("pitfall example needs " + " and ".join(missing))


def test_examples_run() -> None:
    _require_example_stack()
    _eager_public_names()
    scripts = sorted(EXAMPLES.rglob("*.py"))
    assert scripts, "examples/ has no scripts"
    for script in scripts:
        if script.name == "yaml_11_footguns.py":
            try:
                yaml_found = importlib.util.find_spec("yaml") is not None
            except (ImportError, ValueError):
                yaml_found = False
            if not yaml_found:
                continue
        if script.name == "policy_reentry_whipsaw.py":
            try:
                pandas_found = importlib.util.find_spec("pandas") is not None
            except (ImportError, ValueError):
                pandas_found = False
            if not pandas_found:
                continue
        runpy.run_path(str(script), run_name="__main__")


def test_sharpe_missing_data_naive_result() -> None:
    _require_example_stack()
    _eager_public_names()
    results = _load_sharpe().naive_results()
    assert results["gap_day"] == "2024-05-20"
    assert results["filled_min"] == -1.0
    assert results["filled_has_posinf"]
    assert math.isnan(results["sharpe_inf_kept"])
    assert round(results["clean_sharpe"], 3) == 0.443
    assert round(results["sharpe_inf_dropped"], 3) == -0.936
    assert round(results["skipped_sharpe"], 3) == 0.381
    assert results["skipped_count"] == 250
    assert results["pct_change_nan_count"] == 3
    assert results["pct_change_nan_positions"] == [0, 100, 101]
    assert round(results["fillna_return_sharpe"], 3) == 0.379
    assert results["ffill_gap_return"] == 0.0
    assert round(results["ffill_sharpe"], 3) == 0.442
    assert results["quantplex_public_names"] == []
    assert results["quantplex_version"] == qpx.__version__
    assert not hasattr(qpx, "sharpe_ratio")


def test_pitfall_page_quotes_the_example() -> None:
    text = PAGE.read_text(encoding="utf-8")
    assert "(sharpe-missing-data)=" in text
    for snippet in (
        "clean Sharpe ratio is 0.443",
        "minimum return −1.0",
        "Sharpe ratio of that series is NaN",
        "falls to −0.936",
        "returns 0.381",
        "250 of the 251",
        "three NaN returns",
        "Sharpe ratio of 0.379",
        "exactly 0.0",
        "Sharpe ratio of 0.442",
        "2024-05-20",
    ):
        assert snippet in text, snippet


def test_percent_vs_decimal_units_naive_result() -> None:
    _require_example_stack()
    results = _load_example(UNITS_PITFALL, "percent_vs_decimal_units").naive_results()
    assert results["decimal_specific_variance"] == pytest.approx(0.04)
    assert results["naive_percent_specific_variance"] == pytest.approx(400.0)
    assert results["variance_ratio"] == pytest.approx(10_000.0)
    assert results["volatility_ratio"] == pytest.approx(100.0)
    assert results["decimal_total_variance"] == pytest.approx(0.08)
    assert results["naive_mixed_variance"] == pytest.approx(400.04)
    if results["risk_extra"]:
        assert results["schema_caught_mismatch"]
        assert "return unit" in str(results["schema_message"])


def test_yaml_11_footguns_naive_result() -> None:
    try:
        yaml_found = importlib.util.find_spec("yaml") is not None
    except (ImportError, ValueError):
        yaml_found = False
    if not yaml_found:
        pytest.skip("yaml pitfall example needs PyYAML")
    results = _load_example(YAML_PITFALL, "yaml_11_footguns").naive_results()
    assert results["pyyaml_sci"] == "1e-2"
    assert results["pyyaml_bool"] is False
    assert results["pyyaml_sexagesimal"] == 90
    assert results["pyyaml_percent"] == "5%"
    assert results["pyyaml_duplicate"] == {"a": 2}
    rejected = results.get("strict_rejected")
    if results["risk_extra"]:
        assert isinstance(rejected, dict)
        assert all(rejected.values())
        assert "1e-2" in str(rejected["sci"])
        assert "NO" in str(rejected["bool"])
        assert "1:30" in str(rejected["sexagesimal"])
        assert "5%" in str(rejected["percent"])
        assert "duplicate key" in str(rejected["duplicate"])


def test_policy_reentry_whipsaw_naive_result() -> None:
    _require_example_stack()
    results = _load_example(WHIPSAW_PITFALL, "policy_reentry_whipsaw").naive_results()
    assert results["navs"] == [100.0, 95.0, 95.1, 94.9, 95.2, 94.8]
    assert results["naive_statuses"] == [
        "active",
        "halted",
        "active",
        "halted",
        "active",
        "halted",
    ]
    assert results["naive_transitions"] == 5
    if results["risk_extra"]:
        assert results["naive_policy_statuses"] == results["naive_statuses"]
        assert results["policy_statuses"] == [
            "active",
            "halted",
            "cooldown",
            "cooldown",
            "cooldown",
            "cooldown",
        ]
        assert results["policy_transitions"] == 2


def test_whipsaw_pitfall_page_quotes_the_example() -> None:
    text = YAML_PAGE.read_text(encoding="utf-8")
    assert "(policy-reentry-whipsaw)=" in text
    for snippet in (
        "examples/pitfalls/policy_reentry_whipsaw.py",
        "naive statuses: active, halted, active, halted, active, halted",
        "naive transitions: 5",
        "policy statuses: active, halted, cooldown, cooldown, cooldown, cooldown",
        "policy transitions: 2",
        "(nav - hwm) / hwm",
    ):
        assert snippet in text, snippet


def test_yaml_pitfall_page_quotes_the_example() -> None:
    text = YAML_PAGE.read_text(encoding="utf-8")
    assert "(yaml-11-footguns)=" in text
    for snippet in (
        "examples/pitfalls/yaml_11_footguns.py",
        "PyYAML safe_load('1e-2')",
        "PyYAML safe_load('NO')",
        "PyYAML safe_load('1:30')",
        "PyYAML safe_load('5%')",
        "duplicate keys",
    ):
        assert snippet in text, snippet


def test_units_pitfall_page_quotes_the_example() -> None:
    text = UNITS_PAGE.read_text(encoding="utf-8")
    assert "(percent-vs-decimal-units)=" in text
    for snippet in (
        "decimal volatility of 0.20",
        "20 percent",
        "specific variance of 0.04",
        "specific variance of 400",
        "mixed variance is 400.04",
        "10,000",
        "volatility is wrong by 100",
        "return unit must be decimal",
        "does not infer a unit from that magnitude",
        "examples/pitfalls/percent_vs_decimal_units.py",
    ):
        assert snippet in text, snippet
