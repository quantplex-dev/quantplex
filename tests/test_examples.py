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
GREEK_UNITS = EXAMPLES / "pitfalls" / "options_greek_units.py"
PAGE = ROOT / "docs" / "chapters" / "risk-adjusted-performance.md"
DERIVATIVES_PAGE = ROOT / "docs" / "chapters" / "derivatives.md"


def _eager_public_names() -> None:
    """Drop a lazily loaded risk namespace so ``dir`` sees the fresh package.

    ``qpx.risk`` is filled in on first access. The example asserts that a fresh
    import does not already list public names.
    """
    qpx.__dict__.pop("risk", None)
    qpx.__dict__.pop("dates", None)


def _load_sharpe():
    spec = importlib.util.spec_from_file_location("sharpe_missing_data", PITFALL)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {PITFALL}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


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


def _require_risk_extra() -> None:
    from quantplex.risk._optional import risk_extra_installed

    if not risk_extra_installed():
        pytest.skip("quantplex[risk] is not installed")


def test_examples_run() -> None:
    _require_example_stack()
    _eager_public_names()
    scripts = sorted(EXAMPLES.rglob("*.py"))
    assert scripts, "examples/ has no scripts"
    from quantplex.risk._optional import risk_extra_installed

    extra = risk_extra_installed()
    for script in scripts:
        if script.name == "options_greek_units.py" and not extra:
            continue
        _eager_public_names()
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


def _load_greek_units():
    spec = importlib.util.spec_from_file_location("options_greek_units", GREEK_UNITS)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {GREEK_UNITS}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_options_greek_units_example() -> None:
    _require_example_stack()
    _require_risk_extra()
    results = _load_greek_units().unit_results()
    assert round(results["price"], 12) == 9.826297782739
    assert round(results["vega_per_1"], 12) == 37.759294329065
    assert round(results["vega_per_0_01"], 12) == 0.377592943291
    assert round(results["rho_per_1"], 12) == 51.350012298249
    assert round(results["rho_per_0_01"], 12) == 0.513500122982
    assert round(results["theta_per_year"], 12) == -5.731666947009
    assert round(results["theta_per_calendar_day"], 12) == -0.015703197115
    assert results["vega_ratio"] == 100.0
    assert results["rho_ratio"] == 100.0
    assert results["theta_ratio"] == 365.0
    assert "vega_scale" in str(results["omitted_vega_scale"])


def test_derivatives_page_quotes_the_example() -> None:
    text = DERIVATIVES_PAGE.read_text(encoding="utf-8")
    assert "(derivatives-pitfall)=" in text
    for snippet in (
        "vega per 1.00 37.759294329065",
        "vega per 0.01 0.377592943291",
        "theta per year -5.731666947009",
        "theta per calendar day -0.015703197115",
        "vega ratio 100.0",
        "theta ratio 365.0",
        "missing 1 required keyword-only argument: 'vega_scale'",
        "vega and rho per 1%",
        "Actual365Fixed",
        "1e-10",
    ):
        assert snippet in text, snippet
