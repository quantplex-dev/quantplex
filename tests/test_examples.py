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
STRESS_PITFALL = EXAMPLES / "pitfalls" / "naive_sqrt_t_var.py"
BACKTEST_PITFALL = EXAMPLES / "pitfalls" / "var_exception_clustering.py"
PAGE = ROOT / "docs" / "chapters" / "risk-adjusted-performance.md"
STRESS_PAGE = ROOT / "docs" / "chapters" / "stress.md"


def _eager_public_names() -> None:
    """Drop a lazily loaded risk namespace so ``dir`` sees the fresh package.

    ``qpx.risk`` is filled in on first access. The example asserts that a fresh
    import does not already list public names.
    """
    qpx.__dict__.pop("risk", None)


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


def test_examples_run() -> None:
    _require_example_stack()
    _eager_public_names()
    scripts = sorted(EXAMPLES.rglob("*.py"))
    assert scripts, "examples/ has no scripts"
    from quantplex.risk._optional import risk_extra_installed

    extra = risk_extra_installed()
    _eager_public_names()
    for script in scripts:
        if script.name in {"naive_sqrt_t_var.py", "var_exception_clustering.py"} and not extra:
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


def _load_stress_pitfall():
    spec = importlib.util.spec_from_file_location("naive_sqrt_t_var", STRESS_PITFALL)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {STRESS_PITFALL}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_naive_sqrt_t_var_example() -> None:
    from quantplex.risk._optional import risk_extra_installed

    _require_example_stack()
    if not risk_extra_installed():
        pytest.skip("quantplex[risk] is not installed")
    results = _load_stress_pitfall().pitfall_results()
    assert round(results["one_day_var"], 6) == 0.192566
    assert round(results["one_day_es"], 6) == 0.241477
    assert round(results["naive_sqrt_t_var"], 6) == 0.608946
    assert round(results["naive_sqrt_t_es"], 6) == 0.763617
    assert round(results["fhs_ten_day_var"], 6) == 0.481522
    assert round(results["fhs_ten_day_es"], 6) == 0.580455
    assert round(results["var_gap"], 6) == -0.127424
    assert round(results["es_gap"], 6) == -0.183162
    assert results["naive_sqrt_t_var"] > results["fhs_ten_day_var"]
    assert results["fhs_ten_day_es"] >= results["fhs_ten_day_var"]


def _load_backtest_pitfall():
    spec = importlib.util.spec_from_file_location("var_exception_clustering", BACKTEST_PITFALL)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {BACKTEST_PITFALL}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_var_exception_clustering_example() -> None:
    from quantplex.risk._optional import risk_extra_installed

    _require_example_stack()
    if not risk_extra_installed():
        pytest.skip("quantplex[risk] is not installed")
    results = _load_backtest_pitfall().pitfall_results()
    assert results["n_obs"] == 250
    assert results["n_exceptions"] == 4
    assert round(results["expected_exceptions"], 6) == 2.5
    assert round(results["observed_rate"], 6) == 0.016
    assert round(results["lr_pof"], 6) == 0.769138
    assert round(results["pof_pvalue"], 6) == 0.380484
    assert results["n00"] == 244
    assert results["n01"] == 1
    assert results["n10"] == 1
    assert results["n11"] == 3
    assert round(results["lr_ind"], 6) == 23.487554
    assert round(results["ind_pvalue"], 6) == 0.000001
    assert round(results["lr_cc"], 6) == 24.256692
    assert round(results["cc_pvalue"], 6) == 0.000005
    assert results["basel_zone"] == "green"
    assert results["kupiec_does_not_reject"]
    assert results["christoffersen_rejects"]
    assert results["min_n_warning"]


def test_stress_page_quotes_the_example() -> None:
    text = STRESS_PAGE.read_text(encoding="utf-8")
    assert "(stress-sqrt-pitfall)=" in text
    for snippet in (
        "one-day 99% VaR is 0.192566",
        "ten-day VaR of 0.608946",
        "reports 0.481522",
        "overstates the ten-day VaR by 0.127424",
        "0.763617 against 0.580455",
    ):
        assert snippet in text, snippet
    assert "(stress-clustering-pitfall)=" in text
    for snippet in (
        "four exceptions on four consecutive days",
        "Kupiec LR_pof is 0.769138",
        "p-value 0.380484",
        "Basel green zone",
        "Christoffersen LR_ind is 23.487554",
        "independence p-value 0.000001",
        "LR_cc is 24.256692",
    ):
        assert snippet in text, snippet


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
