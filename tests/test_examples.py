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
TRACKING_PITFALL = EXAMPLES / "pitfalls" / "unexplained_pnl_and_fx_quote.py"
PAGE = ROOT / "docs" / "chapters" / "risk-adjusted-performance.md"
TRACKING_PAGE = ROOT / "docs" / "chapters" / "tracking.md"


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
        if script.name == "unexplained_pnl_and_fx_quote.py" and not extra:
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


def _load_tracking_pitfall():
    spec = importlib.util.spec_from_file_location("unexplained_pnl_and_fx_quote", TRACKING_PITFALL)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {TRACKING_PITFALL}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_unexplained_pnl_and_fx_quote_example() -> None:
    from quantplex.risk._optional import risk_extra_installed

    _require_example_stack()
    if not risk_extra_installed():
        pytest.skip("quantplex[risk] is not installed")
    results = _load_tracking_pitfall().pitfall_results()
    assert results["live_pnl"] == 140.0
    assert results["target_pnl"] == 140.0
    assert results["simulation_friction"] == 0.0
    assert results["live_slippage"] == 0.0
    assert results["ledger_pnl"] == 141.0
    assert results["unexplained"] == 1.0
    assert results["status"] == "unexplained"
    assert results["correct_fx_value"] == 62.5
    assert results["inverted_fx_value"] == 40.0


def test_tracking_page_quotes_the_example() -> None:
    text = TRACKING_PAGE.read_text(encoding="utf-8")
    assert "(tracking-unexplained-pitfall)=" in text
    for snippet in (
        "live P&L 140",
        "unexplained P&L is 1",
        "EUR 50 at `base_per_local` 1.25 is 62.5 USD",
        "inverted quote 0.80 would report 40 USD",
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
