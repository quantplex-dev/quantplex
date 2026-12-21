"""Hand-computed tracking-error and three-way P&L fixtures."""

from __future__ import annotations

import math

import pytest

pytest.importorskip("pandas")

from quantplex.risk._optional import risk_extra_installed
from schema_fixtures import AS_OF, TIMESTAMP
from tracking_fixtures import (
    BASE_CURRENCY,
    LEDGER_PNL,
    LIVE_PNL,
    LIVE_SLIPPAGE,
    SIMULATION_ASSUMPTIONS,
    SIMULATION_FRICTION,
    TARGET_PNL,
    TOLERANCE,
    cashflows_frame,
    empty_cashflows_frame,
    empty_holdings_frame,
    empty_trades_frame,
    holdings_frame,
    ledger_mapping,
    local_returns_frame,
    prices_frame,
    returns_frame,
    trades_frame,
)

pytestmark = pytest.mark.skipif(
    not risk_extra_installed(),
    reason="quantplex[risk] is not installed",
)


def _tracking():
    import quantplex.risk.tracking as tracking

    return tracking


def _attribution(**overrides):
    tracking = _tracking()
    payload = {
        "live_holdings": holdings_frame(),
        "live_prices": prices_frame(),
        "live_trades": trades_frame(exec_price=109.0),
        "live_cashflows": cashflows_frame(fee=4.5),
        "target_holdings": holdings_frame(),
        "target_prices": prices_frame(),
        "target_trades": empty_trades_frame(),
        "target_cashflows": cashflows_frame(fee=3.0),
        "simulated_holdings": holdings_frame(),
        "simulated_prices": prices_frame(),
        "simulated_trades": trades_frame(exec_price=108.0),
        "simulated_cashflows": cashflows_frame(fee=4.0),
        "ledger": ledger_mapping(),
        "base_currency": BASE_CURRENCY,
        "tolerance": TOLERANCE,
        "simulation_assumptions": SIMULATION_ASSUMPTIONS,
        "as_of": AS_OF,
        "timestamp": TIMESTAMP,
    }
    payload.update(overrides)
    return tracking.pnl_attribution(**payload)


def _te(**overrides):
    tracking = _tracking()
    payload = {
        "returns": returns_frame(),
        "annualisation_factor": 252,
        "return_unit": "decimal",
        "currency_basis": "base",
        "return_currency": BASE_CURRENCY,
        "base_currency": BASE_CURRENCY,
        "ddof": 1,
        "window": None,
        "as_of": AS_OF,
        "timestamp": TIMESTAMP,
    }
    payload.update(overrides)
    return tracking.tracking_error(**payload)


def _sample_std(values: list[float], *, ddof: int) -> float:
    n = len(values)
    mean = sum(values) / n
    variance = sum((value - mean) ** 2 for value in values) / (n - ddof)
    return math.sqrt(variance)


def test_independent_pnl_cross_check() -> None:
    tracking = _tracking()
    target = tracking.book_pnl(
        holdings_frame(),
        prices_frame(),
        empty_trades_frame(),
        cashflows_frame(fee=3.0),
        book="target",
        base_currency=BASE_CURRENCY,
        as_of=AS_OF,
        timestamp=TIMESTAMP,
    )
    mark_usd = 10.0 * (110.0 - 100.0)
    mark_eur = 4.0 * (55.0 * 1.25 - 50.0 * 1.20)
    expected = mark_usd + mark_eur + 8.0 - 3.0
    assert expected == TARGET_PNL
    assert target.pnl == pytest.approx(expected)
    target.verify()
    assert target.run.as_of == "2026-12-18"
    assert target.run.parameters["base_currency"] == BASE_CURRENCY


def test_three_effects_telescope_and_unexplained_is_zero() -> None:
    report = _attribution()
    assert report.target_pnl == pytest.approx(TARGET_PNL)
    assert report.simulation_friction == pytest.approx(SIMULATION_FRICTION)
    assert report.live_slippage == pytest.approx(LIVE_SLIPPAGE)
    telescoping = report.target_pnl + report.simulation_friction + report.live_slippage
    assert abs(telescoping - LIVE_PNL) <= 1e-12 * max(1.0, abs(LIVE_PNL))
    assert report.live_pnl == pytest.approx(LIVE_PNL)
    assert report.ledger_pnl == pytest.approx(LEDGER_PNL)
    assert report.unexplained == pytest.approx(0.0)
    assert report.status == "reconciled"
    effects = report.effects
    assert list(effects["effect"]) == [
        "target_pnl",
        "simulation_friction",
        "live_slippage",
        "live_pnl",
        "telescoping_sum",
        "ledger_pnl",
        "unexplained",
    ]
    assert float(effects.loc["unexplained", "amount"]) == pytest.approx(0.0)
    report.verify()
    assert report.run.parameters["tolerance"] == TOLERANCE
    assert report.run.parameters["simulation_assumptions"]["fill_price"] == "end_of_day_close"


def test_unexplained_is_surfaced_and_never_absorbed() -> None:
    report = _attribution(ledger=ledger_mapping(nav_end=1141.5), tolerance=0.01)
    assert report.live_pnl == pytest.approx(LIVE_PNL)
    assert report.target_pnl == pytest.approx(TARGET_PNL)
    assert report.simulation_friction == pytest.approx(SIMULATION_FRICTION)
    assert report.live_slippage == pytest.approx(LIVE_SLIPPAGE)
    assert report.unexplained == pytest.approx(1.0)
    assert report.status == "unexplained"
    assert float(report.effects.loc["unexplained", "amount"]) == pytest.approx(1.0)
    telescoping = report.target_pnl + report.simulation_friction + report.live_slippage
    assert telescoping == pytest.approx(report.live_pnl)


def test_pnl_alignment_ignores_row_order() -> None:
    ordered = _attribution()
    shuffled = _attribution(
        live_holdings=holdings_frame(reverse=True),
        live_prices=prices_frame(reverse=True),
        live_trades=trades_frame(exec_price=109.0, reverse=True),
        live_cashflows=cashflows_frame(fee=4.5, reverse=True),
        target_holdings=holdings_frame(reverse=True),
        target_prices=prices_frame(reverse=True),
        target_cashflows=cashflows_frame(fee=3.0, reverse=True),
        simulated_holdings=holdings_frame(reverse=True),
        simulated_prices=prices_frame(reverse=True),
        simulated_trades=trades_frame(exec_price=108.0, reverse=True),
        simulated_cashflows=cashflows_frame(fee=4.0, reverse=True),
    )
    assert shuffled.live_pnl == pytest.approx(ordered.live_pnl)
    assert shuffled.target_pnl == pytest.approx(ordered.target_pnl)
    assert shuffled.unexplained == pytest.approx(ordered.unexplained)


def test_fx_translation_is_explicit() -> None:
    tracking = _tracking()
    prices = prices_frame()
    prices.loc[:, "fx_end"] = [1.0, float("nan")]
    with pytest.raises(tracking.MissingFxRateError):
        tracking.book_pnl(
            holdings_frame(),
            prices,
            empty_trades_frame(),
            cashflows_frame(fee=3.0),
            book="target",
            base_currency=BASE_CURRENCY,
            as_of=AS_OF,
            timestamp=TIMESTAMP,
        )
    mixed = prices_frame()
    mixed.loc[mixed.index[0], "fx_start"] = 1.1
    with pytest.raises(tracking.CurrencyError, match="1.0"):
        tracking.book_pnl(
            holdings_frame(),
            mixed,
            empty_trades_frame(),
            cashflows_frame(fee=3.0),
            book="target",
            base_currency=BASE_CURRENCY,
            as_of=AS_OF,
            timestamp=TIMESTAMP,
        )


def test_ledger_currency_must_match_base() -> None:
    tracking = _tracking()
    ledger = ledger_mapping()
    ledger["currency"] = "EUR"
    with pytest.raises(tracking.CurrencyError, match="base currency"):
        _attribution(ledger=ledger)


def test_numeric_inputs_reject_bool_nan_inf_and_strings() -> None:
    tracking = _tracking()
    with pytest.raises(TypeError, match="tolerance"):
        _attribution(tolerance=True)
    with pytest.raises(tracking.TrackingError, match="tolerance"):
        _attribution(tolerance=float("nan"))
    with pytest.raises(tracking.TrackingError, match="tolerance"):
        _attribution(tolerance=float("inf"))
    with pytest.raises(TypeError, match="tolerance"):
        _attribution(tolerance="0.1")
    holdings = holdings_frame()
    holdings["quantity"] = holdings["quantity"].astype(object)
    holdings.iloc[0, holdings.columns.get_loc("quantity")] = "10"
    with pytest.raises(Exception, match="quantity|dtype|float"):
        tracking.book_pnl(
            holdings,
            prices_frame(),
            empty_trades_frame(),
            cashflows_frame(fee=3.0),
            book="target",
            base_currency=BASE_CURRENCY,
            as_of=AS_OF,
            timestamp=TIMESTAMP,
        )


def test_on_missing_propagate_keeps_nan() -> None:
    pd = pytest.importorskip("pandas")
    tracking = _tracking()
    prices = prices_frame()
    prices.loc[prices.index[0], "price_end"] = pd.NA
    report = tracking.book_pnl(
        holdings_frame(),
        prices,
        empty_trades_frame(),
        cashflows_frame(fee=3.0),
        book="target",
        base_currency=BASE_CURRENCY,
        as_of=AS_OF,
        timestamp=TIMESTAMP,
        on_missing="propagate",
    )
    assert pd.isna(report.pnl)


def test_independent_tracking_error_cross_check() -> None:
    report = _te()
    live = [0.010, 0.020, -0.010, 0.000, 0.030]
    target = [0.000, 0.010, -0.020, 0.010, 0.020]
    simulated = [0.005, 0.015, -0.015, 0.005, 0.025]
    active_lt = [left - right for left, right in zip(live, target, strict=True)]
    active_ls = [left - right for left, right in zip(live, simulated, strict=True)]
    active_st = [left - right for left, right in zip(simulated, target, strict=True)]
    expected_lt = math.sqrt(252) * _sample_std(active_lt, ddof=1)
    expected_ls = math.sqrt(252) * _sample_std(active_ls, ddof=1)
    expected_st = math.sqrt(252) * _sample_std(active_st, ddof=1)
    assert report.live_target == pytest.approx(expected_lt)
    assert report.live_simulated == pytest.approx(expected_ls)
    assert report.simulated_target == pytest.approx(expected_st)
    assert report.n_obs == 5
    report.verify()
    assert report.run.parameters["annualisation_factor"] == 252.0
    assert report.run.parameters["return_unit"] == "decimal"
    assert report.run.parameters["base_currency"] == BASE_CURRENCY


def test_tracking_error_alignment_ignores_row_order() -> None:
    ordered = _te()
    shuffled = _te(returns=returns_frame(reverse=True))
    assert shuffled.live_target == pytest.approx(ordered.live_target)
    assert shuffled.live_simulated == pytest.approx(ordered.live_simulated)
    assert shuffled.simulated_target == pytest.approx(ordered.simulated_target)
    assert list(shuffled.active_returns.index) == list(ordered.active_returns.index)


def test_percent_unit_and_annualisation_are_declared() -> None:
    decimal = _te()
    percent = _te(returns=returns_frame(unit="percent"), return_unit="percent")
    monthly = _te(annualisation_factor=12)
    assert percent.live_target == pytest.approx(decimal.live_target * 100.0)
    assert monthly.live_target == pytest.approx(
        decimal.live_target * math.sqrt(12) / math.sqrt(252)
    )
    with pytest.raises(Exception, match="annualisation"):
        _te(annualisation_factor=0)
    with pytest.raises(Exception, match="annualisation"):
        _te(annualisation_factor=1e-300)
    with pytest.raises(Exception, match="annualisation"):
        _te(annualisation_factor=1e308)
    with pytest.raises(Exception, match="annualisation"):
        _te(annualisation_factor=True)
    with pytest.raises(Exception, match="annualisation"):
        _te(annualisation_factor="252")
    np = pytest.importorskip("numpy")
    numpy_factor = _te(annualisation_factor=np.int64(252))
    assert numpy_factor.live_target == pytest.approx(decimal.live_target)


def test_local_returns_translate_with_fx() -> None:
    report = _te(
        returns=local_returns_frame(),
        currency_basis="local",
        return_currency="EUR",
    )
    live = [0.010, 0.020, -0.010, 0.000, 0.030]
    target = [0.000, 0.010, -0.020, 0.010, 0.020]
    fx_start = [1.20, 1.21, 1.22, 1.23, 1.24]
    fx_end = [1.21, 1.22, 1.23, 1.24, 1.25]

    def translate(values: list[float]) -> list[float]:
        return [
            (1.0 + value) * end / start - 1.0
            for value, start, end in zip(values, fx_start, fx_end, strict=True)
        ]

    live_b = translate(live)
    target_b = translate(target)
    expected = math.sqrt(252) * _sample_std(
        [left - right for left, right in zip(live_b, target_b, strict=True)],
        ddof=1,
    )
    assert report.live_target == pytest.approx(expected)
    tracking = _tracking()
    missing_fx = local_returns_frame()
    missing_fx.loc[missing_fx.index[0], "fx_end"] = float("nan")
    with pytest.raises(tracking.MissingFxRateError):
        _te(returns=missing_fx, currency_basis="local", return_currency="EUR")
    with pytest.raises(Exception, match="base"):
        _te(currency_basis="base", return_currency="EUR")


def test_window_uses_most_recent_aligned_observations() -> None:
    full = _te()
    windowed = _te(window=3)
    live = [0.010, 0.020, -0.010, 0.000, 0.030][-3:]
    target = [0.000, 0.010, -0.020, 0.010, 0.020][-3:]
    expected = math.sqrt(252) * _sample_std(
        [left - right for left, right in zip(live, target, strict=True)],
        ddof=1,
    )
    assert windowed.n_obs == 3
    assert windowed.live_target == pytest.approx(expected)
    assert windowed.live_target != pytest.approx(full.live_target)


def test_naive_timestamp_index_is_rejected() -> None:
    pd = pytest.importorskip("pandas")
    frame = returns_frame()
    frame.index = pd.DatetimeIndex([stamp.tz_localize(None) for stamp in frame.index])
    tracking = _tracking()
    with pytest.raises(tracking.AlignmentError, match="UTC"):
        _te(returns=frame)


def test_tracking_public_names_stay_read_only() -> None:
    tracking = _tracking()
    blocked = (
        "optimize",
        "rebalance",
        "allocate",
        "build_portfolio",
        "target_weight",
        "order",
        "hedge",
        "trade_list",
    )
    for name in tracking.__all__:
        lowered = name.lower()
        assert not any(token in lowered for token in blocked), name
    source_names = (
        "book_pnl",
        "pnl_attribution",
        "tracking_error",
    )
    for name in source_names:
        assert name in tracking.__all__


def test_cross_book_price_fx_and_holdings_mismatches_raise() -> None:
    tracking = _tracking()
    live_prices = prices_frame()
    live_prices.loc[live_prices.index[0], "price_end"] = 111.0
    with pytest.raises(tracking.AlignmentError, match="price_end"):
        _attribution(live_prices=live_prices)
    target_prices = prices_frame()
    target_prices.loc[target_prices.index[1], "fx_end"] = 1.30
    with pytest.raises(tracking.AlignmentError, match="fx_end"):
        _attribution(target_prices=target_prices)
    simulated_holdings = holdings_frame()
    simulated_holdings.loc[simulated_holdings.index[0], "quantity"] = 9.0
    with pytest.raises(tracking.AlignmentError, match="quantity"):
        _attribution(simulated_holdings=simulated_holdings)
    shuffled_live = prices_frame(reverse=True)
    shuffled_live.loc[shuffled_live.index[0], "price_end"] = 111.0
    with pytest.raises(tracking.AlignmentError, match="price_end"):
        _attribution(live_prices=shuffled_live)
    allowed = _attribution(live_prices=live_prices, allow_cross_book_mismatch=True)
    assert allowed.run.parameters["allow_cross_book_mismatch"] is True


def test_record_hash_changes_when_raw_inputs_change_with_same_pnl() -> None:
    common = {
        "live_trades": empty_trades_frame(),
        "target_trades": empty_trades_frame(),
        "simulated_trades": empty_trades_frame(),
        "live_cashflows": cashflows_frame(fee=3.0),
        "target_cashflows": cashflows_frame(fee=3.0),
        "simulated_cashflows": cashflows_frame(fee=3.0),
        "ledger": ledger_mapping(nav_end=1140.0),
    }
    first = _attribution(**common)
    holdings = holdings_frame()
    prices = prices_frame()
    holdings.loc[holdings.index[0], "quantity"] = 5.0
    prices.loc[prices.index[0], "price_end"] = 120.0
    second = _attribution(
        live_holdings=holdings,
        live_prices=prices,
        target_holdings=holdings,
        target_prices=prices,
        simulated_holdings=holdings,
        simulated_prices=prices,
        **common,
    )
    assert first.live_pnl == pytest.approx(140.0)
    assert second.live_pnl == pytest.approx(first.live_pnl)
    assert second.run.record_hash != first.run.record_hash
    assert "live_holdings" in second.run.input_hashes
    assert second.live_book.pnl == pytest.approx(first.live_pnl)


def test_detail_keeps_cashflows_off_security_rows() -> None:
    tracking = _tracking()
    report = tracking.book_pnl(
        holdings_frame(),
        prices_frame(),
        empty_trades_frame(),
        cashflows_frame(fee=3.0),
        book="target",
        base_currency=BASE_CURRENCY,
        as_of=AS_OF,
        timestamp=TIMESTAMP,
    )
    detail = report.detail
    securities = detail.drop(index="__BOOK_CASHFLOWS__")
    assert list(securities["income"]) == [0.0, 0.0]
    assert list(securities["fees"]) == [0.0, 0.0]
    assert float(detail.loc["__BOOK_CASHFLOWS__", "income"]) == pytest.approx(8.0)
    assert float(detail.loc["__BOOK_CASHFLOWS__", "fees"]) == pytest.approx(3.0)
    assert float(detail["pnl"].sum()) == pytest.approx(report.pnl)
    cash_only = tracking.book_pnl(
        empty_holdings_frame(),
        prices_frame(),
        empty_trades_frame(),
        cashflows_frame(fee=3.0),
        book="target",
        base_currency=BASE_CURRENCY,
        as_of=AS_OF,
        timestamp=TIMESTAMP,
    )
    assert list(cash_only.detail.index) == ["__BOOK_CASHFLOWS__"]
    assert float(cash_only.detail["pnl"].sum()) == pytest.approx(cash_only.pnl)
    assert cash_only.pnl == pytest.approx(5.0)


def test_nan_security_does_not_overwrite_cashflows() -> None:
    pd = pytest.importorskip("pandas")
    tracking = _tracking()
    prices = prices_frame()
    prices.loc[prices.index[0], "price_end"] = pd.NA
    report = tracking.book_pnl(
        holdings_frame(),
        prices,
        empty_trades_frame(),
        cashflows_frame(fee=3.0),
        book="target",
        base_currency=BASE_CURRENCY,
        as_of=AS_OF,
        timestamp=TIMESTAMP,
        on_missing="propagate",
    )
    assert pd.isna(report.pnl)
    assert float(report.detail.loc["__BOOK_CASHFLOWS__", "income"]) == pytest.approx(8.0)
    assert float(report.detail.loc["__BOOK_CASHFLOWS__", "fees"]) == pytest.approx(3.0)


def test_percent_unit_metadata_on_summary() -> None:
    from quantplex.risk.schema.tables import UNIT_ATTR

    decimal = _te()
    percent = _te(returns=returns_frame(unit="percent"), return_unit="percent")
    assert decimal.summary.attrs[UNIT_ATTR]["tracking_error"] == "decimal_return"
    assert percent.summary.attrs[UNIT_ATTR]["tracking_error"] == "percent_return"
    assert decimal.active_returns.attrs[UNIT_ATTR]["live_minus_target"] == "decimal_return"


def test_raise_on_unexplained_and_missing_status() -> None:
    pd = pytest.importorskip("pandas")
    tracking = _tracking()
    with pytest.raises(tracking.ReconciliationError):
        _attribution(ledger=ledger_mapping(nav_end=1141.5), raise_on_unexplained=True)
    ledger = ledger_mapping()
    ledger["nav_end"] = pd.NA
    report = _attribution(ledger=ledger, on_missing="propagate")
    assert pd.isna(report.unexplained)
    assert report.status == "missing"


def test_trade_only_name_ignores_missing_start_mark() -> None:
    pd = pytest.importorskip("pandas")
    tracking = _tracking()
    prices = prices_frame()
    prices.loc[prices.index[0], "price_start"] = pd.NA
    prices.loc[prices.index[0], "fx_start"] = pd.NA
    holdings = holdings_frame().drop(index=holdings_frame().index[0])
    report = tracking.book_pnl(
        holdings,
        prices,
        trades_frame(exec_price=109.0),
        empty_cashflows_frame(),
        book="live",
        base_currency=BASE_CURRENCY,
        as_of=AS_OF,
        timestamp=TIMESTAMP,
        on_missing="propagate",
    )
    traded = report.detail.loc[holdings_frame().index[0]]
    assert float(traded["mark_pnl"]) == pytest.approx(0.0)
    assert float(traded["trade_pnl"]) == pytest.approx(2.0)


def test_short_empty_union_and_tracking_edge_cases() -> None:
    pd = pytest.importorskip("pandas")
    tracking = _tracking()
    holdings = holdings_frame()
    holdings.loc[holdings.index[0], "quantity"] = -10.0
    short = tracking.book_pnl(
        holdings,
        prices_frame(),
        empty_trades_frame(),
        empty_cashflows_frame(),
        book="target",
        base_currency=BASE_CURRENCY,
        as_of=AS_OF,
        timestamp=TIMESTAMP,
    )
    assert short.pnl == pytest.approx(-100.0 + 35.0)
    empty = tracking.book_pnl(
        empty_holdings_frame(),
        prices_frame(),
        empty_trades_frame(),
        empty_cashflows_frame(),
        book="target",
        base_currency=BASE_CURRENCY,
        as_of=AS_OF,
        timestamp=TIMESTAMP,
    )
    assert empty.pnl == pytest.approx(0.0)
    live_holdings = holdings_frame()
    target_holdings = holdings_frame().iloc[:1]
    simulated_holdings = holdings_frame().iloc[:1]
    union = _attribution(
        live_holdings=live_holdings,
        target_holdings=target_holdings,
        simulated_holdings=simulated_holdings,
        target_cashflows=empty_cashflows_frame(),
        simulated_cashflows=empty_cashflows_frame(),
        live_cashflows=empty_cashflows_frame(),
        live_trades=empty_trades_frame(),
        simulated_trades=empty_trades_frame(),
        ledger=ledger_mapping(nav_end=1135.0),
        allow_cross_book_mismatch=False,
    )
    assert union.live_pnl == pytest.approx(135.0)
    flat = returns_frame()
    flat["live"] = flat["target"]
    flat["simulated"] = flat["target"]
    zero = _te(returns=flat)
    assert zero.live_target == pytest.approx(0.0)
    drifted = returns_frame()
    drifted["live"] = [value + 0.01 for value in drifted["target"]]
    drift = _te(returns=drifted)
    assert drift.live_target == pytest.approx(0.0)
    assert float(drift.summary.loc["L-T", "active_return_mean"]) == pytest.approx(0.01)
    with pytest.raises(tracking.TrackingError, match="two observations"):
        _te(window=1)
    with pytest.raises(tracking.AlignmentError, match="unique"):
        frame = returns_frame()
        stamps = list(frame.index)
        stamps[1] = stamps[0]
        frame.index = pd.DatetimeIndex(stamps, tz="UTC")
        _te(returns=frame)
    sample = _te(ddof=1)
    population = _te(ddof=0)
    assert population.live_target != pytest.approx(sample.live_target)
    ns = returns_frame()
    us = returns_frame()
    us.index = us.index.as_unit("us")
    assert (
        _te(returns=ns).run.input_hashes["returns"] == _te(returns=us).run.input_hashes["returns"]
    )


def test_ledger_int_and_float_hash_equal_and_unknown_keys_raise() -> None:
    tracking = _tracking()
    integer = ledger_mapping()
    integer["nav_start"] = 1000
    first = _attribution(ledger=integer)
    second = _attribution(ledger=ledger_mapping())
    assert first.run.input_hashes["ledger"] == second.run.input_hashes["ledger"]
    bad = ledger_mapping()
    bad["extra"] = 1.0
    with pytest.raises(tracking.TrackingError, match="unknown ledger"):
        _attribution(ledger=bad)


def test_caller_cannot_overwrite_conventions() -> None:
    report = _attribution(parameters={"conventions": "caller", "seed": 3})
    assert report.run.parameters["conventions"] == "quantplex.risk.tracking.pnl.v1"


def test_duplicate_columns_and_float32_and_unit_mismatch() -> None:
    pd = pytest.importorskip("pandas")
    tracking = _tracking()
    holdings = holdings_frame()
    holdings = pd.concat([holdings, holdings[["quantity"]]], axis=1)
    with pytest.raises(tracking.DuplicateColumnError):
        tracking.book_pnl(
            holdings,
            prices_frame(),
            empty_trades_frame(),
            cashflows_frame(fee=3.0),
            book="target",
            base_currency=BASE_CURRENCY,
            as_of=AS_OF,
            timestamp=TIMESTAMP,
        )
    prices = prices_frame()
    prices["price_end"] = prices["price_end"].astype("float32")
    with pytest.raises(tracking.TrackingError, match="float32"):
        tracking.book_pnl(
            holdings_frame(),
            prices,
            empty_trades_frame(),
            cashflows_frame(fee=3.0),
            book="target",
            base_currency=BASE_CURRENCY,
            as_of=AS_OF,
            timestamp=TIMESTAMP,
        )
    frame = returns_frame()
    frame.attrs["quantplex_units"] = {
        "live": "percent_return",
        "target": "percent_return",
        "simulated": "percent_return",
    }
    with pytest.raises(tracking.ReturnUnitError, match="return_unit"):
        _te(returns=frame, return_unit="decimal")
