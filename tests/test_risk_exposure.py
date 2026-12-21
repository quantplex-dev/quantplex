"""Hand-computed gross, net, beta, and ETF look-through fixtures."""

from __future__ import annotations

from datetime import timedelta

import pytest

pytest.importorskip("pandas")

from exposure_fixtures import (
    BASE_CURRENCY,
    FX_RATES,
    STALE_AS_OF,
    SYNTHETIC_CASH,
    SYNTHETIC_FIGI_LEV,
    etf_constituents_frame,
    inverse_constituents_frame,
    leveraged_positions_frame,
    long_short_positions_frame,
    lookthrough_positions_frame,
    make_constituents,
    make_positions,
    residual_constituents_frame,
)
from quantplex.risk._optional import risk_extra_installed
from schema_fixtures import (
    AS_OF,
    PARAMETERS,
    SYNTHETIC_FIGI_ETF,
    SYNTHETIC_ISIN,
    SYNTHETIC_ISIN_B,
    TIMESTAMP,
)

pytestmark = pytest.mark.skipif(
    not risk_extra_installed(),
    reason="quantplex[risk] is not installed",
)

# 800 USD + 400 EUR * 1.25 - 300 USD
LONG = 800.0 + 500.0
SHORT = -300.0
GROSS = LONG + abs(SHORT)
NET = LONG + SHORT
NAV = NET

# betas 1.2, 0.8, 1.0 on the translated notionals
BETA_EXPOSURE = 800.0 * 1.2 + 500.0 * 0.8 + (-300.0) * 1.0
PORTFOLIO_BETA = BETA_EXPOSURE / NAV


def _exposure():
    import quantplex.risk.exposure as exposure

    return exposure


def _schema():
    import quantplex.risk.schema as schema

    return schema


def test_gross_net_matches_hand_computed_fx_fixture() -> None:
    exposure = _exposure()
    positions = make_positions(long_short_positions_frame())
    report = exposure.gross_net_exposure(
        positions,
        base_currency=BASE_CURRENCY,
        fx_rates=FX_RATES,
        timestamp=TIMESTAMP,
        parameters=PARAMETERS,
        nav=NAV,
    )
    assert report.long == pytest.approx(LONG)
    assert report.short == pytest.approx(SHORT)
    assert report.gross == pytest.approx(GROSS)
    assert report.net == pytest.approx(NET)
    assert report.nav == pytest.approx(NAV)
    summary = report.summary
    assert float(summary.loc["portfolio", "gross_nav"]) == pytest.approx(GROSS / NAV)
    assert float(summary.loc["portfolio", "net_nav"]) == pytest.approx(1.0)
    translated = report.positions
    assert float(translated.loc[SYNTHETIC_ISIN_B, "fx_rate"]) == pytest.approx(1.25)
    assert float(translated.loc[SYNTHETIC_ISIN_B, "market_value_base"]) == pytest.approx(500.0)
    report.verify()
    schema = _schema()
    schema.verify_run_record(report.summary)
    schema.verify_run_record(report.positions)
    schema.verify_run_record(report.residuals)
    assert report.run.timestamp == TIMESTAMP
    assert report.run.parameters["seed"] == 7


def test_gross_net_rejects_missing_fx_and_silent_one_to_one() -> None:
    exposure = _exposure()
    positions = make_positions(long_short_positions_frame())
    with pytest.raises(exposure.MissingFxRateError, match="EUR"):
        exposure.gross_net_exposure(
            positions,
            base_currency=BASE_CURRENCY,
            fx_rates={"USD": 1.0},
            timestamp=TIMESTAMP,
            parameters=PARAMETERS,
        )


def test_gross_net_residual_mode_reports_missing_fx() -> None:
    exposure = _exposure()
    positions = make_positions(long_short_positions_frame())
    report = exposure.gross_net_exposure(
        positions,
        base_currency=BASE_CURRENCY,
        fx_rates={"USD": 1.0},
        timestamp=TIMESTAMP,
        parameters=PARAMETERS,
        nav=NAV,
        on_missing="residual",
        residual_tolerance=0.5,
    )
    assert SYNTHETIC_ISIN_B in report.residuals.index
    assert str(report.residuals.loc[SYNTHETIC_ISIN_B, "reason"]) == "missing_fx"
    assert report.long == pytest.approx(800.0)
    report.verify()


def test_beta_matches_hand_computed_fixture() -> None:
    exposure = _exposure()
    positions = make_positions(long_short_positions_frame())
    report = exposure.beta_exposure(
        positions,
        {
            SYNTHETIC_ISIN: 1.2,
            SYNTHETIC_ISIN_B: 0.8,
            "QSQPLX000039": 1.0,
        },
        base_currency=BASE_CURRENCY,
        fx_rates=FX_RATES,
        timestamp=TIMESTAMP,
        parameters=PARAMETERS,
        nav=NAV,
    )
    assert report.beta_exposure == pytest.approx(BETA_EXPOSURE)
    assert report.portfolio_beta == pytest.approx(PORTFOLIO_BETA)
    securities = report.securities
    assert float(securities.loc[SYNTHETIC_ISIN, "beta_exposure"]) == pytest.approx(960.0)
    report.verify()
    _schema().verify_run_record(report.securities)


def test_beta_rejects_missing_beta_and_residual_reports_it() -> None:
    exposure = _exposure()
    positions = make_positions(long_short_positions_frame())
    betas = {SYNTHETIC_ISIN: 1.2, SYNTHETIC_ISIN_B: 0.8}
    with pytest.raises(exposure.MissingBetaError, match="QSQPLX000039"):
        exposure.beta_exposure(
            positions,
            betas,
            base_currency=BASE_CURRENCY,
            fx_rates=FX_RATES,
            timestamp=TIMESTAMP,
            parameters=PARAMETERS,
            nav=NAV,
        )
    report = exposure.beta_exposure(
        positions,
        betas,
        base_currency=BASE_CURRENCY,
        fx_rates=FX_RATES,
        timestamp=TIMESTAMP,
        parameters=PARAMETERS,
        nav=NAV,
        on_missing="residual",
    )
    assert "QSQPLX000039" in report.residuals.index
    assert str(report.residuals.loc["QSQPLX000039", "reason"]) == "missing_beta"
    report.verify()


def test_lookthrough_combines_direct_and_etf_without_double_counting() -> None:
    exposure = _exposure()
    positions = make_positions(lookthrough_positions_frame())
    constituents = {
        SYNTHETIC_FIGI_ETF: make_constituents(etf_constituents_frame(), etf=SYNTHETIC_FIGI_ETF)
    }
    report = exposure.look_through(
        positions,
        constituents,
        etfs={SYNTHETIC_FIGI_ETF},
        base_currency=BASE_CURRENCY,
        fx_rates={"USD": 1.0},
        timestamp=TIMESTAMP,
        parameters=PARAMETERS,
        nav=1000.0,
    )
    holdings = report.holdings
    assert SYNTHETIC_FIGI_ETF not in holdings.index
    assert float(holdings.loc[SYNTHETIC_ISIN, "market_value"]) == pytest.approx(700.0)
    assert float(holdings.loc[SYNTHETIC_ISIN_B, "market_value"]) == pytest.approx(300.0)
    assert str(holdings.loc[SYNTHETIC_ISIN, "source"]) == "combined"
    assert report.looked_through_market_value == pytest.approx(1000.0)
    assert report.residual_market_value == pytest.approx(0.0)
    assert report.gap == pytest.approx(0.0)
    report.verify()
    schema = _schema()
    schema.verify_run_record(report.holdings)
    schema.verify_run_record(report.residuals)
    schema.verify_run_record(report.reconciliation)
    assert report.run.timestamp == TIMESTAMP


def test_lookthrough_raise_fails_on_unmapped_and_weight_gap() -> None:
    exposure = _exposure()
    positions = make_positions(lookthrough_positions_frame())
    constituents = {
        SYNTHETIC_FIGI_ETF: make_constituents(residual_constituents_frame(), etf=SYNTHETIC_FIGI_ETF)
    }
    with pytest.raises(exposure.UnmappedConstituentError, match="CASH"):
        exposure.look_through(
            positions,
            constituents,
            etfs={SYNTHETIC_FIGI_ETF},
            base_currency=BASE_CURRENCY,
            fx_rates={"USD": 1.0},
            timestamp=TIMESTAMP,
            parameters=PARAMETERS,
            residual_identifiers={SYNTHETIC_CASH},
        )


def test_lookthrough_residual_mode_reports_cash_and_weight_gap() -> None:
    exposure = _exposure()
    positions = make_positions(lookthrough_positions_frame())
    constituents = {
        SYNTHETIC_FIGI_ETF: make_constituents(residual_constituents_frame(), etf=SYNTHETIC_FIGI_ETF)
    }
    report = exposure.look_through(
        positions,
        constituents,
        etfs={SYNTHETIC_FIGI_ETF},
        base_currency=BASE_CURRENCY,
        fx_rates={"USD": 1.0},
        timestamp=TIMESTAMP,
        parameters=PARAMETERS,
        nav=1000.0,
        residual_identifiers={SYNTHETIC_CASH},
        on_missing="residual",
        residual_tolerance=0.05,
    )
    reasons = set(report.residuals["reason"].astype(str))
    assert "residual_identifier" in reasons
    assert "weight_gap" in reasons
    # Direct 400 + ETF look-through 0.50*600 + 0.45*600 = 400 + 300 + 270 = 970
    # Cash residual 0.02*600 = 12; weight gap 0.03*600 = 18; total 1000
    assert report.looked_through_market_value == pytest.approx(970.0)
    assert report.residual_market_value == pytest.approx(30.0)
    assert report.gap == pytest.approx(0.0)
    report.verify()


def test_lookthrough_missing_etf_holdings_raise_and_residual() -> None:
    exposure = _exposure()
    positions = make_positions(lookthrough_positions_frame())
    with pytest.raises(exposure.MissingHoldingsError, match=SYNTHETIC_FIGI_ETF):
        exposure.look_through(
            positions,
            {},
            etfs={SYNTHETIC_FIGI_ETF},
            base_currency=BASE_CURRENCY,
            fx_rates={"USD": 1.0},
            timestamp=TIMESTAMP,
            parameters=PARAMETERS,
        )
    report = exposure.look_through(
        positions,
        {},
        etfs={SYNTHETIC_FIGI_ETF},
        base_currency=BASE_CURRENCY,
        fx_rates={"USD": 1.0},
        timestamp=TIMESTAMP,
        parameters=PARAMETERS,
        nav=1000.0,
        on_missing="residual",
        residual_tolerance=0.0,
    )
    assert any(str(reason) == "missing_holdings" for reason in report.residuals["reason"])
    report.verify()


def test_stale_holdings_raise_or_warn() -> None:
    exposure = _exposure()
    positions = make_positions(lookthrough_positions_frame(), as_of=AS_OF)
    stale = make_constituents(
        etf_constituents_frame(),
        etf=SYNTHETIC_FIGI_ETF,
        as_of=STALE_AS_OF,
    )
    kwargs = dict(
        positions=positions,
        constituents={SYNTHETIC_FIGI_ETF: stale},
        etfs={SYNTHETIC_FIGI_ETF},
        base_currency=BASE_CURRENCY,
        fx_rates={"USD": 1.0},
        timestamp=TIMESTAMP,
        parameters=PARAMETERS,
        stale_tolerance=timedelta(days=1),
    )
    with pytest.raises(exposure.StaleHoldingsError, match="stale"):
        exposure.look_through(**kwargs)
    with pytest.warns(UserWarning, match="stale"):
        report = exposure.look_through(**kwargs, on_stale="warn")
    report.verify()


def test_stale_as_of_rejects_naive_aware_mixing() -> None:
    exposure = _exposure()
    schema = _schema()
    from datetime import UTC, datetime

    positions = make_positions(lookthrough_positions_frame(), as_of=AS_OF)
    aware = make_constituents(
        etf_constituents_frame(),
        etf=SYNTHETIC_FIGI_ETF,
        as_of=datetime(2026, 12, 18, 21, 0, tzinfo=UTC),
    )
    with pytest.raises(schema.MixedTimezoneError, match="cannot mix"):
        exposure.look_through(
            positions,
            {SYNTHETIC_FIGI_ETF: aware},
            etfs={SYNTHETIC_FIGI_ETF},
            base_currency=BASE_CURRENCY,
            fx_rates={"USD": 1.0},
            timestamp=TIMESTAMP,
            parameters=PARAMETERS,
        )


def test_leveraged_etf_requires_explicit_factor_and_applies_it() -> None:
    exposure = _exposure()
    positions = make_positions(leveraged_positions_frame())
    constituents = {
        SYNTHETIC_FIGI_LEV: make_constituents(inverse_constituents_frame(), etf=SYNTHETIC_FIGI_LEV)
    }
    with pytest.raises(exposure.LeverageError, match="not treated as 1x"):
        exposure.look_through(
            positions,
            constituents,
            etfs={SYNTHETIC_FIGI_LEV},
            leveraged_etfs={SYNTHETIC_FIGI_LEV},
            base_currency=BASE_CURRENCY,
            fx_rates={"USD": 1.0},
            timestamp=TIMESTAMP,
            parameters=PARAMETERS,
        )
    report = exposure.look_through(
        positions,
        constituents,
        etfs={SYNTHETIC_FIGI_LEV},
        leveraged_etfs={SYNTHETIC_FIGI_LEV},
        leverage={SYNTHETIC_FIGI_LEV: -1.0},
        base_currency=BASE_CURRENCY,
        fx_rates={"USD": 1.0},
        timestamp=TIMESTAMP,
        parameters=PARAMETERS,
        nav=200.0,
    )
    holdings = report.holdings
    assert float(holdings.loc[SYNTHETIC_ISIN, "market_value"]) == pytest.approx(200.0)
    assert float(holdings.loc[SYNTHETIC_ISIN, "exposure"]) == pytest.approx(-200.0)
    assert report.gap == pytest.approx(0.0)
    report.verify()


def test_lookthrough_rejects_missing_fx() -> None:
    exposure = _exposure()
    frame = lookthrough_positions_frame()
    frame.loc[SYNTHETIC_FIGI_ETF, "currency"] = "EUR"
    positions = make_positions(frame)
    constituents = {
        SYNTHETIC_FIGI_ETF: make_constituents(etf_constituents_frame(), etf=SYNTHETIC_FIGI_ETF)
    }
    with pytest.raises(exposure.MissingFxRateError, match="EUR"):
        exposure.look_through(
            positions,
            constituents,
            etfs={SYNTHETIC_FIGI_ETF},
            base_currency=BASE_CURRENCY,
            fx_rates={"USD": 1.0},
            timestamp=TIMESTAMP,
            parameters=PARAMETERS,
        )


def test_exposure_public_names_stay_read_only() -> None:
    exposure = _exposure()
    blocked = ("optimize", "rebalance", "allocate", "build_portfolio", "target_weight", "hedge")
    for name in exposure.__all__:
        lowered = name.lower()
        assert not any(token in lowered for token in blocked), name
        assert lowered not in {"order", "orders"}


def test_default_on_missing_is_raise() -> None:
    exposure = _exposure()
    positions = make_positions(long_short_positions_frame())
    with pytest.raises(ValueError, match="raise"):
        exposure.gross_net_exposure(
            positions,
            base_currency=BASE_CURRENCY,
            fx_rates=FX_RATES,
            timestamp=TIMESTAMP,
            parameters=PARAMETERS,
            on_missing="skip",
        )
