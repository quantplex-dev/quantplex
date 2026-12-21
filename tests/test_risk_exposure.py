"""Hand-computed gross, net, beta, and ETF look-through fixtures."""

from __future__ import annotations

from datetime import timedelta

import pytest

pytest.importorskip("pandas")

from datetime import UTC, date, datetime

from exposure_fixtures import (
    BASE_CURRENCY,
    FX_RATES,
    STALE_AS_OF,
    SYNTHETIC_CASH,
    SYNTHETIC_FIGI_ETF_B,
    SYNTHETIC_FIGI_LEV,
    SYNTHETIC_ISIN_C,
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
        residual_tolerance=0.3,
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
    with pytest.raises(exposure.UnmappedConstituentError, match="weights sum"):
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


def test_gross_net_missing_fx_requires_nav_and_zero_tolerance_breaches() -> None:
    exposure = _exposure()
    positions = make_positions(long_short_positions_frame())
    with pytest.raises(exposure.ExposureError, match="explicit positive nav"):
        exposure.gross_net_exposure(
            positions,
            base_currency=BASE_CURRENCY,
            fx_rates={"USD": 1.0},
            timestamp=TIMESTAMP,
            parameters=PARAMETERS,
            on_missing="residual",
            residual_tolerance=0.5,
        )
    with pytest.raises(exposure.ReconciliationError, match="tolerance"):
        exposure.gross_net_exposure(
            positions,
            base_currency=BASE_CURRENCY,
            fx_rates={"USD": 1.0},
            timestamp=TIMESTAMP,
            parameters=PARAMETERS,
            nav=NAV,
            on_missing="residual",
            residual_tolerance=0.0,
        )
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
    assert float(report.residuals.loc[SYNTHETIC_ISIN_B, "market_value_local"]) == pytest.approx(
        400.0
    )
    assert str(report.residuals.loc[SYNTHETIC_ISIN_B, "currency"]) == "EUR"
    report.verify()


def test_nav_must_be_strictly_positive() -> None:
    exposure = _exposure()
    positions = make_positions(long_short_positions_frame())
    with pytest.raises(exposure.ExposureError, match="greater than zero"):
        exposure.gross_net_exposure(
            positions,
            base_currency=BASE_CURRENCY,
            fx_rates=FX_RATES,
            timestamp=TIMESTAMP,
            parameters=PARAMETERS,
            nav=-1000.0,
        )
    short_book = long_short_positions_frame()
    short_book["market_value"] = [-800.0, -400.0, -300.0]
    short_book["quantity"] = [-8.0, -4.0, -3.0]
    with pytest.raises(exposure.ExposureError, match="not positive"):
        exposure.gross_net_exposure(
            make_positions(short_book),
            base_currency=BASE_CURRENCY,
            fx_rates=FX_RATES,
            timestamp=TIMESTAMP,
            parameters=PARAMETERS,
        )


def test_lookthrough_rejects_mismatched_snapshot_identity() -> None:
    exposure = _exposure()
    positions = make_positions(lookthrough_positions_frame())
    snapshot = make_constituents(etf_constituents_frame(), etf=SYNTHETIC_FIGI_ETF_B)
    with pytest.raises(exposure.ExposureError, match="does not match snapshot ETF"):
        exposure.look_through(
            positions,
            {SYNTHETIC_FIGI_ETF: snapshot},
            etfs={SYNTHETIC_FIGI_ETF},
            base_currency=BASE_CURRENCY,
            fx_rates={"USD": 1.0},
            timestamp=TIMESTAMP,
            parameters=PARAMETERS,
        )


def test_nested_self_holding_and_cycle_are_rejected() -> None:
    exposure = _exposure()
    pd = pytest.importorskip("pandas")
    fof = SYNTHETIC_FIGI_ETF_B
    spy = SYNTHETIC_FIGI_ETF
    fof_positions = pd.DataFrame(
        {
            "identifier_kind": ["FIGI", "FIGI"],
            "quantity": [5.0, 5.0],
            "market_value": [500.0, 500.0],
            "weight": [0.5, 0.5],
            "currency": ["USD", "USD"],
        },
        index=pd.Index([fof, spy], name="identifier"),
    )
    fof_holdings = pd.DataFrame(
        {
            "identifier_kind": ["FIGI"],
            "weight": [1.0],
            "shares": [5.0],
            "market_value": [500.0],
            "currency": ["USD"],
        },
        index=pd.Index([spy], name="identifier"),
    )
    snapshots = {
        fof: make_constituents(fof_holdings, etf=fof),
        spy: make_constituents(etf_constituents_frame(), etf=spy),
    }
    with pytest.raises(exposure.ExposureError, match="nested ETF"):
        exposure.look_through(
            make_positions(fof_positions),
            snapshots,
            etfs={fof, spy},
            base_currency=BASE_CURRENCY,
            fx_rates={"USD": 1.0},
            timestamp=TIMESTAMP,
            parameters=PARAMETERS,
        )
    residual = exposure.look_through(
        make_positions(fof_positions),
        snapshots,
        etfs={fof, spy},
        base_currency=BASE_CURRENCY,
        fx_rates={"USD": 1.0},
        timestamp=TIMESTAMP,
        parameters=PARAMETERS,
        nav=1000.0,
        on_missing="residual",
        residual_tolerance=0.5,
    )
    assert any(str(reason) == "nested_etf" for reason in residual.residuals["reason"])

    self_hold = pd.DataFrame(
        {
            "identifier_kind": ["FIGI"],
            "weight": [1.0],
            "shares": [1.0],
            "market_value": [600.0],
            "currency": ["USD"],
        },
        index=pd.Index([spy], name="identifier"),
    )
    with pytest.raises(exposure.ExposureError, match="cycle"):
        exposure.look_through(
            make_positions(lookthrough_positions_frame()),
            {spy: make_constituents(self_hold, etf=spy)},
            etfs={spy},
            base_currency=BASE_CURRENCY,
            fx_rates={"USD": 1.0},
            timestamp=TIMESTAMP,
            parameters=PARAMETERS,
        )

    cycle_positions = pd.DataFrame(
        {
            "identifier_kind": ["FIGI", "FIGI"],
            "quantity": [1.0, 1.0],
            "market_value": [500.0, 500.0],
            "weight": [0.5, 0.5],
            "currency": ["USD", "USD"],
        },
        index=pd.Index([fof, spy], name="identifier"),
    )
    a_holds_b = pd.DataFrame(
        {
            "identifier_kind": ["FIGI"],
            "weight": [1.0],
            "shares": [1.0],
            "market_value": [500.0],
            "currency": ["USD"],
        },
        index=pd.Index([spy], name="identifier"),
    )
    b_holds_a = pd.DataFrame(
        {
            "identifier_kind": ["FIGI"],
            "weight": [1.0],
            "shares": [1.0],
            "market_value": [500.0],
            "currency": ["USD"],
        },
        index=pd.Index([fof], name="identifier"),
    )
    with pytest.raises(exposure.ExposureError, match="cycle"):
        exposure.look_through(
            make_positions(cycle_positions),
            {
                fof: make_constituents(a_holds_b, etf=fof),
                spy: make_constituents(b_holds_a, etf=spy),
            },
            etfs={fof, spy},
            base_currency=BASE_CURRENCY,
            fx_rates={"USD": 1.0},
            timestamp=TIMESTAMP,
            parameters=PARAMETERS,
            on_missing="residual",
            residual_tolerance=1.0,
        )


def test_future_constituent_snapshots_are_rejected() -> None:
    exposure = _exposure()
    positions = make_positions(lookthrough_positions_frame(), as_of=AS_OF)
    future = make_constituents(
        etf_constituents_frame(),
        etf=SYNTHETIC_FIGI_ETF,
        as_of=date(2026, 12, 19),
    )
    with pytest.raises(exposure.FutureHoldingsError, match="lookahead"):
        exposure.look_through(
            positions,
            {SYNTHETIC_FIGI_ETF: future},
            etfs={SYNTHETIC_FIGI_ETF},
            base_currency=BASE_CURRENCY,
            fx_rates={"USD": 1.0},
            timestamp=TIMESTAMP,
            parameters=PARAMETERS,
        )
    aware_positions = make_positions(
        lookthrough_positions_frame(),
        as_of=datetime(2026, 12, 18, 21, 0, tzinfo=UTC),
    )
    future_ts = make_constituents(
        etf_constituents_frame(),
        etf=SYNTHETIC_FIGI_ETF,
        as_of=datetime(2026, 12, 18, 22, 0, tzinfo=UTC),
    )
    with pytest.raises(exposure.FutureHoldingsError, match="lookahead"):
        exposure.look_through(
            aware_positions,
            {SYNTHETIC_FIGI_ETF: future_ts},
            etfs={SYNTHETIC_FIGI_ETF},
            base_currency=BASE_CURRENCY,
            fx_rates={"USD": 1.0},
            timestamp=TIMESTAMP,
            parameters=PARAMETERS,
        )


def test_missing_holdings_residual_applies_leverage() -> None:
    exposure = _exposure()
    positions = make_positions(leveraged_positions_frame())
    report = exposure.look_through(
        positions,
        {},
        etfs={SYNTHETIC_FIGI_LEV},
        leveraged_etfs={SYNTHETIC_FIGI_LEV},
        leverage={SYNTHETIC_FIGI_LEV: -1.0},
        base_currency=BASE_CURRENCY,
        fx_rates={"USD": 1.0},
        timestamp=TIMESTAMP,
        parameters=PARAMETERS,
        nav=200.0,
        on_missing="residual",
        residual_tolerance=0.0,
    )
    row = report.residuals.iloc[0]
    assert str(row["reason"]) == "missing_holdings"
    assert float(row["market_value"]) == pytest.approx(200.0)
    assert float(row["exposure"]) == pytest.approx(-200.0)


def test_lookthrough_missing_fx_requires_nav_and_zero_tolerance_breaches() -> None:
    exposure = _exposure()
    frame = lookthrough_positions_frame()
    frame.loc[SYNTHETIC_FIGI_ETF, "currency"] = "EUR"
    positions = make_positions(frame)
    constituents = {
        SYNTHETIC_FIGI_ETF: make_constituents(etf_constituents_frame(), etf=SYNTHETIC_FIGI_ETF)
    }
    with pytest.raises(exposure.ExposureError, match="explicit positive nav"):
        exposure.look_through(
            positions,
            constituents,
            etfs={SYNTHETIC_FIGI_ETF},
            base_currency=BASE_CURRENCY,
            fx_rates={"USD": 1.0},
            timestamp=TIMESTAMP,
            parameters=PARAMETERS,
            on_missing="residual",
            residual_tolerance=0.5,
        )
    with pytest.raises(exposure.ReconciliationError, match="tolerance"):
        exposure.look_through(
            positions,
            constituents,
            etfs={SYNTHETIC_FIGI_ETF},
            base_currency=BASE_CURRENCY,
            fx_rates={"USD": 1.0},
            timestamp=TIMESTAMP,
            parameters=PARAMETERS,
            nav=1000.0,
            on_missing="residual",
            residual_tolerance=0.0,
        )
    report = exposure.look_through(
        positions,
        constituents,
        etfs={SYNTHETIC_FIGI_ETF},
        base_currency=BASE_CURRENCY,
        fx_rates={"USD": 1.0},
        timestamp=TIMESTAMP,
        parameters=PARAMETERS,
        nav=1000.0,
        on_missing="residual",
        residual_tolerance=0.6,
    )
    assert any(str(reason) == "missing_fx" for reason in report.residuals["reason"])
    fx_row = report.residuals.loc[f"MISSING_FX:{SYNTHETIC_FIGI_ETF}"]
    assert str(fx_row["currency"]) == "EUR"
    assert float(fx_row["market_value_local"]) == pytest.approx(600.0)


def test_canonical_identifiers_and_unlisted_snapshots() -> None:
    exposure = _exposure()
    positions = make_positions(lookthrough_positions_frame())
    constituents = {
        SYNTHETIC_FIGI_ETF.lower(): make_constituents(
            etf_constituents_frame(), etf=SYNTHETIC_FIGI_ETF
        )
    }
    report = exposure.look_through(
        positions,
        constituents,
        etfs={SYNTHETIC_FIGI_ETF.lower()},
        mapped_identifiers={SYNTHETIC_ISIN.lower(), SYNTHETIC_ISIN_B.lower()},
        base_currency=BASE_CURRENCY,
        fx_rates={"USD": 1.0},
        timestamp=TIMESTAMP,
        parameters=PARAMETERS,
        nav=1000.0,
    )
    assert float(report.holdings.loc[SYNTHETIC_ISIN, "market_value"]) == pytest.approx(700.0)
    with pytest.raises(exposure.ExposureError, match="missing from etfs"):
        exposure.look_through(
            positions,
            {
                SYNTHETIC_FIGI_ETF: make_constituents(
                    etf_constituents_frame(), etf=SYNTHETIC_FIGI_ETF
                )
            },
            etfs=set(),
            base_currency=BASE_CURRENCY,
            fx_rates={"USD": 1.0},
            timestamp=TIMESTAMP,
            parameters=PARAMETERS,
        )


def test_declared_residual_identifiers_are_expected_under_raise() -> None:
    exposure = _exposure()
    pd = pytest.importorskip("pandas")
    frame = pd.DataFrame(
        {
            "identifier_kind": ["ISIN", "ISIN", "TICKER"],
            "weight": [0.50, 0.48, 0.02],
            "shares": [10.0, 9.0, 1.0],
            "market_value": [300.0, 288.0, 12.0],
            "currency": ["USD", "USD", "USD"],
        },
        index=pd.Index([SYNTHETIC_ISIN, SYNTHETIC_ISIN_B, SYNTHETIC_CASH], name="identifier"),
    )
    report = exposure.look_through(
        make_positions(lookthrough_positions_frame()),
        {SYNTHETIC_FIGI_ETF: make_constituents(frame, etf=SYNTHETIC_FIGI_ETF)},
        etfs={SYNTHETIC_FIGI_ETF},
        residual_identifiers={SYNTHETIC_CASH},
        base_currency=BASE_CURRENCY,
        fx_rates={"USD": 1.0},
        timestamp=TIMESTAMP,
        parameters=PARAMETERS,
        nav=1000.0,
    )
    key = f"RESIDUAL_ID:{SYNTHETIC_FIGI_ETF}:{SYNTHETIC_CASH}"
    assert key in report.residuals.index
    assert str(report.residuals.loc[key, "reason"]) == "residual_identifier"
    assert report.gap == pytest.approx(0.0)


def test_beta_duplicates_nan_coverage_and_tolerance() -> None:
    exposure = _exposure()
    pd = pytest.importorskip("pandas")
    positions = make_positions(long_short_positions_frame())
    duplicated = pd.DataFrame(
        {"beta": [1.2, 0.8]},
        index=pd.Index([SYNTHETIC_ISIN, SYNTHETIC_ISIN], name="identifier"),
    )
    with pytest.raises(exposure.ExposureError, match="unique"):
        exposure.beta_exposure(
            positions,
            duplicated,
            base_currency=BASE_CURRENCY,
            fx_rates=FX_RATES,
            timestamp=TIMESTAMP,
            parameters=PARAMETERS,
            nav=NAV,
        )
    betas = {
        SYNTHETIC_ISIN: 1.2,
        SYNTHETIC_ISIN_B: 0.8,
        SYNTHETIC_ISIN_C: float("nan"),
    }
    with pytest.raises(exposure.MissingBetaError, match=SYNTHETIC_ISIN_C):
        exposure.beta_exposure(
            positions,
            betas,
            base_currency=BASE_CURRENCY,
            fx_rates=FX_RATES,
            timestamp=TIMESTAMP,
            parameters=PARAMETERS,
            nav=NAV,
        )
    with pytest.raises(exposure.ReconciliationError, match="tolerance"):
        exposure.beta_exposure(
            positions,
            betas,
            base_currency=BASE_CURRENCY,
            fx_rates=FX_RATES,
            timestamp=TIMESTAMP,
            parameters=PARAMETERS,
            nav=NAV,
            on_missing="residual",
            residual_tolerance=0.0,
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
        residual_tolerance=0.3,
    )
    assert str(report.residuals.loc[SYNTHETIC_ISIN_C, "reason"]) == "missing_beta"
    assert report.beta_coverage == pytest.approx((800.0 + 500.0) / (800.0 + 500.0 + 300.0))
    with pytest.raises(ValueError, match="finite"):
        exposure.beta_exposure(
            positions,
            {SYNTHETIC_ISIN: 1.2, SYNTHETIC_ISIN_B: 0.8, SYNTHETIC_ISIN_C: float("inf")},
            base_currency=BASE_CURRENCY,
            fx_rates=FX_RATES,
            timestamp=TIMESTAMP,
            parameters=PARAMETERS,
            nav=NAV,
        )


def test_run_record_parameters_and_input_hash_collisions() -> None:
    exposure = _exposure()
    positions = make_positions(lookthrough_positions_frame())
    constituents = {
        SYNTHETIC_FIGI_ETF: make_constituents(etf_constituents_frame(), etf=SYNTHETIC_FIGI_ETF)
    }
    first = exposure.look_through(
        positions,
        constituents,
        etfs={SYNTHETIC_FIGI_ETF},
        base_currency=BASE_CURRENCY,
        fx_rates={"USD": 1.0},
        timestamp=TIMESTAMP,
        parameters=PARAMETERS,
        nav=1000.0,
    )
    second = exposure.look_through(
        positions,
        constituents,
        etfs={SYNTHETIC_FIGI_ETF},
        base_currency=BASE_CURRENCY,
        fx_rates={"USD": 1.0},
        timestamp=TIMESTAMP,
        parameters=PARAMETERS,
        nav=1000.0,
        residual_tolerance=0.01,
        on_missing="residual",
    )
    assert first.run.parameters["on_missing"] == "raise"
    assert second.run.parameters["on_missing"] == "residual"
    assert first.run.record_hash != second.run.record_hash
    assert first.run.parameters["nav_source"] == "caller"
    with pytest.raises(exposure.ExposureError, match="collides"):
        exposure.look_through(
            positions,
            constituents,
            etfs={SYNTHETIC_FIGI_ETF},
            base_currency=BASE_CURRENCY,
            fx_rates={"USD": 1.0},
            timestamp=TIMESTAMP,
            parameters=PARAMETERS,
            input_hashes={"positions": "a" * 64},
        )


def test_numpy_integers_are_accepted_as_real_numbers() -> None:
    from quantplex.risk.exposure._common import require_finite_number

    np = pytest.importorskip("numpy")
    assert require_finite_number(np.int64(800), label="market_value") == 800.0
    with pytest.raises(TypeError, match="real number"):
        require_finite_number(True, label="flag")
