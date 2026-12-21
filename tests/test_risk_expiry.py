"""Expiry ladder, pin-risk, and gamma-profile diagnostics."""

from __future__ import annotations

import math
from datetime import date

import pytest

from derivatives_fixtures import PARAMETERS, VALUATION_DATE, market_frame, option_book_frame
from quantplex.dates import year_fraction
from quantplex.risk._optional import risk_extra_installed
from schema_fixtures import AS_OF, SYNTHETIC_ISIN, SYNTHETIC_ISIN_B, SYNTHETIC_TICKER, TIMESTAMP

pytest.importorskip("pandas")

pytestmark = pytest.mark.skipif(
    not risk_extra_installed(),
    reason="quantplex[risk] is not installed",
)

LADDER = {
    "valuation_date": VALUATION_DATE,
    "risk_free_rate": 0.05,
    "dividend_yield": 0.01,
    "borrow_cost": 0.0,
    "day_count": "ACT/365",
    "calendar": None,
    "group_by": "expiry_date",
    "pin_band": 2.0,
    "near_expiry_year_fraction": 0.10,
    "vega_scale": "1.00",
    "theta_period": "year",
    "timestamp": TIMESTAMP,
    "parameters": PARAMETERS,
    "as_of": AS_OF,
}


def _deriv():
    import quantplex.risk.derivatives as derivatives

    return derivatives


def test_expiry_ladder_groups_by_expiry_date() -> None:
    derivatives = _deriv()
    ladder = derivatives.expiry_ladder(option_book_frame(), **LADDER)
    assert list(ladder.index) == ["2026-02-16", "2027-01-15"]
    short = ladder.loc["2026-02-16"]
    long = ladder.loc["2027-01-15"]
    assert short["n_rows"] == 1.0
    assert long["n_rows"] == 2.0
    assert short["contract_count"] == pytest.approx(-2.0)
    assert long["contract_count"] == pytest.approx(12.0)
    book = option_book_frame()
    expected_notional = float(book.loc[SYNTHETIC_ISIN, "quantity"]) * float(
        book.loc[SYNTHETIC_ISIN, "contract_multiplier"]
    ) * float(book.loc[SYNTHETIC_ISIN, "spot"]) + float(
        book.loc[SYNTHETIC_TICKER, "quantity"]
    ) * float(book.loc[SYNTHETIC_TICKER, "contract_multiplier"]) * float(
        book.loc[SYNTHETIC_TICKER, "spot"]
    )
    assert long["notional"] == pytest.approx(expected_notional)
    assert math.isfinite(float(long["delta"]))
    assert math.isfinite(float(long["gamma"]))
    assert math.isfinite(float(long["vega"]))
    assert math.isfinite(float(long["theta"]))


def test_expiry_ladder_day_count_buckets() -> None:
    derivatives = _deriv()
    ladder = derivatives.expiry_ladder(
        option_book_frame(),
        **{**LADDER, "group_by": "day_count_bucket"},
        bucket_edges=(0.0, 0.25, 1.5),
    )
    short_tenor = year_fraction(
        VALUATION_DATE, date(2026, 2, 16), day_count="ACT/365", calendar=None
    )
    assert 0.0 < short_tenor <= 0.25
    assert list(ladder.index) == ["(0, 0.25]", "(0.25, 1.5]"]
    assert ladder.loc["(0, 0.25]", "n_rows"] == 1.0
    assert ladder.loc["(0.25, 1.5]", "n_rows"] == 2.0


def test_pin_risk_flags_distance_inside_band() -> None:
    derivatives = _deriv()
    pin = derivatives.pin_risk_diagnostics(
        option_book_frame(),
        valuation_date=VALUATION_DATE,
        risk_free_rate=0.05,
        dividend_yield=0.01,
        borrow_cost=0.0,
        day_count="ACT/365",
        calendar=None,
        pin_band=2.0,
        near_expiry_year_fraction=0.10,
        timestamp=TIMESTAMP,
        parameters=PARAMETERS,
        as_of=AS_OF,
    )
    assert bool(pin.loc[SYNTHETIC_ISIN, "in_pin_band"]) is True
    assert pin.loc[SYNTHETIC_ISIN, "pin_distance"] == pytest.approx(0.0)
    assert bool(pin.loc[SYNTHETIC_ISIN_B, "in_pin_band"]) is False
    assert pin.loc[SYNTHETIC_ISIN_B, "pin_distance"] == pytest.approx(10.0)
    ladder = derivatives.expiry_ladder(option_book_frame(), **LADDER)
    assert ladder.loc["2027-01-15", "pin_contract_count"] == pytest.approx(10.0)
    assert ladder.loc["2027-01-15", "min_pin_distance"] == pytest.approx(0.0)


def test_gamma_profile_matches_analytic_and_local_convexity() -> None:
    derivatives = _deriv()
    profile = derivatives.gamma_profile(
        option_book_frame(),
        valuation_date=VALUATION_DATE,
        risk_free_rate=0.05,
        dividend_yield=0.01,
        borrow_cost=0.0,
        day_count="ACT/365",
        calendar=None,
        spot_levels=(90.0, 100.0, 110.0),
        spot_level_mode="absolute",
        local_spot_step=0.5,
        timestamp=TIMESTAMP,
        parameters=PARAMETERS,
        as_of=AS_OF,
    )
    row = profile.loc[f"spot_level={100.0!r}"]
    book = option_book_frame()
    share = 0.0
    dollar = 0.0
    value = 0.0
    up = 0.0
    down = 0.0
    for _identifier, contract in book.iterrows():
        tenor = year_fraction(
            VALUATION_DATE,
            date.fromisoformat(str(contract["expiry"])),
            day_count="ACT/365",
            calendar=None,
        )
        greeks = derivatives.european_greeks(
            option_type=contract["option_type"],
            exercise_style="european",
            spot=100.0,
            strike=float(contract["strike"]),
            volatility=float(contract["volatility"]),
            risk_free_rate=0.05,
            dividend_yield=0.01,
            borrow_cost=0.0,
            contract_multiplier=float(contract["contract_multiplier"]),
            time_to_expiry=tenor,
            vega_scale="1.00",
            rho_scale="1.00",
            theta_period="year",
        )
        quantity = float(contract["quantity"])
        share += greeks.gamma * quantity
        dollar += greeks.gamma * quantity * 100.0
        scale = quantity * float(contract["contract_multiplier"])
        value += (
            derivatives.european_price(
                option_type=contract["option_type"],
                exercise_style="european",
                spot=100.0,
                strike=float(contract["strike"]),
                volatility=float(contract["volatility"]),
                risk_free_rate=0.05,
                dividend_yield=0.01,
                borrow_cost=0.0,
                contract_multiplier=1.0,
                time_to_expiry=tenor,
            )
            * scale
        )
        up += (
            derivatives.european_price(
                option_type=contract["option_type"],
                exercise_style="european",
                spot=100.5,
                strike=float(contract["strike"]),
                volatility=float(contract["volatility"]),
                risk_free_rate=0.05,
                dividend_yield=0.01,
                borrow_cost=0.0,
                contract_multiplier=1.0,
                time_to_expiry=tenor,
            )
            * scale
        )
        down += (
            derivatives.european_price(
                option_type=contract["option_type"],
                exercise_style="european",
                spot=99.5,
                strike=float(contract["strike"]),
                volatility=float(contract["volatility"]),
                risk_free_rate=0.05,
                dividend_yield=0.01,
                borrow_cost=0.0,
                contract_multiplier=1.0,
                time_to_expiry=tenor,
            )
            * scale
        )
    assert row["share_gamma"] == pytest.approx(share)
    assert row["dollar_gamma"] == pytest.approx(dollar)
    assert row["book_value"] == pytest.approx(value)
    assert row["local_convexity"] == pytest.approx((up - 2.0 * value + down) / 0.25)
    assert row["share_gamma_unit"] == "share_gamma"
    assert row["dollar_gamma_unit"] == "dollar_gamma"


def test_market_table_aligns_by_identifier() -> None:
    derivatives = _deriv()
    baseline = derivatives.expiry_ladder(option_book_frame(), **LADDER)
    shuffled = derivatives.expiry_ladder(
        option_book_frame(),
        market_frame(reverse=True),
        **LADDER,
    )
    assert list(shuffled.index) == list(baseline.index)
    assert shuffled["delta"].tolist() == pytest.approx(baseline["delta"].tolist())


def test_non_european_exercise_style_raises() -> None:
    derivatives = _deriv()
    frame = option_book_frame()
    frame.loc[SYNTHETIC_ISIN, "exercise_style"] = "american"
    with pytest.raises(NotImplementedError, match="american"):
        derivatives.expiry_ladder(frame, **LADDER)
    with pytest.raises(NotImplementedError, match="bermudan"):
        frame.loc[SYNTHETIC_ISIN, "exercise_style"] = "bermudan"
        derivatives.gamma_profile(
            frame,
            valuation_date=VALUATION_DATE,
            risk_free_rate=0.05,
            dividend_yield=0.01,
            borrow_cost=0.0,
            day_count="ACT/365",
            calendar=None,
            spot_levels=(100.0,),
            spot_level_mode="absolute",
            local_spot_step=0.5,
            timestamp=TIMESTAMP,
            parameters=PARAMETERS,
            as_of=AS_OF,
        )


def test_required_expiry_arguments_and_bad_inputs() -> None:
    derivatives = _deriv()
    payload = dict(LADDER)
    del payload["group_by"]
    with pytest.raises(TypeError, match="group_by"):
        derivatives.expiry_ladder(option_book_frame(), **payload)
    with pytest.raises(derivatives.DerivativesError, match="bucket_edges"):
        derivatives.expiry_ladder(
            option_book_frame(),
            **{**LADDER, "group_by": "day_count_bucket"},
        )
    with pytest.raises(TypeError, match="pin_band"):
        derivatives.expiry_ladder(option_book_frame(), **{**LADDER, "pin_band": True})
    with pytest.raises(ValueError, match="pin_band"):
        derivatives.expiry_ladder(option_book_frame(), **{**LADDER, "pin_band": float("inf")})
    frame = option_book_frame()
    frame["spot"] = frame["spot"].astype("float32")
    with pytest.raises(Exception, match="float64|dtype"):
        derivatives.expiry_ladder(frame, **LADDER)


def test_expiry_outputs_carry_run_record_and_are_frozen() -> None:
    derivatives = _deriv()
    schema = __import__("quantplex.risk.schema", fromlist=["schema"])
    ladder = derivatives.expiry_ladder(option_book_frame(), **LADDER)
    record = schema.verify_run_record(ladder)
    assert record.parameters["group_by"] == "expiry_date"
    assert record.parameters["pin_band"] == 2.0
    assert record.as_of == "2026-12-18"
    values = ladder["gamma"].to_numpy(copy=False)
    assert values.flags.writeable is False
    profile = derivatives.gamma_profile(
        option_book_frame(),
        valuation_date=VALUATION_DATE,
        risk_free_rate=0.05,
        dividend_yield=0.01,
        borrow_cost=0.0,
        day_count="ACT/365",
        calendar=None,
        spot_levels=(100.0,),
        spot_level_mode="absolute",
        local_spot_step=0.5,
        timestamp=TIMESTAMP,
        parameters=PARAMETERS,
        as_of=AS_OF,
    )
    profile_record = schema.verify_run_record(profile)
    assert profile_record.parameters["share_gamma_unit"].startswith("share_gamma")
    assert profile["share_gamma"].to_numpy(copy=False).flags.writeable is False


def test_empty_expiry_tables_raise() -> None:
    derivatives = _deriv()
    empty = option_book_frame().iloc[0:0]
    with pytest.raises(derivatives.DerivativesError, match="non-empty"):
        derivatives.expiry_ladder(empty, **LADDER)
    with pytest.raises(derivatives.DerivativesError, match="non-empty"):
        derivatives.pin_risk_diagnostics(
            empty,
            valuation_date=VALUATION_DATE,
            risk_free_rate=0.05,
            dividend_yield=0.01,
            borrow_cost=0.0,
            day_count="ACT/365",
            calendar=None,
            pin_band=2.0,
            near_expiry_year_fraction=0.10,
            timestamp=TIMESTAMP,
            parameters=PARAMETERS,
            as_of=AS_OF,
        )
    with pytest.raises(derivatives.DerivativesError, match="non-empty"):
        derivatives.gamma_profile(
            empty,
            valuation_date=VALUATION_DATE,
            risk_free_rate=0.05,
            dividend_yield=0.01,
            borrow_cost=0.0,
            day_count="ACT/365",
            calendar=None,
            spot_levels=(100.0,),
            spot_level_mode="absolute",
            local_spot_step=0.5,
            timestamp=TIMESTAMP,
            parameters=PARAMETERS,
            as_of=AS_OF,
        )


def test_reserved_input_hashes_are_rejected() -> None:
    derivatives = _deriv()
    with pytest.raises(derivatives.DerivativesError, match="reserved keys"):
        derivatives.expiry_ladder(
            option_book_frame(),
            **LADDER,
            input_hashes={"contracts": "a" * 64},
        )
    with pytest.raises(derivatives.DerivativesError, match="reserved keys"):
        derivatives.gamma_profile(
            option_book_frame(),
            valuation_date=VALUATION_DATE,
            risk_free_rate=0.05,
            dividend_yield=0.01,
            borrow_cost=0.0,
            day_count="ACT/365",
            calendar=None,
            spot_levels=(100.0,),
            spot_level_mode="absolute",
            local_spot_step=0.5,
            timestamp=TIMESTAMP,
            parameters=PARAMETERS,
            as_of=AS_OF,
            input_hashes={"spot_levels": "b" * 64},
        )


def test_gamma_profile_labels_use_repr() -> None:
    derivatives = _deriv()
    neighbour = 100.0 + 1e-14
    profile = derivatives.gamma_profile(
        option_book_frame(),
        valuation_date=VALUATION_DATE,
        risk_free_rate=0.05,
        dividend_yield=0.01,
        borrow_cost=0.0,
        day_count="ACT/365",
        calendar=None,
        spot_levels=(100.0, neighbour),
        spot_level_mode="absolute",
        local_spot_step=0.5,
        timestamp=TIMESTAMP,
        parameters=PARAMETERS,
        as_of=AS_OF,
    )
    assert list(profile.index) == [f"spot_level={100.0!r}", f"spot_level={neighbour!r}"]
    assert profile.index.is_unique


def test_contract_count_and_gamma_concentration_conventions() -> None:
    derivatives = _deriv()
    ladder = derivatives.expiry_ladder(option_book_frame(), **LADDER)
    assert ladder.loc["2027-01-15", "contract_count"] == pytest.approx(12.0)
    pin = derivatives.pin_risk_diagnostics(
        option_book_frame(),
        valuation_date=VALUATION_DATE,
        risk_free_rate=0.05,
        dividend_yield=0.01,
        borrow_cost=0.0,
        day_count="ACT/365",
        calendar=None,
        pin_band=2.0,
        near_expiry_year_fraction=0.10,
        timestamp=TIMESTAMP,
        parameters=PARAMETERS,
        as_of=AS_OF,
    )
    assert ladder.loc["2027-01-15", "pin_contract_count"] == pytest.approx(
        abs(float(pin.loc[SYNTHETIC_ISIN, "quantity"]))
    )
    concentration = float(ladder.loc["2026-02-16", "gamma_concentration"])
    assert 0.0 <= concentration <= 1.0


def test_expiry_public_names_stay_read_only() -> None:
    derivatives = _deriv()
    blocked = (
        "optimize",
        "rebalance",
        "allocate",
        "build_portfolio",
        "target_weight",
        "hedge",
        "order",
    )
    for name in (
        "expiry_ladder",
        "pin_risk_diagnostics",
        "gamma_profile",
        "OPTION_BOOK_SPEC",
        "EXPIRY_LADDER_SPEC",
        "PIN_RISK_SPEC",
        "GAMMA_PROFILE_SPEC",
    ):
        assert name in derivatives.__all__
        lowered = name.lower()
        assert not any(token in lowered for token in blocked), name
