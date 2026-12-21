"""Full-revaluation spot-by-vol grids for European options."""

from __future__ import annotations

import math
from datetime import date

import pytest

from derivatives_fixtures import (
    PARAMETERS,
    VALUATION_DATE,
    market_frame,
    option_contracts_frame,
)
from quantplex.risk._optional import risk_extra_installed
from schema_fixtures import AS_OF, SYNTHETIC_ISIN, SYNTHETIC_TICKER, TIMESTAMP

pytest.importorskip("pandas")

pytestmark = pytest.mark.skipif(
    not risk_extra_installed(),
    reason="quantplex[risk] is not installed",
)

SCALAR = {
    "identifier": SYNTHETIC_TICKER,
    "identifier_kind": "TICKER",
    "option_type": "call",
    "exercise_style": "european",
    "spot": 100.0,
    "strike": 100.0,
    "volatility": 0.20,
    "risk_free_rate": 0.05,
    "dividend_yield": 0.01,
    "borrow_cost": 0.0,
    "contract_multiplier": 1.0,
    "time_to_expiry": 1.0,
    "spot_shocks": (-0.2, 0.0, 0.2),
    "vol_shocks": (-0.05, 0.0, 0.10),
    "spot_shock_mode": "relative",
    "vol_shock_mode": "absolute",
    "timestamp": TIMESTAMP,
    "parameters": PARAMETERS,
    "as_of": AS_OF,
}


def _deriv():
    import quantplex.risk.derivatives as derivatives

    return derivatives


def test_grid_reproduces_direct_bsm_repricing() -> None:
    derivatives = _deriv()
    grid = derivatives.revaluation_grid(**SCALAR)
    for spot_shock in SCALAR["spot_shocks"]:
        shocked_spot = 100.0 * (1.0 + spot_shock)
        for vol_shock in SCALAR["vol_shocks"]:
            shocked_vol = 0.20 + vol_shock
            label = f"QPXA|spot_shock={spot_shock!r}|vol_shock={vol_shock!r}"
            direct = derivatives.european_price(
                option_type="call",
                exercise_style="european",
                spot=shocked_spot,
                strike=100.0,
                volatility=shocked_vol,
                risk_free_rate=0.05,
                dividend_yield=0.01,
                borrow_cost=0.0,
                contract_multiplier=1.0,
                time_to_expiry=1.0,
            )
            assert grid.loc[label, "shocked_price"] == pytest.approx(direct, abs=0.0)
            base = derivatives.european_price(
                option_type="call",
                exercise_style="european",
                spot=100.0,
                strike=100.0,
                volatility=0.20,
                risk_free_rate=0.05,
                dividend_yield=0.01,
                borrow_cost=0.0,
                contract_multiplier=1.0,
                time_to_expiry=1.0,
            )
            assert grid.loc[label, "base_price"] == pytest.approx(base, abs=0.0)
            assert grid.loc[label, "pnl_full"] == pytest.approx(direct - base, abs=0.0)


def test_absolute_spot_and_relative_vol_modes() -> None:
    derivatives = _deriv()
    grid = derivatives.revaluation_grid(
        **{
            **SCALAR,
            "spot_shocks": (-10.0, 0.0),
            "vol_shocks": (0.0, 0.25),
            "spot_shock_mode": "absolute",
            "vol_shock_mode": "relative",
        }
    )
    row = grid.loc["QPXA|spot_shock=-10.0|vol_shock=0.25"]
    assert row["shocked_spot"] == pytest.approx(90.0)
    assert row["shocked_volatility"] == pytest.approx(0.25)
    direct = derivatives.european_price(
        option_type="call",
        exercise_style="european",
        spot=90.0,
        strike=100.0,
        volatility=0.25,
        risk_free_rate=0.05,
        dividend_yield=0.01,
        borrow_cost=0.0,
        contract_multiplier=1.0,
        time_to_expiry=1.0,
    )
    assert row["shocked_price"] == pytest.approx(direct, abs=0.0)


def test_shock_modes_are_required() -> None:
    derivatives = _deriv()
    payload = dict(SCALAR)
    del payload["spot_shock_mode"]
    with pytest.raises(TypeError, match="spot_shock_mode"):
        derivatives.revaluation_grid(**payload)
    payload = dict(SCALAR)
    del payload["vol_shock_mode"]
    with pytest.raises(TypeError, match="vol_shock_mode"):
        derivatives.revaluation_grid(**payload)


def test_non_european_exercise_style_raises() -> None:
    derivatives = _deriv()
    with pytest.raises(NotImplementedError, match="american"):
        derivatives.revaluation_grid(**{**SCALAR, "exercise_style": "american"})
    with pytest.raises(NotImplementedError, match="bermudan"):
        derivatives.revaluation_grid(**{**SCALAR, "exercise_style": "bermudan"})


def test_delta_and_delta_gamma_are_reported() -> None:
    derivatives = _deriv()
    grid = derivatives.revaluation_grid(**SCALAR)
    greeks = derivatives.european_greeks(
        option_type="call",
        exercise_style="european",
        spot=100.0,
        strike=100.0,
        volatility=0.20,
        risk_free_rate=0.05,
        dividend_yield=0.01,
        borrow_cost=0.0,
        contract_multiplier=1.0,
        time_to_expiry=1.0,
        vega_scale="1.00",
        rho_scale="1.00",
        theta_period="year",
    )
    row = grid.loc["QPXA|spot_shock=-0.2|vol_shock=0.0"]
    d_spot = -20.0
    assert row["delta"] == pytest.approx(greeks.delta)
    assert row["gamma"] == pytest.approx(greeks.gamma)
    assert row["pnl_delta"] == pytest.approx(greeks.delta * d_spot)
    assert row["pnl_delta_gamma"] == pytest.approx(
        greeks.delta * d_spot + 0.5 * greeks.gamma * d_spot * d_spot
    )
    vol_only = grid.loc["QPXA|spot_shock=0.0|vol_shock=0.1"]
    assert vol_only["pnl_delta"] == pytest.approx(0.0)
    assert vol_only["pnl_delta_gamma"] == pytest.approx(0.0)
    assert vol_only["pnl_full"] != pytest.approx(0.0)


def test_grid_carries_run_record_and_is_frozen() -> None:
    derivatives = _deriv()
    schema = __import__("quantplex.risk.schema", fromlist=["schema"])
    grid = derivatives.revaluation_grid(**SCALAR)
    record = schema.verify_run_record(grid)
    assert record.parameters["spot_shock_mode"] == "relative"
    assert record.parameters["vol_shock_mode"] == "absolute"
    assert list(record.parameters["spot_shocks"]) == [-0.2, 0.0, 0.2]
    assert record.as_of == "2026-12-18"
    values = grid["pnl_full"].to_numpy(copy=False)
    assert values.flags.writeable is False


def test_rejects_bool_inf_nan_and_non_positive() -> None:
    derivatives = _deriv()
    with pytest.raises(TypeError, match="spot"):
        derivatives.revaluation_grid(**{**SCALAR, "spot": True})
    with pytest.raises(ValueError, match="spot"):
        derivatives.revaluation_grid(**{**SCALAR, "spot": float("inf")})
    with pytest.raises(ValueError, match="volatility"):
        derivatives.revaluation_grid(**{**SCALAR, "volatility": float("nan")})
    with pytest.raises(ValueError, match="time_to_expiry"):
        derivatives.revaluation_grid(**{**SCALAR, "time_to_expiry": 0.0})
    with pytest.raises(ValueError, match="shocked spot"):
        derivatives.revaluation_grid(**{**SCALAR, "spot_shocks": (-1.0,)})
    with pytest.raises(TypeError, match="spot_shocks"):
        derivatives.revaluation_grid(**{**SCALAR, "spot_shocks": (True,)})


def _table_grid(**overrides):
    derivatives = _deriv()
    payload = {
        "valuation_date": VALUATION_DATE,
        "risk_free_rate": 0.05,
        "dividend_yield": 0.01,
        "borrow_cost": 0.0,
        "day_count": "ACT/365",
        "calendar": None,
        "spot_shocks": (-0.1, 0.0, 0.1),
        "vol_shocks": (0.0, 0.05),
        "spot_shock_mode": "relative",
        "vol_shock_mode": "absolute",
        "timestamp": TIMESTAMP,
        "parameters": PARAMETERS,
        "as_of": AS_OF,
    }
    payload.update(overrides)
    return derivatives.revaluation_grid_option_contracts(option_contracts_frame(), **payload)


def test_table_grid_aligns_by_identifier() -> None:
    derivatives = _deriv()
    baseline = _table_grid()
    shuffled = derivatives.revaluation_grid_option_contracts(
        option_contracts_frame(),
        market_frame(reverse=True),
        valuation_date=VALUATION_DATE,
        risk_free_rate=0.05,
        dividend_yield=0.01,
        borrow_cost=0.0,
        day_count="ACT/365",
        calendar=None,
        spot_shocks=(-0.1, 0.0, 0.1),
        vol_shocks=(0.0, 0.05),
        spot_shock_mode="relative",
        vol_shock_mode="absolute",
        timestamp=TIMESTAMP,
        parameters=PARAMETERS,
        as_of=AS_OF,
    )
    assert list(shuffled.index) == list(baseline.index)
    assert shuffled["shocked_price"].tolist() == pytest.approx(baseline["shocked_price"].tolist())
    assert SYNTHETIC_ISIN in set(baseline["contract_identifier"])


def test_table_grid_matches_direct_repricing() -> None:
    derivatives = _deriv()
    from quantplex.dates import year_fraction

    grid = _table_grid()
    contracts = option_contracts_frame()
    for identifier, row in contracts.iterrows():
        tenor = year_fraction(
            VALUATION_DATE,
            date.fromisoformat(str(row["expiry"])),
            day_count="ACT/365",
            calendar=None,
        )
        for spot_shock in (-0.1, 0.0, 0.1):
            shocked_spot = float(row["spot"]) * (1.0 + spot_shock)
            for vol_shock in (0.0, 0.05):
                shocked_vol = float(row["volatility"]) + vol_shock
                label = f"{identifier}|spot_shock={spot_shock!r}|vol_shock={vol_shock!r}"
                direct = derivatives.european_price(
                    option_type=row["option_type"],
                    exercise_style="european",
                    spot=shocked_spot,
                    strike=float(row["strike"]),
                    volatility=shocked_vol,
                    risk_free_rate=0.05,
                    dividend_yield=0.01,
                    borrow_cost=0.0,
                    contract_multiplier=float(row["contract_multiplier"]),
                    time_to_expiry=tenor,
                )
                assert grid.loc[label, "shocked_price"] == pytest.approx(direct, abs=1e-12)


def test_american_row_raises_on_table() -> None:
    derivatives = _deriv()
    frame = option_contracts_frame()
    frame.loc[SYNTHETIC_ISIN, "exercise_style"] = "american"
    with pytest.raises(NotImplementedError, match="american"):
        derivatives.revaluation_grid_option_contracts(
            frame,
            valuation_date=VALUATION_DATE,
            risk_free_rate=0.05,
            dividend_yield=0.01,
            borrow_cost=0.0,
            day_count="ACT/365",
            calendar=None,
            spot_shocks=(0.0,),
            vol_shocks=(0.0,),
            spot_shock_mode="relative",
            vol_shock_mode="absolute",
            timestamp=TIMESTAMP,
            parameters=PARAMETERS,
            as_of=AS_OF,
        )


def test_zero_maturity_contract_raises() -> None:
    derivatives = _deriv()
    frame = option_contracts_frame()
    frame.loc[SYNTHETIC_ISIN, "expiry"] = "2026-01-15"
    with pytest.raises(ValueError, match="time_to_expiry"):
        derivatives.revaluation_grid_option_contracts(
            frame,
            valuation_date=VALUATION_DATE,
            risk_free_rate=0.05,
            dividend_yield=0.01,
            borrow_cost=0.0,
            day_count="ACT/365",
            calendar=None,
            spot_shocks=(0.0,),
            vol_shocks=(0.0,),
            spot_shock_mode="relative",
            vol_shock_mode="absolute",
            timestamp=TIMESTAMP,
            parameters=PARAMETERS,
            as_of=AS_OF,
        )


def test_revaluation_public_names_stay_read_only() -> None:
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
        "revaluation_grid",
        "revaluation_grid_option_contracts",
        "REVALUATION_SPEC",
    ):
        assert name in derivatives.__all__
        lowered = name.lower()
        assert not any(token in lowered for token in blocked), name
    assert math.isfinite(1.0)


def test_run_record_includes_option_type_and_multiplier() -> None:
    derivatives = _deriv()
    schema = __import__("quantplex.risk.schema", fromlist=["schema"])
    call = derivatives.revaluation_grid(**SCALAR)
    put = derivatives.revaluation_grid(**{**SCALAR, "option_type": "put"})
    scaled = derivatives.revaluation_grid(**{**SCALAR, "contract_multiplier": 100.0})
    call_record = schema.verify_run_record(call)
    put_record = schema.verify_run_record(put)
    scaled_record = schema.verify_run_record(scaled)
    assert call_record.parameters["option_type"] == "call"
    assert put_record.parameters["option_type"] == "put"
    assert call_record.parameters["contract_multiplier"] == 1.0
    assert scaled_record.parameters["contract_multiplier"] == 100.0
    assert call_record.input_hashes["contract"] != put_record.input_hashes["contract"]
    assert call_record.input_hashes["contract"] != scaled_record.input_hashes["contract"]
    assert dict(call_record.parameters) != dict(put_record.parameters)
    assert dict(call_record.parameters) != dict(scaled_record.parameters)


def test_empty_contracts_table_raises() -> None:
    derivatives = _deriv()
    frame = option_contracts_frame().iloc[0:0]
    with pytest.raises(derivatives.DerivativesError, match="contracts must be non-empty"):
        derivatives.revaluation_grid_option_contracts(
            frame,
            valuation_date=VALUATION_DATE,
            risk_free_rate=0.05,
            dividend_yield=0.01,
            borrow_cost=0.0,
            day_count="ACT/365",
            calendar=None,
            spot_shocks=(0.0,),
            vol_shocks=(0.0,),
            spot_shock_mode="relative",
            vol_shock_mode="absolute",
            timestamp=TIMESTAMP,
            parameters=PARAMETERS,
            as_of=AS_OF,
        )


def test_adjacent_float_shock_labels_do_not_collide() -> None:
    derivatives = _deriv()
    first = 0.1
    second = math.nextafter(0.1, 1.0)
    grid = derivatives.revaluation_grid(
        **{**SCALAR, "spot_shocks": (first, second), "vol_shocks": (0.0,)}
    )
    assert len(grid) == 2
    assert f"QPXA|spot_shock={first!r}|vol_shock={0.0!r}" in grid.index
    assert f"QPXA|spot_shock={second!r}|vol_shock={0.0!r}" in grid.index


def test_overflow_shock_raises() -> None:
    derivatives = _deriv()
    with pytest.raises(ValueError, match="shocked spot"):
        derivatives.revaluation_grid(
            **{
                **SCALAR,
                "spot": 1e308,
                "spot_shocks": (1.0,),
                "vol_shocks": (0.0,),
                "spot_shock_mode": "relative",
            }
        )


def test_table_absolute_vol_matches_direct_model_price() -> None:
    derivatives = _deriv()
    from quantplex.dates import year_fraction
    from quantplex.risk.derivatives.bsm import model_price

    grid = derivatives.revaluation_grid_option_contracts(
        option_contracts_frame(),
        valuation_date=VALUATION_DATE,
        risk_free_rate=0.05,
        dividend_yield=0.01,
        borrow_cost=0.0,
        day_count="ACT/365",
        calendar=None,
        spot_shocks=(-0.1, 0.0),
        vol_shocks=(0.0, 0.05),
        spot_shock_mode="relative",
        vol_shock_mode="absolute",
        timestamp=TIMESTAMP,
        parameters=PARAMETERS,
        as_of=AS_OF,
    )
    contracts = option_contracts_frame()
    for identifier, row in contracts.iterrows():
        tenor = year_fraction(
            VALUATION_DATE,
            date.fromisoformat(str(row["expiry"])),
            day_count="ACT/365",
            calendar=None,
        )
        for spot_shock in (-0.1, 0.0):
            shocked_spot = float(row["spot"]) * (1.0 + spot_shock)
            for vol_shock in (0.0, 0.05):
                shocked_vol = float(row["volatility"]) + vol_shock
                label = f"{identifier}|spot_shock={spot_shock!r}|vol_shock={vol_shock!r}"
                model = model_price(
                    option_type=row["option_type"],
                    spot=shocked_spot,
                    strike=float(row["strike"]),
                    volatility=shocked_vol,
                    risk_free_rate=0.05,
                    dividend_yield=0.01,
                    borrow_cost=0.0,
                    time_to_expiry=tenor,
                )
                expected = model * float(row["contract_multiplier"])
                assert grid.loc[label, "shocked_price"] == pytest.approx(expected, abs=1e-12)
