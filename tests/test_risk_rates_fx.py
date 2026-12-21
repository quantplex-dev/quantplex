"""Yield curves, DV01, key-rate DV01, and FX delta."""

from __future__ import annotations

from datetime import date

import pytest

from derivatives_fixtures import PARAMETERS
from quantplex.risk._optional import risk_extra_installed
from schema_fixtures import AS_OF, TIMESTAMP

pytest.importorskip("pandas")

pytestmark = pytest.mark.skipif(
    not risk_extra_installed(),
    reason="quantplex[risk] is not installed",
)

CURVE_KW = {
    "as_of": date(2026, 1, 15),
    "tenors": (0.5, 1.0, 2.0, 5.0),
    "zero_rates": (0.03, 0.035, 0.04, 0.045),
    "compounding": "continuous",
    "interpolation": "linear_zero",
    "day_count": "ACT/365",
    "calendar": None,
}


def _deriv():
    import quantplex.risk.derivatives as derivatives

    return derivatives


def _curve(**overrides):
    derivatives = _deriv()
    payload = dict(CURVE_KW)
    payload.update(overrides)
    return derivatives.YieldCurve(**payload)


def _cashflows():
    import pandas as pd

    return pd.DataFrame(
        {
            "identifier_kind": ["TICKER", "TICKER", "TICKER"],
            "amount": [3.0, 3.0, 103.0],
            "currency": ["USD", "USD", "USD"],
            "tenor": [1.0, 2.0, 3.0],
            "payment_date": [None, None, None],
        },
        index=pd.Index(["CF1", "CF2", "CF3"], name="identifier"),
    )


def _positions():
    import pandas as pd

    return pd.DataFrame(
        {
            "identifier_kind": ["TICKER", "TICKER", "TICKER"],
            "currency": ["USD", "EUR", "JPY"],
            "local_value": [100.0, 50.0, 10000.0],
        },
        index=pd.Index(["PUSD", "PEUR", "PJPY"], name="identifier"),
    )


def _fx_rates(*, reverse: bool = False):
    import pandas as pd

    identifiers = ["EUR", "JPY"]
    rates = [1.10, 0.0067]
    directions = ["base_per_foreign", "base_per_foreign"]
    if reverse:
        identifiers = list(reversed(identifiers))
        rates = list(reversed(rates))
        directions = list(reversed(directions))
    return pd.DataFrame(
        {"base_per_foreign": rates, "quote_direction": directions},
        index=pd.Index(identifiers, name="identifier"),
    )


def test_yield_curve_discount_and_zero_round_trip() -> None:
    curve = _curve()
    assert curve.discount_factor(0.0) == 1.0
    assert curve.zero_rate(1.0) == pytest.approx(0.035)
    assert curve.discount_factor(1.0) == pytest.approx(math_exp(-0.035))
    mid = curve.zero_rate(1.5)
    assert mid == pytest.approx(0.0375)
    dated = _deriv().YieldCurve.from_pillar_dates(
        as_of=date(2026, 1, 15),
        pillar_dates=(date(2026, 7, 14), date(2027, 1, 15)),
        zero_rates=(0.03, 0.035),
        compounding="continuous",
        interpolation="linear_zero",
        day_count="ACT/365",
        calendar=None,
    )
    assert dated.tenors[1] == pytest.approx(1.0)


def math_exp(value: float) -> float:
    import math

    return math.exp(value)


def test_compounding_and_interpolation_change_discount() -> None:
    continuous = _curve()
    annual = _curve(compounding="annual")
    log_linear = _curve(interpolation="log_linear_df")
    assert continuous.discount_factor(1.0) != pytest.approx(annual.discount_factor(1.0))
    assert log_linear.discount_factor(1.0) == pytest.approx(continuous.discount_factor(1.0))
    bond = continuous.present_value_coupon_bond(
        face=100.0, coupon_rate=0.04, frequency=2, maturity=2.0
    )
    zero = continuous.present_value_zero_coupon(face=100.0, maturity=2.0)
    assert bond > zero


def test_yield_curve_rejects_bad_pillars_and_conventions() -> None:
    derivatives = _deriv()
    with pytest.raises(TypeError, match="tenor"):
        _curve(tenors=(True, 1.0, 2.0, 5.0))
    with pytest.raises(ValueError, match="finite"):
        _curve(zero_rates=(0.03, float("nan"), 0.04, 0.045))
    with pytest.raises(ValueError, match="finite"):
        _curve(zero_rates=(0.03, float("inf"), 0.04, 0.045))
    with pytest.raises(derivatives.YieldCurveError, match="strictly increasing"):
        _curve(tenors=(0.5, 2.0, 1.0, 5.0))
    with pytest.raises(derivatives.YieldCurveError, match="unique"):
        _curve(tenors=(0.5, 1.0, 1.0, 5.0))
    with pytest.raises(derivatives.YieldCurveError, match="positive"):
        _curve(tenors=(-0.5, 1.0, 2.0, 5.0))
    with pytest.raises(derivatives.YieldCurveError, match="compounding"):
        _curve(compounding="quarterly")
    with pytest.raises(derivatives.YieldCurveError, match="interpolation"):
        _curve(interpolation="cubic")
    with pytest.raises(ValueError, match="day_count"):
        _curve(day_count="ACT/999")
    with pytest.raises(derivatives.YieldCurveError, match="negative|non-negative"):
        _curve().discount_factor(-0.1)


def test_parallel_dv01_matches_bump_and_reprice() -> None:
    derivatives = _deriv()
    curve = _curve()
    table = derivatives.parallel_dv01(
        curve,
        _cashflows(),
        curve_currency="USD",
        bump_bp=1.0,
        timestamp=TIMESTAMP,
        parameters=PARAMETERS,
        as_of=AS_OF,
    )
    direct = derivatives.bump_and_reprice_dv01(
        curve, _cashflows(), curve_currency="USD", bump_bp=1.0
    )
    assert table.loc["parallel", "dv01"] == pytest.approx(direct, abs=0.0)
    assert table.loc["parallel", "sign_convention"] == "pnl_for_plus_1bp"
    assert table.loc["parallel", "dv01"] < 0.0
    five = derivatives.parallel_dv01(
        curve,
        _cashflows(),
        curve_currency="USD",
        bump_bp=5.0,
        timestamp=TIMESTAMP,
        parameters=PARAMETERS,
        as_of=AS_OF,
    )
    bumped = curve.bumped(bump=5e-4)
    tenors = [1.0, 2.0, 3.0]
    amounts = [3.0, 3.0, 103.0]
    expected = (
        bumped.present_value_cashflows(tenors, amounts)
        - curve.present_value_cashflows(tenors, amounts)
    ) / 5.0
    assert five.loc["parallel", "dv01"] == pytest.approx(expected, abs=0.0)


def test_key_rate_dv01_matches_bump_and_sum_reconciles() -> None:
    derivatives = _deriv()
    curve = _curve()
    keys = (0.5, 1.0, 2.0, 5.0)
    table = derivatives.key_rate_dv01(
        curve,
        _cashflows(),
        curve_currency="USD",
        bump_bp=1.0,
        key_tenors=keys,
        timestamp=TIMESTAMP,
        parameters=PARAMETERS,
        as_of=AS_OF,
    )
    parallel = derivatives.parallel_dv01(
        curve,
        _cashflows(),
        curve_currency="USD",
        bump_bp=1.0,
        timestamp=TIMESTAMP,
        parameters=PARAMETERS,
        as_of=AS_OF,
    )
    total = 0.0
    for key in keys:
        label = f"key_tenor={key!r}"
        direct = derivatives.bump_and_reprice_key_rate_dv01(
            curve,
            _cashflows(),
            curve_currency="USD",
            bump_bp=1.0,
            key_tenors=keys,
            key_tenor=key,
        )
        assert table.loc[label, "key_rate_dv01"] == pytest.approx(direct, abs=0.0)
        total += float(table.loc[label, "key_rate_dv01"])
    assert total == pytest.approx(float(parallel.loc["parallel", "dv01"]), abs=1e-5)
    weights = derivatives.hat_weights(1.5, keys)
    assert sum(weights) == pytest.approx(1.0)
    assert weights[1] == pytest.approx(0.5)
    assert weights[2] == pytest.approx(0.5)


def test_option_rate_dv01_matches_curve_reprice() -> None:
    derivatives = _deriv()
    curve = _curve()
    table = derivatives.option_rate_dv01(
        curve,
        option_type="call",
        exercise_style="european",
        spot=100.0,
        strike=100.0,
        volatility=0.20,
        dividend_yield=0.01,
        borrow_cost=0.0,
        contract_multiplier=1.0,
        time_to_expiry=1.0,
        bump_bp=1.0,
        timestamp=TIMESTAMP,
        parameters=PARAMETERS,
        as_of=AS_OF,
    )
    base = curve.european_option_rate_value(
        option_type="call",
        exercise_style="european",
        spot=100.0,
        strike=100.0,
        volatility=0.20,
        dividend_yield=0.01,
        borrow_cost=0.0,
        contract_multiplier=1.0,
        time_to_expiry=1.0,
    )
    bumped = curve.bumped(bump=1e-4).european_option_rate_value(
        option_type="call",
        exercise_style="european",
        spot=100.0,
        strike=100.0,
        volatility=0.20,
        dividend_yield=0.01,
        borrow_cost=0.0,
        contract_multiplier=1.0,
        time_to_expiry=1.0,
    )
    assert table.loc["option", "base_pv"] == pytest.approx(base)
    assert table.loc["option", "dv01"] == pytest.approx(bumped - base)
    with pytest.raises(NotImplementedError, match="american"):
        derivatives.option_rate_dv01(
            curve,
            option_type="call",
            exercise_style="american",
            spot=100.0,
            strike=100.0,
            volatility=0.20,
            dividend_yield=0.01,
            borrow_cost=0.0,
            contract_multiplier=1.0,
            time_to_expiry=1.0,
            bump_bp=1.0,
            timestamp=TIMESTAMP,
            parameters=PARAMETERS,
            as_of=AS_OF,
        )


def test_fx_delta_matches_bump_and_reprice() -> None:
    derivatives = _deriv()
    table = derivatives.fx_delta(
        _positions(),
        _fx_rates(),
        base_currency="USD",
        quote_direction="base_per_foreign",
        move_pct=1.0,
        timestamp=TIMESTAMP,
        parameters=PARAMETERS,
        as_of=AS_OF,
    )
    direct = derivatives.bump_and_reprice_fx_delta(
        _positions(),
        _fx_rates(),
        base_currency="USD",
        quote_direction="base_per_foreign",
        move_pct=1.0,
    )
    for identifier, value in direct.items():
        assert table.loc[identifier, "fx_delta"] == pytest.approx(value, abs=0.0)
    assert table.loc["PUSD", "fx_delta"] == pytest.approx(0.0)
    assert table.loc["PEUR", "base_value"] == pytest.approx(55.0)
    assert table.loc["PEUR", "fx_delta"] == pytest.approx(0.55)
    shuffled = derivatives.fx_delta(
        _positions(),
        _fx_rates(reverse=True),
        base_currency="USD",
        quote_direction="base_per_foreign",
        move_pct=1.0,
        timestamp=TIMESTAMP,
        parameters=PARAMETERS,
        as_of=AS_OF,
    )
    assert shuffled["fx_delta"].tolist() == pytest.approx(table["fx_delta"].tolist())
    assert table.loc["PEUR", "quote_direction"] == "base_per_foreign"
    assert table.loc["PEUR", "sign_convention"] == "base_pnl_for_foreign_appreciation"


def test_fx_and_currency_contracts_raise() -> None:
    derivatives = _deriv()
    with pytest.raises(derivatives.FxRateError, match="missing FX rate"):
        derivatives.fx_delta(
            _positions(),
            None,
            base_currency="USD",
            quote_direction="base_per_foreign",
            move_pct=1.0,
            timestamp=TIMESTAMP,
            parameters=PARAMETERS,
            as_of=AS_OF,
        )
    import pandas as pd

    bad_same = pd.DataFrame(
        {
            "base_per_foreign": [1.01, 1.10, 0.0067],
            "quote_direction": ["base_per_foreign"] * 3,
        },
        index=pd.Index(["USD", "EUR", "JPY"], name="identifier"),
    )
    with pytest.raises(derivatives.FxRateError, match="1.0"):
        derivatives.fx_delta(
            _positions(),
            bad_same,
            base_currency="USD",
            quote_direction="base_per_foreign",
            move_pct=1.0,
            timestamp=TIMESTAMP,
            parameters=PARAMETERS,
            as_of=AS_OF,
        )
    with pytest.raises(derivatives.FxRateError, match="base_per_foreign"):
        derivatives.fx_delta(
            _positions(),
            _fx_rates(),
            base_currency="USD",
            quote_direction="foreign_per_base",
            move_pct=1.0,
            timestamp=TIMESTAMP,
            parameters=PARAMETERS,
            as_of=AS_OF,
        )
    with pytest.raises(derivatives.CurrencyError):
        derivatives.validate_iso_currency("usd")
    with pytest.raises(derivatives.CurrencyError):
        derivatives.validate_iso_currency("ZZZ")
    with pytest.raises(TypeError, match="bump_bp"):
        derivatives.parallel_dv01(
            _curve(),
            _cashflows(),
            curve_currency="USD",
            bump_bp=True,
            timestamp=TIMESTAMP,
            parameters=PARAMETERS,
            as_of=AS_OF,
        )
    with pytest.raises(ValueError, match="bump_bp"):
        derivatives.parallel_dv01(
            _curve(),
            _cashflows(),
            curve_currency="USD",
            bump_bp=0.0,
            timestamp=TIMESTAMP,
            parameters=PARAMETERS,
            as_of=AS_OF,
        )


def test_cashflow_table_aligns_and_present_value() -> None:
    derivatives = _deriv()
    curve = _curve()
    table = derivatives.present_value_cashflows(
        curve,
        _cashflows(),
        curve_currency="USD",
        timestamp=TIMESTAMP,
        parameters=PARAMETERS,
        as_of=AS_OF,
    )
    expected = curve.present_value_cashflows([1.0, 2.0, 3.0], [3.0, 3.0, 103.0])
    assert float(table["present_value"].sum()) == pytest.approx(expected)
    shuffled = _cashflows().iloc[::-1]
    again = derivatives.present_value_cashflows(
        curve,
        shuffled,
        curve_currency="USD",
        timestamp=TIMESTAMP,
        parameters=PARAMETERS,
        as_of=AS_OF,
    )
    assert list(again.index) == ["CF3", "CF2", "CF1"]
    assert again.loc["CF1", "present_value"] == pytest.approx(table.loc["CF1", "present_value"])


def test_rates_outputs_carry_run_record_and_are_frozen() -> None:
    derivatives = _deriv()
    schema = __import__("quantplex.risk.schema", fromlist=["schema"])
    table = derivatives.parallel_dv01(
        _curve(),
        _cashflows(),
        curve_currency="USD",
        bump_bp=1.0,
        timestamp=TIMESTAMP,
        parameters=PARAMETERS,
        as_of=AS_OF,
    )
    record = schema.verify_run_record(table)
    assert record.parameters["dv01_sign_convention"] == "pnl_for_plus_1bp"
    assert record.parameters["bump_bp"] == 1.0
    assert record.parameters["curve"]["compounding"] == "continuous"
    assert table["dv01"].to_numpy(copy=False).flags.writeable is False
    fx = derivatives.fx_delta(
        _positions(),
        _fx_rates(),
        base_currency="USD",
        quote_direction="base_per_foreign",
        move_pct=1.0,
        timestamp=TIMESTAMP,
        parameters=PARAMETERS,
        as_of=AS_OF,
    )
    fx_record = schema.verify_run_record(fx)
    assert fx_record.parameters["quote_direction"] == "base_per_foreign"
    assert fx_record.parameters["move_pct"] == 1.0


def test_yield_curve_rejects_invalid_pillar_discount_factors() -> None:
    derivatives = _deriv()
    with pytest.raises(derivatives.YieldCurveError):
        _curve(compounding="annual", zero_rates=(-1.0, 0.035, 0.04, 0.045))
    with pytest.raises(derivatives.YieldCurveError):
        _curve(compounding="semiannual", zero_rates=(-2.0, 0.035, 0.04, 0.045))
    with pytest.raises(derivatives.YieldCurveError):
        _curve(compounding="simple", zero_rates=(-3.0, 0.035, 0.04, 0.045))
    with pytest.raises(derivatives.YieldCurveError):
        _curve(
            compounding="continuous",
            tenors=(1.0, 2.0, 5.0, 10.0),
            zero_rates=(-1000.0, 0.035, 0.04, 0.045),
        )
    with pytest.raises(derivatives.YieldCurveError):
        _curve(compounding="continuous", zero_rates=(1e100, 0.035, 0.04, 0.045))


def test_simple_log_linear_zero_rate_at_zero_is_continuous() -> None:
    import math

    curve = _curve(compounding="simple", interpolation="log_linear_df")
    limit = math.log(1.0 + curve.zero_rates[0] * curve.tenors[0]) / curve.tenors[0]
    assert curve.zero_rate(0.0) == pytest.approx(limit)
    assert curve.zero_rate(0.0) == pytest.approx(curve.zero_rate(1e-8), abs=1e-8)


def test_wing_extrapolation_beyond_last_pillar() -> None:
    curve = _curve()
    assert curve.zero_rate(7.0) == pytest.approx(curve.zero_rates[-1])
    log_curve = _curve(interpolation="log_linear_df")
    expected = log_curve.discount_factor(7.0)
    from quantplex.risk.derivatives.rates_fx import discount_factor_from_zero

    assert expected == pytest.approx(
        discount_factor_from_zero(log_curve.zero_rates[-1], 7.0, compounding="continuous")
    )


def test_empty_rates_and_fx_tables_raise() -> None:
    derivatives = _deriv()
    empty_cf = _cashflows().iloc[0:0]
    empty_pos = _positions().iloc[0:0]
    curve = _curve()
    with pytest.raises(derivatives.DerivativesError, match="non-empty"):
        derivatives.present_value_cashflows(
            curve,
            empty_cf,
            curve_currency="USD",
            timestamp=TIMESTAMP,
            parameters=PARAMETERS,
            as_of=AS_OF,
        )
    with pytest.raises(derivatives.DerivativesError, match="non-empty"):
        derivatives.parallel_dv01(
            curve,
            empty_cf,
            curve_currency="USD",
            bump_bp=1.0,
            timestamp=TIMESTAMP,
            parameters=PARAMETERS,
            as_of=AS_OF,
        )
    with pytest.raises(derivatives.DerivativesError, match="non-empty"):
        derivatives.key_rate_dv01(
            curve,
            empty_cf,
            curve_currency="USD",
            bump_bp=1.0,
            key_tenors=(1.0, 2.0),
            timestamp=TIMESTAMP,
            parameters=PARAMETERS,
            as_of=AS_OF,
        )
    with pytest.raises(derivatives.DerivativesError, match="non-empty"):
        derivatives.fx_delta(
            empty_pos,
            _fx_rates(),
            base_currency="USD",
            quote_direction="base_per_foreign",
            move_pct=1.0,
            timestamp=TIMESTAMP,
            parameters=PARAMETERS,
            as_of=AS_OF,
        )


def test_reserved_rates_input_hashes_are_rejected() -> None:
    derivatives = _deriv()
    curve = _curve()
    with pytest.raises(derivatives.DerivativesError, match="reserved keys"):
        derivatives.present_value_cashflows(
            curve,
            _cashflows(),
            curve_currency="USD",
            timestamp=TIMESTAMP,
            parameters=PARAMETERS,
            as_of=AS_OF,
            input_hashes={"cashflows": "a" * 64},
        )
    with pytest.raises(derivatives.DerivativesError, match="reserved keys"):
        derivatives.parallel_dv01(
            curve,
            _cashflows(),
            curve_currency="USD",
            bump_bp=1.0,
            timestamp=TIMESTAMP,
            parameters=PARAMETERS,
            as_of=AS_OF,
            input_hashes={"curve": "b" * 64},
        )
    with pytest.raises(derivatives.DerivativesError, match="reserved keys"):
        derivatives.key_rate_dv01(
            curve,
            _cashflows(),
            curve_currency="USD",
            bump_bp=1.0,
            key_tenors=(0.5, 1.0, 2.0, 5.0),
            timestamp=TIMESTAMP,
            parameters=PARAMETERS,
            as_of=AS_OF,
            input_hashes={"key_tenors": "c" * 64},
        )
    with pytest.raises(derivatives.DerivativesError, match="reserved keys"):
        derivatives.fx_delta(
            _positions(),
            _fx_rates(),
            base_currency="USD",
            quote_direction="base_per_foreign",
            move_pct=1.0,
            timestamp=TIMESTAMP,
            parameters=PARAMETERS,
            as_of=AS_OF,
            input_hashes={"positions": "d" * 64},
        )


def test_key_rate_dv01_inserts_missing_key_tenors() -> None:
    derivatives = _deriv()
    import pandas as pd

    curve = derivatives.YieldCurve(
        as_of=CURVE_KW["as_of"],
        tenors=(1.0, 10.0),
        zero_rates=(0.03, 0.05),
        compounding="continuous",
        interpolation="linear_zero",
        day_count="ACT/365",
        calendar=None,
    )
    cashflows = pd.DataFrame(
        {
            "identifier_kind": ["TICKER"],
            "amount": [100.0],
            "currency": ["USD"],
            "tenor": [3.0],
            "payment_date": [None],
        },
        index=pd.Index(["Z3"], name="identifier"),
    )
    keys = (2.0, 3.0, 5.0)
    table = derivatives.key_rate_dv01(
        curve,
        cashflows,
        curve_currency="USD",
        bump_bp=1.0,
        key_tenors=keys,
        timestamp=TIMESTAMP,
        parameters=PARAMETERS,
        as_of=AS_OF,
    )
    parallel = derivatives.parallel_dv01(
        curve,
        cashflows,
        curve_currency="USD",
        bump_bp=1.0,
        timestamp=TIMESTAMP,
        parameters=PARAMETERS,
        as_of=AS_OF,
    )
    krdv01_3y = float(table.loc[f"key_tenor={3.0!r}", "key_rate_dv01"])
    assert krdv01_3y != pytest.approx(0.0)
    total = float(table["key_rate_dv01"].sum())
    assert total == pytest.approx(float(parallel.loc["parallel", "dv01"]), abs=1e-5)
    neighbour = 3.0 + 1e-14
    labelled = derivatives.key_rate_dv01(
        curve,
        cashflows,
        curve_currency="USD",
        bump_bp=1.0,
        key_tenors=(2.0, 3.0, neighbour),
        timestamp=TIMESTAMP,
        parameters=PARAMETERS,
        as_of=AS_OF,
    )
    assert list(labelled.index) == [
        f"key_tenor={2.0!r}",
        f"key_tenor={3.0!r}",
        f"key_tenor={neighbour!r}",
    ]


def test_non_continuous_dv01_matches_hand_computation() -> None:
    derivatives = _deriv()
    import pandas as pd

    cashflows = pd.DataFrame(
        {
            "identifier_kind": ["TICKER"],
            "amount": [100.0],
            "currency": ["USD"],
            "tenor": [1.0],
            "payment_date": [None],
        },
        index=pd.Index(["Z1"], name="identifier"),
    )
    for compounding, interpolation in (
        ("annual", "linear_zero"),
        ("semiannual", "linear_zero"),
        ("simple", "linear_zero"),
        ("continuous", "log_linear_df"),
    ):
        curve = _curve(compounding=compounding, interpolation=interpolation)
        table = derivatives.parallel_dv01(
            curve,
            cashflows,
            curve_currency="USD",
            bump_bp=1.0,
            timestamp=TIMESTAMP,
            parameters=PARAMETERS,
            as_of=AS_OF,
        )
        base = 100.0 * curve.discount_factor(1.0)
        bumped = 100.0 * curve.bumped(bump=1e-4).discount_factor(1.0)
        assert table.loc["parallel", "base_pv"] == pytest.approx(base)
        assert table.loc["parallel", "dv01"] == pytest.approx(bumped - base)
        keys = (0.5, 1.0, 2.0, 5.0)
        key_table = derivatives.key_rate_dv01(
            curve,
            cashflows,
            curve_currency="USD",
            bump_bp=1.0,
            key_tenors=keys,
            timestamp=TIMESTAMP,
            parameters=PARAMETERS,
            as_of=AS_OF,
        )
        assert float(key_table["key_rate_dv01"].sum()) == pytest.approx(
            float(table.loc["parallel", "dv01"]), abs=1e-5
        )


def test_option_rate_dv01_hashes_canonical_inputs() -> None:
    derivatives = _deriv()
    schema = __import__("quantplex.risk.schema", fromlist=["schema"])
    curve = _curve()
    left = derivatives.option_rate_dv01(
        curve,
        option_type="Call",
        exercise_style="European",
        spot=100,
        strike=100,
        volatility=0.20,
        dividend_yield=0.01,
        borrow_cost=0.0,
        contract_multiplier=1,
        time_to_expiry=1,
        bump_bp=1.0,
        timestamp=TIMESTAMP,
        parameters=PARAMETERS,
        as_of=AS_OF,
    )
    right = derivatives.option_rate_dv01(
        curve,
        option_type="call",
        exercise_style="european",
        spot=100.0,
        strike=100.0,
        volatility=0.20,
        dividend_yield=0.01,
        borrow_cost=0.0,
        contract_multiplier=1.0,
        time_to_expiry=1.0,
        bump_bp=1.0,
        timestamp=TIMESTAMP,
        parameters=PARAMETERS,
        as_of=AS_OF,
    )
    left_record = schema.verify_run_record(left)
    right_record = schema.verify_run_record(right)
    assert left_record.input_hashes["option"] == right_record.input_hashes["option"]
    assert left_record.record_hash == right_record.record_hash


def test_rates_fx_public_names_stay_read_only() -> None:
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
        "YieldCurve",
        "parallel_dv01",
        "key_rate_dv01",
        "fx_delta",
        "bump_and_reprice_dv01",
        "bump_and_reprice_key_rate_dv01",
        "bump_and_reprice_fx_delta",
        "present_value_cashflows",
        "option_rate_dv01",
        "hat_weights",
        "validate_iso_currency",
    ):
        assert name in derivatives.__all__
        lowered = name.lower()
        assert not any(token in lowered for token in blocked), name
