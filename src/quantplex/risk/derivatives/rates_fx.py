"""Read-only yield-curve, DV01, key-rate DV01, and FX sensitivities.

``YieldCurve`` is an explicit frozen contract: as-of date, strictly
increasing positive pillars, compounding, interpolation, and day count.
DV01 is the P&L of a +1bp parallel or key-rate move. FX quotes are units of
base currency per one unit of foreign currency. FX delta is base-currency
P&L for a stated percentage foreign-currency appreciation.

The functions report. They do not construct hedges or emit orders.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime
from typing import Any, Literal, cast

import pandas as pd

from quantplex.risk.derivatives._common import (
    CONVENTIONS,
    RATES_FX_RESERVED_INPUT_HASH_KEYS,
    attach_output_record,
    canonical_identifier,
    hash_mapping,
    parse_option_type,
    protect_caller_input_hashes,
    require_derivatives_on_missing,
    require_european,
    require_finite_number,
    require_numeric_cell,
    require_parameters,
    require_positive_number,
    stamp_units,
)
from quantplex.risk.derivatives.bsm import model_price
from quantplex.risk.derivatives.errors import (
    CurrencyError,
    DerivativesError,
    FxRateError,
    RatesFxError,
    YieldCurveError,
)
from quantplex.risk.schema.dates import year_fraction
from quantplex.risk.schema.errors import IdentifierError, MissingDataError, SchemaError
from quantplex.risk.schema.provenance import hash_table
from quantplex.risk.schema.tables import (
    ColumnSpec,
    TableSpec,
    Unit,
    canonical_as_of,
    check_currency_code,
    copy_frame,
    normalize_as_of,
)

COMPOUNDING = ("continuous", "annual", "semiannual", "simple")
INTERPOLATION = ("linear_zero", "log_linear_df")
QUOTE_DIRECTION = "base_per_foreign"
DV01_SIGN = "pnl_for_plus_1bp"
FX_DELTA_SIGN = "base_pnl_for_foreign_appreciation"

# Active ISO-4217 alphabetic codes used by the FX contract.
ISO_4217: frozenset[str] = frozenset(
    {
        "AED",
        "AFN",
        "ALL",
        "AMD",
        "ANG",
        "AOA",
        "ARS",
        "AUD",
        "AWG",
        "AZN",
        "BAM",
        "BBD",
        "BDT",
        "BGN",
        "BHD",
        "BIF",
        "BMD",
        "BND",
        "BOB",
        "BRL",
        "BSD",
        "BTN",
        "BWP",
        "BYN",
        "BZD",
        "CAD",
        "CDF",
        "CHF",
        "CLP",
        "CNY",
        "COP",
        "CRC",
        "CUP",
        "CVE",
        "CZK",
        "DJF",
        "DKK",
        "DOP",
        "DZD",
        "EGP",
        "ERN",
        "ETB",
        "EUR",
        "FJD",
        "FKP",
        "GBP",
        "GEL",
        "GHS",
        "GIP",
        "GMD",
        "GNF",
        "GTQ",
        "GYD",
        "HKD",
        "HNL",
        "HTG",
        "HUF",
        "IDR",
        "ILS",
        "INR",
        "IQD",
        "IRR",
        "ISK",
        "JMD",
        "JOD",
        "JPY",
        "KES",
        "KGS",
        "KHR",
        "KMF",
        "KPW",
        "KRW",
        "KWD",
        "KYD",
        "KZT",
        "LAK",
        "LBP",
        "LKR",
        "LRD",
        "LSL",
        "LYD",
        "MAD",
        "MDL",
        "MGA",
        "MKD",
        "MMK",
        "MNT",
        "MOP",
        "MRU",
        "MUR",
        "MVR",
        "MWK",
        "MXN",
        "MYR",
        "MZN",
        "NAD",
        "NGN",
        "NIO",
        "NOK",
        "NPR",
        "NZD",
        "OMR",
        "PAB",
        "PEN",
        "PGK",
        "PHP",
        "PKR",
        "PLN",
        "PYG",
        "QAR",
        "RON",
        "RSD",
        "RUB",
        "RWF",
        "SAR",
        "SBD",
        "SCR",
        "SDG",
        "SEK",
        "SGD",
        "SHP",
        "SLE",
        "SOS",
        "SRD",
        "SSP",
        "STN",
        "SVC",
        "SYP",
        "SZL",
        "THB",
        "TJS",
        "TMT",
        "TND",
        "TOP",
        "TRY",
        "TTD",
        "TWD",
        "TZS",
        "UAH",
        "UGX",
        "USD",
        "UYU",
        "UZS",
        "VES",
        "VND",
        "VUV",
        "WST",
        "XAF",
        "XCD",
        "XOF",
        "XPF",
        "YER",
        "ZAR",
        "ZMW",
        "ZWG",
    }
)

CASHFLOWS_SPEC = TableSpec(
    name="cashflows",
    columns=(
        ColumnSpec("identifier_kind", "string", False, Unit.LABEL),
        ColumnSpec("amount", "float64", False, Unit.CURRENCY_AMOUNT),
        ColumnSpec("currency", "string", False, Unit.CURRENCY_CODE),
        ColumnSpec("tenor", "float64", True, Unit.YEAR_FRACTION),
        ColumnSpec("payment_date", "string", True, Unit.LABEL),
    ),
    index_unique=True,
    index_name="identifier",
)

FX_POSITIONS_SPEC = TableSpec(
    name="fx_positions",
    columns=(
        ColumnSpec("identifier_kind", "string", False, Unit.LABEL),
        ColumnSpec("currency", "string", False, Unit.CURRENCY_CODE),
        ColumnSpec("local_value", "float64", False, Unit.CURRENCY_AMOUNT),
    ),
    index_unique=True,
    index_name="identifier",
)

FX_RATES_SPEC = TableSpec(
    name="fx_rates",
    columns=(
        ColumnSpec("base_per_foreign", "float64", False, Unit.UNDERLYING_PRICE),
        ColumnSpec("quote_direction", "string", False, Unit.LABEL),
    ),
    index_unique=True,
    index_name="identifier",
)

CASHFLOW_PV_SPEC = TableSpec(
    name="cashflow_present_values",
    columns=(
        ColumnSpec("amount", "float64", False, Unit.CURRENCY_AMOUNT),
        ColumnSpec("tenor", "float64", False, Unit.YEAR_FRACTION),
        ColumnSpec("zero_rate", "float64", False, Unit.ZERO_RATE),
        ColumnSpec("discount_factor", "float64", False, Unit.DISCOUNT_FACTOR),
        ColumnSpec("present_value", "float64", False, Unit.CURRENCY_AMOUNT),
        ColumnSpec("currency", "string", False, Unit.CURRENCY_CODE),
    ),
    index_unique=True,
    index_name="identifier",
)

DV01_SPEC = TableSpec(
    name="parallel_dv01",
    columns=(
        ColumnSpec("base_pv", "float64", False, Unit.CURRENCY_AMOUNT),
        ColumnSpec("bumped_pv", "float64", False, Unit.CURRENCY_AMOUNT),
        ColumnSpec("bump_bp", "float64", False, Unit.BASIS_POINT),
        ColumnSpec("dv01", "float64", False, Unit.DV01),
        ColumnSpec("sign_convention", "string", False, Unit.LABEL),
        ColumnSpec("compounding", "string", False, Unit.LABEL),
        ColumnSpec("interpolation", "string", False, Unit.LABEL),
        ColumnSpec("day_count", "string", False, Unit.LABEL),
    ),
    index_unique=True,
    index_name="identifier",
)

KEY_RATE_DV01_SPEC = TableSpec(
    name="key_rate_dv01",
    columns=(
        ColumnSpec("key_tenor", "float64", False, Unit.YEAR_FRACTION),
        ColumnSpec("base_pv", "float64", False, Unit.CURRENCY_AMOUNT),
        ColumnSpec("bumped_pv", "float64", False, Unit.CURRENCY_AMOUNT),
        ColumnSpec("bump_bp", "float64", False, Unit.BASIS_POINT),
        ColumnSpec("key_rate_dv01", "float64", False, Unit.DV01),
        ColumnSpec("sign_convention", "string", False, Unit.LABEL),
        ColumnSpec("hat_weights", "string", False, Unit.LABEL),
    ),
    index_unique=True,
    index_name="identifier",
)

FX_DELTA_SPEC = TableSpec(
    name="fx_delta",
    columns=(
        ColumnSpec("currency", "string", False, Unit.CURRENCY_CODE),
        ColumnSpec("local_value", "float64", False, Unit.CURRENCY_AMOUNT),
        ColumnSpec("base_per_foreign", "float64", False, Unit.UNDERLYING_PRICE),
        ColumnSpec("base_value", "float64", False, Unit.CURRENCY_AMOUNT),
        ColumnSpec("move_pct", "float64", False, Unit.PERCENT_MOVE),
        ColumnSpec("fx_delta", "float64", False, Unit.FX_DELTA),
        ColumnSpec("quote_direction", "string", False, Unit.LABEL),
        ColumnSpec("base_currency", "string", False, Unit.CURRENCY_CODE),
        ColumnSpec("sign_convention", "string", False, Unit.LABEL),
    ),
    index_unique=True,
    index_name="identifier",
)


def parse_compounding(value: object) -> Literal["continuous", "annual", "semiannual", "simple"]:
    """Return a supported compounding convention."""
    if not isinstance(value, str) or not value:
        raise TypeError("compounding must be a non-empty string")
    if value not in COMPOUNDING:
        known = ", ".join(COMPOUNDING)
        raise YieldCurveError(f"compounding must be one of {known}, got {value!r}")
    if value == "annual":
        return "annual"
    if value == "semiannual":
        return "semiannual"
    if value == "simple":
        return "simple"
    return "continuous"


def parse_interpolation(value: object) -> Literal["linear_zero", "log_linear_df"]:
    """Return a supported interpolation rule."""
    if not isinstance(value, str) or not value:
        raise TypeError("interpolation must be a non-empty string")
    if value not in INTERPOLATION:
        known = ", ".join(INTERPOLATION)
        raise YieldCurveError(f"interpolation must be one of {known}, got {value!r}")
    if value == "log_linear_df":
        return "log_linear_df"
    return "linear_zero"


def validate_iso_currency(value: object, *, label: str = "currency") -> str:
    """Return a validated ISO-4217 alphabetic currency code."""
    try:
        code = check_currency_code(value, column=label)
    except SchemaError as exc:
        raise CurrencyError(str(exc)) from exc
    if code not in ISO_4217:
        raise CurrencyError(f"{label} {code!r} is not a validated ISO-4217 alphabetic code")
    return code


def discount_factor_from_zero(
    zero_rate: float,
    tenor: float,
    *,
    compounding: Literal["continuous", "annual", "semiannual", "simple"],
) -> float:
    """Return the discount factor implied by a zero rate and compounding."""
    if tenor < 0.0:
        raise YieldCurveError("tenor must be non-negative")
    if tenor == 0.0:
        return 1.0
    if compounding == "continuous":
        return math.exp(-zero_rate * tenor)
    if compounding == "annual":
        base = 1.0 + zero_rate
        if base <= 0.0:
            raise YieldCurveError("annual compounding requires 1 + zero_rate > 0")
        return base ** (-tenor)
    if compounding == "semiannual":
        base = 1.0 + zero_rate / 2.0
        if base <= 0.0:
            raise YieldCurveError("semiannual compounding requires 1 + zero_rate/2 > 0")
        return base ** (-2.0 * tenor)
    denom = 1.0 + zero_rate * tenor
    if denom <= 0.0:
        raise YieldCurveError("simple compounding requires 1 + zero_rate * tenor > 0")
    return 1.0 / denom


def continuous_rate_from_zero(
    zero_rate: float,
    tenor: float,
    *,
    compounding: Literal["continuous", "annual", "semiannual", "simple"],
) -> float:
    """Return the continuously compounded rate equivalent to a zero rate."""
    if tenor <= 0.0:
        raise YieldCurveError("tenor must be positive to convert a zero rate")
    discount = discount_factor_from_zero(zero_rate, tenor, compounding=compounding)
    if discount <= 0.0:
        raise YieldCurveError("discount factor must be positive")
    return -math.log(discount) / tenor


def _require_pillars(
    tenors: object,
    zero_rates: object,
) -> tuple[tuple[float, ...], tuple[float, ...]]:
    if isinstance(tenors, (str, bytes)) or not isinstance(tenors, Sequence):
        raise TypeError("tenors must be a sequence of real numbers")
    if isinstance(zero_rates, (str, bytes)) or not isinstance(zero_rates, Sequence):
        raise TypeError("zero_rates must be a sequence of real numbers")
    tenor_seq = cast(Sequence[object], tenors)
    zero_seq = cast(Sequence[object], zero_rates)
    if len(tenor_seq) == 0:
        raise YieldCurveError("tenors must be non-empty")
    if len(tenor_seq) != len(zero_seq):
        raise YieldCurveError("tenors and zero_rates must have the same length")
    parsed_tenors: list[float] = []
    parsed_zeros: list[float] = []
    previous: float | None = None
    seen: set[float] = set()
    for tenor_raw, zero_raw in zip(tenor_seq, zero_seq, strict=True):
        tenor = require_finite_number(tenor_raw, label="tenor")
        zero = require_finite_number(zero_raw, label="zero_rate")
        if tenor <= 0.0:
            raise YieldCurveError("pillar tenors must be positive")
        if tenor in seen:
            raise YieldCurveError("pillar tenors must be unique")
        if previous is not None and tenor <= previous:
            raise YieldCurveError("pillar tenors must be strictly increasing")
        seen.add(tenor)
        parsed_tenors.append(tenor)
        parsed_zeros.append(zero)
        previous = tenor
    return tuple(parsed_tenors), tuple(parsed_zeros)


def _as_of_date(value: object) -> date:
    normalised = normalize_as_of(value)
    if isinstance(normalised, pd.Timestamp):
        return normalised.date()
    return normalised


@dataclass(frozen=True)
class YieldCurve:
    """Immutable zero-rate curve with explicit conventions.

    Parameters
    ----------
    as_of :
        Snapshot date or timezone-aware UTC timestamp. The clock is never read.
    tenors :
        Strictly increasing positive pillar year fractions.
    zero_rates :
        Finite zero rates at each pillar.
    compounding :
        ``continuous``, ``annual``, ``semiannual``, or ``simple``.
    interpolation :
        ``linear_zero`` or ``log_linear_df``.
    day_count :
        Day-count basis reused from ``quantplex.risk.schema.dates.year_fraction``.
    calendar :
        Calendar name, or ``None`` when the day count does not use a calendar.
    pillar_dates :
        Optional ISO pillar dates corresponding to ``tenors``.
    """

    as_of: date | pd.Timestamp
    tenors: tuple[float, ...]
    zero_rates: tuple[float, ...]
    compounding: Literal["continuous", "annual", "semiannual", "simple"]
    interpolation: Literal["linear_zero", "log_linear_df"]
    day_count: str
    calendar: str | None
    pillar_dates: tuple[str, ...] | None = None

    def __post_init__(self) -> None:
        as_of = normalize_as_of(self.as_of)
        compounding = parse_compounding(self.compounding)
        interpolation = parse_interpolation(self.interpolation)
        tenors, zeros = _require_pillars(self.tenors, self.zero_rates)
        if not self.day_count:
            raise TypeError("day_count must be a non-empty string")
        # Validate day_count and calendar through the shared year-fraction helper.
        year_fraction(
            _as_of_date(as_of),
            _as_of_date(as_of),
            day_count=self.day_count,
            calendar=self.calendar,
        )
        pillar_dates = self.pillar_dates
        if pillar_dates is not None:
            if len(pillar_dates) != len(tenors):
                raise YieldCurveError("pillar_dates must match tenors")
            converted: list[str] = []
            start = _as_of_date(as_of)
            previous_date: date | None = None
            for raw, tenor in zip(pillar_dates, tenors, strict=True):
                pillar = _parse_pillar_date(raw)
                if pillar <= start:
                    raise YieldCurveError("pillar dates must be after as_of")
                if previous_date is not None and pillar <= previous_date:
                    raise YieldCurveError("pillar dates must be strictly increasing")
                implied = year_fraction(
                    start, pillar, day_count=self.day_count, calendar=self.calendar
                )
                if abs(implied - tenor) > 1e-12:
                    raise YieldCurveError("pillar dates do not match tenors under day_count")
                converted.append(pillar.isoformat())
                previous_date = pillar
            pillar_dates = tuple(converted)
        object.__setattr__(self, "as_of", as_of)
        object.__setattr__(self, "tenors", tenors)
        object.__setattr__(self, "zero_rates", zeros)
        object.__setattr__(self, "compounding", compounding)
        object.__setattr__(self, "interpolation", interpolation)
        object.__setattr__(self, "pillar_dates", pillar_dates)
        for tenor, zero in zip(tenors, zeros, strict=True):
            try:
                discount = discount_factor_from_zero(zero, tenor, compounding=compounding)
            except OverflowError as exc:
                raise YieldCurveError(
                    "pillar discount factor overflowed under the compounding convention"
                ) from exc
            if not math.isfinite(discount) or discount <= 0.0:
                raise YieldCurveError("pillar discount factor must be finite and positive")

    @classmethod
    def from_pillar_dates(
        cls,
        *,
        as_of: object,
        pillar_dates: object,
        zero_rates: object,
        compounding: str,
        interpolation: str,
        day_count: str,
        calendar: str | None,
    ) -> YieldCurve:
        """Build a curve from pillar dates converted with ``year_fraction``."""
        start = _as_of_date(as_of)
        if isinstance(pillar_dates, (str, bytes)) or not isinstance(pillar_dates, Sequence):
            raise TypeError("pillar_dates must be a sequence of dates")
        date_seq = cast(Sequence[object], pillar_dates)
        zero_seq = cast(Sequence[object], zero_rates)
        dates = [_parse_pillar_date(item) for item in date_seq]
        tenors = [
            year_fraction(start, pillar, day_count=day_count, calendar=calendar) for pillar in dates
        ]
        return cls(
            as_of=normalize_as_of(as_of),
            tenors=tuple(tenors),
            zero_rates=tuple(require_finite_number(item, label="zero_rate") for item in zero_seq),
            compounding=parse_compounding(compounding),
            interpolation=parse_interpolation(interpolation),
            day_count=day_count,
            calendar=calendar,
            pillar_dates=tuple(item.isoformat() for item in dates),
        )

    def zero_rate(self, tenor: object) -> float:
        """Return the interpolated zero rate at ``tenor``."""
        maturity = require_finite_number(tenor, label="tenor")
        if maturity < 0.0:
            raise YieldCurveError("tenor must be non-negative")
        if maturity == 0.0:
            if self.interpolation == "log_linear_df" and self.compounding == "simple":
                first_tenor = self.tenors[0]
                first_zero = self.zero_rates[0]
                return math.log(1.0 + first_zero * first_tenor) / first_tenor
            return self.zero_rates[0]
        if self.interpolation == "linear_zero":
            return _linear_zero(maturity, self.tenors, self.zero_rates)
        discount = self.discount_factor(maturity)
        return _zero_from_discount(discount, maturity, compounding=self.compounding)

    def discount_factor(self, tenor: object) -> float:
        """Return the discount factor at ``tenor``."""
        maturity = require_finite_number(tenor, label="tenor")
        if maturity < 0.0:
            raise YieldCurveError("tenor must be non-negative")
        if maturity == 0.0:
            return 1.0
        if self.interpolation == "linear_zero":
            zero = _linear_zero(maturity, self.tenors, self.zero_rates)
            return discount_factor_from_zero(zero, maturity, compounding=self.compounding)
        return _log_linear_df(
            maturity,
            self.tenors,
            self.zero_rates,
            compounding=self.compounding,
        )

    def continuous_rate(self, tenor: object) -> float:
        """Return the continuously compounded zero rate at ``tenor``."""
        maturity = require_positive_number(tenor, label="tenor")
        return continuous_rate_from_zero(
            self.zero_rate(maturity),
            maturity,
            compounding=self.compounding,
        )

    def bumped(
        self,
        *,
        bump: float,
        weights: Sequence[float] | None = None,
    ) -> YieldCurve:
        """Return a curve with pillar zeros shifted by ``bump * weight``."""
        shift = require_finite_number(bump, label="bump")
        if weights is None:
            applied = tuple(shift for _ in self.tenors)
        else:
            if len(weights) != len(self.tenors):
                raise YieldCurveError("weights must match pillar tenors")
            applied = tuple(
                shift * require_finite_number(weight, label="weight") for weight in weights
            )
        zeros = tuple(zero + delta for zero, delta in zip(self.zero_rates, applied, strict=True))
        return YieldCurve(
            as_of=self.as_of,
            tenors=self.tenors,
            zero_rates=zeros,
            compounding=self.compounding,
            interpolation=self.interpolation,
            day_count=self.day_count,
            calendar=self.calendar,
            pillar_dates=self.pillar_dates,
        )

    def present_value_cashflows(self, tenors: Sequence[object], amounts: Sequence[object]) -> float:
        """Return the present value of a cashflow schedule."""
        if len(tenors) != len(amounts):
            raise YieldCurveError("tenors and amounts must have the same length")
        total = 0.0
        for tenor_raw, amount_raw in zip(tenors, amounts, strict=True):
            tenor = require_finite_number(tenor_raw, label="tenor")
            amount = require_finite_number(amount_raw, label="amount")
            if tenor < 0.0:
                raise YieldCurveError("cashflow tenor must be non-negative")
            total += amount * self.discount_factor(tenor)
        return total

    def present_value_zero_coupon(self, *, face: float, maturity: float) -> float:
        """Return the present value of a zero-coupon bond."""
        principal = require_finite_number(face, label="face")
        tenor = require_positive_number(maturity, label="maturity")
        return principal * self.discount_factor(tenor)

    def present_value_coupon_bond(
        self,
        *,
        face: float,
        coupon_rate: float,
        frequency: object,
        maturity: float,
    ) -> float:
        """Return the present value of a fixed coupon bond."""
        principal = require_finite_number(face, label="face")
        coupon = require_finite_number(coupon_rate, label="coupon_rate")
        if isinstance(frequency, bool) or not isinstance(frequency, int):
            raise TypeError("frequency must be an integer")
        if frequency <= 0:
            raise YieldCurveError("frequency must be positive")
        tenor = require_positive_number(maturity, label="maturity")
        payments = tenor * frequency
        n_payments = round(payments)
        if abs(payments - n_payments) > 1e-10 or n_payments <= 0:
            raise YieldCurveError("maturity must be a positive multiple of 1/frequency")
        cash_tenors = [index / frequency for index in range(1, n_payments + 1)]
        coupon_amount = principal * coupon / frequency
        amounts = [coupon_amount for _ in cash_tenors]
        amounts[-1] += principal
        return self.present_value_cashflows(cash_tenors, amounts)

    def european_option_rate_value(
        self,
        *,
        option_type: str,
        exercise_style: str,
        spot: float,
        strike: float,
        volatility: float,
        dividend_yield: float,
        borrow_cost: float,
        contract_multiplier: float,
        time_to_expiry: float,
    ) -> float:
        """Return a European option value using this curve's continuous rate."""
        require_european(exercise_style)
        kind = parse_option_type(option_type)
        tenor = require_positive_number(time_to_expiry, label="time_to_expiry")
        rate = self.continuous_rate(tenor)
        price = model_price(
            option_type=kind,
            spot=require_positive_number(spot, label="spot"),
            strike=require_positive_number(strike, label="strike"),
            volatility=require_positive_number(volatility, label="volatility"),
            risk_free_rate=rate,
            dividend_yield=require_finite_number(dividend_yield, label="dividend_yield"),
            borrow_cost=require_finite_number(borrow_cost, label="borrow_cost"),
            time_to_expiry=tenor,
        )
        return price * require_positive_number(contract_multiplier, label="contract_multiplier")

    def record_mapping(self) -> dict[str, object]:
        """Return curve conventions for a ``RunRecord``."""
        return {
            "as_of": canonical_as_of(self.as_of),
            "tenors": list(self.tenors),
            "zero_rates": list(self.zero_rates),
            "compounding": self.compounding,
            "interpolation": self.interpolation,
            "day_count": self.day_count,
            "calendar": self.calendar,
            "pillar_dates": None if self.pillar_dates is None else list(self.pillar_dates),
        }


def augment_curve_with_key_tenors(curve: YieldCurve, key_tenors: Sequence[float]) -> YieldCurve:
    """Return ``curve`` with any missing key tenors inserted at interpolated zeros."""
    keys = _require_key_tenors(key_tenors)
    mapping = {tenor: zero for tenor, zero in zip(curve.tenors, curve.zero_rates, strict=True)}
    for key in keys:
        if key not in mapping:
            mapping[key] = curve.zero_rate(key)
    tenors = tuple(sorted(mapping))
    zeros = tuple(mapping[tenor] for tenor in tenors)
    return YieldCurve(
        as_of=curve.as_of,
        tenors=tenors,
        zero_rates=zeros,
        compounding=curve.compounding,
        interpolation=curve.interpolation,
        day_count=curve.day_count,
        calendar=curve.calendar,
        pillar_dates=None,
    )


def hat_weights(tenor: object, key_tenors: Sequence[object]) -> tuple[float, ...]:
    """Return triangular hat weights of ``tenor`` on ``key_tenors``."""
    keys = _require_key_tenors(key_tenors)
    maturity = require_finite_number(tenor, label="tenor")
    if maturity < 0.0:
        raise YieldCurveError("tenor must be non-negative")
    weights = [0.0] * len(keys)
    if maturity <= keys[0]:
        weights[0] = 1.0
        return tuple(weights)
    if maturity >= keys[-1]:
        weights[-1] = 1.0
        return tuple(weights)
    for index in range(len(keys) - 1):
        left = keys[index]
        right = keys[index + 1]
        if left <= maturity <= right:
            span = right - left
            weights[index] = (right - maturity) / span
            weights[index + 1] = (maturity - left) / span
            return tuple(weights)
    raise YieldCurveError("tenor is outside the key-tenor span")


def present_value_cashflows(
    curve: YieldCurve,
    cashflows: pd.DataFrame,
    *,
    curve_currency: str,
    timestamp: object,
    parameters: Mapping[str, Any],
    as_of: object,
    input_hashes: Mapping[str, str] | None = None,
    on_missing: str = "raise",
) -> pd.DataFrame:
    """Return discounted cashflows aligned by identifier."""
    policy = require_derivatives_on_missing(on_missing)
    currency = validate_iso_currency(curve_currency, label="curve_currency")
    frozen = _canonical_cashflows(cashflows, curve=curve, currency=currency, on_missing=policy)
    rows: list[dict[str, object]] = []
    identifiers = [str(label) for label in frozen.index]
    for identifier in identifiers:
        amount = _as_float(frozen.at[identifier, "amount"], label="amount")
        tenor = _as_float(frozen.at[identifier, "resolved_tenor"], label="tenor")
        zero = curve.zero_rate(tenor)
        discount = curve.discount_factor(tenor)
        rows.append(
            {
                "amount": amount,
                "tenor": tenor,
                "zero_rate": zero,
                "discount_factor": discount,
                "present_value": amount * discount,
                "currency": currency,
            }
        )
    hashes = _rates_input_hashes(
        input_hashes,
        cashflows_hash=hash_table(frozen.drop(columns=["resolved_tenor"])),
        curve=curve,
    )
    recorded = require_parameters(
        parameters,
        extra={
            "conventions": parameters.get("conventions", CONVENTIONS),
            "curve": curve.record_mapping(),
            "curve_currency": currency,
        },
    )
    hashes["parameters"] = hash_mapping({key: recorded[key] for key in sorted(recorded)})
    return _finalize(
        rows, identifiers, CASHFLOW_PV_SPEC, recorded, hashes, timestamp, as_of, policy
    )


def parallel_dv01(
    curve: YieldCurve,
    cashflows: pd.DataFrame,
    *,
    curve_currency: str,
    bump_bp: float,
    timestamp: object,
    parameters: Mapping[str, Any],
    as_of: object,
    input_hashes: Mapping[str, str] | None = None,
    on_missing: str = "raise",
) -> pd.DataFrame:
    """Return parallel DV01 as P&L for a +1bp move.

    ``bump_bp`` is required and strictly positive. DV01 is
    ``(PV(curve + bump) - PV(curve)) / bump_bp``.
    """
    policy = require_derivatives_on_missing(on_missing)
    bump = require_positive_number(bump_bp, label="bump_bp")
    currency = validate_iso_currency(curve_currency, label="curve_currency")
    frozen = _canonical_cashflows(cashflows, curve=curve, currency=currency, on_missing=policy)
    tenors = [
        _as_float(frozen.at[identifier, "resolved_tenor"], label="tenor")
        for identifier in frozen.index
    ]
    amounts = [
        _as_float(frozen.at[identifier, "amount"], label="amount") for identifier in frozen.index
    ]
    base = curve.present_value_cashflows(tenors, amounts)
    bumped = curve.bumped(bump=bump * 1e-4).present_value_cashflows(tenors, amounts)
    dv01 = (bumped - base) / bump
    rows: list[dict[str, object]] = [
        {
            "base_pv": base,
            "bumped_pv": bumped,
            "bump_bp": bump,
            "dv01": dv01,
            "sign_convention": DV01_SIGN,
            "compounding": curve.compounding,
            "interpolation": curve.interpolation,
            "day_count": curve.day_count,
        }
    ]
    hashes = _rates_input_hashes(
        input_hashes,
        cashflows_hash=hash_table(frozen.drop(columns=["resolved_tenor"])),
        curve=curve,
    )
    recorded = require_parameters(
        parameters,
        extra={
            "conventions": parameters.get("conventions", CONVENTIONS),
            "curve": curve.record_mapping(),
            "curve_currency": currency,
            "bump_bp": bump,
            "dv01_sign_convention": DV01_SIGN,
            "dv01_definition": "(PV(curve + bump_bp) - PV(curve)) / bump_bp",
            "dv01_unit": "dv01_pnl_per_plus_1bp",
        },
    )
    hashes["parameters"] = hash_mapping({key: recorded[key] for key in sorted(recorded)})
    return _finalize(rows, ["parallel"], DV01_SPEC, recorded, hashes, timestamp, as_of, policy)


def key_rate_dv01(
    curve: YieldCurve,
    cashflows: pd.DataFrame,
    *,
    curve_currency: str,
    bump_bp: float,
    key_tenors: Sequence[float],
    timestamp: object,
    parameters: Mapping[str, Any],
    as_of: object,
    input_hashes: Mapping[str, str] | None = None,
    on_missing: str = "raise",
) -> pd.DataFrame:
    """Return key-rate DV01s using triangular hat weights.

    Each key tenor is bumped with hat weights on the curve pillars. The
    reported figure is P&L for a +1bp key-rate move.
    """
    policy = require_derivatives_on_missing(on_missing)
    bump = require_positive_number(bump_bp, label="bump_bp")
    keys = _require_key_tenors(key_tenors)
    currency = validate_iso_currency(curve_currency, label="curve_currency")
    frozen = _canonical_cashflows(cashflows, curve=curve, currency=currency, on_missing=policy)
    working = augment_curve_with_key_tenors(curve, keys)
    tenors = [
        _as_float(frozen.at[identifier, "resolved_tenor"], label="tenor")
        for identifier in frozen.index
    ]
    amounts = [
        _as_float(frozen.at[identifier, "amount"], label="amount") for identifier in frozen.index
    ]
    base = working.present_value_cashflows(tenors, amounts)
    rows: list[dict[str, object]] = []
    labels: list[str] = []
    shift = bump * 1e-4
    for key in keys:
        key_index = keys.index(key)
        pillar_weights = [hat_weights(pillar, keys)[key_index] for pillar in working.tenors]
        bumped_curve = working.bumped(bump=shift, weights=pillar_weights)
        bumped = bumped_curve.present_value_cashflows(tenors, amounts)
        label = f"key_tenor={key!r}"
        labels.append(label)
        rows.append(
            {
                "key_tenor": key,
                "base_pv": base,
                "bumped_pv": bumped,
                "bump_bp": bump,
                "key_rate_dv01": (bumped - base) / bump,
                "sign_convention": DV01_SIGN,
                "hat_weights": "triangular",
            }
        )
    hashes = _rates_input_hashes(
        input_hashes,
        cashflows_hash=hash_table(frozen.drop(columns=["resolved_tenor"])),
        curve=curve,
    )
    hashes["key_tenors"] = hash_table(pd.DataFrame({"key_tenors": list(keys)}))
    recorded = require_parameters(
        parameters,
        extra={
            "conventions": parameters.get("conventions", CONVENTIONS),
            "curve": curve.record_mapping(),
            "curve_currency": currency,
            "bump_bp": bump,
            "key_tenors": list(keys),
            "hat_weights": "triangular",
            "key_tenor_augmentation": "insert missing key tenors at interpolated base zeros",
            "dv01_sign_convention": DV01_SIGN,
            "dv01_definition": "(PV(curve + bump_bp) - PV(curve)) / bump_bp",
            "dv01_unit": "dv01_pnl_per_plus_1bp",
        },
    )
    hashes["parameters"] = hash_mapping({key: recorded[key] for key in sorted(recorded)})
    return _finalize(rows, labels, KEY_RATE_DV01_SPEC, recorded, hashes, timestamp, as_of, policy)


def option_rate_dv01(
    curve: YieldCurve,
    *,
    option_type: str,
    exercise_style: str,
    spot: float,
    strike: float,
    volatility: float,
    dividend_yield: float,
    borrow_cost: float,
    contract_multiplier: float,
    time_to_expiry: float,
    bump_bp: float,
    timestamp: object,
    parameters: Mapping[str, Any],
    as_of: object,
    input_hashes: Mapping[str, str] | None = None,
    on_missing: str = "raise",
) -> pd.DataFrame:
    """Return European option DV01 from a parallel curve bump."""
    policy = require_derivatives_on_missing(on_missing)
    bump = require_positive_number(bump_bp, label="bump_bp")
    kind = parse_option_type(option_type)
    style = require_european(exercise_style)
    option_kwargs = {
        "option_type": kind,
        "exercise_style": style,
        "spot": require_positive_number(spot, label="spot"),
        "strike": require_positive_number(strike, label="strike"),
        "volatility": require_positive_number(volatility, label="volatility"),
        "dividend_yield": require_finite_number(dividend_yield, label="dividend_yield"),
        "borrow_cost": require_finite_number(borrow_cost, label="borrow_cost"),
        "contract_multiplier": require_positive_number(
            contract_multiplier, label="contract_multiplier"
        ),
        "time_to_expiry": require_positive_number(time_to_expiry, label="time_to_expiry"),
    }
    base = curve.european_option_rate_value(
        option_type=kind,
        exercise_style=style,
        spot=float(option_kwargs["spot"]),
        strike=float(option_kwargs["strike"]),
        volatility=float(option_kwargs["volatility"]),
        dividend_yield=float(option_kwargs["dividend_yield"]),
        borrow_cost=float(option_kwargs["borrow_cost"]),
        contract_multiplier=float(option_kwargs["contract_multiplier"]),
        time_to_expiry=float(option_kwargs["time_to_expiry"]),
    )
    bumped = curve.bumped(bump=bump * 1e-4).european_option_rate_value(
        option_type=kind,
        exercise_style=style,
        spot=float(option_kwargs["spot"]),
        strike=float(option_kwargs["strike"]),
        volatility=float(option_kwargs["volatility"]),
        dividend_yield=float(option_kwargs["dividend_yield"]),
        borrow_cost=float(option_kwargs["borrow_cost"]),
        contract_multiplier=float(option_kwargs["contract_multiplier"]),
        time_to_expiry=float(option_kwargs["time_to_expiry"]),
    )
    rows: list[dict[str, object]] = [
        {
            "base_pv": base,
            "bumped_pv": bumped,
            "bump_bp": bump,
            "dv01": (bumped - base) / bump,
            "sign_convention": DV01_SIGN,
            "compounding": curve.compounding,
            "interpolation": curve.interpolation,
            "day_count": curve.day_count,
        }
    ]
    hashes = protect_caller_input_hashes(input_hashes, reserved=RATES_FX_RESERVED_INPUT_HASH_KEYS)
    hashes["curve"] = hash_mapping(curve.record_mapping())
    hashes["option"] = hash_mapping(option_kwargs)
    recorded = require_parameters(
        parameters,
        extra={
            "conventions": parameters.get("conventions", CONVENTIONS),
            "curve": curve.record_mapping(),
            "bump_bp": bump,
            "dv01_sign_convention": DV01_SIGN,
            "rate_mapping": "continuous_rate from curve zero at option tenor",
        },
    )
    hashes["parameters"] = hash_mapping({key: recorded[key] for key in sorted(recorded)})
    return _finalize(rows, ["option"], DV01_SPEC, recorded, hashes, timestamp, as_of, policy)


def bump_and_reprice_dv01(
    curve: YieldCurve,
    cashflows: pd.DataFrame,
    *,
    curve_currency: str,
    bump_bp: float,
    on_missing: str = "raise",
) -> float:
    """Return parallel DV01 by direct bump-and-reprice."""
    policy = require_derivatives_on_missing(on_missing)
    bump = require_positive_number(bump_bp, label="bump_bp")
    currency = validate_iso_currency(curve_currency, label="curve_currency")
    frozen = _canonical_cashflows(cashflows, curve=curve, currency=currency, on_missing=policy)
    tenors = [
        _as_float(frozen.at[identifier, "resolved_tenor"], label="tenor")
        for identifier in frozen.index
    ]
    amounts = [
        _as_float(frozen.at[identifier, "amount"], label="amount") for identifier in frozen.index
    ]
    base = curve.present_value_cashflows(tenors, amounts)
    bumped = curve.bumped(bump=bump * 1e-4).present_value_cashflows(tenors, amounts)
    return (bumped - base) / bump


def bump_and_reprice_key_rate_dv01(
    curve: YieldCurve,
    cashflows: pd.DataFrame,
    *,
    curve_currency: str,
    bump_bp: float,
    key_tenors: Sequence[float],
    key_tenor: float,
    on_missing: str = "raise",
) -> float:
    """Return one key-rate DV01 by direct bump-and-reprice."""
    policy = require_derivatives_on_missing(on_missing)
    bump = require_positive_number(bump_bp, label="bump_bp")
    keys = _require_key_tenors(key_tenors)
    target = require_positive_number(key_tenor, label="key_tenor")
    if target not in keys:
        raise RatesFxError("key_tenor must be one of key_tenors")
    currency = validate_iso_currency(curve_currency, label="curve_currency")
    frozen = _canonical_cashflows(cashflows, curve=curve, currency=currency, on_missing=policy)
    working = augment_curve_with_key_tenors(curve, keys)
    tenors = [
        _as_float(frozen.at[identifier, "resolved_tenor"], label="tenor")
        for identifier in frozen.index
    ]
    amounts = [
        _as_float(frozen.at[identifier, "amount"], label="amount") for identifier in frozen.index
    ]
    base = working.present_value_cashflows(tenors, amounts)
    key_index = keys.index(target)
    pillar_weights = [hat_weights(pillar, keys)[key_index] for pillar in working.tenors]
    bumped = working.bumped(bump=bump * 1e-4, weights=pillar_weights).present_value_cashflows(
        tenors, amounts
    )
    return (bumped - base) / bump


def fx_delta(
    positions: pd.DataFrame,
    fx_rates: pd.DataFrame | None,
    *,
    base_currency: str,
    quote_direction: str,
    move_pct: float,
    timestamp: object,
    parameters: Mapping[str, Any],
    as_of: object,
    input_hashes: Mapping[str, str] | None = None,
    on_missing: str = "raise",
) -> pd.DataFrame:
    """Return FX delta as base-currency P&L per stated percentage move.

    ``quote_direction`` must be ``base_per_foreign``. ``move_pct`` is in
    percent points: ``1.0`` means a +1% foreign-currency appreciation.
    A foreign position without a supplied rate raises ``FxRateError``.
    """
    policy = require_derivatives_on_missing(on_missing)
    base = validate_iso_currency(base_currency, label="base_currency")
    direction = _parse_quote_direction(quote_direction)
    move = require_finite_number(move_pct, label="move_pct")
    if move == 0.0:
        raise RatesFxError("move_pct must be non-zero")
    frozen = _canonical_fx_positions(positions, on_missing=policy)
    rates = _align_fx_rates(frozen, fx_rates, base_currency=base, quote_direction=direction)
    rows: list[dict[str, object]] = []
    identifiers = [str(label) for label in frozen.index]
    shock = 1.0 + move / 100.0
    if shock <= 0.0:
        raise RatesFxError("move_pct implies a non-positive FX rate")
    for identifier in identifiers:
        currency = str(frozen.at[identifier, "currency"])
        local = _as_float(frozen.at[identifier, "local_value"], label="local_value")
        rate = rates[identifier]
        base_value = local * rate
        bumped_value = local * (rate if currency == base else rate * shock)
        rows.append(
            {
                "currency": currency,
                "local_value": local,
                "base_per_foreign": rate,
                "base_value": base_value,
                "move_pct": move,
                "fx_delta": bumped_value - base_value,
                "quote_direction": direction,
                "base_currency": base,
                "sign_convention": FX_DELTA_SIGN,
            }
        )
    hashes = protect_caller_input_hashes(input_hashes, reserved=RATES_FX_RESERVED_INPUT_HASH_KEYS)
    hashes["positions"] = hash_table(frozen)
    if fx_rates is not None:
        hashes["fx_rates"] = hash_table(_canonical_fx_rates(fx_rates))
    recorded = require_parameters(
        parameters,
        extra={
            "conventions": parameters.get("conventions", CONVENTIONS),
            "base_currency": base,
            "quote_direction": direction,
            "move_pct": move,
            "fx_delta_sign_convention": FX_DELTA_SIGN,
            "fx_delta_definition": "base P&L for a +move_pct foreign appreciation",
            "fx_delta_unit": "fx_delta_base_pnl_per_move_pct",
        },
    )
    hashes["parameters"] = hash_mapping({key: recorded[key] for key in sorted(recorded)})
    return _finalize(rows, identifiers, FX_DELTA_SPEC, recorded, hashes, timestamp, as_of, policy)


def bump_and_reprice_fx_delta(
    positions: pd.DataFrame,
    fx_rates: pd.DataFrame | None,
    *,
    base_currency: str,
    quote_direction: str,
    move_pct: float,
    on_missing: str = "raise",
) -> dict[str, float]:
    """Return FX delta by identifier from direct bump-and-reprice."""
    policy = require_derivatives_on_missing(on_missing)
    base = validate_iso_currency(base_currency, label="base_currency")
    direction = _parse_quote_direction(quote_direction)
    move = require_finite_number(move_pct, label="move_pct")
    if move == 0.0:
        raise RatesFxError("move_pct must be non-zero")
    frozen = _canonical_fx_positions(positions, on_missing=policy)
    rates = _align_fx_rates(frozen, fx_rates, base_currency=base, quote_direction=direction)
    shock = 1.0 + move / 100.0
    if shock <= 0.0:
        raise RatesFxError("move_pct implies a non-positive FX rate")
    result: dict[str, float] = {}
    for identifier in frozen.index:
        currency = str(frozen.at[identifier, "currency"])
        local = _as_float(frozen.at[identifier, "local_value"], label="local_value")
        rate = rates[str(identifier)]
        base_value = local * rate
        bumped_value = local * (rate if currency == base else rate * shock)
        result[str(identifier)] = bumped_value - base_value
    return result


def _as_float(value: object, *, label: str) -> float:
    return require_finite_number(value, label=label)


def _rates_input_hashes(
    caller: Mapping[str, str] | None,
    *,
    cashflows_hash: str,
    curve: YieldCurve,
) -> dict[str, str]:
    hashes = protect_caller_input_hashes(caller, reserved=RATES_FX_RESERVED_INPUT_HASH_KEYS)
    hashes["cashflows"] = cashflows_hash
    hashes["curve"] = hash_mapping(curve.record_mapping())
    return hashes


def _parse_quote_direction(value: object) -> Literal["base_per_foreign"]:
    if not isinstance(value, str) or not value:
        raise TypeError("quote_direction must be 'base_per_foreign'")
    if value != QUOTE_DIRECTION:
        raise FxRateError("quote_direction must be 'base_per_foreign'")
    return "base_per_foreign"


def _parse_pillar_date(value: object) -> date:
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    if isinstance(value, str):
        try:
            return date.fromisoformat(value)
        except ValueError as exc:
            raise YieldCurveError("pillar date must be an ISO date") from exc
    if isinstance(value, pd.Timestamp):
        return value.date()
    raise TypeError("pillar date must be a date, datetime, or ISO date string")


def _linear_zero(tenor: float, pillars: tuple[float, ...], zeros: tuple[float, ...]) -> float:
    if tenor <= pillars[0]:
        return zeros[0]
    if tenor >= pillars[-1]:
        return zeros[-1]
    for index in range(len(pillars) - 1):
        left = pillars[index]
        right = pillars[index + 1]
        if left <= tenor <= right:
            weight = (tenor - left) / (right - left)
            return zeros[index] + weight * (zeros[index + 1] - zeros[index])
    return zeros[-1]


def _log_linear_df(
    tenor: float,
    pillars: tuple[float, ...],
    zeros: tuple[float, ...],
    *,
    compounding: Literal["continuous", "annual", "semiannual", "simple"],
) -> float:
    discounts = [
        discount_factor_from_zero(zero, pillar, compounding=compounding)
        for zero, pillar in zip(zeros, pillars, strict=True)
    ]
    if tenor <= pillars[0]:
        # Interpolate log DF from DF(0) = 1 to the first pillar.
        weight = tenor / pillars[0]
        log_df = (1.0 - weight) * 0.0 + weight * math.log(discounts[0])
        return math.exp(log_df)
    if tenor >= pillars[-1]:
        return discount_factor_from_zero(zeros[-1], tenor, compounding=compounding)
    for index in range(len(pillars) - 1):
        left = pillars[index]
        right = pillars[index + 1]
        if left <= tenor <= right:
            weight = (tenor - left) / (right - left)
            log_df = (1.0 - weight) * math.log(discounts[index]) + weight * math.log(
                discounts[index + 1]
            )
            return math.exp(log_df)
    return discounts[-1]


def _zero_from_discount(
    discount: float,
    tenor: float,
    *,
    compounding: Literal["continuous", "annual", "semiannual", "simple"],
) -> float:
    if discount <= 0.0:
        raise YieldCurveError("discount factor must be positive")
    if compounding == "continuous":
        return -math.log(discount) / tenor
    if compounding == "annual":
        return discount ** (-1.0 / tenor) - 1.0
    if compounding == "semiannual":
        return 2.0 * (discount ** (-1.0 / (2.0 * tenor)) - 1.0)
    return (1.0 / discount - 1.0) / tenor


def _require_key_tenors(values: object) -> tuple[float, ...]:
    if isinstance(values, (str, bytes)) or not isinstance(values, Sequence):
        raise TypeError("key_tenors must be a sequence of real numbers")
    sequence = cast(Sequence[object], values)
    if len(sequence) == 0:
        raise RatesFxError("key_tenors must be non-empty")
    parsed: list[float] = []
    previous: float | None = None
    seen: set[float] = set()
    for item in sequence:
        tenor = require_positive_number(item, label="key_tenors")
        if tenor in seen:
            raise RatesFxError("key_tenors must be unique")
        if previous is not None and tenor <= previous:
            raise RatesFxError("key_tenors must be strictly increasing")
        seen.add(tenor)
        parsed.append(tenor)
        previous = tenor
    return tuple(parsed)


def _canonical_cashflows(
    cashflows: pd.DataFrame,
    *,
    curve: YieldCurve,
    currency: str,
    on_missing: Literal["raise", "propagate"],
) -> pd.DataFrame:
    if cashflows.empty:
        raise DerivativesError("cashflows must be non-empty")
    copied = copy_frame(cashflows)
    if copied.index.name != "identifier":
        raise SchemaError("cashflows index name must be 'identifier'")
    if "identifier_kind" not in copied.columns:
        raise SchemaError("column 'identifier_kind': required column is missing")
    labels: list[str] = []
    for identifier, kind in zip(copied.index, copied["identifier_kind"], strict=True):
        if not isinstance(identifier, str):
            raise IdentifierError("cashflow index labels must be identifier strings")
        labels.append(canonical_identifier(identifier, kind))
    copied.index = pd.Index(labels, name="identifier")
    frozen = CASHFLOWS_SPEC.validate(copied, on_missing=on_missing)
    resolved: list[float] = []
    start = _as_of_date(curve.as_of)
    for identifier in frozen.index:
        row_currency = validate_iso_currency(frozen.at[identifier, "currency"], label="currency")
        if row_currency != currency:
            raise CurrencyError("cashflow currency must match curve_currency")
        tenor_value = frozen.at[identifier, "tenor"]
        date_value = frozen.at[identifier, "payment_date"]
        tenor_missing = _is_missing_cell(tenor_value)
        date_missing = _is_missing_cell(date_value)
        if tenor_missing and date_missing:
            if on_missing == "raise":
                raise MissingDataError("tenor")
            raise RatesFxError("cashflow requires tenor or payment_date")
        if not tenor_missing and not date_missing:
            raise RatesFxError("pass either tenor or payment_date, not both")
        if not tenor_missing:
            tenor = require_numeric_cell(tenor_value, label="tenor", on_missing=on_missing)
            if tenor < 0.0:
                raise YieldCurveError("cashflow tenor must be non-negative")
        else:
            payment = _parse_pillar_date(date_value)
            tenor = year_fraction(
                start, payment, day_count=curve.day_count, calendar=curve.calendar
            )
            if tenor < 0.0:
                raise YieldCurveError("payment_date must not be before curve as_of")
        resolved.append(tenor)
        require_numeric_cell(frozen.at[identifier, "amount"], label="amount", on_missing=on_missing)
    output = frozen.copy()
    output["resolved_tenor"] = resolved
    return output


def _canonical_fx_positions(
    positions: pd.DataFrame,
    *,
    on_missing: Literal["raise", "propagate"],
) -> pd.DataFrame:
    if positions.empty:
        raise DerivativesError("positions must be non-empty")
    copied = copy_frame(positions)
    if copied.index.name != "identifier":
        raise SchemaError("positions index name must be 'identifier'")
    if "identifier_kind" not in copied.columns:
        raise SchemaError("column 'identifier_kind': required column is missing")
    labels: list[str] = []
    for identifier, kind in zip(copied.index, copied["identifier_kind"], strict=True):
        if not isinstance(identifier, str):
            raise IdentifierError("FX position index labels must be identifier strings")
        labels.append(canonical_identifier(identifier, kind))
    copied.index = pd.Index(labels, name="identifier")
    frozen = FX_POSITIONS_SPEC.validate(copied, on_missing=on_missing)
    for identifier in frozen.index:
        validate_iso_currency(frozen.at[identifier, "currency"], label="currency")
        require_numeric_cell(
            frozen.at[identifier, "local_value"], label="local_value", on_missing=on_missing
        )
    return frozen


def _canonical_fx_rates(fx_rates: pd.DataFrame) -> pd.DataFrame:
    copied = copy_frame(fx_rates)
    if copied.index.name != "identifier":
        raise SchemaError("fx_rates index name must be 'identifier'")
    labels = [validate_iso_currency(label, label="currency") for label in copied.index]
    copied.index = pd.Index(labels, name="identifier")
    frozen = FX_RATES_SPEC.validate(copied, on_missing="raise")
    for identifier in frozen.index:
        direction = frozen.at[identifier, "quote_direction"]
        _parse_quote_direction(direction)
        rate = require_positive_number(
            frozen.at[identifier, "base_per_foreign"], label="base_per_foreign"
        )
        if rate <= 0.0:
            raise FxRateError("base_per_foreign must be positive")
    return frozen


def _align_fx_rates(
    positions: pd.DataFrame,
    fx_rates: pd.DataFrame | None,
    *,
    base_currency: str,
    quote_direction: str,
) -> dict[str, float]:
    supplied: dict[str, float] = {}
    if fx_rates is not None:
        frozen = _canonical_fx_rates(fx_rates)
        for identifier in frozen.index:
            if str(frozen.at[identifier, "quote_direction"]) != quote_direction:
                raise FxRateError("quote_direction must be 'base_per_foreign'")
            supplied[str(identifier)] = _as_float(
                frozen.at[identifier, "base_per_foreign"], label="base_per_foreign"
            )
        if base_currency in supplied and supplied[base_currency] != 1.0:
            raise FxRateError("same-currency FX rate must be 1.0")
    aligned: dict[str, float] = {}
    for identifier in positions.index:
        currency = str(positions.at[identifier, "currency"])
        if currency == base_currency:
            if currency in supplied and supplied[currency] != 1.0:
                raise FxRateError("same-currency FX rate must be 1.0")
            aligned[str(identifier)] = 1.0
            continue
        if currency not in supplied:
            raise FxRateError(f"missing FX rate for currency {currency}")
        aligned[str(identifier)] = supplied[currency]
    return aligned


def _is_missing_cell(value: object) -> bool:
    if value is None:
        return True
    if isinstance(value, float) and math.isnan(value):
        return True
    try:
        result = pd.isna(value)
    except (TypeError, ValueError):
        return False
    return bool(result) if isinstance(result, (bool, int)) else False


def _finalize(
    rows: Sequence[Mapping[str, object]],
    labels: Sequence[str],
    spec: TableSpec,
    parameters: Mapping[str, Any],
    input_hashes: Mapping[str, str],
    timestamp: object,
    as_of: object,
    on_missing: str,
) -> pd.DataFrame:
    output = pd.DataFrame(rows, index=pd.Index(labels, name="identifier"))
    units = {column.name: str(column.unit) for column in spec.columns}
    stamp_units(output, units)
    validated = spec.validate(output, on_missing=on_missing)
    stamp_units(validated, units)
    return attach_output_record(
        validated,
        timestamp=timestamp,
        parameters=parameters,
        input_hashes=input_hashes,
        as_of=as_of,
        on_missing=on_missing,
    )
