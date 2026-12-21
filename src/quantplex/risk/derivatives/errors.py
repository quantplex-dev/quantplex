"""Explicit errors for European option measurement."""

from __future__ import annotations


class DerivativesError(ValueError):
    """An option input, unit, or solver contract failed."""


class ExerciseStyleError(NotImplementedError):
    """A non-European exercise style was requested.

    Phase 1 prices European exercise only. An American or Bermudan style
    raises this error rather than returning a European number.
    """

    def __init__(self, exercise_style: object) -> None:
        self.exercise_style = exercise_style
        super().__init__(
            f"exercise_style {exercise_style!r} is not implemented; Phase 1 supports 'european' only"
        )


class TimeInputError(DerivativesError):
    """Valuation date, expiry, day count, and time to expiry were mixed or missing."""


class YieldCurveError(DerivativesError):
    """A yield-curve pillar, compounding, interpolation, or day-count contract failed."""


class CurrencyError(DerivativesError):
    """A currency code is not a validated ISO-4217 alphabetic code."""


class FxRateError(DerivativesError):
    """An FX quote is missing, mis-directed, or inconsistent with the base currency."""


class RatesFxError(DerivativesError):
    """A rates or FX sensitivity input failed validation."""


class ImpliedVolatilityError(DerivativesError):
    """Implied volatility could not be returned.

    Parameters
    ----------
    status :
        ``price_outside_bounds``, ``near_zero_vega``, or ``non_convergence``.
    message :
        What failed.
    """

    def __init__(self, status: str, message: str) -> None:
        self.status = status
        super().__init__(message)
