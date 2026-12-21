"""Read-only European option measurement.

Black-Scholes-Merton prices, analytic Greeks, implied volatility,
spot-by-vol revaluation, and SVI surface diagnostics live here.
Importing the subpackage requires the ``risk`` extra.

``import quantplex`` and ``import quantplex.risk`` stay dependency-free.
These functions report. They do not construct hedges or emit orders.
"""

from __future__ import annotations

from quantplex.risk import _optional

_optional.require_risk_extra("quantplex.risk.derivatives")

from quantplex.risk.derivatives.bsm import PRICE_SPEC as PRICE_SPEC
from quantplex.risk.derivatives.bsm import european_price as european_price
from quantplex.risk.derivatives.bsm import price_option_contracts as price_option_contracts
from quantplex.risk.derivatives.contracts import OPTION_CONTRACTS_SPEC as OPTION_CONTRACTS_SPEC
from quantplex.risk.derivatives.contracts import OPTION_IV_SPEC as OPTION_IV_SPEC
from quantplex.risk.derivatives.errors import DerivativesError as DerivativesError
from quantplex.risk.derivatives.errors import ExerciseStyleError as ExerciseStyleError
from quantplex.risk.derivatives.errors import ImpliedVolatilityError as ImpliedVolatilityError
from quantplex.risk.derivatives.errors import TimeInputError as TimeInputError
from quantplex.risk.derivatives.greeks import EuropeanGreeks as EuropeanGreeks
from quantplex.risk.derivatives.greeks import bump_and_reprice_greeks as bump_and_reprice_greeks
from quantplex.risk.derivatives.greeks import european_greeks as european_greeks
from quantplex.risk.derivatives.greeks import greeks_option_contracts as greeks_option_contracts
from quantplex.risk.derivatives.greeks import greeks_spec as greeks_spec
from quantplex.risk.derivatives.iv import IV_SPEC as IV_SPEC
from quantplex.risk.derivatives.iv import ImpliedVolatilityResult as ImpliedVolatilityResult
from quantplex.risk.derivatives.iv import implied_volatility as implied_volatility
from quantplex.risk.derivatives.iv import (
    implied_volatility_option_contracts as implied_volatility_option_contracts,
)
from quantplex.risk.derivatives.revaluation import REVALUATION_SPEC as REVALUATION_SPEC
from quantplex.risk.derivatives.revaluation import revaluation_grid as revaluation_grid
from quantplex.risk.derivatives.revaluation import (
    revaluation_grid_option_contracts as revaluation_grid_option_contracts,
)
from quantplex.risk.derivatives.surface import SVI_BUTTERFLY_GRID_SPEC as SVI_BUTTERFLY_GRID_SPEC
from quantplex.risk.derivatives.surface import SVI_CALENDAR_GRID_SPEC as SVI_CALENDAR_GRID_SPEC
from quantplex.risk.derivatives.surface import SVI_FIT_SPEC as SVI_FIT_SPEC
from quantplex.risk.derivatives.surface import SVI_QUOTES_SPEC as SVI_QUOTES_SPEC
from quantplex.risk.derivatives.surface import SVI_RESIDUAL_SPEC as SVI_RESIDUAL_SPEC
from quantplex.risk.derivatives.surface import SVI_SLICE_SUMMARY_SPEC as SVI_SLICE_SUMMARY_SPEC
from quantplex.risk.derivatives.surface import SVI_SLICES_SPEC as SVI_SLICES_SPEC
from quantplex.risk.derivatives.surface import SVI_STARTS_SPEC as SVI_STARTS_SPEC
from quantplex.risk.derivatives.surface import SVI_SURFACE_SUMMARY_SPEC as SVI_SURFACE_SUMMARY_SPEC
from quantplex.risk.derivatives.surface import SviCalibrationResult as SviCalibrationResult
from quantplex.risk.derivatives.surface import SviSliceDiagnostics as SviSliceDiagnostics
from quantplex.risk.derivatives.surface import SviSurfaceDiagnostics as SviSurfaceDiagnostics
from quantplex.risk.derivatives.surface import calibrate_svi as calibrate_svi
from quantplex.risk.derivatives.surface import raw_svi_bounds as raw_svi_bounds
from quantplex.risk.derivatives.surface import svi_derivatives as svi_derivatives
from quantplex.risk.derivatives.surface import svi_durrleman_g as svi_durrleman_g
from quantplex.risk.derivatives.surface import svi_total_variance as svi_total_variance
from quantplex.risk.derivatives.surface import validate_svi_slice as validate_svi_slice
from quantplex.risk.derivatives.surface import validate_svi_surface as validate_svi_surface

__all__ = [
    "IV_SPEC",
    "OPTION_CONTRACTS_SPEC",
    "OPTION_IV_SPEC",
    "PRICE_SPEC",
    "REVALUATION_SPEC",
    "SVI_BUTTERFLY_GRID_SPEC",
    "SVI_CALENDAR_GRID_SPEC",
    "SVI_FIT_SPEC",
    "SVI_QUOTES_SPEC",
    "SVI_RESIDUAL_SPEC",
    "SVI_SLICES_SPEC",
    "SVI_SLICE_SUMMARY_SPEC",
    "SVI_STARTS_SPEC",
    "SVI_SURFACE_SUMMARY_SPEC",
    "DerivativesError",
    "EuropeanGreeks",
    "ExerciseStyleError",
    "ImpliedVolatilityError",
    "ImpliedVolatilityResult",
    "SviCalibrationResult",
    "SviSliceDiagnostics",
    "SviSurfaceDiagnostics",
    "TimeInputError",
    "bump_and_reprice_greeks",
    "calibrate_svi",
    "european_greeks",
    "european_price",
    "greeks_option_contracts",
    "greeks_spec",
    "implied_volatility",
    "implied_volatility_option_contracts",
    "price_option_contracts",
    "raw_svi_bounds",
    "revaluation_grid",
    "revaluation_grid_option_contracts",
    "svi_derivatives",
    "svi_durrleman_g",
    "svi_total_variance",
    "validate_svi_slice",
    "validate_svi_surface",
]
