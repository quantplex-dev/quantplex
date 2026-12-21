"""Read-only European option measurement.

Black-Scholes-Merton prices, analytic Greeks, and implied volatility live
here. Importing the subpackage requires the ``risk`` extra.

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

__all__ = [
    "IV_SPEC",
    "OPTION_CONTRACTS_SPEC",
    "OPTION_IV_SPEC",
    "PRICE_SPEC",
    "DerivativesError",
    "EuropeanGreeks",
    "ExerciseStyleError",
    "ImpliedVolatilityError",
    "ImpliedVolatilityResult",
    "TimeInputError",
    "bump_and_reprice_greeks",
    "european_greeks",
    "european_price",
    "greeks_option_contracts",
    "greeks_spec",
    "implied_volatility",
    "implied_volatility_option_contracts",
    "price_option_contracts",
]
