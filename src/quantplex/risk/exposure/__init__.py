"""Read-only exposure measurement.

Gross, net, and beta exposure, and ETF look-through to security level, live
here. Importing the subpackage requires the ``risk`` extra.

``import quantplex`` and ``import quantplex.risk`` stay dependency-free.
These functions report. They do not choose holdings or construct hedges.
"""

from __future__ import annotations

from quantplex.risk import _optional

_optional.require_risk_extra("quantplex.risk.exposure")

from quantplex.risk.exposure.beta import BetaReport as BetaReport
from quantplex.risk.exposure.beta import beta_exposure as beta_exposure
from quantplex.risk.exposure.errors import ExposureError as ExposureError
from quantplex.risk.exposure.errors import FutureHoldingsError as FutureHoldingsError
from quantplex.risk.exposure.errors import LeverageError as LeverageError
from quantplex.risk.exposure.errors import MissingBetaError as MissingBetaError
from quantplex.risk.exposure.errors import MissingFxRateError as MissingFxRateError
from quantplex.risk.exposure.errors import MissingHoldingsError as MissingHoldingsError
from quantplex.risk.exposure.errors import ReconciliationError as ReconciliationError
from quantplex.risk.exposure.errors import StaleHoldingsError as StaleHoldingsError
from quantplex.risk.exposure.errors import UnmappedConstituentError as UnmappedConstituentError
from quantplex.risk.exposure.gross_net import GrossNetReport as GrossNetReport
from quantplex.risk.exposure.gross_net import gross_net_exposure as gross_net_exposure
from quantplex.risk.exposure.lookthrough import LookThroughReport as LookThroughReport
from quantplex.risk.exposure.lookthrough import look_through as look_through

__all__ = [
    "BetaReport",
    "ExposureError",
    "FutureHoldingsError",
    "GrossNetReport",
    "LeverageError",
    "LookThroughReport",
    "MissingBetaError",
    "MissingFxRateError",
    "MissingHoldingsError",
    "ReconciliationError",
    "StaleHoldingsError",
    "UnmappedConstituentError",
    "beta_exposure",
    "gross_net_exposure",
    "look_through",
]
