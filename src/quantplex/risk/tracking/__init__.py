"""Read-only tracking error and profit-and-loss attribution.

Live, target, and simulated books are measured here. Importing the
subpackage requires the ``risk`` extra.

``import quantplex`` and ``import quantplex.risk`` stay dependency-free.
These functions report. They do not choose holdings, simulate fills, or
emit orders.
"""

from __future__ import annotations

from quantplex.risk import _optional

_optional.require_risk_extra("quantplex.risk.tracking")

from quantplex.risk.tracking.errors import AlignmentError as AlignmentError
from quantplex.risk.tracking.errors import AnnualisationError as AnnualisationError
from quantplex.risk.tracking.errors import CurrencyError as CurrencyError
from quantplex.risk.tracking.errors import DuplicateColumnError as DuplicateColumnError
from quantplex.risk.tracking.errors import MissingFxRateError as MissingFxRateError
from quantplex.risk.tracking.errors import ReconciliationError as ReconciliationError
from quantplex.risk.tracking.errors import ReturnUnitError as ReturnUnitError
from quantplex.risk.tracking.errors import TrackingError as TrackingError
from quantplex.risk.tracking.pnl_attribution import BookPnlReport as BookPnlReport
from quantplex.risk.tracking.pnl_attribution import PnlAttributionReport as PnlAttributionReport
from quantplex.risk.tracking.pnl_attribution import book_pnl as book_pnl
from quantplex.risk.tracking.pnl_attribution import pnl_attribution as pnl_attribution
from quantplex.risk.tracking.tracking_error import TrackingErrorReport as TrackingErrorReport
from quantplex.risk.tracking.tracking_error import tracking_error as tracking_error

__all__ = [
    "AlignmentError",
    "AnnualisationError",
    "BookPnlReport",
    "CurrencyError",
    "DuplicateColumnError",
    "MissingFxRateError",
    "PnlAttributionReport",
    "ReconciliationError",
    "ReturnUnitError",
    "TrackingError",
    "TrackingErrorReport",
    "book_pnl",
    "pnl_attribution",
    "tracking_error",
]
