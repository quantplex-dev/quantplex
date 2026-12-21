"""Read-only ex-ante VaR, expected shortfall, and VaR backtests.

Filtered historical simulation with an EWMA filter or an ``arch`` GARCH(1,1)
model lives here, together with Kupiec and Christoffersen VaR backtests.
Importing the subpackage requires the ``risk`` extra.

``import quantplex`` and ``import quantplex.risk`` stay dependency-free.
These functions report. They do not choose holdings or emit orders.

Inputs are decimal returns, never losses. VaR and ES measure the right
tail of ``L = -return``. ``seed`` controls residual resampling. The
volatility fit is deterministic. Estimation for date ``t`` uses
observations strictly before ``t``. Backtests align returns and VaR by
UTC timestamp and treat ``0 * log(0)`` as 0.
"""

from __future__ import annotations

from quantplex.risk import _optional

_optional.require_risk_extra("quantplex.risk.stress")

from quantplex.risk.stress._common import LOSS_SIGN_CONVENTION as LOSS_SIGN_CONVENTION
from quantplex.risk.stress._fhs import StressReport as StressReport
from quantplex.risk.stress._fhs import VolatilityForecast as VolatilityForecast
from quantplex.risk.stress._fhs import volatility_forecast as volatility_forecast
from quantplex.risk.stress.backtest import BacktestReport as BacktestReport
from quantplex.risk.stress.backtest import TrafficLightReport as TrafficLightReport
from quantplex.risk.stress.backtest import basel_traffic_light as basel_traffic_light
from quantplex.risk.stress.backtest import binomial_traffic_light as binomial_traffic_light
from quantplex.risk.stress.backtest import christoffersen as christoffersen
from quantplex.risk.stress.backtest import kupiec_pof as kupiec_pof
from quantplex.risk.stress.backtest import var_backtest as var_backtest
from quantplex.risk.stress.errors import BacktestError as BacktestError
from quantplex.risk.stress.errors import ConfidenceError as ConfidenceError
from quantplex.risk.stress.errors import HorizonError as HorizonError
from quantplex.risk.stress.errors import ModelError as ModelError
from quantplex.risk.stress.errors import ReturnIndexError as ReturnIndexError
from quantplex.risk.stress.errors import StressError as StressError
from quantplex.risk.stress.errors import TrafficLightError as TrafficLightError
from quantplex.risk.stress.errors import WindowError as WindowError
from quantplex.risk.stress.es import expected_shortfall as expected_shortfall
from quantplex.risk.stress.var import value_at_risk as value_at_risk

__all__ = [
    "LOSS_SIGN_CONVENTION",
    "BacktestError",
    "BacktestReport",
    "ConfidenceError",
    "HorizonError",
    "ModelError",
    "ReturnIndexError",
    "StressError",
    "StressReport",
    "TrafficLightError",
    "TrafficLightReport",
    "VolatilityForecast",
    "WindowError",
    "basel_traffic_light",
    "binomial_traffic_light",
    "christoffersen",
    "expected_shortfall",
    "kupiec_pof",
    "value_at_risk",
    "var_backtest",
    "volatility_forecast",
]
