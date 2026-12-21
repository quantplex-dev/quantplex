"""Ex-ante expected shortfall by filtered historical simulation.

Inputs are decimal returns, never losses. ES is reported as a number
measuring the right tail of the loss variable ``L = -return`` over the
stated horizon:

* ``ES_alpha`` is the Acerbi-Tasche coherent tail expectation of ``L``
* ``ES >= VaR``
* if the tail is a gain the value is negative and is returned as-is

``on_missing="propagate"`` keeps NaN observations in place. It does not
drop rows or extend a rolling window. A window that contains NaN produces
NaN outputs.

The volatility forecast and the standardised residual pool for date ``t``
use observations strictly before ``t``. Multi-day ES iterates the EWMA or
GARCH variance recursion over the horizon. It does not scale a one-day
figure by the square root of time.

``seed`` controls resampling of standardised residuals. The EWMA filter
and the GARCH fit are deterministic.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from quantplex.risk.stress._fhs import StressReport, measure_stress


def expected_shortfall(
    returns: object,
    *,
    confidence: object,
    horizon: object,
    model: object,
    seed: object,
    as_of: object,
    timestamp: object,
    window_policy: object,
    min_obs: object,
    n_simulations: object = 5000,
    window: object = None,
    decay: object = None,
    mean: object = "zero",
    dist: object = None,
    maxiter: object = None,
    parameters: Mapping[str, Any] | None = None,
    input_hashes: Mapping[str, str] | None = None,
    on_missing: str = "raise",
) -> StressReport:
    """Return ex-ante expected shortfall from filtered historical simulation.

    Parameters
    ----------
    returns :
        Decimal returns as a pandas Series, or a DataFrame with a
        ``return`` column or a single column. The index must be a unique,
        sorted, timezone-aware UTC datetime index.
    confidence :
        Quantile level of the loss distribution, strictly inside ``(0, 1)``.
    horizon :
        Number of return periods, an integer ``>= 1``.
    model :
        ``ewma`` or ``garch``. GARCH is the ``arch`` GARCH(1,1) model.
    seed :
        Non-negative integer. Controls resampling of standardised residuals
        for the simulated paths. The volatility fit itself is deterministic.
    as_of :
        Forecast date ``t``. Estimation uses returns with timestamps
        strictly before this value.
    timestamp :
        Caller-supplied timezone-aware UTC timestamp for the run record.
    window_policy :
        ``rolling`` or ``expanding``.
    min_obs :
        Minimum estimation sample size.
    n_simulations :
        Number of simulated horizon paths.
    window :
        Rolling window length. Required for ``rolling`` and must be
        ``None`` for ``expanding``.
    decay :
        EWMA decay, strictly inside ``(0, 1)``. Required for ``ewma``.
    mean :
        ``zero`` or ``constant``.
    dist :
        ``normal`` or ``t``. Used only by the GARCH fit. EWMA rejects it.
    maxiter :
        Optional iteration cap for the GARCH optimiser, an integer ``>= 1``.
        EWMA rejects it.
    parameters :
        Optional extra run-record parameters. Library-owned keys win.
    input_hashes :
        Optional extra input hashes. Caller-supplied reserved keys raise.
    on_missing :
        ``raise`` or ``propagate``.
    """
    return measure_stress(
        returns,
        measure="es",
        confidence=confidence,
        horizon=horizon,
        model=model,
        seed=seed,
        as_of=as_of,
        timestamp=timestamp,
        window_policy=window_policy,
        min_obs=min_obs,
        n_simulations=n_simulations,
        window=window,
        decay=decay,
        mean=mean,
        dist=dist,
        maxiter=maxiter,
        parameters=parameters,
        input_hashes=input_hashes,
        on_missing=on_missing,
    )
