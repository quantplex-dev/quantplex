(tracking)=
# Tracking error and P&L attribution

```python
import quantplex as qpx
```

(tracking-status)=
## Status

`quantplex.risk.tracking` measures live, target, and simulated books. Importing that subpackage requires the `risk` extra. `import quantplex` and `import quantplex.risk` stay dependency-free.

The functions report. They do not choose holdings, simulate fills, or emit orders.

(tracking-books)=
## Books and independent P&L

Each book \(X \in \{\text{live } L, \text{target } T, \text{simulated } S\}\) has its P&L computed independently in the base currency over the period:

\[
P\&L_X = \sum_i \Bigl[ q_{i,\text{start}} \times (p_{i,\text{end}} - p_{i,\text{start}}) + \sum_{\text{trades}} q \times (p_{i,\text{end}} - p_{\text{exec}}) \Bigr] + \text{income} - \text{fees}.
\]

Local prices, income, and fees translate into the base currency through caller-supplied FX rates. Rates are quoted as **base currency units per 1 unit of local currency** (`base_per_local`), so `base_amount = local_amount × fx_rate`. A start value uses the start rate, an end value uses the end rate, and a trade uses the execution rate. In base currency the mark on a starting holding is

\[
q_{i,\text{start}} \times (p_{i,\text{end}} \times fx_{i,\text{end}} - p_{i,\text{start}} \times fx_{i,\text{start}}).
\]

A missing rate is never treated as 1:1. Same-currency amounts translate at `1.0`. Holdings, prices, trades, and cash flows align by identifier. Row position is never used.

Security rows in the detail table stay security-level: `mark_pnl + trade_pnl`. Book-level income and fees sit on a dedicated `__BOOK_CASHFLOWS__` row, including a cashflow-only book.

The simulated book \(S\) is the target book executed under stated simulation assumptions: fill price, costs, and timing. Those labels are recorded on the run record. The library measures a supplied simulated book. It does not generate the fills.

Before the three effects are formed, shared identifiers must have the same currency, prices, and FX rates across the live, target, and simulated price tables, and simulated starting holdings must match the target. A mismatch raises unless `allow_cross_book_mismatch` is enabled and recorded.

(tracking-effects)=
## Three telescoping effects

* `target_pnl` (paper P&L) = \(P\&L_T\)
* `simulation_friction` = \(P\&L_S - P\&L_T\)
* `live_slippage` (live-versus-simulation slippage and operational difference) = \(P\&L_L - P\&L_S\)

By construction, to floating-point precision,

\[
P\&L_T + (P\&L_S - P\&L_T) + (P\&L_L - P\&L_S) = P\&L_L.
\]

(tracking-unexplained)=
## Ledger reconciliation and the unexplained row

There is no plug term. Live P&L from the ledger is computed independently as

\[
P\&L_{\text{ledger}} = NAV_{\text{end}} - NAV_{\text{start}} - \text{net flows}.
\]

The difference \(P\&L_{\text{ledger}} - P\&L_L\) is an explicit `unexplained` row. The caller declares an absolute base-currency tolerance. When the absolute difference is within that tolerance the status is `reconciled`; otherwise the status is `unexplained`. A missing unexplained value has status `missing`. The difference is never absorbed into `target_pnl`, `simulation_friction`, or `live_slippage`. `raise_on_unexplained` raises when the status is `unexplained`.

(tracking-unexplained-pitfall)=
## Pitfall: unexplained P&L and the FX quote direction

A synthetic book has live P&L 140. The ledger NAV change is 141, so unexplained P&L is 1. That 1 stays on the `unexplained` row. It is not added to simulation friction or live slippage. The same page quotes the FX direction: EUR 50 at `base_per_local` 1.25 is 62.5 USD. The inverted quote 0.80 would report 40 USD. The figures on this page come from `examples/pitfalls/unexplained_pnl_and_fx_quote.py`. The test suite runs that script.

(tracking-unexplained-pitfall-reproduce)=
### Reproduce

```bash
python examples/pitfalls/unexplained_pnl_and_fx_quote.py
```

```{doctest}
>>> live_pnl = 140.0
>>> ledger_pnl = 141.0
>>> unexplained = ledger_pnl - live_pnl
>>> unexplained
1.0
>>> 50.0 * 1.25
62.5
>>> 50.0 * 0.80
40.0
```

(tracking-error)=
## Tracking error

Tracking error is the annualised standard deviation of active returns for \(L-T\), \(L-S\), and \(S-T\) over a stated window:

\[
TE = \sqrt{\text{annualisation\_factor}} \times \operatorname{std}(\text{active returns},\, ddof).
\]

`annualisation_factor` is the number of periods in a year: `252` for daily observations, `12` for monthly, and `1` when the series is already annual. `return_unit` is `decimal` or `percent`. The library does not infer a unit from the magnitude of the values. `ddof=1` is the sample standard deviation. `ddof=0` is the population standard deviation. At least two aligned observations are required. `window` is the number of most recent aligned observations, or the full aligned sample.

`active_returns` is stored in decimal. Summary `tracking_error`, `active_return_mean`, and `active_return_ann` follow the declared `return_unit`. The mean and annualised mean are reported so a constant active drift is visible even when tracking error is near zero.

Return series align by UTC timestamp label. A timezone-naive index is rejected.

Ex-ante tracking error, the information ratio, and multi-period cash-FX balance tracking are follow-up work. This page does not give signatures for those measures.

(tracking-fx-returns)=
## Local versus base-currency returns

`currency_basis` is `local` or `base`. Base-currency returns must already be in the base currency. Local returns translate with explicit start and end FX rates quoted as `base_per_local`:

\[
r_{\text{base}} = (1 + r_{\text{local}}) \times \frac{fx_{\text{end}}}{fx_{\text{start}}} - 1.
\]

A local series is never mixed with a base-currency series.

`on_missing` defaults to `raise`. `propagate` keeps a missing value as NaN.

Every output table carries a `RunRecord` with a caller-supplied UTC timestamp, `as_of`, conventions, annualisation factor, return unit, base currency, tolerance, and input hashes.

(tracking-api)=
## API

```{eval-rst}
.. autosummary::

   quantplex.risk.tracking.book_pnl
   quantplex.risk.tracking.pnl_attribution
   quantplex.risk.tracking.tracking_error
   quantplex.risk.tracking.BookPnlReport
   quantplex.risk.tracking.PnlAttributionReport
   quantplex.risk.tracking.TrackingErrorReport
```
