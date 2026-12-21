(exposure)=
# Exposure and ETF look-through

```python
import quantplex as qpx
```

(exposure-status)=
## Status

`quantplex.risk.exposure` reports gross, net, and beta exposure, and looks through ETF holdings to security level. Importing that subpackage requires the `risk` extra. `import quantplex` and `import quantplex.risk` stay dependency-free.

The functions report. They do not choose holdings, construct a hedge, or emit orders.

Local amounts translate through caller-supplied FX rates into an explicit base currency. A missing rate is never treated as 1:1. Same-currency amounts translate at `1.0`.

`on_missing` defaults to `raise`. That policy fails on a missing FX rate, a missing beta, missing ETF holdings, an unmapped constituent, or constituent weights that do not sum to 1. The documented `residual` mode reports those gaps as residual or unmapped rows, with a configurable NAV-relative tolerance and a reconciliation report.

Portfolio `as_of` and ETF constituent `as_of` use the same strict typing as the schema: a calendar date or a timezone-aware timestamp. Mixing those kinds raises. A configurable staleness tolerance then warns or raises.

Leveraged and inverse ETFs do not look through linearly. Flagged ETFs without a factor are rejected. Unflagged ETFs default to 1x. The caller supplies an explicit leverage factor such as `2.0`, `-1.0`, or `-3.0` for a flagged fund.

NAV look-through allocates each ETF market value by constituent weight and combines that allocation with any direct holding of the same name. The ETF row is not kept beside its constituents. `weight` is the NAV allocation divided by NAV. Economic `exposure` multiplies the NAV allocation by the leverage factor, and `exposure_weight` is that exposure divided by NAV. Residual sleeves, including cash and weight gaps, use the same leverage factor as the fund. Under `raise`, looked-through market value reconciles to NAV within a documented scale-relative tolerance of `1e-9 * max(1.0, abs(nav))`. Constituent weights may differ from 1 by the documented `weight_sum_tolerance`, default `1e-6`. Under `residual`, residual rows stay visible and the gap stays within the declared tolerance.

A constituent snapshot dated after the positions snapshot is lookahead and is rejected. Staleness applies only to older snapshots. Nested ETF constituents are not expanded: `raise` fails, and `residual` reports `nested_etf` rows. A self-holding or multi-ETF cycle always raises. Declared `residual_identifiers` are expected residual rows in both modes.

Every output table carries a `RunRecord` with a caller-supplied UTC timestamp, the table hash, input hashes, versions, and parameters.

(lookthrough-double-counting)=
## Pitfall: double counting through look-through

A book holds 400 of a name and 600 of an ETF that is half that name. The direct weight of the name is 40 percent of NAV 1000. After look-through the same name is 700, which is 70 percent of NAV. Adding the ETF market value on top of its constituents double-counts NAV: 400 + 600 + 300 + 300 = 1600. The figures on this page come from `examples/pitfalls/lookthrough_double_counting.py`. The test suite runs that script.

`quantplex.risk.exposure.look_through` replaces the ETF with its constituents, adds the overlapping name to the direct holding, and reconciles to NAV 1000. The looked-through name market value is 700.

(lookthrough-double-counting-reproduce)=
### Reproduce

```bash
python examples/pitfalls/lookthrough_double_counting.py
```

```{doctest}
>>> direct = 400.0
>>> etf = 600.0
>>> nav = direct + etf
>>> naive_weight = direct / nav
>>> true_weight = (direct + etf * 0.5) / nav
>>> round(naive_weight, 1)
0.4
>>> round(true_weight, 1)
0.7
>>> direct + etf + etf * 0.5 + etf * 0.5
1600.0
>>> nav
1000.0
```

(exposure-planned)=
## Planned for 0.2.0

:::{admonition} Planned for 0.2.0
:class: attention

Nested look-through through an ETF that itself holds another ETF is planned as a later monitoring step. This page does not give a signature. Exposure measurement does not choose holdings and does not construct a hedge.
:::

(exposure-api)=
## API

```{eval-rst}
.. autosummary::

   quantplex.risk.exposure.gross_net_exposure
   quantplex.risk.exposure.beta_exposure
   quantplex.risk.exposure.look_through
   quantplex.risk.exposure.GrossNetReport
   quantplex.risk.exposure.BetaReport
   quantplex.risk.exposure.LookThroughReport
```
