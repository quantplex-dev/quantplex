(risk-adjusted-performance)=
# Risk-adjusted performance

```python
import quantplex as qpx
```

(risk-adjusted-performance-status)=
## Status

quantplex 0.0.2 does not compute a Sharpe ratio or any other risk-adjusted statistic. `import quantplex as qpx` exposes `qpx.__version__`. `qpx.risk` is a namespace and does not compute a Sharpe ratio.

(risk-adjusted-performance-planned)=
## Planned for 0.1.0

:::{admonition} Planned for 0.1.0
:class: attention

A Sharpe ratio is planned, and so is a downside deviation. An annual risk-free rate and the number of periods in a year are planned to be keyword-only arguments with no default ({ref}`conventions-keyword`). A price that is zero, negative, or not finite is planned to be rejected with `ValueError` before a return is computed ({ref}`conventions-prices`). There is no function to call in this release, and this page does not show a signature.
:::

(sharpe-missing-data)=
## Pitfall: a missing price changes the Sharpe ratio

A gap in a price series is easy to turn into a return of −100%, an infinite return, or a silently shorter sample. The ratio then moves, and pandas does not raise. The figures on this page are pandas and NumPy results from `examples/pitfalls/sharpe_missing_data.py`. The test suite runs that script. They are not results from QuantPlex.

(sharpe-missing-data-series)=
### The series

The script builds 252 business days starting on 2024-01-01. Each price is `100` times the cumulative product of `1 + ε`, where `ε` is drawn from a normal distribution with mean `0.0005` and standard deviation `0.01`, using NumPy's Generator seeded with `0`. Position 100 of that series, the business day 2024-05-20, is then set to NaN.

The naive ratio is

```text
mean(r − 0.04 / 252) / std(r − 0.04 / 252, ddof=1) × sqrt(252)
```

applied to simple percentage changes. `0.04` is an annual rate used inside the example. It is not a default of this package. pandas {py:meth}`Series.std <pandas.Series.std>` uses the sample divisor. The same arithmetic written out in pure Python, which the script also runs, matches pandas on the complete series.

Measured with NumPy 2.5.5 and pandas 3.1.2.

(sharpe-missing-data-naive)=
### Naive result

On the complete series the clean Sharpe ratio is 0.443, from 251 returns.

{py:meth}`Series.fillna(0) <pandas.Series.fillna>` on the prices and then {py:meth}`Series.pct_change <pandas.Series.pct_change>` makes the minimum return −1.0 and produces a positive infinity on the following day. The Sharpe ratio of that series is NaN. After the infinite return is dropped, the ratio falls to −0.936. The pure-Python formula is NaN as well while the infinity remains.

Putting one NaN into the return series, pandas still returns 0.381 and uses 250 of the 251 returns, because `mean` and `std` skip NaN. NumPy's {py:func}`numpy.mean` of the same values is NaN. The pure-Python formula is NaN too.

`pct_change(..., fill_method=None)` on the price series with that one missing price yields three NaN returns: the leading return, the missing day, and the day after. pandas 2.2 still forward-fills by default, which leaves only the leading NaN; the script passes `fill_method=None` so 2.2.2 and 3.x agree.

Filling the NaN return with 0 gives a Sharpe ratio of 0.379. Forward-filling the price gives a gap return of exactly 0.0 and a Sharpe ratio of 0.442.

{py:meth}`Series.std <pandas.Series.std>` and {py:func}`numpy.std` disagree on the finite returns. They agree when NumPy is called with ``ddof=1``.

(sharpe-missing-data-cause)=
### Why

`fillna(0)` stores a missing price as zero. The next percentage change is a total loss, and the change after that is unbounded, so the mean and the deviation are not usable and the ratio is NaN. Dropping only the infinity leaves the fabricated −100% day in the sample, and the finite ratio is not the ratio of the prices that were observed.

Skipping NaN, which is the pandas default, shortens the sample and still scales the result as though every period were present. Filling the hole with 0, or carrying the previous price forward, invents a day whose return is 0.

(sharpe-missing-data-planned)=
### What QuantPlex does

Nothing yet. 0.0.2 has no Sharpe function, and the example does not import one. The plan, which is not code in this release, is the rule in {ref}`conventions-prices`: reject the bad price with `ValueError` in the first function that receives it, rather than filling or skipping it and then quoting a ratio.

(sharpe-missing-data-reproduce)=
### Reproduce

The three-price doctest below shows the −100% and the infinity. The Sharpe figures above come from the 252-day script, which asserts each of them.

```bash
python examples/pitfalls/sharpe_missing_data.py
```

```{doctest}
>>> import quantplex as qpx
>>> import numpy as np
>>> import pandas as pd
>>> prices = pd.Series([100.0, float("nan"), 110.0])
>>> moved = prices.fillna(0).pct_change(fill_method=None)
>>> float(moved.min()) == -1.0
True
>>> bool(np.isposinf(moved).any())
True
```

(risk-adjusted-performance-api)=
## API

No risk-adjusted function is implemented. The generated reference for the package that is installed today:

```{eval-rst}
.. autosummary::

   quantplex
   quantplex.__version__
```

{ref}`api-quantplex` is the module page. No risk-adjusted function is a public name in this release.
