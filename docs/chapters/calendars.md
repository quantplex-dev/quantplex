(calendars)=
# Calendars

```python
import quantplex as qpx
```

(calendars-status)=
## Status

`quantplex.dates.year_fraction` returns a year fraction for an explicit `day_count`. `calendar` is keyword-only. Pass `calendar=None` when the day count does not use a calendar. The library never reads the clock.

(calendars-planned)=
## Planned for 0.1.0

:::{admonition} Planned for 0.1.0
:class: attention

Reporting gaps, duplicated dates, and weekend dates in a list of trading days is planned. This page does not give a signature for those planned functions.
:::

(calendars-api)=
## API

```{eval-rst}
.. autosummary::

   quantplex.dates.year_fraction
```

The generated reference lists `quantplex.dates.year_fraction`.
