.. _api:

API reference
=============

.. code-block:: python

   import quantplex as qpx

This page lists the public names of the installed package. Sphinx writes the
generated module page to ``api/_generated/`` when the docs are built.
``quantplex.risk`` is a namespace. Its framework subpackages are lazy. The
generated module page lists them when the docs are built with the ``risk``
extra installed. ``quantplex.risk.schema`` documents the table contracts.
``quantplex.risk.stress`` documents ex-ante VaR, expected shortfall, and VaR backtests.
This release has no book-core calculation functions.

.. autosummary::
   :toctree: _generated
   :recursive:

   quantplex

Schema contracts exported by ``quantplex.risk.schema``:

.. autosummary::

   quantplex.risk.schema.TableSpec
   quantplex.risk.schema.ColumnSpec
   quantplex.risk.schema.Unit
   quantplex.risk.schema.POSITIONS_SPEC
   quantplex.risk.schema.CONSTITUENTS_SPEC
   quantplex.risk.schema.Positions
   quantplex.risk.schema.Constituents
   quantplex.risk.schema.RunRecord
   quantplex.risk.schema.Identifier
   quantplex.risk.schema.IdentifierKind
   quantplex.risk.schema.SchemaError
   quantplex.risk.schema.validate_identifier
   quantplex.risk.schema.verify_run_record
   quantplex.risk.schema.hash_table
   quantplex.risk.schema.normalize_as_of
   quantplex.risk.schema.require_utc_timestamp
   quantplex.risk.schema.series_from_list
   quantplex.risk.schema.list_from_series
   quantplex.risk.schema.column_sum
   quantplex.risk.schema.check_on_missing

Filtered historical simulation exported by ``quantplex.risk.stress``:

.. autosummary::

   quantplex.risk.stress.value_at_risk
   quantplex.risk.stress.expected_shortfall
   quantplex.risk.stress.volatility_forecast
   quantplex.risk.stress.StressReport
   quantplex.risk.stress.VolatilityForecast
   quantplex.risk.stress.LOSS_SIGN_CONVENTION
   quantplex.risk.stress.var_backtest
   quantplex.risk.stress.kupiec_pof
   quantplex.risk.stress.christoffersen
   quantplex.risk.stress.basel_traffic_light
   quantplex.risk.stress.binomial_traffic_light
   quantplex.risk.stress.BacktestReport
   quantplex.risk.stress.TrafficLightReport

The clustering pitfall figures are 0.769138, 0.380484, 23.487554, 0.000001, and 24.256692.

The version constant is :ref:`quantplex-version`.
