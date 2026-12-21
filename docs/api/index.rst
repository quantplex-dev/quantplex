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
``quantplex.risk.derivatives`` documents European prices, Greeks,
implied volatility, spot-by-vol revaluation, SVI surface diagnostics,
expiry ladders, and rates/FX sensitivities.
``quantplex.dates.year_fraction`` documents the day-count year fraction.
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

European option measurement exported by ``quantplex.risk.derivatives``:

.. autosummary::

   quantplex.risk.derivatives.european_price
   quantplex.risk.derivatives.european_greeks
   quantplex.risk.derivatives.implied_volatility
   quantplex.risk.derivatives.bump_and_reprice_greeks
   quantplex.risk.derivatives.price_option_contracts
   quantplex.risk.derivatives.greeks_option_contracts
   quantplex.risk.derivatives.implied_volatility_option_contracts
   quantplex.risk.derivatives.revaluation_grid
   quantplex.risk.derivatives.revaluation_grid_option_contracts
   quantplex.risk.derivatives.validate_svi_slice
   quantplex.risk.derivatives.validate_svi_surface
   quantplex.risk.derivatives.calibrate_svi
   quantplex.risk.derivatives.expiry_ladder
   quantplex.risk.derivatives.pin_risk_diagnostics
   quantplex.risk.derivatives.gamma_profile
   quantplex.risk.derivatives.YieldCurve
   quantplex.risk.derivatives.present_value_cashflows
   quantplex.risk.derivatives.parallel_dv01
   quantplex.risk.derivatives.key_rate_dv01
   quantplex.risk.derivatives.option_rate_dv01
   quantplex.risk.derivatives.fx_delta

Day-count year fractions exported by ``quantplex.dates``:

.. autosummary::

   quantplex.dates.year_fraction

The version constant is :ref:`quantplex-version`.
