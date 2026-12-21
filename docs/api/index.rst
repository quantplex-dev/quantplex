.. _api:

API reference
=============

.. code-block:: python

   import quantplex as qpx

This page lists the public names of the installed package. Sphinx writes the
generated module page to ``api/_generated/`` when the docs are built.
``quantplex.risk`` is a namespace. Its framework subpackages are lazy. The
generated module page lists them when the docs are built with the ``risk``
extra installed. ``quantplex.risk.schema`` documents the table contracts, including the
factor-model bundle. ``quantplex.risk.adapters`` documents the Phase 1
adapter protocols and the flat-file adapter. ``quantplex.risk.policy``
documents declarative YAML limits. ``quantplex.risk.exposure`` documents
gross, net, and beta exposure and ETF look-through.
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
   quantplex.risk.schema.FactorModelBundle
   quantplex.risk.schema.FactorRiskReport
   quantplex.risk.adapters.FlatFileAdapter
   quantplex.risk.adapters.PositionsAdapter
   quantplex.risk.adapters.FactorModelAdapter
   quantplex.risk.policy.Policy
   quantplex.risk.policy.load_policy
   quantplex.risk.policy.load_policy_yaml
   quantplex.risk.policy.diff_policies
   quantplex.risk.schema.policy_checksum
   quantplex.risk.exposure.gross_net_exposure
   quantplex.risk.exposure.beta_exposure
   quantplex.risk.exposure.look_through
   quantplex.risk.exposure.GrossNetReport
   quantplex.risk.exposure.BetaReport
   quantplex.risk.exposure.LookThroughReport

The version constant is :ref:`quantplex-version`.
