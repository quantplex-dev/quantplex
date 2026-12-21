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
   quantplex.risk.schema.Positions
   quantplex.risk.schema.Constituents
   quantplex.risk.schema.RunRecord
   quantplex.risk.schema.Identifier
   quantplex.risk.schema.validate_identifier
   quantplex.risk.schema.verify_run_record

The version constant is :ref:`quantplex-version`.
