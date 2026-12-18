.. _api:

API reference
=============

.. code-block:: python

   import quantplex as qpx

This page lists the public names of the installed package. Sphinx writes the
generated module page to ``api/_generated/`` when the docs are built.
``quantplex.risk`` is a namespace. Its framework subpackages are lazy. The
generated module page lists them when the docs are built with the ``risk``
extra installed. This release has no calculation functions, so the generated
pages have no signatures.

.. autosummary::
   :toctree: _generated
   :recursive:

   quantplex

The version constant is :ref:`quantplex-version`.
