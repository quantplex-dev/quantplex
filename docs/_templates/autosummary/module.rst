.. _api-{{ fullname | replace(".", "-") }}:

{{ fullname | escape | underline }}

.. currentmodule:: {{ fullname }}

.. automodule:: {{ fullname }}
   :no-members:

{% for item in functions %}
.. _api-{{ fullname | replace(".", "-") }}-{{ item | replace("_", "-") }}:

{{ item }}
{{ "-" * item|length }}

.. autofunction:: {{ item }}

{% endfor %}
{% for item in classes %}
.. _api-{{ fullname | replace(".", "-") }}-{{ item | replace("_", "-") }}:

{{ item }}
{{ "-" * item|length }}

.. autoclass:: {{ item }}
   :members:
   :undoc-members:

{% endfor %}
{% for item in exceptions %}
.. _api-{{ fullname | replace(".", "-") }}-{{ item | replace("_", "-") }}:

{{ item }}
{{ "-" * item|length }}

.. autoexception:: {{ item }}

{% endfor %}
{% if modules %}
.. rubric:: Subpackages

.. autosummary::
   :toctree:
   :recursive:
{% for item in modules|unique %}
   {{ item }}
{%- endfor %}
{% endif %}
{% if fullname == "quantplex" %}
.. _quantplex-version:

__version__
-----------

.. autodata:: quantplex.__version__
{% endif %}
