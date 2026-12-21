"""Sphinx configuration for the QuantPlex documentation."""

from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path

DOCS = Path(__file__).resolve().parent
ROOT = DOCS.parent
sys.path.insert(0, str(ROOT / "src"))

import quantplex as qpx

project = "QuantPlex"
author = "Maurizio Attisani"
copyright = "2026, Maurizio Attisani"
release = qpx.__version__
version = release

# Site slot (dev, latest, or a release), independent of the package version.
docs_version = os.environ.get("DOCS_VERSION", "dev")

extensions = [
    "myst_parser",
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.napoleon",
    "sphinx.ext.intersphinx",
    "sphinx.ext.viewcode",
    "sphinx.ext.doctest",
]

autosummary_generate = True
autosummary_imported_members = False

napoleon_google_docstring = True
napoleon_numpy_docstring = True

myst_enable_extensions = ["colon_fence"]

templates_path = ["_templates"]
exclude_patterns = ["_build", "Thumbs.db", ".DS_Store"]
source_suffix = {
    ".rst": "restructuredtext",
    ".md": "markdown",
}
root_doc = "index"

html_theme = "pydata_sphinx_theme"
html_static_path = ["_static"]
html_title = "QuantPlex"
html_theme_options = {
    "switcher": {
        "json_url": "https://docs.quantplex.org/switcher.json",
        "version_match": docs_version,
    },
    # The public file is not served until the owner enables Pages.
    # Fetching it during the build would fail ``sphinx-build -W``.
    "check_switcher": False,
    # The theme's banner allows a single preferred version key. ``latest``
    # and a numbered release are the same docs under two keys, so the banner
    # would call the numbered release outdated. The switcher still lists both.
    "show_version_warning_banner": False,
    "navbar_end": ["version-switcher", "theme-switcher", "navbar-icon-links"],
    "icon_links": [
        {
            "name": "GitHub",
            "url": "https://github.com/quantplex-dev/quantplex",
            "icon": "fa-brands fa-github",
        },
    ],
    "use_edit_page_button": False,
    "navigation_with_keys": False,
}

intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "numpy": ("https://numpy.org/doc/stable", None),
    "pandas": ("https://pandas.pydata.org/docs", None),
}
intersphinx_timeout = 20

doctest_global_setup = """\
import quantplex as qpx
import numpy as np
import pandas as pd

# Autosummary imports quantplex.risk before doctests run, which binds the
# lazy namespace onto the package. Drop it so a doctest sees a fresh import.
qpx.__dict__.pop("risk", None)
qpx.__dict__.pop("dates", None)
"""

_switcher = json.loads((DOCS / "_static" / "switcher.json").read_text(encoding="utf-8"))
_versions = {entry["version"] for entry in _switcher}
if not {"dev", "latest"} <= _versions:
    raise RuntimeError("docs/_static/switcher.json must list dev and latest")
if not any(re.fullmatch(r"\d+\.\d+\.\d+", entry["version"]) for entry in _switcher):
    raise RuntimeError("docs/_static/switcher.json must list a release version")
if any("url" not in entry or "version" not in entry or "name" not in entry for entry in _switcher):
    raise RuntimeError("switcher.json entries need name, version, and url")
