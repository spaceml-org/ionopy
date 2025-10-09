# docs/conf.py
import os, sys
sys.path.insert(0, os.path.abspath('..'))

project = "ionopy"
author = "Giacomo Acciarini"
extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.napoleon",
    "sphinx.ext.viewcode",
    "sphinx.ext.mathjax",
    "myst_parser",
    "nbsphinx",
]
autosummary_generate = True
autodoc_member_order = "bysource"
napoleon_google_docstring = True
napoleon_numpy_docstring = True
templates_path = ["_templates"]
exclude_patterns = ["_build", "Thumbs.db", ".DS_Store", "**/.ipynb_checkpoints"]
html_static_path = ["_static"]
html_theme = "sphinx_rtd_theme"
myst_enable_extensions = ["colon_fence", "deflist", "linkify"]
nbsphinx_allow_errors = False
