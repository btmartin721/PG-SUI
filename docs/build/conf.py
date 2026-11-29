"""Build the PG-SUI release guides and Python API reference."""

import os
import sys
from pathlib import Path

SOURCE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SOURCE_DIR.parents[1]))
sys.path.insert(0, str(SOURCE_DIR / "_ext"))

project = "PG-SUI"
author = "Bradley T. Martin and Tyler K. Chafin"
copyright = "2021–2026, Bradley T. Martin and Tyler K. Chafin"

# These guides document the published API, including on post-release docs commits.
version = "1.8.7"
release = f"v{version}"

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",
    "sphinx.ext.intersphinx",
    "sphinx.ext.viewcode",
    "config_tables",
]
intersphinx_mapping = {"sklearn": ("https://scikit-learn.org/stable/", None)}
language = "en"
exclude_patterns = ["_build", ".DS_Store", "Thumbs.db"]
autodoc_member_order = "bysource"
autodoc_typehints = "signature"
napoleon_include_init_with_doc = True
napoleon_use_ivar = True

html_theme = "sphinx_rtd_theme"
html_theme_options = {"collapse_navigation": True, "titles_only": True}
html_title = f"PG-SUI {release} documentation"
html_static_path = ["_static"]
html_css_files = ["custom.css"]
html_context = {
    "display_github": True,
    "github_user": "btmartin721",
    "github_repo": "PG-SUI",
    "github_version": os.environ.get("READTHEDOCS_GIT_IDENTIFIER", "master"),
    "conf_py_path": "/docs/build/",
}
