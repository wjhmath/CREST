project = "CREST"
author = "CREST Authors"
release = "1.0.0"

extensions = [
    "myst_parser",
    "nbsphinx",
]

myst_enable_extensions = ["colon_fence", "deflist"]
nbsphinx_execute = "never"
html_theme = "sphinx_rtd_theme"
html_static_path = ["_static"]
html_context = {
    "display_github": True,
    "github_user": "wjhmath",
    "github_repo": "CREST",
    "github_version": "main",
    "conf_py_path": "/docs/",
}
source_suffix = {
    ".rst": "restructuredtext",
    ".md": "markdown",
}
