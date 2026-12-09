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
source_suffix = {
    ".rst": "restructuredtext",
    ".md": "markdown",
}
