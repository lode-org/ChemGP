# -- Project information -----------------------------------------------------
project = "ChemGP"
copyright = "2026, Rohit Goswami"
author = "Rohit Goswami"

# -- General configuration ---------------------------------------------------
extensions = [
    "sphinx.ext.intersphinx",
    "sphinx.ext.mathjax",
    "sphinx_sitemap",
    "sphinxcontrib.bibtex",
]

bibtex_bibfiles = ["references.bib"]
bibtex_default_style = "unsrt"

templates_path = ["_templates"]
exclude_patterns = []

intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
}

# -- Options for HTML output -------------------------------------------------
html_theme = "shibuya"
html_static_path = ["_static"]

html_context = {
    "source_type": "github",
    "source_user": "lode-org",
    "source_repo": "ChemGP",
    "source_version": "main",
    "source_docs_path": "/docs/orgmode/",
}

html_theme_options = {
    "github_url": "https://github.com/lode-org/ChemGP",
    "accent_color": "teal",
    "show_ai_links": False,
    "dark_code": True,
    "globaltoc_expand_depth": 1,
    "nav_links": [
        {
            "title": "Ecosystem",
            "children": [
                {
                    "title": "rgpycrumbs",
                    "url": "https://rgpycrumbs.rgoswami.me",
                    "summary": "Analytical and visualization suite for chemical physics",
                    "external": True,
                },
                {
                    "title": "eOn",
                    "url": "https://eondocs.org",
                    "summary": "Long-timescale molecular dynamics engine",
                    "external": True,
                },
                {
                    "title": "rgpot",
                    "url": "https://rgpot.rgoswami.me/",
                    "summary": "RPC potential evaluation for GP-accelerated optimization",
                    "external": True,
                },
            ],
        },
        {
            "title": "crates.io",
            "url": "https://crates.io/crates/chemgp-core",
            "external": True,
        },
    ],
}

html_sidebars = {
    "**": [
        "sidebars/localtoc.html",
        "sidebars/repo-stats.html",
        "sidebars/edit-this-page.html",
    ],
}

html_baseurl = "https://chemgp.rgoswami.me/"
sitemap_url_scheme = "{link}"
html_extra_path = ["robots.txt", "llms.txt", "llms-full.txt"]


def org_source(app, pagename, templatename, context, doctree):
    """The editable chapters live in the Org tree."""
    if doctree is not None and context.get("page_source_suffix"):
        context["page_source_suffix"] = ".org"


def setup(app):
    app.connect("html-page-context", org_source)
