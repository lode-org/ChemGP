from pathlib import Path
from urllib.parse import urljoin

from docutils import nodes

# -- Project information -----------------------------------------------------
project = "ChemGP"
copyright = "2026, Rohit Goswami"
author = "Rohit Goswami"

# -- General configuration ---------------------------------------------------
extensions = [
    "sphinx.ext.mathjax",
    "sphinx_sitemap",
    "sphinxcontrib.bibtex",
]

bibtex_bibfiles = ["references.bib"]
bibtex_default_style = "unsrt"

templates_path = ["_templates"]
exclude_patterns = []

# -- Options for HTML output -------------------------------------------------
html_theme = "shibuya"
html_static_path = []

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
            "title": "Rust API",
            "url": "rustdoc/chemgp_core/index.html",
            "resource": True,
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
html_extra_path = ["robots.txt"]


def org_source(app, pagename, templatename, context, doctree):
    """The editable chapters live in the Org tree."""
    if doctree is not None and context.get("page_source_suffix"):
        context["page_source_suffix"] = ".org"


def plain_chapter(node):
    """Keep tables, code and displayed equations legible in the text export."""
    if isinstance(node, nodes.table):
        return "\n".join(
            " | ".join(cell.astext() for cell in row.children)
            for row in node.findall(nodes.row)
        )
    if isinstance(node, nodes.literal_block):
        return f"```\n{node.astext()}\n```"
    if isinstance(node, nodes.math_block):
        return f"\\[\n{node.astext()}\n\\]"
    if isinstance(node, nodes.section):
        return "\n\n".join(filter(None, map(plain_chapter, node.children)))
    if isinstance(node, nodes.image):
        return node.get("alt", "")
    if isinstance(node, (nodes.comment, nodes.target)):
        return ""
    return node.astext().strip()


def export_manual(app, exception):
    """Derive the index and complete text from the same chapters as the HTML."""
    if exception is not None or app.builder.name != "html":
        return

    base = app.config.html_baseurl
    root = app.config.root_doc
    pages = []
    relations = app.env.collect_relations()
    current = root
    while current is not None:
        tree = app.env.get_doctree(current)
        sections = [plain_chapter(node) for node in tree.children]
        pages.append(
            {
                "title": app.env.titles[current].astext(),
                "url": urljoin(base, app.builder.get_target_uri(current)),
                "text": "\n\n".join(filter(None, sections)),
            }
        )
        current = relations[current][2]

    for filename in ("llms.txt", "llms-full.txt"):
        template = (Path(app.srcdir) / filename).read_text(encoding="utf-8")
        text = app.builder.templates.render_string(
            template, {"base": base, "pages": pages, "project": app.config.project}
        )
        (Path(app.outdir) / filename).write_text(text.rstrip() + "\n", encoding="utf-8")


def setup(app):
    app.connect("html-page-context", org_source)
    app.connect("build-finished", export_manual)
