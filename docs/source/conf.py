import base64
import hashlib
import html as _html
import re
from pathlib import Path
from urllib.parse import unquote, urljoin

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
exclude_patterns = [".well-known"]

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
sitemap_excludes = ["search.html", "genindex.html", "py-modindex.html"]
html_extra_path = ["robots.txt", "_headers"]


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


def _manual_preview(app, pagename, templatename, context, doctree):
    """Supply a description and cover to Shibuya before it renders each page."""
    import html
    import re

    meta = dict(context.get("meta") or {})
    if not meta.get("cover") and not meta.get("image"):
        meta["cover"] = html_baseurl + "_static/preview.png"
    if pagename == "index":
        meta["description"] = "Locate a minimum or saddle point and trace a path between molecular structures with Gaussian process models in ChemGP."
    elif not meta.get("description"):
        title = context.get("title") or pagename.rsplit("/", 1)[-1]
        title = html.unescape(re.sub("<[^>]*>", "", title))
        meta["description"] = f"{title} in the {project} manual."
        if doctree is not None:
            for para in doctree.findall(nodes.paragraph):
                text = " ".join(para.astext().split())
                if len(text) >= 45:
                    if len(text) > 160:
                        text = text[:157].rsplit(" ", 1)[0] + "..."
                    meta["description"] = text
                    break
    context["meta"] = meta


def _publish_well_known(app, exception):
    """Copy .well-known discovery assets and .nojekyll into the HTML output."""
    if exception is not None or app.builder.name not in ("html", "dirhtml"):
        return
    import shutil

    src_dir = Path(app.confdir) / ".well-known"
    out_dir = Path(app.outdir)
    if src_dir.is_dir():
        shutil.copytree(src_dir, out_dir / ".well-known", dirs_exist_ok=True)
    (out_dir / ".nojekyll").touch()


_SCRIPT_TAG_RE = re.compile(r"<script\b([^>]*)>(.*?)</script>", re.IGNORECASE | re.DOTALL)
_SCRIPT_ATTR_RE = re.compile(
    r"""([a-zA-Z_:][-a-zA-Z0-9_:.]*)(?:\s*=\s*(?:"([^"]*)"|'([^']*)'|([^\s"'=<>`]+)))?"""
)
_EXECUTABLE_SCRIPT_TYPES = frozenset(
    {
        "",
        "text/javascript",
        "application/javascript",
        "text/ecmascript",
        "application/ecmascript",
        "module",
    }
)
_FINGERPRINTED_ASSET_RE = re.compile(r"\.[0-9a-f]{8,}\.(?:css|js)$", re.IGNORECASE)
_CSP_HEADER_RE = re.compile(
    r"^([ \t]*Content-Security-Policy:[ \t]*)(.+)$", re.IGNORECASE | re.MULTILINE
)


def _parse_script_attrs(attr_text):
    attrs = {}
    for m in _SCRIPT_ATTR_RE.finditer(attr_text):
        key = m.group(1).lower()
        val = (
            m.group(2)
            if m.group(2) is not None
            else (m.group(3) if m.group(3) is not None else (m.group(4) or ""))
        )
        attrs[key] = _html.unescape(val)
    return attrs


def _harden_scripts_and_headers(app, exception):
    if exception is not None or app.builder.name not in ("html", "dirhtml"):
        return
    root = Path(app.outdir).resolve()
    sri_cache = {}
    inline_hashes = set()
    for page in sorted(root.rglob("*.html")):
        rel = page.relative_to(root)
        if rel.parts and rel.parts[0] in ("_static", "_sources"):
            continue
        original = page.read_text(encoding="utf-8")
        page_dir = page.parent.resolve()

        def replace(match, _page_dir=page_dir):
            attrs_text, body = match.group(1), match.group(2)
            attrs = _parse_script_attrs(attrs_text)
            if "src" not in attrs:
                stype = attrs.get("type", "").split(";", 1)[0].strip().lower()
                if stype in _EXECUTABLE_SCRIPT_TYPES and body:
                    digest = base64.b64encode(
                        hashlib.sha256(body.encode("utf-8")).digest()
                    ).decode("ascii")
                    inline_hashes.add(f"'sha256-{digest}'")
                return match.group(0)
            src = attrs.get("src", "").strip()
            if not src or src.startswith(
                ("http://", "https://", "//", "data:", "blob:")
            ):
                return match.group(0)
            clean_src = unquote(src.split("?", 1)[0].split("#", 1)[0])
            if not clean_src:
                return match.group(0)
            target = (
                root / clean_src.lstrip("/")
                if clean_src.startswith("/")
                else _page_dir / clean_src
            )
            try:
                resolved = target.resolve()
            except OSError:
                return match.group(0)
            if not resolved.is_relative_to(root) or not resolved.is_file():
                return match.group(0)
            integrity = sri_cache.get(resolved)
            if integrity is None:
                integrity = "sha384-" + base64.b64encode(
                    hashlib.sha384(resolved.read_bytes()).digest()
                ).decode("ascii")
                sri_cache[resolved] = integrity
            if "integrity" in attrs:
                if attrs["integrity"] == integrity:
                    return match.group(0)
                updated_attrs = re.sub(
                    r"""\bintegrity\s*=\s*(?:"[^"]*"|'[^']*'|[^\s"'=<>`]+)""",
                    f'integrity="{integrity}"',
                    attrs_text,
                    count=1,
                    flags=re.IGNORECASE,
                )
                return f"<script{updated_attrs}>{body}</script>"
            return f'<script{attrs_text} integrity="{integrity}">{body}</script>'

        updated = _SCRIPT_TAG_RE.sub(replace, original)
        if updated != original:
            page.write_text(updated, encoding="utf-8")

    headers_path = root / "_headers"
    if not headers_path.is_file():
        return
    sorted_hashes = sorted(inline_hashes)

    def rewrite_policy(match):
        prefix, policy = match.group(1), match.group(2)
        out_directives = []
        for directive in (d.strip() for d in policy.split(";") if d.strip()):
            parts = directive.split()
            if parts and parts[0].lower() == "script-src":
                filtered = [
                    tok for tok in parts[1:] if tok.lower() != "'unsafe-inline'"
                ]
                new_tokens = []
                inserted = False
                for tok in filtered:
                    new_tokens.append(tok)
                    if not inserted and tok.lower() == "'self'":
                        for h in sorted_hashes:
                            if h not in filtered:
                                new_tokens.append(h)
                        inserted = True
                if not inserted:
                    for h in sorted_hashes:
                        if h not in new_tokens:
                            new_tokens.append(h)
                out_directives.append("script-src " + " ".join(new_tokens))
            else:
                out_directives.append(directive)
        return prefix + "; ".join(out_directives)

    text = headers_path.read_text(encoding="utf-8")
    rewritten = _CSP_HEADER_RE.sub(rewrite_policy, text)
    existing_headings = {
        line.strip()
        for line in rewritten.splitlines()
        if line and not line[0].isspace()
    }
    static_dir = root / "_static"
    additions = []
    if static_dir.is_dir():
        for asset in sorted(static_dir.rglob("*")):
            if asset.is_file() and _FINGERPRINTED_ASSET_RE.search(asset.name):
                rel_path = "/" + asset.relative_to(root).as_posix()
                if rel_path not in existing_headings:
                    additions.append(
                        f"{rel_path}\n"
                        "  ! Cache-Control\n"
                        "  Cache-Control: public, max-age=31536000, immutable"
                    )
    if additions:
        rewritten = rewritten.rstrip("\n") + "\n\n" + "\n\n".join(additions) + "\n"
    if rewritten != text:
        headers_path.write_text(rewritten, encoding="utf-8")


def setup(app):
    app.connect("html-page-context", _manual_preview, priority=620)
    app.connect("html-page-context", org_source)
    app.connect("build-finished", export_manual)
    app.connect("build-finished", _publish_well_known)
    app.connect("build-finished", _harden_scripts_and_headers, priority=950)
