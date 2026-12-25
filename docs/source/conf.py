"""Settings of the manual. CITATION.cff and meerkat.toml give the rest."""

extensions = ["sphinxcontrib.bibtex", "meerkat.sphinx_site"]

bibtex_default_style = "unsrt"

meerkat_api_pages = {"rustdoc": "target/rust-api/doc"}

meerkat_nav_links = [
    {
        "title": "Rust API",
        "url": "rustdoc/chemgp_core/index.html",
        "resource": True,
    },
]
