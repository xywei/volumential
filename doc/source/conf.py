"""Sphinx build configuration for the Volumential documentation.

Build with::

    sphinx-build -W --keep-going -b html doc/source doc/build/html

``volumential`` must be importable, so build inside an environment created as
described in ``DEVELOPMENT.md``.
"""

import html
import json
import posixpath
import re
import sys
from datetime import UTC, datetime
from pathlib import Path

from sphinx.ext import intersphinx


# Make an uninstalled source checkout importable, so that the build works from
# a plain clone as well as from an installed environment.  This has to run
# before ``volumential`` is imported, hence the import below the statement.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from volumential.version import VERSION, VERSION_TEXT


# -- Project information --------------------------------------------------

project = "Volumential"
author = "Xiaoyu Wei"
copyright = f"{datetime.now(tz=UTC).year}, {author}"

# The short X.Y version, and the full version including alpha/beta/rc tags.
version = str(VERSION[0])
release = VERSION_TEXT


# -- General configuration ------------------------------------------------

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.coverage",
    "sphinx.ext.githubpages",
    "sphinx.ext.ifconfig",
    "sphinx.ext.intersphinx",
    "sphinx.ext.mathjax",
    "sphinx.ext.napoleon",
    "sphinx.ext.todo",
    "sphinx.ext.viewcode",
    # ``myst_nb`` is a superset of ``myst_parser``: it parses the Markdown
    # pages exactly as ``myst_parser`` did, honours the same ``myst_*``
    # settings, and additionally reads ``.ipynb``.  Upstream asks that only
    # one of the two be loaded, so ``myst_parser`` is not listed here even
    # though it is still what does the Markdown parsing.
    "myst_nb",
    "sphinx_copybutton",
    "sphinx_design",
    "sphinx_sitemap",
    "sphinxext.opengraph",
]

source_suffix = {
    ".rst": "restructuredtext",
    # ``myst-nb`` is the parser ``myst_nb`` registers, and it reads both: the
    # Markdown pages, exactly as ``myst_parser`` did, and the notebooks.
    ".md": "myst-nb",
    ".ipynb": "myst-nb",
}
root_doc = "index"
language = "en"
exclude_patterns = ["**/.ipynb_checkpoints"]
pygments_style = "sphinx"
templates_path = ["_templates"]
todo_include_todos = True

# The build is run with ``-W --keep-going``, so every cross-reference below
# has to resolve.  ``nitpick_ignore`` carries the exceptions.
nitpicky = True

nitpick_ignore = [
    # boxtree no longer documents ``DeviceDataRecord``, so the base class of
    # the interpolation lookups is absent from its inventory.
    ("py:class", "boxtree.tools.DeviceDataRecord"),
    # pytential's inventory omits IdentityMapper and stringified annotations
    # from ``from __future__ import annotations`` resolve bare type names.
    ("py:class", "pytential.symbolic.mappers.IdentityMapper"),
    ("py:class", "GeometryCollection"),
    ("py:class", "ComputePotential"),
    ("py:class", "BoundExpression"),
    ("py:class", "IntG"),
    ("py:class", "PyOpenCLArrayContext"),
    # loopty, mpmath and pyfmmlib publish no objects.inv at all.
    ("py:mod", "loopty"),
    ("py:mod", "mpmath"),
    ("py:mod", "pyfmmlib"),
    # Bare names from ``volumential._runtime.*`` and ``Literal`` type aliases
    # emitted when ``from __future__ import annotations`` keeps annotations
    # stringified on functions whose ``TYPE_CHECKING``-only GPU/BIE imports
    # (such as ``cl`` or ``pyopencl``) are absent at runtime.
    ("py:class", "PrecisionPolicy"),
    ("py:class", "SubtreeStreamConfig"),
    ("py:class", "TraversalPlan"),
    ("py:class", "NativeTraversalMode"),
    ("py:class", "LayerKernelKind"),
    ("py:class", "WindowKind"),
    ("py:class", "List1Mode"),
]

nitpick_ignore_regex = [
    # numpy publishes ``ArrayLike`` as a ``py:data`` type alias, so the
    # annotation has no class target under any of the names autodoc renders
    # it with: the bare alias under Sphinx 8, a private ``numpy._typing``
    # path under Sphinx 9, at a depth that moves with the numpy version.
    ("py:class", r"([\w.]+\.)?ArrayLike"),
    # loopty publishes no Sphinx inventory; ignore its annotation types.
    ("py:class", r"loopty(\.[\w.]+)?"),
    (
        "py:class",
        r"(Schedule|Kernel|Program|Compiled|LaunchPlan|PolymorphicCompiled|Rows)",
    ),
    # Private modules and underscore-prefixed helper classes are excluded from
    # autosummary (both fully qualified and bare stringified PEP-563 forms).
    ("py:class", r"volumential\._runtime\.[\w.]+"),
    ("py:class", r"volumential\.[\w.]*\._[\w.]+"),
    ("py:class", r"_[A-Za-z][\w]*"),
]


# -- MyST (Markdown) ------------------------------------------------------

myst_enable_extensions = [
    "amsmath",
    "colon_fence",
    "deflist",
    "dollarmath",
]
myst_heading_anchors = 3


# -- Notebooks (myst-nb) --------------------------------------------------

# Never execute a notebook during a docs build.  Every one of them needs a
# working OpenCL device, which a contributor building the documentation may not
# have, and the two Poisson tutorials run co-refinement studies far past what a
# docs build can afford; the Helmholtz one is a smoke-mode wrapper and would be
# cheap, but a docs build is still not where it belongs.  Pages therefore show
# the prose, the code and whatever outputs the notebook carries in the
# repository -- today, none -- except that staging drops the outputs of a file
# over ``_MAX_STAGED_NOTEBOOK_BYTES``, so an oversized notebook renders without
# them whatever it was committed with.
nb_execution_mode = "off"


# -- autodoc / autosummary ------------------------------------------------

# Generate a stub page per module from ``_templates/autosummary``.
autosummary_generate = True

autodoc_default_options = {
    "members": True,
    "undoc-members": True,
    "show-inheritance": True,
    # Document every object on the page of the module that defines it, rather
    # than duplicating re-exported names from ``__all__``.
    "ignore-module-all": True,
    # Module-level ``logger`` objects are an implementation detail.
    "exclude-members": "logger",
}
autodoc_member_order = "bysource"
# Preserve source-written default values (such as ``dtype=np.float64``) instead
# of formatting them via ``repr()`` into invalid Python syntax like
# ``<class 'numpy.float64'>``, which forces Sphinx's Python signature parser
# onto its naive comma-splitting fallback and breaks ``Callable[..., Any]``.
autodoc_preserve_defaults = True

# Optional backends are not installed in every doc environment; autodoc must
# not fail on them.
autodoc_mock_imports = [
    "gmsh",
    "gmsh_interop",
    "pyfmmlib",
]

napoleon_google_docstring = True
napoleon_numpy_docstring = True


# -- Coverage of the API by the site --------------------------------------

# ``sphinx-build -q -W --keep-going -b coverage`` answers one question: does
# every module, function, class and method of the package reach a page of this
# site?  The ``Documentation`` job of ``.github/workflows/ci.yml`` runs it
# and uploads ``doc/build/coverage/``, so anything that never reaches a page
# becomes visible instead of staying silent.
#
# Two limits are worth stating rather than discovering.  It is deliberately
# *not* a docstring check: ``autodoc_default_options`` sets ``undoc-members``,
# so an object with no docstring still gets an entry and still counts as
# covered.  ``interrogate volumential`` is the docstring half of the same
# question, configured in ``[tool.interrogate]`` of ``pyproject.toml``.  And
# this builder does not see properties: it inspects a class attribute only
# when it is a method or a function, so a ``@property`` that fell off a page
# would not be reported here.  Nothing in this package documents a property
# anywhere but on its class's page, so that gap has no reach today.
# Enumerate the package rather than letting the builder infer the module set
# from the documentation.  Without this it checks only the modules it already
# saw on a page, so a module that fell out of the autosummary tree -- the exact
# regression this report is here to catch -- would simply not be looked at, and
# the total would stay at 100%.  With it, a module in the package but not on a
# page, and a module on a page but not in the package, are both warnings.
coverage_modules = ["volumential"]
coverage_ignore_modules = [
    # Any module with an underscore-prefixed component.  Recursive autosummary
    # omits those, so without this a private implementation module would be a
    # missing-module warning here -- and, under ``-W``, a failed job -- for
    # correctly having no page.
    r"(.*\.)?_.*",
]
# ``coverage_show_missing_items`` names the objects rather than only counting
# them, so ``doc/build/coverage/python.txt`` reads as a list of what to fix.
coverage_show_missing_items = True
coverage_write_headline = True
coverage_statistics_to_report = True
coverage_statistics_to_stdout = True


# -- intersphinx ----------------------------------------------------------

intersphinx_mapping = {
    "arraycontext": ("https://documen.tician.de/arraycontext", None),
    "boxtree": ("https://documen.tician.de/boxtree", None),
    "loopy": ("https://documen.tician.de/loopy", None),
    "matplotlib": ("https://matplotlib.org/stable", None),
    "meshmode": ("https://documen.tician.de/meshmode", None),
    "numpy": ("https://numpy.org/doc/stable", None),
    "pymbolic": ("https://documen.tician.de/pymbolic", None),
    "pyopencl": ("https://documen.tician.de/pyopencl", None),
    "pytential": ("https://documen.tician.de/pytential", None),
    "python": ("https://docs.python.org/3", None),
    "pytools": ("https://documen.tician.de/pytools", None),
    # The official SciPy inventory is occasionally unreachable from CI.
    # Refresh the checked-in objects.inv from this release URL when bumping.
    "scipy": (
        "https://docs.scipy.org/doc/scipy-1.17.0",
        "../inventories/scipy-1.17.0.inv",
    ),
    "sumpy": ("https://documen.tician.de/sumpy", None),
}


# -- Options for HTML output ----------------------------------------------

html_theme = "pydata_sphinx_theme"
html_title = "Volumential"
html_static_path = ["_static"]
# Frames and crops the thumbnails of examples/gallery.md; see the file.
html_css_files = ["figures.css"]
html_last_updated_fmt = "%Y-%m-%d"

# Where the built site is served from.  Sphinx uses it for the ``canonical``
# link of every page, ``sphinx_sitemap`` for the URLs in ``sitemap.xml``, and
# ``sphinxext.opengraph`` for the ``og:url`` metadata.  A trailing slash is
# required by all three.
#
# The GitHub Pages site, live since 2026-09-13 and deployed from ``main`` by
# .github/workflows/docs-pages.yml; ``_static/switcher.json`` names the same
# URL.  A build published anywhere else carries canonical links here on
# purpose: this is the one copy search engines and the switcher should treat
# as current.
html_baseurl = "https://xywei.github.io/volumential/"

html_theme_options = {
    "github_url": "https://github.com/xywei/volumential",
    "header_links_before_dropdown": 6,
    "navbar_align": "left",
    "navbar_start": ["navbar-logo", "version-switcher"],
    "show_toc_level": 2,
    # Only for the pages that have a source file in the repository; see
    # ``_disable_edit_button_on_generated_pages`` below.
    "use_edit_page_button": True,
    "switcher": {
        # Served from the live site, not relative to the build being viewed:
        # ``_static/switcher.json`` carries a single "latest" entry until
        # tagged versions are published, and an absolute URL is what lets an
        # older tagged build show the current list rather than its own frozen
        # copy (#145).
        "json_url": "https://xywei.github.io/volumential/_static/switcher.json",
        "version_match": "latest",
    },
    # The theme would otherwise fetch ``json_url`` at build time and warn when
    # it is unreachable, and every documentation build runs with ``-W``: the
    # live site would become a prerequisite for rebuilding or recovering it.
    # The committed copy is validated below instead; the browser still reads
    # the absolute URL.
    "check_switcher": False,
}

# Validate the committed switcher index ourselves, since the theme's remote
# check is off: it must parse, every entry must carry the keys the theme's
# browser code reads (``name``, ``version``, ``url``, each a non-empty string;
# ``preferred`` optional and boolean), and one entry must match
# ``version_match``.  This is the check that guards the first tagged entry
# added per development/releases.md.
_switcher_path = Path(__file__).parent / "_static" / "switcher.json"
with open(_switcher_path, encoding="utf-8") as _f:
    _switcher_entries = json.load(_f)
if not isinstance(_switcher_entries, list) or not _switcher_entries:
    raise ValueError("doc/source/_static/switcher.json must be a non-empty list")
for _index, _entry in enumerate(_switcher_entries):
    if not isinstance(_entry, dict):
        raise ValueError(f"switcher.json entry {_index} is not an object")
    for _key in ("name", "version", "url"):
        if not isinstance(_entry.get(_key), str) or not _entry[_key].strip():
            raise ValueError(
                f"switcher.json entry {_index} lacks a non-empty string {_key!r}"
            )
    if "preferred" in _entry and not isinstance(_entry["preferred"], bool):
        raise ValueError(
            f"switcher.json entry {_index}: 'preferred' must be a boolean"
        )
if not any(
    _entry["version"] == html_theme_options["switcher"]["version_match"]
    for _entry in _switcher_entries
):
    raise ValueError(
        "doc/source/_static/switcher.json has no entry matching version_match "
        f"{html_theme_options['switcher']['version_match']!r}"
    )

# -- Sitemap and social metadata ------------------------------------------

# One flat set of URLs: the site publishes ``latest`` only and is not
# translated, so the default ``{lang}{version}{link}`` scheme would invent a
# ``en/latest/`` prefix that does not exist.
sitemap_url_scheme = "{link}"
# Generated navigation, not content: a crawler that indexes them finds nothing
# it has not already found on the pages they point at.
sitemap_excludes = ["genindex.html", "py-modindex.html", "search.html"]

ogp_site_url = html_baseurl
ogp_site_name = "Volumential"
ogp_enable_meta_description = True
# Rendering a social-preview image per page needs matplotlib and a bundled
# font, which is a build dependency and a per-page cost for something no reader
# of these pages sees.  The text metadata above is what link unfurls use.
ogp_social_cards = {"enable": False}


html_context = {
    "github_user": "xywei",
    "github_repo": "volumential",
    "github_version": "main",
    "doc_path": "doc/source",
    # Follow the reader's system preference; the navbar toggle overrides it.
    "default_mode": "auto",
}


# -- Staging the example notebooks ----------------------------------------

# The notebooks are maintained in ``examples/``, beside the scripts they
# demonstrate and where a reader runs them from.  Sphinx reads only what is
# under ``doc/source``, so copy them in at the start of every build;
# ``doc/source/examples/notebooks/`` is generated and git-ignored, exactly like
# ``doc/source/api/generated/``.
_REPO_ROOT = Path(__file__).resolve().parents[2]
_NOTEBOOK_SOURCE_DIR = _REPO_ROOT / "examples"
_NOTEBOOK_STAGE_DIR = Path(__file__).resolve().parent / "examples" / "notebooks"

# Nothing is executed (``nb_execution_mode``), so a page shows the outputs the
# notebook was committed with.  Today every notebook is committed stripped and
# the largest is well under 100 KiB, but a notebook saved with its figures --
# or with an image pasted into a Markdown cell, which lands in that cell's
# ``attachments`` -- would ship those bytes into the page, so above this size
# the staged copy keeps the prose and the code and drops both payloads.  The
# file in ``examples/`` is never modified.
_MAX_STAGED_NOTEBOOK_BYTES = 2 * 1024 * 1024


def _strip_notebook_payloads(text):
    """Return *text*, a notebook document, with its heavy cell payloads removed.

    Two of them, because either can be what made the file large: the outputs of
    a code cell, and the ``attachments`` of a Markdown cell, which is where a
    pasted image ends up.
    """
    notebook = json.loads(text)
    for cell in notebook.get("cells", []):
        cell.pop("attachments", None)
        if cell.get("cell_type") == "code":
            cell["outputs"] = []
            cell["execution_count"] = None
    return json.dumps(notebook, indent=1, ensure_ascii=False) + "\n"


def _stage_example_notebooks(app):
    """Copy ``examples/*.ipynb`` under ``doc/source`` so Sphinx can read them."""
    _NOTEBOOK_STAGE_DIR.mkdir(parents=True, exist_ok=True)

    staged = set()
    for source in sorted(_NOTEBOOK_SOURCE_DIR.glob("*.ipynb")):
        text = source.read_text(encoding="utf-8")
        if source.stat().st_size > _MAX_STAGED_NOTEBOOK_BYTES:
            text = _strip_notebook_payloads(text)

        target = _NOTEBOOK_STAGE_DIR / source.name
        # Write only on a real change: an unconditional write moves the mtime
        # and makes every incremental build re-read every notebook.
        if not target.is_file() or target.read_text(encoding="utf-8") != text:
            target.write_text(text, encoding="utf-8")
        staged.add(target.name)

    # A notebook renamed or deleted in ``examples/`` must not keep a page here.
    for leftover in _NOTEBOOK_STAGE_DIR.glob("*.ipynb"):
        if leftover.name not in staged:
            leftover.unlink()


# Pages whose source Sphinx reads from a directory this build generated.  An
# "Edit this page" link for one of them would point at a path that does not
# exist in the repository.
_GENERATED_PAGE_PREFIXES = (
    # ``sphinx.ext.autosummary`` writes one page per module here.
    "api/generated/",
    # ``_stage_example_notebooks`` copies the notebooks here; the files they
    # come from are under ``examples/``, linked from the gallery page.
    "examples/notebooks/",
)


def _disable_edit_button_on_generated_pages(
    app, pagename, templatename, context, doctree
):
    """Hide "Edit this page" where there is no source file to edit."""
    if pagename.startswith(_GENERATED_PAGE_PREFIXES):
        context["theme_use_edit_page_button"] = False


# -- Redirects for the pre-Diataxis flat layout ---------------------------

# Until the 2026-09 restructure every page lived directly under the site root,
# and the published build is replaced in place, so a bookmark or an external
# link to one of those flat URLs would 404 against the new tree.  Emit a
# meta-refresh stub at each old path instead.  These are cheap and removable:
# delete an entry once its inbound links have aged out.
_LEGACY_REDIRECTS = {
    # Moved under a section.
    "derivative_support.html": "user-guide/derivative_support.html",
    "helmholtz_split.html": "user-guide/windowed-rke-tables.html",
    "user-guide/helmholtz_split.html": "user-guide/windowed-rke-tables.html",
    "m1_kernels.html": "user-guide/supported-kernels.html",
    "user-guide/m1_kernels.html": "user-guide/supported-kernels.html",
    "nearfield_symmetry.html": "user-guide/nearfield_symmetry.html",
    "validation_matrix.html": "user-guide/supported-kernels.html",
    "user-guide/validation_matrix.html": "user-guide/supported-kernels.html",
    # Superseded; sent to the page that took over the content.
    "api/modules.html": "api/index.html",
    "development.html": "development/index.html",
    "indices_tables.html": "api/index.html",
    "install.html": "getting-started/installation.html",
    "intro.html": "index.html",
    "sphinx.html": "development/index.html",
}

# The script carries ``location.hash`` across, so a deep link into one of
# the long moved pages (``helmholtz_split.html#automatic-regime-planner``)
# lands on its section rather than at the top; the meta refresh is the
# no-JavaScript fallback and loses the fragment.
_REDIRECT_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
  <head>
    <meta charset="utf-8">
    <meta http-equiv="refresh" content="1; url={target}">
    <link rel="canonical" href="{target}">
    <title>Page moved</title>
    <script>
      window.location.replace({target_js} + window.location.hash);
    </script>
  </head>
  <body>
    <p>This page has moved to <a href="{target}">{target}</a>.</p>
  </body>
</html>
"""


def _write_legacy_redirects(app, exception):
    """Write a meta-refresh stub at every pre-restructure URL."""
    if exception is not None or app.builder.name != "html":
        return

    out_dir = Path(app.outdir)
    # Ownership comes from the *current* document set, never from what is on
    # disk: an incremental build into an output directory that still holds a
    # removed page's HTML would otherwise skip that page's redirect and leave
    # the stale content served.
    current_pages = {f"{docname}.html" for docname in app.env.found_docs}
    for source, target in _LEGACY_REDIRECTS.items():
        if source in current_pages:
            # A real page owns this path now; never shadow it.
            continue
        stub = out_dir / source
        stub.parent.mkdir(parents=True, exist_ok=True)
        href = posixpath.relpath(target, posixpath.dirname(source) or ".")
        stub.write_text(
            _REDIRECT_TEMPLATE.format(
                target=html.escape(href, quote=True),
                target_js=json.dumps(href),
            ),
            encoding="utf-8",
        )


_UNIFIED_BOXCODE_KERNEL_KIND_RE = re.compile(r"\bKernelKind\b")
_NUMPY_SCALAR_CLASS_RE = re.compile(
    r"^numpy\.(?:u?int|float|complex)(?:8|16|32|64|128)$"
)


def _disambiguate_unified_boxcode_signature(
    app, what, name, obj, options, signature, return_annotation
):
    """Expand stringified ``KernelKind`` aliases inside ``unified_boxcode``.

    ``list1_factored_table`` and ``list1_sog_table`` each document a module-level
    ``KernelKind`` data alias, so a bare stringified ``KernelKind`` in
    ``volumential.fmm.unified_boxcode`` triggers an ambiguous-reference warning
    when ``TYPE_CHECKING``-only ``cl`` annotations prevent ``get_type_hints()``
    from expanding the ``Literal`` alias automatically.
    """
    if (
        signature
        and name.startswith("volumential.fmm.unified_boxcode.")
        and "KernelKind" in signature
    ):
        signature = _UNIFIED_BOXCODE_KERNEL_KIND_RE.sub(
            "Literal['laplace', 'yukawa', 'helmholtz']",
            signature,
        )
    return signature, return_annotation


def _resolve_numpy_alias_reference(app, env, node, contnode):
    """Resolve aliased NumPy type references against the NumPy inventory.

    Stringified PEP-563 annotations leave ``np.dtype`` unexpanded when a
    signature also mentions a ``TYPE_CHECKING``-only import, and NumPy publishes
    scalar types (such as ``numpy.uint8``) as ``py:attribute`` rather than
    ``py:class``.
    """
    if node.get("refdomain") != "py" or node.get("reftype") != "class":
        return None
    target = node.get("reftarget", "")
    if target == "np.dtype":
        alias_node = node.copy()
        alias_node["reftarget"] = "numpy.dtype"
        return intersphinx.missing_reference(app, env, alias_node, contnode)
    if _NUMPY_SCALAR_CLASS_RE.match(target):
        alias_node = node.copy()
        alias_node["reftype"] = "attr"
        return intersphinx.missing_reference(app, env, alias_node, contnode)
    return None


def setup(app):
    app.connect("builder-inited", _stage_example_notebooks)
    app.connect("autodoc-process-signature", _disambiguate_unified_boxcode_signature)
    app.connect("missing-reference", _resolve_numpy_alias_reference)
    app.connect("html-page-context", _disable_edit_button_on_generated_pages)
    app.connect("build-finished", _write_legacy_redirects)


# -- Options for the link checker -----------------------------------------

linkcheck_timeout = 30
linkcheck_retries = 2

# The ``Documentation`` job of .github/workflows/ci.yml runs this builder on
# every pull request, so an entry here is what keeps a host that cannot be
# checked from failing an unrelated change.  Keep the list short and give each
# entry a reason: a 404 that is muted here is a 404 a reader will hit.
linkcheck_ignore = [
    # One citation, not a host: the reference in
    # ``volumential.tables.duffy`` resolves from a browser and from a
    # developer machine, but academic publishers commonly answer a CI runner
    # with 403 or a challenge page, which linkcheck reports as broken.  The
    # URL is DOI-derived and stable, so there is nothing for a check to catch.
    # Spelled out rather than matched by host, so that the next Springer link
    # someone adds is still checked.
    r"https?://link\.springer\.com/10\.1007/BF00370482/?$",
    # The same for the reference in ``volumential.fmm.list1_fold``: the DOI
    # resolves, and the publisher then answers a CI runner with 403.
    r"https?://doi\.org/10\.1177/1094342020964857/?$",
    # The same for two references in the design note on List 3 and List 4.
    r"https?://doi\.org/10\.1145/2898349/?$",
    r"https?://doi\.org/10\.1137/23M1572453/?$",
    # The sphinx-autobuild preview server, which exists only while a
    # contributor is running it.
    r"https?://(127\.0\.0\.1|localhost)(:\d+)?/?.*",
]


# -- Options for LaTeX output ---------------------------------------------

latex_elements = {}

latex_documents = [
    (
        root_doc,
        "Volumential.tex",
        "Volumential Documentation",
        author,
        "manual",
    ),
]
