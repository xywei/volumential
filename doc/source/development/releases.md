# Release and versioning

## Where the version lives

`volumential/version.py` owns the package version metadata:

- `VERSION` / `VERSION_TEXT` (and `VERSION_STATUS`), the package version.
  `pyproject.toml` carries it as a literal too (`2026.1`), and the
  documentation build reads the module, so the two have to be changed together;
  the release workflow stops if they differ from each other or from the tag.

Related invalidation knobs that are *not* the version: a table's build
configuration is hashed into the table-cache fingerprint, so changing a
`DuffyBuildConfig` field invalidates cached tables by itself — which is exactly
why the build-routing strictness switch of
{doc}`../user-guide/table-build-routing` is an environment variable instead.
A fix that changes the values a DuffyRadial builder produces bumps
`DUFFY_BUILDER_REVISION` in `volumential/tables/table/_helpers.py`
(re-exported by {mod}`volumential.tables.table`), not
the table-cache schema version, which describes the layout of the cache file.
Every table records the revision it was built at, and the table manager's
loader reads the cached tables the fix affects, at an older revision or none,
as cache misses, so those are rebuilt and the rest of the cache stays valid.

## Status

The first release is `2026.1`, tag `v2026.1`. The project is still
`Development Status :: 3 - Alpha`, and between releases "the current version"
means `main`. The change log lists merged pull requests under the release
that carries them: {doc}`../changelog`.

The documentation is configured `latest`-only.
`doc/source/_static/switcher.json` carries a single `latest` entry and the
theme's version switcher is wired to it, so publishing tagged versions later is
a matter of adding entries rather than of changing the build. That entry points
at the GitHub Pages site, <https://xywei.github.io/volumential/>, which
`.github/workflows/docs-pages.yml` deploys from `main` (see {doc}`ci`). No
site is built per release yet, so the switcher still lists that one entry and
nothing else.

## PyPI and GitHub Releases

Each release tag `v<version>` publishes pure-Python distributions directly to
PyPI and creates a matching GitHub Release:

```bash
pip install volumential
```

Core Volumential (`loopty>=0.22.0`, `lanky>=0.19.0`, `modepy>=2026.1`, `numpy`,
`scipy`) and the optional `fmmlib` (`pyfmmlib>=2026.1`) and `benchmark`
(`mpmath`) extras install directly from PyPI. `[project.optional-dependencies]`
uses plain PEP 508 package names (no direct VCS URL references) so built wheels
and sdists upload cleanly to PyPI, while `[tool.uv.sources]` and `uv.lock` pin
the tested commits of the optional Inducer GPU/BIE extras (`gpu`, `bie`,
`inducer`) for clone-based `uv sync` environments
({doc}`../getting-started/installation`,
[#211](https://github.com/xywei/volumential/issues/211)).

Pushing the tag runs `.github/workflows/publish.yml`. Its `build` job checks
that the tag, `pyproject.toml`, and `volumential.version` agree, builds the
sdist and the wheel, checks them with `twine check --strict`, and verifies that
no `Requires-Dist` entry carries a direct VCS URL; its `publish` job uploads
the verified distributions to PyPI via Trusted Publishing (OIDC); and its
`release` job, the only one with `contents: write`, creates the GitHub Release
for the tag with both files attached. `DEVELOPMENT.md` has the release steps.

## Making a release

The pieces that have to move together:

1. `volumential/version.py` and the `version` field of `pyproject.toml`. The
   version is a calendar version, `<year>.<n>`, as the `inducer` packages use.
2. A section in {doc}`../changelog`.
3. A Git tag on the release commit.
4. Once a site is built per release, a new entry in
   `doc/source/_static/switcher.json`, with the previous `latest` gaining a
   version-specific URL.

A version does not replace a commit where a build has to be identified:
{doc}`../benchmarks/index` requires the commit of a measurement, and promoted
evidence pins the generating commit and the pinned dependency commits rather
than a version string.
