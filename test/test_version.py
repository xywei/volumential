"""Tests for version metadata helpers."""

from volumential import version


def test_version_constants_are_consistent():
    expected = (
        ".".join(str(part) for part in version.VERSION) + version.VERSION_STATUS
    )
    assert expected == version.VERSION_TEXT
    assert set(version.__all__) == {"VERSION", "VERSION_STATUS", "VERSION_TEXT"}


def test_resolve_git_revision_ignores_stale_generated_module(monkeypatch):
    import sys
    from types import SimpleNamespace

    import pytools

    monkeypatch.setitem(
        sys.modules,
        "volumential._git_rev",
        SimpleNamespace(GIT_REVISION="stale-generated-revision"),
    )
    monkeypatch.setattr(
        pytools,
        "find_module_git_revision",
        lambda *_args, **_kwargs: None,
    )

    assert version._resolve_git_revision() is None


def test_resolve_git_revision_reports_live_git_revision(monkeypatch):
    import importlib.util

    import pytools

    git_revision = "0123456789abcdef0123456789abcdef01234567"
    monkeypatch.setattr(
        pytools,
        "find_module_git_revision",
        lambda *_args, **_kwargs: git_revision,
    )

    spec = importlib.util.spec_from_file_location(
        "_volumential_version_inside_git", version.__file__
    )
    assert spec is not None
    assert spec.loader is not None
    fresh = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fresh)

    assert fresh._resolve_git_revision() == git_revision
    assert fresh._git_rev == git_revision
