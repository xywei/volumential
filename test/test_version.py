"""Tests for the version and kernel-revision helpers."""

from volumential import version


def test_fallback_kernel_revision_is_stable():
    first = version._fallback_kernel_revision()
    second = version._fallback_kernel_revision()

    assert first == second
    assert first.startswith("nogit-")
    assert len(first) > len("nogit-")


def test_fallback_kernel_revision_covers_every_generated_kernel_module():
    """Every module that defines a loopy kernel must move the token.

    ``KERNEL_VERSION`` carries this fingerprint, and it is in the cache key
    ``KernelCacheWrapper`` reuses generated kernels under. A
    module that defines generated-kernel code but is not hashed would let an
    upgrade serve a stale binary under an unchanged key. ``tools.py`` and
    ``expansion_wrangler_fpnd.py`` are now re-export shims, so hashing them
    is not enough on its own.
    """
    import shutil
    import tempfile
    from pathlib import Path

    source_root = Path(version.__file__).resolve().parent

    generated_kernel_modules = [
        "kernel_cache.py",
        "expression_eval.py",
        "box_operators.py",
        "volume_fmm.py",
        "list1.py",
        "nearfield_potential_table.py",
    ]
    generated_kernel_modules += sorted(
        f"wranglers/{path.name}"
        for path in (source_root / "wranglers").glob("*.py")
    )

    baseline = version._fallback_kernel_revision()

    with tempfile.TemporaryDirectory() as scratch:
        copy_root = Path(scratch) / "volumential"
        shutil.copytree(source_root, copy_root)

        # the helper reads relative to the module file, so point it at a copy
        original_file = version.__file__
        try:
            version.__file__ = str(copy_root / "version.py")
            assert version._fallback_kernel_revision() == baseline

            for rel_path in generated_kernel_modules:
                target = copy_root / rel_path
                original = target.read_bytes()
                target.write_bytes(original + b"\n# perturbation\n")
                try:
                    assert version._fallback_kernel_revision() != baseline, (
                        f"{rel_path} does not move the fallback revision"
                    )
                finally:
                    target.write_bytes(original)

            assert version._fallback_kernel_revision() == baseline
        finally:
            version.__file__ = original_file


def test_fallback_kernel_revision_ignores_modules_without_kernel_code():
    """A change outside the kernel-defining modules keeps the token.

    ``table_manager.py`` defines no generated kernel, so a commit that only
    touches it must keep ``KERNEL_VERSION`` and with it the kernel cache.
    """
    import shutil
    import tempfile
    from pathlib import Path

    source_root = Path(version.__file__).resolve().parent
    baseline = version._fallback_kernel_revision()

    with tempfile.TemporaryDirectory() as scratch:
        copy_root = Path(scratch) / "volumential"
        shutil.copytree(source_root, copy_root)
        target = copy_root / "table_manager.py"
        target.write_bytes(target.read_bytes() + b"\n# perturbation\n")

        original_file = version.__file__
        try:
            version.__file__ = str(copy_root / "version.py")
            assert version._fallback_kernel_revision() == baseline
        finally:
            version.__file__ = original_file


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
    monkeypatch.setattr(
        version,
        "_fallback_kernel_revision",
        lambda: "nogit-test-fallback",
    )

    assert version._resolve_git_revision() == "nogit-test-fallback"


def test_kernel_version_is_the_content_fingerprint():
    package_version, revision, serial = version.KERNEL_VERSION
    assert package_version == version.VERSION
    assert revision == version._fallback_kernel_revision()
    assert serial == 0


def test_kernel_version_ignores_the_git_revision(monkeypatch):
    """Inside a Git checkout the kernel revision is still the fingerprint.

    A commit that touches no kernel-defining module must keep the kernel
    cache, so the Git revision cannot be part of the key. Load a fresh copy of
    the module while ``find_module_git_revision`` reports a revision.
    """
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
    assert fresh.KERNEL_VERSION[1] == version._fallback_kernel_revision()
    assert fresh.KERNEL_VERSION[1].startswith("nogit-")
    assert fresh.KERNEL_VERSION == version.KERNEL_VERSION
