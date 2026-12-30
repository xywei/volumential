# SPDX-License-Identifier: MIT
"""Unit and round-trip tests for ``volumential._runtime.aot``.

Covers:
- lazy import hygiene (zero eager ``loopty``, ``numpy``, or optional GPU deps),
- multi-ISA ``loopty.aot.wheel`` builds (``baseline``/``avx2``/``avx512``),
- fail-closed SHA-256 verification and tamper/corruption/missing-binary refusal,
- runtime CPUID ISA dispatch selection and explicit ISA overrides,
- numerical parity against pure NumPy across FP32 and FP64,
- seamless fallback when prebuilt wheel artifacts are absent (on-demand cached
  AOT, ``loopty.DispatchBundle`` with ``.bind()``, and zero-compiler NumPy),
- optional Hatchling / setuptools build hooks and the one-command CLI.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from loopty.aot import AOTError, AOTVerificationError

from volumential._runtime import aot as aot_pkg
from volumential._runtime.aot import (
    DEFAULT_WHEEL_AOT_SUBPATH,
    FallbackDispatchBundle,
    build_wheel_aot_artifacts,
    core_kernel_dispatch_bundles,
    hatch_wheel_hook,
    load_dispatch_bundle,
    main as wheel_cli_main,
    make_volumential_hatch_hook,
    make_volumential_setuptools_build_ext,
    normalize_isa_name,
    normalize_isa_targets,
    resolve_wheel_aot_dir,
    run_setuptools_aot_build,
    select_runtime_isa,
    verify_wheel_manifest,
    volumential_wheel_bundles,
)
from volumential._runtime.native_c_backend import find_c_compiler


_REPO_ROOT = Path(__file__).resolve().parents[1]


def _assert_core_bundle_parity(loaded: Any) -> None:
    """Assert exact NumPy parity for FP32 and FP64 ``core`` bundle kernels."""
    rng = np.random.default_rng(2026)
    for dt_tag, dtype in (("f32", np.float32), ("f64", np.float64)):
        src = np.ascontiguousarray(rng.standard_normal((7, 11)), dtype=dtype)
        dst_copy = np.full_like(src, np.nan)
        getattr(loaded, f"volumential_copy_2d_{dt_tag}")(src=src, out=dst_copy)
        np.testing.assert_array_equal(dst_copy, src)

        dst_tr = np.full((11, 7), np.nan, dtype=dtype)
        getattr(loaded, f"volumential_transpose_2d_{dt_tag}")(
            src=src, dst=dst_tr
        )
        np.testing.assert_array_equal(dst_tr, src.T)


def test_lazy_import_hygiene_blocks_optional_deps_and_heavy_imports() -> None:
    """Importing ``volumential._runtime.aot`` stays lazy and GPU-free."""
    script = """
import sys

class _BlockOptional:
    BLOCKED = {
        "pyopencl", "boxtree", "meshmode", "arraycontext",
        "pytential", "sumpy", "gmsh_interop", "pyfmmlib",
        "hatchling", "setuptools",
    }
    def find_spec(self, fullname, path, target=None):
        if fullname.split(".")[0] in self.BLOCKED:
            raise ImportError(f"blocked optional dep: {fullname}")
        return None

sys.meta_path.insert(0, _BlockOptional())
import volumential._runtime.aot as aot

assert "loopty" not in sys.modules
assert "numpy" not in sys.modules
assert "pyopencl" not in sys.modules
assert "build_wheel_aot_artifacts" in dir(aot)
assert "load_dispatch_bundle" in dir(aot)
"""
    proc = subprocess.run(
        [sys.executable, "-c", script],
        cwd=str(_REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    assert proc.returncode == 0, proc.stderr + proc.stdout


def test_isa_normalization_and_dir_resolution(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """ISA alias normalization and artifact directory resolution work cleanly."""
    assert normalize_isa_name("baseline") == "generic"
    assert normalize_isa_name("portable") == "generic"
    assert normalize_isa_name("AVX2") == "x86_64_avx2"
    assert normalize_isa_name("avx512") == "x86_64_avx512"
    assert normalize_isa_name("neon") == "aarch64_neon"
    assert normalize_isa_name("dotprod") == "aarch64_dotprod"
    assert normalize_isa_name("x86_64_avx2") == "x86_64_avx2"

    with pytest.raises(ValueError, match="non-empty"):
        normalize_isa_name("   ")

    assert normalize_isa_targets(None) is None
    assert normalize_isa_targets(
        ("baseline", "generic", "avx2", "x86_64_avx2", "avx512")
    ) == ("generic", "x86_64_avx2", "x86_64_avx512")

    explicit = tmp_path / "explicit_aot"
    assert resolve_wheel_aot_dir(explicit) == explicit

    env_dir = tmp_path / "env_aot"
    monkeypatch.setenv("VOLUMENTIAL_WHEEL_AOT_DIR", str(env_dir))
    assert resolve_wheel_aot_dir() == env_dir

    monkeypatch.delenv("VOLUMENTIAL_WHEEL_AOT_DIR", raising=False)
    default_dir = resolve_wheel_aot_dir()
    assert default_dir.name == "_prebuilt"
    assert default_dir.parent == Path(aot_pkg.__file__).resolve().parent


def test_multi_isa_wheel_build_verify_cpuid_and_parity(tmp_path: Path) -> None:
    """Build multi-ISA ``core`` bundle, verify CPUID selection, and check parity."""
    if find_c_compiler() is None:
        pytest.skip("No C99 compiler available")

    out_dir = tmp_path / "wheel_core"
    manifest = build_wheel_aot_artifacts(
        ("core",),
        output_dir=out_dir,
        isa_targets=("baseline", "avx2", "avx512"),
        openmp=False,
        skip_unsupported_isa=True,
    )
    assert "core" in manifest.bundle_names
    record = manifest.get_bundle("core")
    built_isas = set(record.isa_artifacts)
    assert "generic" in built_isas
    assert (out_dir / "manifest.json").is_file()

    # Verify manifest (directory, explicit file, bundle-scoped, and ISA-scoped)
    verified_all = verify_wheel_manifest(out_dir)
    assert set(verified_all["core"]) == built_isas
    verified_base = verify_wheel_manifest(
        out_dir / "manifest.json", bundle="core", isa="baseline"
    )
    assert list(verified_base["core"]) == ["generic"]

    # Deterministic CPUID ISA selection across synthetic host profiles
    portable_host = SimpleNamespace(
        arch="x86_64", avx2=False, fma=False, avx512f=False
    )
    assert select_runtime_isa(out_dir, "core", host_isa=portable_host) == "generic"

    if "x86_64_avx2" in built_isas:
        avx2_host = SimpleNamespace(
            arch="x86_64",
            avx2=True,
            fma=True,
            avx512f=False,
            avx512bw=False,
            avx512vl=False,
        )
        assert (
            select_runtime_isa(out_dir, "core", host_isa=avx2_host)
            == "x86_64_avx2"
        )

    if "x86_64_avx512" in built_isas:
        avx512_host = SimpleNamespace(
            arch="x86_64",
            avx2=True,
            fma=True,
            avx512f=True,
            avx512bw=True,
            avx512vl=True,
        )
        assert (
            select_runtime_isa(out_dir, "core", host_isa=avx512_host)
            == "x86_64_avx512"
        )

    arm_host = SimpleNamespace(arch="aarch64", arm_neon=True, arm_dotprod=False)
    assert select_runtime_isa(out_dir, "core", host_isa=arm_host) == "generic"

    # Runtime load using host CPUID + parity check
    loaded = load_dispatch_bundle(
        "core", artifact_dir=out_dir, verify_sha256=True, auto_fallback=False
    )
    assert loaded.from_wheel is True
    assert loaded.sha256_verified is True
    assert loaded.selected_isa in built_isas
    _assert_core_bundle_parity(loaded)

    # Explicit alias override ("baseline" -> "generic") loads portable binary
    loaded_generic = load_dispatch_bundle(
        "core",
        artifact_dir=out_dir,
        verify_sha256=True,
        isa_override="baseline",
        auto_fallback=False,
    )
    assert loaded_generic.from_wheel is True
    assert loaded_generic.selected_isa == "generic"
    _assert_core_bundle_parity(loaded_generic)

    # Invalid explicit ISA override fails closed even with auto_fallback=True
    with pytest.raises(AOTError, match="not present"):
        load_dispatch_bundle(
            "core",
            artifact_dir=out_dir,
            isa_override="nonexistent_isa",
            auto_fallback=True,
        )


def test_fail_closed_sha256_tamper_and_corruption_refusal(
    tmp_path: Path,
) -> None:
    """Tampered binaries, missing ``.so`` files, or corrupt manifests fail closed."""
    if find_c_compiler() is None:
        pytest.skip("No C99 compiler available")

    clean_dir = tmp_path / "clean"
    manifest = build_wheel_aot_artifacts(
        "core",
        output_dir=clean_dir,
        isa_targets=("baseline",),
        openmp=False,
    )
    so_name = manifest.get_bundle("core").isa_artifacts["generic"].filename

    # 1. Tampered shared library must refuse to load even with auto_fallback=True
    tampered_dir = tmp_path / "tampered_so"
    shutil.copytree(clean_dir, tampered_dir)
    so_path = tampered_dir / so_name
    so_path.write_bytes(so_path.read_bytes() + b"\x00")
    with pytest.raises(AOTVerificationError, match="SHA-256 mismatch"):
        verify_wheel_manifest(tampered_dir)
    with pytest.raises(AOTVerificationError, match="SHA-256 mismatch"):
        load_dispatch_bundle(
            "core",
            artifact_dir=tampered_dir,
            verify_sha256=True,
            auto_fallback=True,
        )

    # 2. Missing binary referenced by manifest must refuse to load
    missing_dir = tmp_path / "missing_so"
    shutil.copytree(clean_dir, missing_dir)
    (missing_dir / so_name).unlink()
    with pytest.raises(AOTVerificationError, match="missing"):
        verify_wheel_manifest(missing_dir)
    with pytest.raises(AOTVerificationError, match="missing"):
        load_dispatch_bundle(
            "core",
            artifact_dir=missing_dir,
            verify_sha256=True,
            auto_fallback=True,
        )

    # 3. Malformed manifest JSON must fail closed
    corrupt_dir = tmp_path / "corrupt_manifest"
    corrupt_dir.mkdir()
    (corrupt_dir / "manifest.json").write_text("{not-valid-json", encoding="utf-8")
    with pytest.raises(AOTVerificationError, match="Malformed"):
        verify_wheel_manifest(corrupt_dir)
    with pytest.raises(AOTVerificationError, match="Malformed"):
        load_dispatch_bundle(
            "core",
            artifact_dir=corrupt_dir,
            verify_sha256=True,
            auto_fallback=True,
        )


def test_absent_wheel_artifacts_fallback_modes_and_parity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Pure-Python / editable installs fall back cleanly with exact parity."""
    empty_dir = tmp_path / "no_prebuilt_wheel"
    empty_dir.mkdir()

    # auto_fallback=False fails clearly when prebuilt artifacts are absent
    with pytest.raises(FileNotFoundError, match="manifest not found"):
        load_dispatch_bundle("core", artifact_dir=empty_dir, auto_fallback=False)

    # Pure-NumPy fallback works with ZERO C compiler and ZERO binary artifacts
    numpy_bundle = load_dispatch_bundle(
        "core",
        artifact_dir=empty_dir,
        auto_fallback=True,
        fallback_mode="numpy",
    )
    assert isinstance(numpy_bundle, FallbackDispatchBundle)
    assert numpy_bundle.from_wheel is False
    assert numpy_bundle.selected_isa == "numpy"
    _assert_core_bundle_parity(numpy_bundle)

    # Auto mode selects NumPy fallback when no C compiler is present
    monkeypatch.setattr(
        "volumential._runtime.native_c_backend.find_c_compiler",
        lambda *_a, **_kw: None,
    )
    auto_no_cc = load_dispatch_bundle(
        "core",
        artifact_dir=empty_dir,
        auto_fallback=True,
        fallback_mode="auto",
    )
    assert isinstance(auto_no_cc, FallbackDispatchBundle)
    assert auto_no_cc.selected_isa == "numpy"
    _assert_core_bundle_parity(auto_no_cc)
    monkeypatch.undo()

    if find_c_compiler() is None:
        return

    # DispatchBundle fallback mode with .bind() and .stats()
    dispatch_bundle = load_dispatch_bundle(
        "core",
        artifact_dir=empty_dir,
        auto_fallback=True,
        fallback_mode="dispatch",
    )
    assert isinstance(dispatch_bundle, FallbackDispatchBundle)
    assert dispatch_bundle.selected_isa == "dispatch"
    assert dispatch_bundle.from_wheel is False
    _assert_core_bundle_parity(dispatch_bundle)
    stats = dispatch_bundle.stats()
    assert stats["kernels"]["volumential_copy_2d_f64"]["calls"] == 1

    src = np.arange(15, dtype=np.float64).reshape(3, 5)
    out = np.zeros_like(src)
    bound = dispatch_bundle.bind("volumential_copy_2d_f64", src=src, out=out)
    bound()
    np.testing.assert_array_equal(out, src)
    src2 = src * 3.0 - 1.0
    out2 = np.zeros_like(src)
    bound(src=src2, out=out2)
    np.testing.assert_array_equal(out2, src2)

    # On-demand cached AOT fallback mode
    fb_cache = tmp_path / "fb_cache"
    aot_fb_1 = load_dispatch_bundle(
        "core",
        artifact_dir=empty_dir,
        auto_fallback=True,
        fallback_mode="aot",
        fallback_cache_dir=fb_cache,
        openmp=False,
    )
    assert aot_fb_1.from_wheel is False
    assert aot_fb_1.sha256_verified is True
    _assert_core_bundle_parity(aot_fb_1)

    aot_fb_2 = load_dispatch_bundle(
        "core",
        artifact_dir=empty_dir,
        auto_fallback=True,
        fallback_mode="aot",
        fallback_cache_dir=fb_cache,
        openmp=False,
    )
    assert aot_fb_2.from_wheel is False
    assert aot_fb_2.sha256 == aot_fb_1.sha256
    _assert_core_bundle_parity(aot_fb_2)


def test_core_kernel_dispatch_bundles_polymorphic_and_bound() -> None:
    """``core_kernel_dispatch_bundles`` handles FP32/FP64 via ``DispatchBundle``."""
    if find_c_compiler() is None:
        pytest.skip("No C99 compiler available")

    bundles = core_kernel_dispatch_bundles(targets=("c",))
    assert set(bundles) == {"copy_2d", "transpose_2d"}

    for dt in (np.float32, np.float64):
        src = np.arange(20, dtype=dt).reshape(4, 5)
        out = np.zeros_like(src)
        bundles["copy_2d"](ncols=5, src=src, out=out)
        np.testing.assert_array_equal(out, src)

        dst = np.zeros((5, 4), dtype=dt)
        bundles["transpose_2d"](src=src, dst=dst)
        np.testing.assert_array_equal(dst, src.T)

    # Repeat call hits LRU cache
    src64 = np.linspace(-2.0, 2.0, 20, dtype=np.float64).reshape(4, 5)
    out64 = np.zeros_like(src64)
    bundles["copy_2d"](ncols=5, src=src64, out=out64)
    np.testing.assert_array_equal(out64, src64)
    st = bundles["copy_2d"].stats()
    assert st["compilations"] == 2
    assert st["hits"] >= 1


def test_optional_hatch_and_setuptools_wheel_hooks(tmp_path: Path) -> None:
    """Optional Hatchling and setuptools wheel build hooks emit valid bundles."""
    specs = volumential_wheel_bundles(("core",), openmp=False)
    assert "core" in specs

    if find_c_compiler() is None:
        pytest.skip("No C99 compiler available")

    # 1. Direct hatch_wheel_hook populates build_data
    hatch_out = tmp_path / "hatch_out"
    build_data: dict[str, Any] = {}
    hatch_wheel_hook(
        hatch_out,
        build_data,
        bundles=("core",),
        isa_targets=("baseline",),
        openmp=False,
    )
    assert build_data["pure_python"] is False
    assert build_data["infer_tag"] is True
    force_inc = build_data["force_include"]
    assert f"{DEFAULT_WHEEL_AOT_SUBPATH}/manifest.json" in force_inc.values()
    assert any(
        val.startswith(f"{DEFAULT_WHEEL_AOT_SUBPATH}/core_generic")
        for val in force_inc.values()
    )

    # 2. Hatchling BuildHookInterface subclass skips sdist and builds wheel
    hook_cls = make_volumential_hatch_hook(
        bundles=("core",),
        isa_targets=("baseline",),
        openmp=False,
    )
    hook = object.__new__(hook_cls)
    hook.root = str(tmp_path / "hatch_proj")
    Path(hook.root).mkdir()
    hook.target_name = "sdist"
    sdist_data: dict[str, Any] = {}
    hook.initialize("standard", sdist_data)
    assert sdist_data == {}

    hook.target_name = "wheel"
    wheel_data: dict[str, Any] = {}
    hook.initialize("standard", wheel_data)
    assert wheel_data["pure_python"] is False
    assert (Path(hook.root) / ".volumential_wheel_aot" / "manifest.json").is_file()
    hook.clean(["standard"])
    assert not (Path(hook.root) / ".volumential_wheel_aot").exists()

    # 3. Setuptools build_ext helper & command subclass
    st_build_lib = tmp_path / "setuptools_build_lib"
    run_setuptools_aot_build(
        st_build_lib,
        bundles=("core",),
        isa_targets=("baseline",),
        openmp=False,
    )
    prebuilt_dir = st_build_lib / DEFAULT_WHEEL_AOT_SUBPATH
    verify_wheel_manifest(prebuilt_dir)
    loaded = load_dispatch_bundle(
        "core", artifact_dir=prebuilt_dir, verify_sha256=True, auto_fallback=False
    )
    assert loaded.from_wheel is True
    _assert_core_bundle_parity(loaded)

    cmd_cls = make_volumential_setuptools_build_ext(
        bundles=("core",),
        isa_targets=("baseline",),
        openmp=False,
    )
    assert isinstance(cmd_cls, type)


def test_wheel_cli_round_trip(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Exercise all wheel AOT CLI subcommands end to end."""
    assert wheel_cli_main(["list-bundles", "--json"]) == 0
    listed = json.loads(capsys.readouterr().out)
    assert "core" in listed["bundles"]

    if find_c_compiler() is None:
        pytest.skip("No C99 compiler available")

    out_dir = tmp_path / "cli_wheel"
    rc_build = wheel_cli_main(
        [
            "build-wheel",
            "--bundle",
            "core",
            "--output-dir",
            str(out_dir),
            "--isa",
            "baseline,avx2",
            "--no-openmp",
            "--verify",
            "--json",
        ]
    )
    assert rc_build == 0
    build_payload = json.loads(capsys.readouterr().out)
    assert "generic" in build_payload["bundles"]["core"]
    assert build_payload["verified"]["core"]["generic"]

    rc_verify = wheel_cli_main(["verify-wheel", str(out_dir), "--json"])
    assert rc_verify == 0
    verify_payload = json.loads(capsys.readouterr().out)
    assert "generic" in verify_payload["verified"]["core"]

    rc_isa = wheel_cli_main(
        [
            "inspect-isa",
            str(out_dir),
            "--bundle",
            "core",
            "--isa-override",
            "baseline",
            "--json",
        ]
    )
    assert rc_isa == 0
    isa_payload = json.loads(capsys.readouterr().out)
    assert isa_payload["selected_isa"] == "generic"
