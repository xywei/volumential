# SPDX-License-Identifier: MIT
"""Unit tests for the unified ``volumential._native`` Loopty AOT builder.

Verifies:
- dual-mode precompiled and on-demand ``.so`` building & loading with
  SHA-256 ``manifest.json`` verification via ``loopty.backends.aot``,
- tamper detection when an AOT artifact's SHA-256 no longer matches,
- WebAssembly (``.wasm.c`` + ``manifest.json``) AOT bundle emission,
- :func:`~volumential._native.build_external_c_aot_library` bundling raw C99
  helpers under ``AOTExternalCModule`` with ``"external-c-unverified"``
  provenance and bridge in :mod:`volumential._runtime.native_compile`,
- CLI ``volumential build --target native|wasm --verify`` and ``verify``.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from volumential._native import (
    NativeBundleSpec,
    build_external_c_aot_library,
    build_native_bundle,
    list_aot_kernel_groups,
    load_native_bundle,
    main as cli_main,
    register_aot_kernel_group,
    verify_bundle_manifest,
)
from volumential._runtime.native_c_backend import find_c_compiler
from volumential._runtime.native_compile import (
    compile_external_c_aot_library,
    load_verified_aot_library,
)


def test_aot_registry_lists_core_bundle() -> None:
    """The built-in Layer-0 ``core`` bundle is registered by default."""
    groups = list_aot_kernel_groups()
    assert "core" in groups


def test_build_and_load_native_bundle_dual_mode_and_sha256_tamper(
    tmp_path: Path,
) -> None:
    """Build ``core`` native ``.so``, execute kernels, and catch tampering."""
    if find_c_compiler() is None:
        pytest.skip("No C99 compiler available")

    out_dir = tmp_path / "native_core"
    # On-demand build via load_native_bundle(auto_build=True)
    lib = load_native_bundle(
        "core",
        output_dir=out_dir,
        auto_build=True,
        verify_sha256=True,
        march_native=False,
    )
    assert (out_dir / "manifest.json").is_file()
    assert "volumential_copy_2d_f64" in lib.kernel_names
    assert "volumential_transpose_2d_f64" in lib.kernel_names

    # Execute compiled AOT kernel directly with 0 ms cold codegen
    src = np.arange(12, dtype=np.float64).reshape(3, 4)
    dst_copy = np.zeros_like(src)
    lib.volumential_copy_2d_f64(src=src, out=dst_copy)
    np.testing.assert_array_equal(dst_copy, src)

    dst_tr = np.zeros((4, 3), dtype=np.float64)
    lib.volumential_transpose_2d_f64(src=src, dst=dst_tr)
    np.testing.assert_array_equal(dst_tr, src.T)

    # Precompiled reload (auto_build=False) succeeds and verifies SHA-256
    lib2 = load_native_bundle(
        "core", output_dir=out_dir, auto_build=False, verify_sha256=True
    )
    verified = verify_bundle_manifest(out_dir / "manifest.json")
    assert Path(lib2.path).name in verified

    # Tampering with a copy of the compiled .so must fail SHA-256 verification
    tamper_dir = tmp_path / "tampered_core"
    tamper_dir.mkdir()
    so_path = Path(lib2.path)
    (tamper_dir / "manifest.json").write_bytes(
        (out_dir / "manifest.json").read_bytes()
    )
    (tamper_dir / so_path.name).write_bytes(so_path.read_bytes() + b"\x00")
    for fname in verified:
        if fname != so_path.name and (out_dir / fname).is_file():
            (tamper_dir / fname).write_bytes((out_dir / fname).read_bytes())
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        verify_bundle_manifest(tamper_dir / "manifest.json")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        load_native_bundle(
            "core", output_dir=tamper_dir, auto_build=False, verify_sha256=True
        )


def test_build_wasm_bundle_and_manifest(tmp_path: Path) -> None:
    """Emit a freestanding WebAssembly bundle and verify its manifest."""
    out_dir = tmp_path / "wasm_core"
    artifact = build_native_bundle(
        "core",
        output_dir=out_dir,
        target="wasm",
    )
    manifest_path = Path(artifact.manifest_path)
    assert manifest_path.is_file()
    assert Path(artifact.wasm_c_path).is_file()
    verified = verify_bundle_manifest(manifest_path)
    assert Path(artifact.wasm_c_path).name in verified


def test_external_c_aot_module_bridge_and_unverified_provenance(
    tmp_path: Path,
) -> None:
    """Bundle an external C99 helper via ``AOTExternalCModule`` with honest tags."""
    if find_c_compiler() is None:
        pytest.skip("No C99 compiler available")

    c_src = (
        "#include <stdint.h>\n"
        "void scale_vec_f64(int64_t n, const double *x, double alpha, double *y) {\n"
        "    for (int64_t i = 0; i < n; ++i) {\n"
        "        y[i] = alpha * x[i];\n"
        "    }\n"
        "}\n"
    )
    funcs = (
        {
            "name": "scale_vec_f64",
            "arg_names": ("n", "x", "alpha", "y"),
            "arg_dtypes": ("int64", "const double *", "double", "double *"),
        },
    )
    out_dir = tmp_path / "ext_helper"
    artifact = compile_external_c_aot_library(
        "vol_ext_scale",
        c_src,
        funcs,
        output_dir=out_dir,
        march_native=False,
        description="Unit-test external C99 helper",
    )
    manifest = json.loads(Path(artifact.manifest_path).read_text(encoding="utf-8"))
    ext_funcs = manifest.get("external_functions", [])
    assert len(ext_funcs) == 1
    assert ext_funcs[0]["name"] == "scale_vec_f64"
    assert ext_funcs[0]["evidence"] == "external-c-unverified"

    lib = load_verified_aot_library(artifact.shared_lib_path)
    x = np.array([1.5, -2.0, 4.0], dtype=np.float64)
    y = np.zeros_like(x)
    lib.scale_vec_f64(n=x.size, x=x, alpha=3.0, y=y)
    np.testing.assert_allclose(y, 3.0 * x)

    # Also exercise direct build_external_c_aot_library WASM emission
    wasm_art = build_external_c_aot_library(
        "vol_ext_scale",
        c_src,
        funcs,
        output_dir=tmp_path / "ext_helper_wasm",
        target="wasm",
    )
    assert Path(wasm_art.wasm_c_path).is_file()


def test_cli_build_and_verify(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Exercise ``volumential build --target native|wasm --verify`` & ``verify``."""
    wasm_dir = tmp_path / "cli_wasm"
    rc_w = cli_main(
        [
            "build",
            "--target",
            "wasm",
            "--bundle",
            "core",
            "--output-dir",
            str(wasm_dir),
            "--verify",
            "--json",
        ]
    )
    assert rc_w == 0
    payload_w = json.loads(capsys.readouterr().out)
    assert payload_w["target"] == "wasm"
    assert payload_w["verified_artifacts"]

    rc_v = cli_main(["verify", str(wasm_dir / "manifest.json")])
    assert rc_v == 0
    assert "OK:" in capsys.readouterr().out

    if find_c_compiler() is not None:
        nat_dir = tmp_path / "cli_native"
        rc_n = cli_main(
            [
                "build",
                "--target",
                "native",
                "--bundle",
                "core",
                "--output-dir",
                str(nat_dir),
                "--no-march-native",
                "--verify",
                "--json",
            ]
        )
        assert rc_n == 0
        payload_n = json.loads(capsys.readouterr().out)
        assert Path(payload_n["shared_library"]).is_file()


def test_custom_bundle_registration() -> None:
    """Higher layers can register custom AOT bundles without modifying Layer 0."""
    spec = NativeBundleSpec(
        name="test_custom_dummy",
        description="Dummy spec",
        build_kernels=lambda _t: {},
    )
    register_aot_kernel_group(spec, overwrite=True)
    assert "test_custom_dummy" in list_aot_kernel_groups()
