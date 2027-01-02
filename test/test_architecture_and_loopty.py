# SPDX-License-Identifier: MIT
"""CI architecture, zero-raw-loopy, and full Loopty obligation quality gates.

Enforces three repository-wide invariants without requiring an OpenCL device:

1. **Strict acyclic layering** across ``volumential/``:
   ``_runtime`` / ``version`` (Layer 0) -> ``kernels`` (Layer 1A) &
   ``tree`` (Layer 1B) -> ``mesh`` (Layer 2) -> ``tables`` (Layer 3) ->
   ``fmm`` (Layer 4A) & ``dmk`` (Layer 4B) ->
   ``source`` (Layer 5A) & ``extensions`` (Layer 5B).
2. **Zero raw ``loopy`` / ``make_kernel``** anywhere under ``volumential/``
   except the single justified dynamic symbolic Duffy AST compiler in
   ``volumential/tables/table.py``.
3. **Complete Loopty 0.11 obligation & schedule discharge** (0 ``REFUTED``) for
   every top-level ``@kernel`` across all 6 kernel modules in ``volumential/``,
   plus an exhaustiveness check ensuring newly added ``@kernel`` definitions
   cannot bypass the gate, and static GPU performance budget gates via
   :func:`loopty.tools.assert_perf_budget`.
"""

from __future__ import annotations

import ast
import importlib
from pathlib import Path
from typing import Any

import numpy as np
from lanky.ledger import Status
from loopty import IslOracle, Kernel as LooptyKernel, decided_facts
from loopty.perf.tools import assert_perf_budget

import volumential
from volumential._runtime import tensor_ops
from volumential.dmk import ops as dmk_ops
from volumential.fmm import list4 as fmm_list4
from volumential.fmm.pde_conforming import kernels as pde_kernels
from volumential.mesh import (
    _tree_kernels as mesh_tree_kernels,
    interpolation as mesh_interp,
)
from volumential.tables import list1 as tables_list1, orbit_kernels
from volumential.tables.identity import family, family_kernels


_VOLUMENTIAL_ROOT = Path(volumential.__file__).resolve().parent

# Explicit architectural layer assignment: (layer_rank, sibling_group)
# Imports are strictly allowed only to:
#   - strictly lower layers (target_rank < source_rank), OR
#   - the exact same (layer_rank, sibling_group).
_LAYER_MAP: dict[str, tuple[int, str]] = {
    "version": (0, "version"),
    "_runtime": (0, "_runtime"),
    "_native": (0, "_runtime"),
    "kernels": (1, "kernels"),
    "tree": (1, "tree"),
    "mesh": (2, "mesh"),
    "tables": (3, "tables"),
    "fmm": (4, "fmm"),
    "dmk": (4, "dmk"),
    "solvers": (5, "solvers"),
    "source": (5, "source"),
    "extensions": (5, "extensions"),
    "__main__": (6, "cli"),
}

# Zero files under volumential/ are permitted to import raw ``loopy`` or call
# ``make_kernel`` (volumential/tables/table.py migrated to Loopty @kernel).
_ALLOWED_RAW_LOOPY_FILES: frozenset[str] = frozenset()

# Zero Layer-0 runtime files are exempted from the ad-hoc C99 / CDLL ratchet:
# all native compilation goes through Loopty (`loopty.backends.native_c` /
# `loopty.backends.aot`), and `volumential/_runtime/native_compile.py` retains
# only private cache, ISA fingerprint, and verified AOT loader helpers.
_SANCTIONED_NATIVE_RUNTIME_FILES: frozenset[str] = frozenset()

# Zero files under volumential/ are permitted to use raw C99 subprocess
# compilers or ctypes.CDLL harnesses (all external FFI uses @loopty.foreign).
_ALLOWED_LEGACY_NATIVE_C_FILES: frozenset[str] = frozenset()

# Permanent shrinking allowlist of non-solver infrastructure modules permitted
# to use raw embedded C99 AOT compilation (``AOTExternalCModule`` /
# ``build_external_c_aot_library``). Zero solver modules are allowed.
_ALLOWED_RAW_EMBEDDED_C99_FILES: frozenset[str] = frozenset(
    {
        "_native/builder.py",
        "_runtime/native_compile.py",
        "dmk/_flatiron_bdmk_probe.py",
    }
)

# Permanent monolith ratchet: every Python module under volumential/ must stay
# strictly below 1,500 lines (zero allowlist).
_MAX_MODULE_LINES: int = 1500

_KERNEL_MODULES = (
    "volumential._runtime.tensor_ops",
    "volumential.tables.identity.family_kernels",
    "volumential.tables.list1",
    "volumential.tables.orbit_kernels",
    "volumential.mesh.interpolation",
    "volumential.mesh._tree_kernels",
    "volumential.fmm.list4",
    "volumential.fmm.pde_conforming.kernels",
    "volumential.dmk.ops",
)


def _module_top_component(module_name: str) -> str | None:
    """Return the first subpackage/module name below ``volumential``."""
    parts = module_name.split(".")
    if parts[0] != "volumential":
        return None
    return parts[1] if len(parts) > 1 else None


def _file_to_module_name(path: Path) -> str:
    """Convert a ``.py`` path inside ``volumential/`` to its dotted module name."""
    rel = path.relative_to(_VOLUMENTIAL_ROOT.parent)
    parts = list(rel.with_suffix("").parts)
    if parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts)


def _resolve_imported_volumential_targets(
    path: Path, tree: ast.AST
) -> list[tuple[int, str]]:
    """Return ``(lineno, target_module)`` for each ``volumential`` import."""
    mod_name = _file_to_module_name(path)
    is_pkg = path.name == "__init__.py"
    pkg_parts = mod_name.split(".") if is_pkg else mod_name.split(".")[:-1]

    targets: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                name = alias.name
                if name == "volumential" or name.startswith("volumential."):
                    targets.append((node.lineno, name))
        elif isinstance(node, ast.ImportFrom):
            if node.level > 0:
                up = node.level - 1
                base = pkg_parts[: len(pkg_parts) - up] if up else list(pkg_parts)
                if node.module:
                    resolved = ".".join([*base, node.module])
                else:
                    resolved = ".".join(base)
                if resolved == "volumential" or resolved.startswith("volumential."):
                    if resolved == "volumential":
                        for alias in node.names:
                            targets.append(
                                (node.lineno, f"volumential.{alias.name}")
                            )
                    else:
                        targets.append((node.lineno, resolved))
            elif node.module and (
                node.module == "volumential"
                or node.module.startswith("volumential.")
            ):
                if node.module == "volumential":
                    for alias in node.names:
                        targets.append((node.lineno, f"volumential.{alias.name}"))
                else:
                    targets.append((node.lineno, node.module))
    return targets


def test_strict_acyclic_layering() -> None:
    """Verify strict acyclic layer boundaries across all ``volumential/`` modules."""
    py_files = sorted(_VOLUMENTIAL_ROOT.rglob("*.py"))
    assert py_files

    violations: list[str] = []
    graph: dict[str, set[str]] = {}

    for path in py_files:
        rel = path.relative_to(_VOLUMENTIAL_ROOT.parent).as_posix()
        mod_name = _file_to_module_name(path)
        src_comp = _module_top_component(mod_name)
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=rel)

        if src_comp is None:
            # Top-level ``volumential/__init__.py`` may re-export from any layer.
            continue

        assert src_comp in _LAYER_MAP, (
            f"Unregistered top-level module/package {src_comp!r} in {rel}; "
            "assign it an architectural layer in _LAYER_MAP."
        )
        src_rank, src_group = _LAYER_MAP[src_comp]

        for lineno, target_mod in _resolve_imported_volumential_targets(path, tree):
            tgt_comp = _module_top_component(target_mod)
            if tgt_comp is None:
                violations.append(
                    f"{rel}:{lineno}: subpackage imports root 'volumential' directly"
                )
                continue
            if tgt_comp not in _LAYER_MAP:
                continue
            tgt_rank, tgt_group = _LAYER_MAP[tgt_comp]
            graph.setdefault(src_group, set()).add(tgt_group)

            # Layer 0 siblings: _runtime and version must not depend on each other
            # upward; same rank requires same sibling group.
            if tgt_rank > src_rank:
                violations.append(
                    f"{rel}:{lineno}: upward import from Layer {src_rank} "
                    f"({src_group}) to Layer {tgt_rank} ({tgt_group}) "
                    f"via {target_mod}"
                )
            elif tgt_rank == src_rank and tgt_group != src_group:
                violations.append(
                    f"{rel}:{lineno}: forbidden cross-sibling import at Layer "
                    f"{src_rank} from {src_group!r} to {tgt_group!r} "
                    f"via {target_mod}"
                )

    assert not violations, "Layering violations found:\n" + "\n".join(violations)

    # Confirm source.py sits at Layer 5A and nothing below Layer 5 imports it.
    for group, deps in graph.items():
        if group != "source":
            assert "source" not in deps, (
                f"Module group {group!r} must not import Layer-5A 'source'"
            )


def test_no_monolith_modules_across_volumential() -> None:
    """Every ``.py`` file under ``volumential/`` must stay strictly < 1,500 LOC."""
    py_files = sorted(_VOLUMENTIAL_ROOT.rglob("*.py"))
    assert py_files

    offenders: list[tuple[int, str]] = []
    for path in py_files:
        n_lines = len(path.read_text(encoding="utf-8").splitlines())
        if n_lines >= _MAX_MODULE_LINES:
            rel = path.relative_to(_VOLUMENTIAL_ROOT.parent).as_posix()
            offenders.append((n_lines, rel))

    offenders.sort(reverse=True)
    assert not offenders, (
        f"Monolith modules >= {_MAX_MODULE_LINES} lines found under volumential/ "
        "(zero allowlist; split into cohesive private submodules):\n"
        + "\n".join(f"  {n:5d} {rel}" for n, rel in offenders)
    )


def test_zero_raw_loopy_across_volumential() -> None:
    """Zero modules in ``volumential/`` may import ``loopy`` or ``make_kernel``."""
    py_files = sorted(_VOLUMENTIAL_ROOT.rglob("*.py"))
    assert py_files

    violations: list[str] = []
    for path in py_files:
        rel = path.relative_to(_VOLUMENTIAL_ROOT.parent).as_posix()
        if rel in _ALLOWED_RAW_LOOPY_FILES:
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=rel)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name == "loopy" or alias.name.startswith("loopy."):
                        violations.append(
                            f"{rel}:{node.lineno}: import {alias.name}"
                        )
            elif isinstance(node, ast.ImportFrom):
                if node.module and (
                    node.module == "loopy" or node.module.startswith("loopy.")
                ):
                    violations.append(
                        f"{rel}:{node.lineno}: from {node.module} import ..."
                    )
            elif isinstance(node, ast.Attribute) and node.attr == "make_kernel":
                violations.append(f"{rel}:{node.lineno}: .make_kernel reference")

    assert not violations, (
        "Disallowed raw loopy or make_kernel usage under volumential/:\n"
        + "\n".join(violations)
    )


def test_zero_private_loopty_imports_across_volumential() -> None:
    """Zero modules in ``volumential/`` may import ``loopty.*._*`` internals."""
    py_files = sorted(_VOLUMENTIAL_ROOT.rglob("*.py"))
    assert py_files

    forbidden_internal_modules = frozenset(
        {
            "loopty.ir.contract",
            "loopty.backends.c_isa_simd",
        }
    )
    violations: list[str] = []
    for path in py_files:
        rel = path.relative_to(_VOLUMENTIAL_ROOT.parent).as_posix()
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=rel)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if not alias.name.startswith("loopty."):
                        continue
                    parts = alias.name.split(".")
                    if any(p.startswith("_") for p in parts) or (
                        alias.name in forbidden_internal_modules
                    ):
                        violations.append(
                            f"{rel}:{node.lineno}: import {alias.name}"
                        )
            elif isinstance(node, ast.ImportFrom) and node.module:
                mod = node.module
                if mod != "loopty" and not mod.startswith("loopty."):
                    continue
                mod_parts = mod.split(".")
                if any(p.startswith("_") for p in mod_parts) or (
                    mod in forbidden_internal_modules
                ):
                    violations.append(f"{rel}:{node.lineno}: from {mod} import ...")
                for alias in node.names:
                    if alias.name.startswith("_"):
                        violations.append(
                            f"{rel}:{node.lineno}: from {mod} import {alias.name}"
                        )

    assert not violations, (
        "Disallowed private/internal loopty imports under volumential/:\n"
        + "\n".join(violations)
    )


def test_duffy_multistage_and_wideband_rationale() -> None:
    """Verify Duffy @kernels, LIR/Loopy multi-stage kernels, and wideband audit."""
    from volumential._runtime import native_c_backend as ncb
    from volumential.fmm import (
        _wideband_2d_kernels as wb2,
        _wideband_3d_kernels as wb3,
    )
    from volumential.tables import table as tbl_mod

    oracle = IslOracle()

    # 1. All 4 Duffy Loopty @kernels discharge across c/opencl/wasm (real & complex).
    checked_duffy: set[str] = set()
    for acc_dt in ("<f8", "<c16"):
        s_c = tbl_mod.duffy_quad_accum_schedule(2, 1, "<f8", acc_dt, target="c")
        s_cl = tbl_mod.duffy_quad_accum_schedule(
            2, 1, "<f8", acc_dt, target="opencl"
        )
        s_w = tbl_mod.duffy_quad_accum_schedule(2, 1, "<f8", acc_dt, target="wasm")
        assert s_c.buildable == (True, ""), (1, acc_dt, "c", s_c.buildable)
        assert s_cl.buildable == (True, ""), (1, acc_dt, "opencl", s_cl.buildable)
        assert s_w.buildable == (True, ""), (1, acc_dt, "wasm", s_w.buildable)
        if acc_dt == "<f8":
            _assert_all_obligations_decided(
                oracle,
                tbl_mod.duffy_quad_accum_const_kernel.specialize(
                    T_duffy_acc=np.dtype(acc_dt)
                ),
                [s_c],
                checked_duffy,
                base_name=tbl_mod.duffy_quad_accum_const_kernel.term.name,
            )
        else:
            for fact in s_c.facts():
                assert fact.status is not Status.REFUTED, fact
        for dim, knl in (
            (1, tbl_mod.duffy_quad_accum_1d_kernel),
            (2, tbl_mod.duffy_quad_accum_2d_kernel),
            (3, tbl_mod.duffy_quad_accum_3d_kernel),
        ):
            sc = tbl_mod.duffy_quad_accum_schedule(
                dim, 3, "<f8", acc_dt, target="c"
            )
            scl = tbl_mod.duffy_quad_accum_schedule(
                dim, 3, "<f8", acc_dt, target="opencl"
            )
            sw = tbl_mod.duffy_quad_accum_schedule(
                dim, 3, "<f8", acc_dt, target="wasm"
            )
            assert sc.buildable == (True, ""), (dim, acc_dt, "c", sc.buildable)
            assert scl.buildable == (True, ""), (
                dim,
                acc_dt,
                "opencl",
                scl.buildable,
            )
            assert sw.buildable == (True, ""), (dim, acc_dt, "wasm", sw.buildable)
            if acc_dt == "<f8":
                _assert_all_obligations_decided(
                    oracle,
                    knl.specialize(
                        T_duffy_geom=np.float64,
                        T_duffy_acc=np.dtype(acc_dt),
                        q_ord=3,
                    ),
                    [sc],
                    checked_duffy,
                    base_name=knl.term.name,
                )
            else:
                for fact in sc.facts():
                    assert fact.status is not Status.REFUTED, fact

    # 2. Multi-stage 2D/3D separable tensor contraction compiles and matches
    #    reference parity under both loopy and lir backends.
    if ncb.native_c_available():
        rng = np.random.default_rng(42)
        x2 = rng.standard_normal((8, 3, 4))
        mats2 = [rng.standard_normal((4, s)) for s in (3, 4)]
        ref2 = np.einsum("oi,pj,bij->bop", mats2[0], mats2[1], x2)
        x3 = rng.standard_normal((8, 3, 4, 3))
        mats3 = [rng.standard_normal((4, s)) for s in (3, 4, 3)]
        ref3 = np.einsum("oi,pj,qk,bijk->bopq", mats3[0], mats3[1], mats3[2], x3)
        for backend in ("loopy", "lir"):
            stage2 = ncb._tensor_contract_2d_stage_native_c_kernel("<f8", backend)
            out2 = np.empty((8, 4, 4), dtype=np.float64)
            stage2(x=x2, mat0=mats2[0], mat1=mats2[1], out=out2)
            np.testing.assert_allclose(out2, ref2, rtol=1e-13, atol=1e-13)
            stage3 = ncb._tensor_contract_3d_stage_native_c_kernel("<f8", backend)
            out3 = np.empty((8, 4, 4, 4), dtype=np.float64)
            stage3(x=x3, mat0=mats3[0], mat1=mats3[1], mat2=mats3[2], out=out3)
            np.testing.assert_allclose(out3, ref3, rtol=1e-13, atol=1e-13)

    # 3. Every wideband AOTExternalCFunc carries an explicit audit rationale.
    specs_2d = {spec["name"] for spec in wb2._wideband_2d_ext_func_specs()}
    specs_3d = {spec["name"] for spec in wb3._wideband_3d_ext_func_specs()}
    assert specs_2d == set(wb2.EXTERNAL_C_HELPER_RATIONALE)
    assert specs_3d == set(wb3.EXTERNAL_C_HELPER_RATIONALE)
    assert all(v.strip() for v in wb2.EXTERNAL_C_HELPER_RATIONALE.values())
    assert all(v.strip() for v in wb3.EXTERNAL_C_HELPER_RATIONALE.values())


def test_zero_raw_reduction_kernel_across_volumential() -> None:
    """No module under ``volumential/`` may use raw ``ReductionKernel``."""
    py_files = sorted(_VOLUMENTIAL_ROOT.rglob("*.py"))
    violations: list[str] = []
    for path in py_files:
        rel = path.relative_to(_VOLUMENTIAL_ROOT.parent).as_posix()
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=rel)
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.ImportFrom)
                and node.module == "pyopencl.reduction"
            ):
                violations.append(
                    f"{rel}:{node.lineno}: from pyopencl.reduction import ..."
                )
            elif isinstance(node, ast.Name) and node.id == "ReductionKernel":
                violations.append(f"{rel}:{node.lineno}: ReductionKernel reference")
            elif isinstance(node, ast.Attribute) and node.attr == "ReductionKernel":
                violations.append(f"{rel}:{node.lineno}: .ReductionKernel reference")
    assert not violations, (
        "Disallowed raw ReductionKernel usage:\n" + "\n".join(violations)
    )


def test_legacy_native_c_allowlist_ratchet() -> None:
    """Lock legacy raw-C99/CDLL harnesses so no new ad-hoc compiler glue is added."""
    import volumential._runtime as rt_mod
    from volumential._runtime import native_compile as nc_mod

    py_files = sorted(_VOLUMENTIAL_ROOT.rglob("*.py"))
    assert py_files
    assert (_VOLUMENTIAL_ROOT / "AGENTS.md").is_file()

    retired_c99_harness_symbols = frozenset(
        {
            "CachedNativeLibrary",
            "DEFAULT_OPENMP_FAST_FLAGS",
            "DEFAULT_OPENMP_UNROLL_FLAGS",
            "NativeLibraryInfo",
            "compile_and_load_c99_library",
            "compiler_version_banner",
            "find_c99_compiler",
            "probe_c99_compiler",
        }
    )
    for sym in sorted(retired_c99_harness_symbols):
        assert not hasattr(nc_mod, sym), (
            f"Retired ad-hoc C99 harness symbol {sym!r} must not exist on "
            "volumential._runtime.native_compile"
        )
        assert not hasattr(rt_mod, sym), (
            f"Retired ad-hoc C99 harness symbol {sym!r} must not be exported "
            "from volumential._runtime"
        )

    forbidden_symbols = retired_c99_harness_symbols | {"CDLL"}
    compiler_tokens = ("gcc", "clang", "-shared", "-std=c99")
    found_legacy: set[str] = set()
    violations: list[str] = []

    for path in py_files:
        rel = path.relative_to(_VOLUMENTIAL_ROOT.parent).as_posix()
        if rel in _SANCTIONED_NATIVE_RUNTIME_FILES:
            continue
        source = path.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=rel)
        hits: list[str] = []
        has_subprocess = False
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name == "subprocess":
                        has_subprocess = True
            elif isinstance(node, ast.ImportFrom):
                if node.module == "subprocess":
                    has_subprocess = True
                for alias in node.names:
                    if alias.name in forbidden_symbols:
                        hits.append(f"L{node.lineno}: import {alias.name}")
            elif isinstance(node, ast.Attribute) and node.attr in forbidden_symbols:
                hits.append(f"L{node.lineno}: .{node.attr}")
            elif isinstance(node, ast.Name) and node.id in forbidden_symbols:
                hits.append(f"L{node.lineno}: {node.id}")
        if has_subprocess and any(tok in source for tok in compiler_tokens):
            hits.append("subprocess C compiler invocation")
        if hits:
            found_legacy.add(rel)
            if rel not in _ALLOWED_LEGACY_NATIVE_C_FILES:
                violations.append(f"{rel}: {', '.join(hits[:4])}")

    assert not violations, (
        "Disallowed ad-hoc raw C99 / ctypes.CDLL harness under volumential/:\n"
        + "\n".join(violations)
    )
    stale = _ALLOWED_LEGACY_NATIVE_C_FILES - found_legacy
    assert not stale, (
        "Remove already-migrated files from _ALLOWED_LEGACY_NATIVE_C_FILES "
        f"(ratchet must only shrink): {sorted(stale)}"
    )


def test_zero_raw_embedded_c99_solver_modules() -> None:
    """Zero solver modules under ``volumential/`` may use raw embedded C99 AOT."""
    py_files = sorted(_VOLUMENTIAL_ROOT.rglob("*.py"))
    assert py_files

    target_symbols = frozenset(
        {
            "AOTExternalCModule",
            "build_external_c_aot_library",
            "compile_external_c_aot_library",
        }
    )
    found_files: set[str] = set()
    violations: list[str] = []

    for path in py_files:
        rel = path.relative_to(_VOLUMENTIAL_ROOT).as_posix()
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=rel)
        local_aliases: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                for alias in node.names:
                    if alias.name in target_symbols:
                        local_aliases.add(alias.asname or alias.name)

        watched_names = target_symbols | local_aliases
        hits: list[str] = []
        for node in ast.walk(tree):
            if isinstance(
                node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
            ):
                if node.name in target_symbols:
                    hits.append(f"L{node.lineno}: def {node.name}")
            elif isinstance(node, ast.Name) and node.id in watched_names:
                hits.append(f"L{node.lineno}: {node.id}")
            elif isinstance(node, ast.Attribute) and node.attr in target_symbols:
                hits.append(f"L{node.lineno}: .{node.attr}")

        if hits:
            found_files.add(rel)
            if rel not in _ALLOWED_RAW_EMBEDDED_C99_FILES:
                violations.append(f"{rel}: {', '.join(hits[:4])}")

    assert not violations, (
        "Disallowed raw embedded C99 AOT usage (`AOTExternalCModule` / "
        "`build_external_c_aot_library` / `compile_external_c_aot_library`) "
        "outside non-solver infrastructure:\n" + "\n".join(violations)
    )
    stale = _ALLOWED_RAW_EMBEDDED_C99_FILES - found_files
    assert not stale, (
        "Remove already-migrated files from _ALLOWED_RAW_EMBEDDED_C99_FILES "
        f"(ratchet must only shrink): {sorted(stale)}"
    )


def test_wave_r2b_sog_and_fast_native_kernels_discharged() -> None:
    """Every Wave-R2b SOG and fast_native Loopty ``@kernel`` discharges cleanly."""
    from volumential.fmm import (
        _fast_native_kernels as fn_knls,
        _list1_sog_kernels as sog_knls,
    )

    oracle = IslOracle()

    # 1. All 12 symbolic SOG kernels (even/odd, multi-target c/opencl/wasm)
    sog_checked: set[str] = set()
    for (kind, is_odd), kern in sog_knls._SOG_KERNELS.items():
        s_c = sog_knls.sog_schedule(kind, "<f8", target="c", is_odd=is_odd)
        s_cl = sog_knls.sog_schedule(kind, "<f8", target="opencl", is_odd=is_odd)
        s_w = sog_knls.sog_schedule(kind, "<f8", target="wasm", is_odd=is_odd)
        assert s_c.buildable == (True, ""), (kind, is_odd, s_c.buildable)
        assert s_cl.buildable == (True, ""), (kind, is_odd, s_cl.buildable)
        assert s_w.buildable == (True, ""), (kind, is_odd, s_w.buildable)
        _assert_all_obligations_decided(
            oracle,
            kern.specialize(T_sog=np.float64),
            [s_c],
            sog_checked,
            base_name=kern.term.name,
        )
    sog_discovered = {
        obj.term.name
        for obj in vars(sog_knls).values()
        if isinstance(obj, LooptyKernel)
    }
    assert sog_discovered == sog_checked

    # 2. All 16 fast_native Loopty kernels (multi-target c/opencl/wasm)
    fn_checked: set[str] = set()
    for kind, base_kern in fn_knls._FAST_NATIVE_KERNELS.items():
        s_c = fn_knls.fast_native_schedule(kind, "<f8", target="c")
        s_cl = fn_knls.fast_native_schedule(kind, "<f8", target="opencl")
        s_w = fn_knls.fast_native_schedule(kind, "<f8", target="wasm")
        assert s_c.buildable == (True, ""), (kind, "c", s_c.buildable)
        assert s_cl.buildable == (True, ""), (kind, "opencl", s_cl.buildable)
        assert s_w.buildable == (True, ""), (kind, "wasm", s_w.buildable)
        for fact in s_c.facts():
            assert fact.status is not Status.REFUTED, (kind, fact)
            if fact.kind != "assumption":
                assert fact.status is Status.DECIDED, (kind, fact)
        fn_checked.add(base_kern.term.name)
    fn_discovered = {
        obj.term.name
        for obj in vars(fn_knls).values()
        if isinstance(obj, LooptyKernel)
    }
    assert fn_discovered == fn_checked


def test_wave_r2e_surface_bie_uts_and_bbq_kernels_discharged() -> None:
    """Every Wave-R2e surface-BIE, universal-TS, and BBQ ``@kernel`` discharges."""
    from volumential.fmm import (
        _bbq_kernels as bbq_knls,
        _surface_bie_kernels as sbie_knls,
        _universal_ts_kernels as uts_knls,
    )

    def _check_term_and_sched(spec_kern: Any, sched_c: Any, label: Any) -> None:
        term_facts = decided_facts(spec_kern.term)
        assert term_facts, f"expected non-empty facts for {label}"
        for fact in term_facts:
            assert fact.status is not Status.REFUTED, (label, fact)
            assert fact.status in (Status.DECIDED, Status.ASSUMED), (label, fact)
        for fact in sched_c.facts():
            assert fact.status is not Status.REFUTED, (label, fact)
            if fact.kind != "assumption":
                assert fact.status in (
                    Status.DECIDED,
                    Status.ASSUMED,
                    Status.TESTED,
                ), (label, fact)

    # 1. All 9 surface-BIE Loopty kernels (real & split-complex, c/opencl/wasm)
    sbie_checked: set[str] = set()
    for kind, base_kern in sbie_knls._SURFACE_BIE_KERNELS.items():
        dts = ("<f8", "<c16") if kind in sbie_knls._COMPLEX_ELIGIBLE else ("<f8",)
        for dt in dts:
            s_c = sbie_knls.surface_bie_schedule(kind, dt, target="c")
            s_cl = sbie_knls.surface_bie_schedule(kind, dt, target="opencl")
            s_w = sbie_knls.surface_bie_schedule(kind, dt, target="wasm")
            assert s_c.buildable == (True, ""), (kind, dt, "c", s_c.buildable)
            assert s_cl.buildable == (True, ""), (kind, dt, "opencl", s_cl.buildable)
            assert s_w.buildable == (True, ""), (kind, dt, "wasm", s_w.buildable)
            spec_k = sbie_knls._specialize_surface_bie_kernel(kind, dt)
            _check_term_and_sched(spec_k, s_c, (kind, dt))
        sbie_checked.add(base_kern.term.name)
    sbie_discovered = {
        obj.term.name
        for obj in vars(sbie_knls).values()
        if isinstance(obj, LooptyKernel)
    }
    assert sbie_discovered == sbie_checked

    # 2. All 7 universal target-specific O(p) Loopty kernels (c/opencl/wasm)
    uts_checked: set[str] = set()
    for kind, base_kern in uts_knls._UNIVERSAL_TS_KERNELS.items():
        s_c = uts_knls.universal_ts_schedule(kind, "<f8", target="c", has_ord1=True)
        s_cl = uts_knls.universal_ts_schedule(
            kind, "<f8", target="opencl", has_ord1=True
        )
        s_w = uts_knls.universal_ts_schedule(
            kind, "<f8", target="wasm", has_ord1=True
        )
        assert s_c.buildable == (True, ""), (kind, "c", s_c.buildable)
        assert s_cl.buildable == (True, ""), (kind, "opencl", s_cl.buildable)
        assert s_w.buildable == (True, ""), (kind, "wasm", s_w.buildable)
        spec_k = uts_knls._specialize_uts_kernel(kind, "<f8", has_ord1=True)
        _check_term_and_sched(spec_k, s_c, kind)
        uts_checked.add(base_kern.term.name)
    uts_discovered = {
        obj.term.name
        for obj in vars(uts_knls).values()
        if isinstance(obj, LooptyKernel)
    }
    assert uts_discovered == uts_checked

    # 3. All 7 Fast BBQ Loopty kernels (real & split-complex, c/opencl/wasm)
    bbq_checked: set[str] = set()
    for kind, base_kern in bbq_knls._BBQ_KERNELS.items():
        dts = (
            ("<f8", "<c16") if kind in bbq_knls._BBQ_COMPLEX_ELIGIBLE else ("<f8",)
        )
        for dt in dts:
            s_c = bbq_knls.bbq_schedule(kind, dt, target="c")
            s_cl = bbq_knls.bbq_schedule(kind, dt, target="opencl")
            s_w = bbq_knls.bbq_schedule(kind, dt, target="wasm")
            assert s_c.buildable == (True, ""), (kind, dt, "c", s_c.buildable)
            assert s_cl.buildable == (True, ""), (kind, dt, "opencl", s_cl.buildable)
            assert s_w.buildable == (True, ""), (kind, dt, "wasm", s_w.buildable)
            spec_k = bbq_knls._specialize_bbq_kernel(kind, dt)
            _check_term_and_sched(spec_k, s_c, (kind, dt))
        bbq_checked.add(base_kern.term.name)
    bbq_discovered = {
        obj.term.name
        for obj in vars(bbq_knls).values()
        if isinstance(obj, LooptyKernel)
    }
    assert bbq_discovered == bbq_checked


def test_wave_r2c_adaptive_classical_pareto_kernels_discharged() -> None:
    """Every Wave-R2c adaptive, classical, and pareto ``@kernel`` discharges."""
    from volumential.fmm import (
        _adaptive_fmm_kernels as afmm_knls,
        _classical_kernels as cls_knls,
        _pareto_kernels as par_knls,
    )

    def _check_sched(sched_c: Any, label: Any) -> None:
        for fact in sched_c.facts():
            assert fact.status is not Status.REFUTED, (label, fact)
            if fact.kind != "assumption":
                assert fact.status in (
                    Status.DECIDED,
                    Status.ASSUMED,
                    Status.TESTED,
                ), (label, fact)

    # 1. All 33 adaptive native FMM Loopty kernels (100% C discharge + multi-target)
    afmm_checked: set[str] = set()
    afmm_mt = (
        "direct_p2p_3d",
        "list1_p2p_3d_laplace_chg_pg2",
        "fmm3d_p2m_real",
        "bessel2d_m2m_l2l_level",
    )
    for kind, base_kern in afmm_knls._ADAPTIVE_FMM_KERNELS.items():
        s_c = afmm_knls.adaptive_fmm_schedule(kind, "<f8", target="c")
        assert s_c.buildable == (True, ""), (kind, "c", s_c.buildable)
        _check_sched(s_c, ("adaptive", kind))
        if kind in afmm_mt:
            s_cl = afmm_knls.adaptive_fmm_schedule(kind, "<f8", target="opencl")
            s_w = afmm_knls.adaptive_fmm_schedule(kind, "<f8", target="wasm")
            assert s_cl.buildable == (True, ""), (kind, "opencl", s_cl.buildable)
            assert s_w.buildable == (True, ""), (kind, "wasm", s_w.buildable)
        afmm_checked.add(base_kern.term.name)
    afmm_discovered = {
        obj.term.name
        for obj in vars(afmm_knls).values()
        if isinstance(obj, LooptyKernel)
    }
    assert afmm_discovered == afmm_checked

    # 2. All 39 classical kernels (100% C discharge + multi-target)
    cls_checked: set[str] = set()
    cls_mt = (
        "direct_2d_laplace",
        "direct_3d_laplace_hess",
        "direct_3d_stokes",
        "direct_3d_maxwell",
    )
    for kind, base_kern in cls_knls._CLASSICAL_KERNELS.items():
        s_c = cls_knls.classical_schedule(kind, "<f8", target="c")
        assert s_c.buildable == (True, ""), (kind, "c", s_c.buildable)
        _check_sched(s_c, ("classical", kind))
        if kind in cls_mt:
            s_cl = cls_knls.classical_schedule(kind, "<f8", target="opencl")
            s_w = cls_knls.classical_schedule(kind, "<f8", target="wasm")
            assert s_cl.buildable == (True, ""), (kind, "opencl", s_cl.buildable)
            assert s_w.buildable == (True, ""), (kind, "wasm", s_w.buildable)
        cls_checked.add(base_kern.term.name)
    cls_discovered = {
        obj.term.name
        for obj in vars(cls_knls).values()
        if isinstance(obj, LooptyKernel)
    }
    assert cls_discovered == cls_checked

    # 3. All 45 Pareto volume FMM / BoxDMK kernels (100% C discharge + multi-target)
    par_checked: set[str] = set()
    par_mt = ("sog_1d_mats", "sog_accum_modes", "dmk_p2pw_axis", "sh_m2p")
    for kind, base_kern in par_knls._PARETO_KERNELS.items():
        s_c = par_knls.pareto_schedule(kind, "<f8", target="c")
        assert s_c.buildable == (True, ""), (kind, "c", s_c.buildable)
        _check_sched(s_c, ("pareto", kind))
        if kind in par_mt:
            s_cl = par_knls.pareto_schedule(kind, "<f8", target="opencl")
            s_w = par_knls.pareto_schedule(kind, "<f8", target="wasm")
            assert s_cl.buildable == (True, ""), (kind, "opencl", s_cl.buildable)
            assert s_w.buildable == (True, ""), (kind, "wasm", s_w.buildable)
        par_checked.add(base_kern.term.name)
    par_discovered = {
        obj.term.name
        for obj in vars(par_knls).values()
        if isinstance(obj, LooptyKernel)
    }
    assert par_discovered == par_checked


def _assert_all_obligations_decided(
    oracle: IslOracle,
    kern,
    schedules,
    checked_names: set[str],
    *,
    base_name: str | None = None,
) -> None:
    """Assert 0 REFUTED facts and every term/schedule obligation is decided."""
    checked_names.add(kern.term.name if base_name is None else base_name)
    term_facts = decided_facts(kern.term)
    assert term_facts, f"expected non-empty facts for {kern.term.name}"
    for fact in term_facts:
        assert fact.status is not Status.REFUTED, f"{kern.term.name}: {fact}"
        if fact.status is Status.DECIDED:
            continue
        assert fact.status is Status.ASSUMED, f"{kern.term.name}: {fact}"
        verdict = oracle.decide(fact.term)
        assert verdict.ok, (
            f"{kern.term.name} {fact.kind}: {fact.statement} -> {verdict}"
        )

    for sched in schedules:
        assert sched.buildable == (True, ""), (
            kern.term.name,
            sched,
            sched.buildable,
        )
        sched_facts = sched.facts()
        assert sched_facts, f"expected non-empty schedule facts for {kern.term.name}"
        for fact in sched_facts:
            assert fact.status is not Status.REFUTED, f"{kern.term.name}: {fact}"
            if fact.kind == "assumption":
                assert fact.status is Status.ASSUMED, f"{kern.term.name}: {fact}"
            else:
                assert fact.status is Status.DECIDED, f"{kern.term.name}: {fact}"


def _orbit_kernel_schedules():
    """The orbit fold and unfold kernels with their CPU and GPU schedules."""
    return (
        (
            orbit_kernels.orbit_axis_codes_kernel,
            orbit_kernels.orbit_axis_codes_schedule,
        ),
        (
            orbit_kernels.orbit_fold_product_kernel,
            orbit_kernels.orbit_fold_product_schedule,
        ),
        (
            orbit_kernels.orbit_fold_coset_kernel,
            orbit_kernels.orbit_fold_coset_schedule,
        ),
        (
            orbit_kernels.orbit_rank_to_position_kernel,
            orbit_kernels.orbit_rank_to_position_schedule,
        ),
        (
            orbit_kernels.orbit_unfold_kernel,
            orbit_kernels.orbit_unfold_schedule,
        ),
    )


def _check_orbit_kernels(oracle: IslOracle, checked: set[str]) -> None:
    """Discharge the index-map obligations of the orbit fold and unfold kernels."""
    for kern, sched_fn in _orbit_kernel_schedules():
        _assert_all_obligations_decided(
            oracle,
            kern,
            [sched_fn("cpu"), sched_fn("gpu", 16), sched_fn("gpu", 64)],
            checked,
        )


def test_orbit_fold_kernels_discharged() -> None:
    """The orbit fold and unfold kernels decide every bounds and writer fact."""
    checked: set[str] = set()
    _check_orbit_kernels(IslOracle(), checked)
    assert checked == {k.term.name for k, _ in _orbit_kernel_schedules()}


def test_all_volumential_loopty_kernels_discharged() -> None:
    """Every top-level Loopty 0.8 ``@kernel`` and schedule discharges cleanly."""
    oracle = IslOracle()
    checked: set[str] = set()

    # 1. Layer 0: volumential._runtime.tensor_ops (15 kernels)
    _assert_all_obligations_decided(
        oracle,
        tensor_ops.pack_int_to_inexact_kernel,
        [
            tensor_ops._pack_int_to_inexact_schedule("cpu"),
            tensor_ops._pack_int_to_inexact_schedule("gpu", 64),
        ],
        checked,
    )
    for take_real in (False, True):
        for accum in (False, True):
            _assert_all_obligations_decided(
                oracle,
                tensor_ops.contract_axis_kernel.specialize(
                    take_real=take_real, accumulate=accum
                ),
                [
                    tensor_ops.contract_axis_schedule("cpu").specialize(
                        take_real=take_real, accumulate=accum
                    ),
                    tensor_ops.contract_axis_schedule("gpu", 16).specialize(
                        take_real=take_real, accumulate=accum
                    ),
                    tensor_ops.contract_axis_schedule("gpu", 1, 16).specialize(
                        take_real=take_real, accumulate=accum
                    ),
                    tensor_ops.contract_axis_schedule("gpu", 4, 4).specialize(
                        take_real=take_real, accumulate=accum
                    ),
                ],
                checked,
                base_name=tensor_ops.contract_axis_kernel.term.name,
            )
            _assert_all_obligations_decided(
                oracle,
                tensor_ops.contract_last_axis_gpu_kernel.specialize(
                    take_real=take_real, accumulate=accum
                ),
                [
                    tensor_ops.contract_last_axis_gpu_schedule(
                        16, 16, 16
                    ).specialize(take_real=take_real, accumulate=accum),
                    tensor_ops.contract_last_axis_gpu_schedule(
                        64, 32, 8
                    ).specialize(take_real=take_real, accumulate=accum),
                ],
                checked,
                base_name=tensor_ops.contract_last_axis_gpu_kernel.term.name,
            )
    _assert_all_obligations_decided(
        oracle,
        tensor_ops.transpose_2d_kernel,
        [
            tensor_ops.transpose_2d_schedule("cpu"),
            tensor_ops.transpose_2d_schedule("gpu", 16),
            tensor_ops.transpose_2d_schedule("gpu", 4, 4),
        ],
        checked,
    )
    _assert_all_obligations_decided(
        oracle,
        tensor_ops.gather_boxes_kernel,
        [
            tensor_ops.gather_boxes_schedule("cpu"),
            tensor_ops.gather_boxes_schedule("gpu", 16),
            tensor_ops.gather_boxes_schedule("gpu", 1, 16),
            tensor_ops.gather_boxes_schedule("gpu", 4, 4),
        ],
        checked,
    )
    for accum in (False, True):
        _assert_all_obligations_decided(
            oracle,
            tensor_ops.scatter_boxes_kernel.specialize(accumulate=accum),
            [
                tensor_ops.scatter_boxes_schedule("cpu").specialize(accumulate=accum),
                tensor_ops.scatter_boxes_schedule("gpu", 16).specialize(
                    accumulate=accum
                ),
                tensor_ops.scatter_boxes_schedule("gpu", 1, 16).specialize(
                    accumulate=accum
                ),
                tensor_ops.scatter_boxes_schedule("gpu", 4, 4).specialize(
                    accumulate=accum
                ),
            ],
            checked,
            base_name=tensor_ops.scatter_boxes_kernel.term.name,
        )
        _assert_all_obligations_decided(
            oracle,
            tensor_ops.scatter_add_leaf_particles_kernel.specialize(accumulate=accum),
            [
                tensor_ops.scatter_add_leaf_particles_schedule("cpu").specialize(
                    accumulate=accum
                ),
                tensor_ops.scatter_add_leaf_particles_schedule("gpu", 16).specialize(
                    accumulate=accum
                ),
                tensor_ops.scatter_add_leaf_particles_schedule(
                    "gpu", 4, 4
                ).specialize(accumulate=accum),
            ],
            checked,
            base_name=tensor_ops.scatter_add_leaf_particles_kernel.term.name,
        )
    _assert_all_obligations_decided(
        oracle,
        tensor_ops.gather_leaf_particles_kernel,
        [
            tensor_ops.gather_leaf_particles_schedule("cpu", weighted=False),
            tensor_ops.gather_leaf_particles_schedule("gpu", 16, weighted=False),
            tensor_ops.gather_leaf_particles_schedule(
                "gpu", 4, weighted=False, outer_wg_size=4
            ),
        ],
        checked,
    )
    _assert_all_obligations_decided(
        oracle,
        tensor_ops.gather_leaf_particles_weighted_kernel,
        [
            tensor_ops.gather_leaf_particles_schedule("cpu", weighted=True),
            tensor_ops.gather_leaf_particles_schedule("gpu", 16, weighted=True),
            tensor_ops.gather_leaf_particles_schedule(
                "gpu", 4, weighted=True, outer_wg_size=4
            ),
        ],
        checked,
    )
    for kern, sched_fn in (
        (
            tensor_ops.copy_2d_contiguous_kernel,
            tensor_ops.copy_2d_contiguous_schedule,
        ),
        (
            tensor_ops.permute_leaf_local_kernel,
            tensor_ops.permute_leaf_local_schedule,
        ),
        (
            tensor_ops.permute_leaf_factored_kernel,
            tensor_ops.permute_leaf_factored_schedule,
        ),
        (
            tensor_ops.per_box_quantize_fp16_kernel,
            tensor_ops.per_box_quantize_fp16_schedule,
        ),
        (
            tensor_ops.per_box_unpack_fp16_kernel,
            tensor_ops.per_box_unpack_fp16_schedule,
        ),
        (
            tensor_ops.gather_unpack_fp16_boxes_kernel,
            tensor_ops.gather_unpack_fp16_boxes_schedule,
        ),
    ):
        _assert_all_obligations_decided(
            oracle,
            kern,
            [
                sched_fn("cpu"),
                sched_fn("gpu", 16),
                sched_fn("gpu", 1, 16),
                sched_fn("gpu", 4, 4),
            ],
            checked,
        )
    _assert_all_obligations_decided(
        oracle,
        tensor_ops.per_box_absmax_tiled_kernel,
        [
            tensor_ops.per_box_absmax_schedule("cpu"),
            tensor_ops.per_box_absmax_schedule("gpu"),
        ],
        checked,
    )
    for kern, sched_fn in (
        (
            tensor_ops.invert_permutation_kernel,
            tensor_ops.invert_permutation_schedule,
        ),
        (
            tensor_ops.count_out_of_range_kernel,
            tensor_ops.count_out_of_range_schedule,
        ),
        (
            tensor_ops.count_indexed_mismatch_kernel,
            tensor_ops.count_indexed_mismatch_schedule,
        ),
        (
            tensor_ops.modulo_int_kernel,
            tensor_ops.modulo_int_schedule,
        ),
        (
            tensor_ops.expand_csr_row_ids_kernel,
            tensor_ops.expand_csr_row_ids_schedule,
        ),
    ):
        _assert_all_obligations_decided(
            oracle,
            kern,
            [sched_fn("cpu"), sched_fn("gpu", 64)],
            checked,
        )

    for is_complex in (False, True):
        _assert_all_obligations_decided(
            oracle,
            tensor_ops.count_nonfinite_kernel.specialize(is_complex=is_complex),
            [
                tensor_ops.count_nonfinite_schedule("cpu").specialize(
                    is_complex=is_complex
                ),
                tensor_ops.count_nonfinite_schedule("gpu", 64).specialize(
                    is_complex=is_complex
                ),
            ],
            checked,
            base_name=tensor_ops.count_nonfinite_kernel.term.name,
        )

    # Fused 2D & 3D separable tensor contraction stage kernels and fused programs
    for stage_kern in (
        tensor_ops.contract_2d_s0_fwd,
        tensor_ops.contract_2d_s0_rev,
        tensor_ops.contract_3d_s0_fwd,
        tensor_ops.contract_3d_s1_fwd,
        tensor_ops.contract_3d_s0_rev,
        tensor_ops.contract_3d_s1_rev,
    ):
        _assert_all_obligations_decided(oracle, stage_kern, [], checked)
    for stage_kern in (
        tensor_ops.contract_2d_s1_fwd,
        tensor_ops.contract_2d_s1_rev,
        tensor_ops.contract_3d_s2_fwd,
        tensor_ops.contract_3d_s2_fwd_t,
        tensor_ops.contract_3d_s2_rev,
    ):
        for take_real in (False, True):
            for accum in (False, True):
                _assert_all_obligations_decided(
                    oracle,
                    stage_kern.specialize(take_real=take_real, accumulate=accum),
                    [],
                    checked,
                    base_name=stage_kern.term.name,
                )
    for s_in, s_out, x_dt, m_dt, o_dt in (
        ((9, 9, 9), (13, 13, 7), np.float64, np.complex128, np.complex128),
        ((13, 13, 7), (9, 9, 9), np.complex128, np.complex128, np.float64),
    ):
        for accum in (False, True):
            sched = tensor_ops.fused_3d_slab_contract_schedule(
                s_in,
                s_out,
                x_dtype=x_dt,
                mat_dtype=m_dt,
                out_dtype=o_dt,
                accumulate=accum,
                local_mem_budget=49152,
            )
            assert sched is not None
            assert sched.buildable == (True, ""), (
                s_in,
                s_out,
                accum,
                sched.buildable,
            )
            for fact in sched.facts():
                assert fact.status is not Status.REFUTED, fact
            checked.add(sched.kernel.default_entrypoint.name.split("__", 1)[0])
    for s_in, s_out, x_dt, m_dt, o_dt, take_real, accum in (
        (
            (9, 9, 9),
            (13, 13, 7),
            np.float64,
            np.complex128,
            np.complex128,
            False,
            False,
        ),
        (
            (9, 9, 9),
            (13, 13, 7),
            np.float64,
            np.complex128,
            np.complex128,
            False,
            True,
        ),
        (
            (14, 14, 14),
            (21, 21, 11),
            np.float64,
            np.complex128,
            np.complex128,
            False,
            False,
        ),
        (
            (13, 13, 7),
            (9, 9, 9),
            np.complex128,
            np.complex128,
            np.float64,
            True,
            True,
        ),
    ):
        plan = tensor_ops.fused_3d_box_contract_plan(
            s_in,
            s_out,
            x_dtype=x_dt,
            mat_dtype=m_dt,
            out_dtype=o_dt,
            accumulate=accum,
            local_mem_budget=49152,
        )
        assert plan is not None
        sched_box, n_c0_val = plan
        tile_m0_val = (s_out[0] + n_c0_val - 1) // n_c0_val
        _assert_all_obligations_decided(
            oracle,
            tensor_ops.contract_3d_box_fused.specialize(
                {
                    tensor_ops.T_x: x_dt,
                    tensor_ops.T_mat: m_dt,
                    tensor_ops.T_out: o_dt,
                },
                n0=s_in[0],
                n1=s_in[1],
                n2=s_in[2],
                m0=s_out[0],
                m1=s_out[1],
                m2=s_out[2],
                tile_m0=tile_m0_val,
                take_real=take_real,
                accumulate=accum,
            ),
            [sched_box],
            checked,
            base_name=tensor_ops.contract_3d_box_fused.term.name,
        )
    for ndim, s_in, s_out, x_dt, m_dt, o_dt, tf_kinds in (
        (
            2,
            (6, 6),
            (9, 5),
            np.float64,
            np.complex128,
            np.complex128,
            ("cpu", "gpu"),
        ),
        (
            2,
            (9, 5),
            (6, 6),
            np.complex128,
            np.complex128,
            np.float64,
            ("cpu", "gpu"),
        ),
        (
            3,
            (9, 9, 9),
            (13, 13, 7),
            np.float64,
            np.complex128,
            np.complex128,
            ("cpu", "gpu"),
        ),
        (
            3,
            (13, 13, 7),
            (9, 9, 9),
            np.complex128,
            np.complex128,
            np.float64,
            ("cpu",),
        ),
        (
            3,
            (6, 6, 4),
            (4, 6, 6),
            np.float64,
            np.float64,
            np.float64,
            ("cpu", "gpu"),
        ),
    ):
        for tf_kind in tf_kinds:
            sched = tensor_ops.fused_tensor_contract_schedule(
                ndim,
                s_in,
                s_out,
                x_dtype=x_dt,
                mat_dtype=m_dt,
                out_dtype=o_dt,
                transform_kind=tf_kind,
            )
            assert sched is not None
            assert sched.buildable == (True, ""), (
                ndim,
                s_in,
                s_out,
                tf_kind,
                sched.buildable,
            )
            for fact in sched.facts():
                assert fact.status is not Status.REFUTED, fact
            checked.add(sched.kernel.default_entrypoint.name.split("__", 1)[0])

    # 2. Layer 2: volumential.mesh.interpolation (12 kernels)
    _assert_all_obligations_decided(
        oracle,
        mesh_interp.from_meshmode_resampling,
        [
            mesh_interp.from_meshmode_resampling_schedule("cpu"),
            mesh_interp.from_meshmode_resampling_schedule("gpu", 64),
        ],
        checked,
    )
    for dim in (2, 3):
        _assert_all_obligations_decided(
            oracle,
            mesh_interp.from_meshmode_map.specialize(dim=dim),
            [
                mesh_interp.from_meshmode_map_schedule(dim, "cpu"),
                mesh_interp.from_meshmode_map_schedule(dim, "gpu", 64),
            ],
            checked,
            base_name=mesh_interp.from_meshmode_map.term.name,
        )
        _assert_all_obligations_decided(
            oracle,
            mesh_interp.from_meshmode_basis.specialize(dim=dim),
            [
                mesh_interp.from_meshmode_basis_schedule(dim, "cpu"),
                mesh_interp.from_meshmode_basis_schedule(dim, "gpu", 64),
            ],
            checked,
            base_name=mesh_interp.from_meshmode_basis.term.name,
        )
        _assert_all_obligations_decided(
            oracle,
            mesh_interp.simplex_lookup.specialize(dim=dim),
            [
                mesh_interp.simplex_lookup_schedule(dim, "cpu"),
                mesh_interp.simplex_lookup_schedule(dim, "gpu", 64),
            ],
            checked,
            base_name=mesh_interp.simplex_lookup.term.name,
        )
    for dim in (1, 2, 3):
        _assert_all_obligations_decided(
            oracle,
            mesh_interp.volume_interp_pair.specialize(dim=dim),
            [
                mesh_interp.volume_interp_pair_schedule(dim, "cpu"),
                mesh_interp.volume_interp_pair_schedule(dim, "gpu", 64),
            ],
            checked,
            base_name=mesh_interp.volume_interp_pair.term.name,
        )
    _assert_all_obligations_decided(
        oracle,
        mesh_interp.volume_interp_reduce,
        [
            mesh_interp.volume_interp_reduce_schedule("cpu"),
            mesh_interp.volume_interp_reduce_schedule("gpu", 64),
        ],
        checked,
    )
    for kern, sched_fn in (
        (mesh_interp.build_box_slot_idx, mesh_interp.build_box_slot_idx_schedule),
        (mesh_interp.remap_box_pot_idx, mesh_interp.remap_box_pot_idx_schedule),
        (
            mesh_interp.box_extents_from_levels,
            mesh_interp.box_extents_from_levels_schedule,
        ),
        (mesh_interp.build_tbox_slot_idx, mesh_interp.build_tbox_slot_idx_schedule),
        (mesh_interp.box_mode_invert, mesh_interp.box_mode_invert_schedule),
    ):
        _assert_all_obligations_decided(
            oracle,
            kern,
            [sched_fn("cpu"), sched_fn("gpu", 64)],
            checked,
        )
    for dim in (1, 2, 3):
        _assert_all_obligations_decided(
            oracle,
            mesh_interp.box_mode_match.specialize(dim=dim),
            [
                mesh_interp.box_mode_match_schedule(dim, "cpu"),
                mesh_interp.box_mode_match_schedule(dim, "gpu", 64),
            ],
            checked,
            base_name=mesh_interp.box_mode_match.term.name,
        )

    # 2b. Layer 2: volumential.mesh._tree_kernels (9 kernels)
    for kern, sched_fn in (
        (
            mesh_tree_kernels.tree_remap_boxes_kernel,
            mesh_tree_kernels.tree_remap_boxes_schedule,
        ),
        (
            mesh_tree_kernels.tree_fill_parent_ids_kernel,
            mesh_tree_kernels.tree_fill_parent_ids_schedule,
        ),
        (
            mesh_tree_kernels.tree_level_accumulate_counts_kernel,
            mesh_tree_kernels.tree_level_accumulate_counts_schedule,
        ),
        (
            mesh_tree_kernels.tree_level_propagate_dfs_starts_kernel,
            mesh_tree_kernels.tree_level_propagate_dfs_starts_schedule,
        ),
        (
            mesh_tree_kernels.tree_scale_box_ranges_kernel,
            mesh_tree_kernels.tree_scale_box_ranges_schedule,
        ),
        (
            mesh_tree_kernels.tree_scatter_leaf_order_kernel,
            mesh_tree_kernels.tree_scatter_leaf_order_schedule,
        ),
        (
            mesh_tree_kernels.tree_build_leaf_perms_kernel,
            mesh_tree_kernels.tree_build_leaf_perms_schedule,
        ),
        (
            mesh_tree_kernels.tree_reorder_leaf_axis_kernel,
            mesh_tree_kernels.tree_reorder_leaf_axis_schedule,
        ),
        (
            mesh_tree_kernels.tree_leaf_radii_kernel,
            mesh_tree_kernels.tree_leaf_radii_schedule,
        ),
        (
            mesh_tree_kernels.tree_leaf_axis_bbox_kernel,
            mesh_tree_kernels.tree_leaf_axis_bbox_schedule,
        ),
        (
            mesh_tree_kernels.tree_level_accumulate_bbox_kernel,
            mesh_tree_kernels.tree_level_accumulate_bbox_schedule,
        ),
    ):
        _assert_all_obligations_decided(
            oracle,
            kern,
            [sched_fn("cpu"), sched_fn("gpu", 128)],
            checked,
        )

    # 3. Layer 3: volumential.tables.list1 (6 kernels)
    _assert_all_obligations_decided(
        oracle,
        tables_list1.list1_box_disp_mass,
        [tables_list1.list1_box_disp_mass_schedule()],
        checked,
    )
    _assert_all_obligations_decided(
        oracle,
        tables_list1.list1_zero_targets,
        [
            tables_list1.list1_zero_targets_schedule("cpu"),
            tables_list1.list1_zero_targets_schedule("gpu"),
            tables_list1.list1_zero_targets_schedule("gpu", 16),
            tables_list1.list1_zero_targets_schedule("gpu", 4, 4),
        ],
        checked,
    )
    for accum in (False, True):
        _assert_all_obligations_decided(
            oracle,
            tables_list1.list1_add_disp.specialize(accumulate=accum),
            [
                tables_list1.list1_add_disp_schedule("cpu").specialize(
                    accumulate=accum
                ),
                tables_list1.list1_add_disp_schedule("gpu").specialize(
                    accumulate=accum
                ),
                tables_list1.list1_add_disp_schedule("gpu", 16).specialize(
                    accumulate=accum
                ),
                tables_list1.list1_add_disp_schedule("gpu", 4, 4).specialize(
                    accumulate=accum
                ),
            ],
            checked,
            base_name=tables_list1.list1_add_disp.term.name,
        )
        _assert_all_obligations_decided(
            oracle,
            tables_list1.list1_add_ext.specialize(accumulate=accum),
            [
                tables_list1.list1_add_ext_schedule("cpu").specialize(accumulate=accum),
                tables_list1.list1_add_ext_schedule("gpu").specialize(accumulate=accum),
                tables_list1.list1_add_ext_schedule("gpu", 16).specialize(
                    accumulate=accum
                ),
                tables_list1.list1_add_ext_schedule("gpu", 4, 4).specialize(
                    accumulate=accum
                ),
            ],
            checked,
            base_name=tables_list1.list1_add_ext.term.name,
        )
        _assert_all_obligations_decided(
            oracle,
            tables_list1.list1_canon_csr_gpu.specialize(accumulate=accum),
            [
                tables_list1.list1_canon_csr_gpu_schedule("cpu").specialize(
                    accumulate=accum
                ),
                tables_list1.list1_canon_csr_gpu_schedule("gpu").specialize(
                    accumulate=accum
                ),
                tables_list1.list1_canon_csr_gpu_schedule("gpu", 16).specialize(
                    accumulate=accum
                ),
                tables_list1.list1_canon_csr_gpu_schedule("gpu", 4, 4).specialize(
                    accumulate=accum
                ),
            ],
            checked,
            base_name=tables_list1.list1_canon_csr_gpu.term.name,
        )
        _assert_all_obligations_decided(
            oracle,
            tables_list1.list1_canon_csr_cpu_staged.specialize(
                T_coef=np.float64,
                T_mat=np.float64,
                T_res=np.float64,
                T_work=np.float64,
                accumulate=accum,
            ),
            [
                tables_list1.list1_canon_csr_cpu_staged_schedule(
                    16,
                    np.float64,
                    np.float64,
                    np.float64,
                    np.float64,
                    accumulate=accum,
                )
            ],
            checked,
            base_name=tables_list1.list1_canon_csr_cpu_staged.term.name,
        )
        _assert_all_obligations_decided(
            oracle,
            tables_list1.list1_canon_local_gpu.specialize(
                work_dtype="float64", accumulate=accum
            ),
            [
                tables_list1.list1_canon_local_gpu_schedule(
                    64, 32, np.float64, accumulate=accum
                ),
                tables_list1.list1_canon_local_gpu_schedule(
                    512, 64, np.float64, accumulate=accum
                ),
            ],
            checked,
            base_name=tables_list1.list1_canon_local_gpu.term.name,
        )
        for transp in (False, True):
            _assert_all_obligations_decided(
                oracle,
                tables_list1.list1_implicit_b2_csr.specialize(
                    T_coef=np.float64,
                    T_mat=np.float64,
                    T_res=np.float64,
                    accumulate=accum,
                    transposed=transp,
                ),
                [
                    tables_list1.list1_implicit_b2_csr_schedule(
                        4, "cpu", accumulate=accum, transposed=transp
                    ),
                    tables_list1.list1_implicit_b2_csr_schedule(
                        4, "gpu", 32, accumulate=accum, transposed=transp
                    ),
                ],
                checked,
                base_name=tables_list1.list1_implicit_b2_csr.term.name,
            )
            _assert_all_obligations_decided(
                oracle,
                tables_list1.list1_implicit_b3_csr.specialize(
                    T_coef=np.float64,
                    T_mat=np.float64,
                    T_res=np.float64,
                    accumulate=accum,
                    transposed=transp,
                ),
                [
                    tables_list1.list1_implicit_b3_csr_schedule(
                        4, "cpu", accumulate=accum, transposed=transp
                    ),
                    tables_list1.list1_implicit_b3_csr_schedule(
                        4, "gpu", 32, accumulate=accum, transposed=transp
                    ),
                ],
                checked,
                base_name=tables_list1.list1_implicit_b3_csr.term.name,
            )

    # 3a-batch. Layer 3: Wave-10a batched multi-RHS List 1 GEMM kernels (7 kernels)
    _assert_all_obligations_decided(
        oracle,
        tables_list1.list1_zero_targets_batch,
        [
            tables_list1.list1_zero_targets_batch_schedule("cpu"),
            tables_list1.list1_zero_targets_batch_schedule("gpu", 32),
        ],
        checked,
    )
    _assert_all_obligations_decided(
        oracle,
        tables_list1.list1_box_disp_mass_batch,
        [
            tables_list1.list1_box_disp_mass_batch_schedule("cpu"),
            tables_list1.list1_box_disp_mass_batch_schedule("gpu", 32),
        ],
        checked,
    )
    for accum in (False, True):
        _assert_all_obligations_decided(
            oracle,
            tables_list1.list1_add_disp_batch.specialize(accumulate=accum),
            [
                tables_list1.list1_add_disp_batch_schedule("cpu").specialize(
                    accumulate=accum
                ),
                tables_list1.list1_add_disp_batch_schedule("gpu", 32).specialize(
                    accumulate=accum
                ),
            ],
            checked,
            base_name=tables_list1.list1_add_disp_batch.term.name,
        )
        _assert_all_obligations_decided(
            oracle,
            tables_list1.list1_add_ext_batch.specialize(accumulate=accum),
            [
                tables_list1.list1_add_ext_batch_schedule("cpu").specialize(
                    accumulate=accum
                ),
                tables_list1.list1_add_ext_batch_schedule("gpu", 32).specialize(
                    accumulate=accum
                ),
            ],
            checked,
            base_name=tables_list1.list1_add_ext_batch.term.name,
        )
        for transp in (False, True):
            _assert_all_obligations_decided(
                oracle,
                tables_list1.list1_canon_csr_batch.specialize(
                    T_coef=np.float64,
                    T_mat=np.float64,
                    T_res=np.float64,
                    tile_k=4,
                    accumulate=accum,
                    transposed=transp,
                ),
                [
                    tables_list1.list1_canon_csr_batch_schedule(
                        "cpu", 1, 4, accumulate=accum, transposed=transp
                    ),
                    tables_list1.list1_canon_csr_batch_schedule(
                        "gpu", 32, 4, accumulate=accum, transposed=transp
                    ),
                ],
                checked,
                base_name=tables_list1.list1_canon_csr_batch.term.name,
            )
    _assert_all_obligations_decided(
        oracle,
        tables_list1.list1_implicit_b2_csr_batch.specialize(
            T_coef=np.float64, T_mat=np.float64, T_res=np.float64, tile_k=4
        ),
        [
            tables_list1.list1_implicit_b2_csr_batch_schedule(4, "cpu", 1, 4),
            tables_list1.list1_implicit_b2_csr_batch_schedule(4, "gpu", 16, 4),
        ],
        checked,
        base_name=tables_list1.list1_implicit_b2_csr_batch.term.name,
    )
    _assert_all_obligations_decided(
        oracle,
        tables_list1.list1_implicit_b3_csr_batch.specialize(
            T_coef=np.float64, T_mat=np.float64, T_res=np.float64, tile_k=4
        ),
        [
            tables_list1.list1_implicit_b3_csr_batch_schedule(2, "cpu", 1, 4),
            tables_list1.list1_implicit_b3_csr_batch_schedule(2, "gpu", 8, 4),
        ],
        checked,
        base_name=tables_list1.list1_implicit_b3_csr_batch.term.name,
    )

    # 3b. Layer 3: volumential.tables.orbit_kernels (7 kernels)
    _check_orbit_kernels(oracle, checked)
    for inv in (False, True):
        for kern, sched_fn in (
            (
                orbit_kernels.b2_transform_box_modes_kernel,
                orbit_kernels.b2_transform_box_modes_schedule,
            ),
            (
                orbit_kernels.b3_transform_box_modes_kernel,
                orbit_kernels.b3_transform_box_modes_schedule,
            ),
        ):
            _assert_all_obligations_decided(
                oracle,
                kern.specialize(T_val=np.float64, inverse=inv),
                [
                    sched_fn(4, "cpu", inverse=inv),
                    sched_fn(4, "gpu", 32, inverse=inv),
                ],
                checked,
                base_name=kern.term.name,
            )

    # 4. Layer 4A: volumential.fmm.list4 (1 kernel)
    _assert_all_obligations_decided(
        oracle,
        fmm_list4.list4_geometry_apply,
        [
            fmm_list4.list4_geometry_schedule("cpu", 1, split_k=False),
            fmm_list4.list4_geometry_schedule("gpu", 1, split_k=False),
            fmm_list4.list4_geometry_schedule("gpu", 4, split_k=True),
        ],
        checked,
    )

    # 5. Layer 4A: volumential.fmm.pde_conforming.kernels (20 kernels)
    _assert_all_obligations_decided(
        oracle,
        pde_kernels.pde_compressed_list1_cpu_tiled.specialize(tile_b=4),
        [pde_kernels.pde_compressed_list1_cpu_tiled_schedule(4)],
        checked,
        base_name=pde_kernels.pde_compressed_list1_cpu_tiled.term.name,
    )
    _assert_all_obligations_decided(
        oracle,
        pde_kernels.pde_compressed_list1_gpu_tiled.specialize(tile_b=8),
        [
            pde_kernels.pde_compressed_list1_gpu_tiled_schedule(8, 64),
            pde_kernels.pde_compressed_list1_gpu_tiled_schedule(4, 32),
            pde_kernels.pde_compressed_list1_gpu_tiled_schedule(24, 128),
            pde_kernels.pde_compressed_list1_gpu_tiled_schedule(12, 128),
        ],
        checked,
        base_name=pde_kernels.pde_compressed_list1_gpu_tiled.term.name,
    )
    _assert_all_obligations_decided(
        oracle,
        pde_kernels.pde_compressed_list1_gpu_outer.specialize(
            tile_b=4, tile_h=2, wg_h=64, T_val=np.float64
        ),
        [
            pde_kernels.pde_compressed_list1_gpu_outer_schedule(
                4, 2, 64, val_dtype=np.float64
            ),
            pde_kernels.pde_compressed_list1_gpu_outer_schedule(
                4, 2, 32, val_dtype=np.float64
            ),
            pde_kernels.pde_compressed_list1_gpu_outer_schedule(
                2, 2, 64, val_dtype=np.complex128
            ),
            pde_kernels.pde_compressed_list1_gpu_outer_schedule(
                4, 4, 32, val_dtype=np.float32
            ),
        ],
        checked,
        base_name=pde_kernels.pde_compressed_list1_gpu_outer.term.name,
    )
    _assert_all_obligations_decided(
        oracle,
        pde_kernels.pde_compressed_list1_gpu_tiled_tail.specialize(tile_b=8),
        [
            pde_kernels.pde_compressed_list1_gpu_tiled_tail_schedule(
                8, 64, val_dtype=np.float64
            ),
            pde_kernels.pde_compressed_list1_gpu_tiled_tail_schedule(
                4, 32, val_dtype=np.complex128
            ),
        ],
        checked,
        base_name=pde_kernels.pde_compressed_list1_gpu_tiled_tail.term.name,
    )
    _assert_all_obligations_decided(
        oracle,
        pde_kernels.pde_stream_case_list1_tiled.specialize(tile_b=8),
        [
            pde_kernels.pde_stream_case_list1_tiled_schedule(8, 64),
            pde_kernels.pde_stream_case_list1_tiled_schedule(4, 32),
            pde_kernels.pde_stream_case_list1_tiled_schedule(24, 128),
            pde_kernels.pde_stream_case_list1_tiled_schedule(12, 128),
        ],
        checked,
        base_name=pde_kernels.pde_stream_case_list1_tiled.term.name,
    )
    _assert_all_obligations_decided(
        oracle,
        pde_kernels.pde_stream_case_list1_outer_gpu.specialize(
            tile_b=4, tile_h=2, wg_h=64, T_val=np.float64
        ),
        [
            pde_kernels.pde_stream_case_list1_outer_gpu_schedule(
                4, 2, 64, val_dtype=np.float64
            ),
            pde_kernels.pde_stream_case_list1_outer_gpu_schedule(
                2, 2, 64, val_dtype=np.complex128
            ),
        ],
        checked,
        base_name=pde_kernels.pde_stream_case_list1_outer_gpu.term.name,
    )
    for rm, wm, rn, wn, bk, dt in (
        (4, 16, 4, 16, 16, np.float64),
        (2, 16, 2, 16, 8, np.complex128),
    ):
        _assert_all_obligations_decided(
            oracle,
            pde_kernels.pde_stream_case_list1_gemm.specialize(
                reg_m=rm, wg_m=wm, reg_n=rn, wg_n=wn, bk=bk, T_val=dt
            ),
            [
                pde_kernels.pde_stream_case_list1_gemm_schedule(
                    rm, wm, rn, wn, bk, val_dtype=dt
                )
            ],
            checked,
            base_name=pde_kernels.pde_stream_case_list1_gemm.term.name,
        )
        _assert_all_obligations_decided(
            oracle,
            pde_kernels.pde_dense_gemm_gpu.specialize(
                reg_m=rm, wg_m=wm, reg_n=rn, wg_n=wn, bk=bk, T_val=dt
            ),
            [
                pde_kernels.pde_dense_gemm_gpu_schedule(
                    rm, wm, rn, wn, bk, val_dtype=dt
                )
            ],
            checked,
            base_name=pde_kernels.pde_dense_gemm_gpu.term.name,
        )
    for is_complex, dt in ((False, np.float64), (True, np.complex128)):
        _assert_all_obligations_decided(
            oracle,
            pde_kernels.pde_verify_canonical_weights.specialize(
                n_slots=256, n_lanes=64, is_complex=is_complex, T_val=dt
            ),
            [
                pde_kernels.pde_verify_canonical_weights_schedule(
                    "cpu", is_complex=is_complex
                ).specialize(T_val=dt),
                pde_kernels.pde_verify_canonical_weights_schedule(
                    "gpu", 64, is_complex=is_complex
                ).specialize(T_val=dt),
            ],
            checked,
            base_name=pde_kernels.pde_verify_canonical_weights.term.name,
        )
    _assert_all_obligations_decided(
        oracle,
        pde_kernels.pde_compressed_list1_local_gpu,
        [
            pde_kernels.pde_compressed_list1_local_gpu_schedule(64, 64, 32),
            pde_kernels.pde_compressed_list1_local_gpu_schedule(256, 256, 64),
        ],
        checked,
    )
    _assert_all_obligations_decided(
        oracle,
        pde_kernels.pde_parity_block_gemm_box_scale_gpu.specialize(tile_b=8),
        [
            pde_kernels.pde_parity_block_gemm_box_scale_gpu_schedule(8, 64),
            pde_kernels.pde_parity_block_gemm_box_scale_gpu_schedule(16, 32),
        ],
        checked,
        base_name=pde_kernels.pde_parity_block_gemm_box_scale_gpu.term.name,
    )
    for accum in (False, True):
        _assert_all_obligations_decided(
            oracle,
            pde_kernels.pde_parity_block_gemm_gpu.specialize(
                tile_b=8, accumulate=accum
            ),
            [
                pde_kernels.pde_parity_block_gemm_gpu_schedule(8, 64).specialize(
                    accumulate=accum
                ),
                pde_kernels.pde_parity_block_gemm_gpu_schedule(16, 32).specialize(
                    accumulate=accum
                ),
            ],
            checked,
            base_name=pde_kernels.pde_parity_block_gemm_gpu.term.name,
        )
    for kern, sched_fn in (
        (pde_kernels.pde_extract_modes, pde_kernels.pde_extract_modes_schedule),
        (
            pde_kernels.pde_extract_modes_box_scale,
            pde_kernels.pde_extract_modes_box_scale_schedule,
        ),
        (
            pde_kernels.pde_parity_matvec_box_scale,
            pde_kernels.pde_parity_matvec_box_scale_schedule,
        ),
        (
            pde_kernels.pde_compressed_list1_csr,
            pde_kernels.pde_compressed_list1_csr_schedule,
        ),
        (
            pde_kernels.pde_stream_case_list1,
            pde_kernels.pde_stream_case_list1_schedule,
        ),
        (
            pde_kernels.pde_zero_2d,
            pde_kernels.pde_zero_2d_schedule,
        ),
        (pde_kernels.pde_direct_add_l2p, pde_kernels.pde_direct_add_l2p_schedule),
        (
            pde_kernels.pde_gather_scale_slice,
            pde_kernels.pde_gather_scale_slice_schedule,
        ),
    ):
        _assert_all_obligations_decided(
            oracle,
            kern,
            [
                sched_fn("auto"),
                sched_fn("cpu"),
                sched_fn("gpu", 16),
                sched_fn("gpu", 4, 4),
            ],
            checked,
        )
    for kern, sched_fn in (
        (pde_kernels.pde_box_disp_mass, pde_kernels.pde_box_disp_mass_schedule),
        (
            pde_kernels.pde_compressed_list1_add_disp,
            pde_kernels.pde_compressed_list1_add_disp_schedule,
        ),
    ):
        _assert_all_obligations_decided(
            oracle,
            kern,
            [sched_fn("auto"), sched_fn("cpu"), sched_fn("gpu", 16)],
            checked,
        )
    _assert_all_obligations_decided(
        oracle,
        pde_kernels.pde_unpack_fp16_col_scaled,
        [
            pde_kernels.pde_unpack_fp16_col_scaled_schedule("cpu"),
            pde_kernels.pde_unpack_fp16_col_scaled_schedule("gpu", 16),
            pde_kernels.pde_unpack_fp16_col_scaled_schedule("gpu", 4, 4),
        ],
        checked,
    )
    for kern, sched_fn in (
        (
            pde_kernels.pde_list1_svd_project,
            pde_kernels.pde_list1_svd_project_schedule,
        ),
        (
            pde_kernels.pde_list1_svd_reconstruct,
            pde_kernels.pde_list1_svd_reconstruct_schedule,
        ),
    ):
        _assert_all_obligations_decided(
            oracle,
            kern.specialize(tile_b=4),
            [
                sched_fn("cpu", 4, 1),
                sched_fn("gpu", 4, 64),
            ],
            checked,
            base_name=kern.term.name,
        )
    for kern, sched_fn in (
        (
            pde_kernels.pde_list1_svd_project_outer_gpu,
            pde_kernels.pde_list1_svd_project_outer_gpu_schedule,
        ),
        (
            pde_kernels.pde_list1_svd_reconstruct_outer_gpu,
            pde_kernels.pde_list1_svd_reconstruct_outer_gpu_schedule,
        ),
    ):
        _assert_all_obligations_decided(
            oracle,
            kern.specialize(tile_b=8, tile_h=2, wg_h=32, T_val=np.float64),
            [
                sched_fn(8, 2, 32, val_dtype=np.float64),
                sched_fn(4, 2, 32, val_dtype=np.complex128),
            ],
            checked,
            base_name=kern.term.name,
        )
    for kern, sched_fn in (
        (
            pde_kernels.pde_list1_svd_project_tail_gpu,
            pde_kernels.pde_list1_svd_project_tail_gpu_schedule,
        ),
        (
            pde_kernels.pde_list1_svd_reconstruct_tail_gpu,
            pde_kernels.pde_list1_svd_reconstruct_tail_gpu_schedule,
        ),
    ):
        _assert_all_obligations_decided(
            oracle,
            kern.specialize(tile_b=8),
            [
                sched_fn(8, 64, val_dtype=np.float64),
                sched_fn(4, 32, val_dtype=np.complex128),
            ],
            checked,
            base_name=kern.term.name,
        )
    for kern, sched_fn in (
        (
            pde_kernels.pde_orbit_list1_csr,
            pde_kernels.pde_orbit_list1_csr_schedule,
        ),
        (
            pde_kernels.pde_orbit_list1_flat,
            pde_kernels.pde_orbit_list1_flat_schedule,
        ),
    ):
        _assert_all_obligations_decided(
            oracle,
            kern,
            [
                sched_fn("cpu"),
                sched_fn("gpu", 32, 1),
                sched_fn("gpu", 16, 4),
            ],
            checked,
        )
    _assert_all_obligations_decided(
        oracle,
        pde_kernels.pde_orbit_list1_tiled.specialize(tile_b=8),
        [
            pde_kernels.pde_orbit_list1_tiled_schedule("cpu", 4),
            pde_kernels.pde_orbit_list1_tiled_schedule("gpu", 8, 64),
            pde_kernels.pde_orbit_list1_tiled_schedule("gpu", 4, 32),
        ],
        checked,
        base_name=pde_kernels.pde_orbit_list1_tiled.term.name,
    )
    _assert_all_obligations_decided(
        oracle,
        pde_kernels.pde_orbit_list1_outer_gpu.specialize(
            tile_b=4, tile_h=2, wg_h=64, T_val=np.float64
        ),
        [
            pde_kernels.pde_orbit_list1_outer_gpu_schedule(
                4, 2, 64, val_dtype=np.float64
            ),
            pde_kernels.pde_orbit_list1_outer_gpu_schedule(
                2, 2, 64, val_dtype=np.complex128
            ),
        ],
        checked,
        base_name=pde_kernels.pde_orbit_list1_outer_gpu.term.name,
    )
    for kern, sched_fn in (
        (
            pde_kernels.pde_orbit_list1_svd_project,
            pde_kernels.pde_orbit_list1_svd_project_schedule,
        ),
        (
            pde_kernels.pde_orbit_list1_svd_reconstruct,
            pde_kernels.pde_orbit_list1_svd_reconstruct_schedule,
        ),
    ):
        _assert_all_obligations_decided(
            oracle,
            kern.specialize(tile_b=8),
            [
                sched_fn("cpu", 4),
                sched_fn("gpu", 8, 64),
            ],
            checked,
            base_name=kern.term.name,
        )
    for kern, sched_fn in (
        (pde_kernels.pde_parity_matvec, pde_kernels.pde_parity_matvec_schedule),
        (
            pde_kernels.pde_parity_matvec_out_scale,
            pde_kernels.pde_parity_matvec_out_scale_schedule,
        ),
        (
            pde_kernels.pde_octant_butterfly_scatter,
            pde_kernels.pde_octant_butterfly_scatter_schedule,
        ),
    ):
        for accum in (False, True):
            _assert_all_obligations_decided(
                oracle,
                kern.specialize(accumulate=accum),
                [
                    sched_fn("cpu").specialize(accumulate=accum),
                    sched_fn("gpu", 16).specialize(accumulate=accum),
                    sched_fn("gpu", 4, 4).specialize(accumulate=accum),
                ],
                checked,
                base_name=kern.term.name,
            )

    # 5b. Layer 4A: Wave-10a batched multi-RHS PDE-conforming GEMM kernels (13)
    for kern, sched_fn in (
        (
            pde_kernels.pde_extract_modes_batch_box_scale,
            pde_kernels.pde_extract_modes_batch_box_scale_schedule,
        ),
        (
            pde_kernels.pde_box_disp_mass_batch,
            pde_kernels.pde_box_disp_mass_batch_schedule,
        ),
        (
            pde_kernels.pde_compressed_list1_add_disp_batch,
            pde_kernels.pde_compressed_list1_add_disp_batch_schedule,
        ),
        (
            pde_kernels.pde_direct_add_l2p_batch,
            pde_kernels.pde_direct_add_l2p_batch_schedule,
        ),
        (
            pde_kernels.pde_gather_scale_slice_batch,
            pde_kernels.pde_gather_scale_slice_batch_schedule,
        ),
    ):
        _assert_all_obligations_decided(
            oracle,
            kern,
            [sched_fn("cpu"), sched_fn("gpu", 32)],
            checked,
        )
    for accum in (False, True):
        _assert_all_obligations_decided(
            oracle,
            pde_kernels.pde_octant_butterfly_scatter_batch.specialize(
                accumulate=accum
            ),
            [
                pde_kernels.pde_octant_butterfly_scatter_batch_schedule(
                    "cpu"
                ).specialize(accumulate=accum),
                pde_kernels.pde_octant_butterfly_scatter_batch_schedule(
                    "gpu", 32
                ).specialize(accumulate=accum),
            ],
            checked,
            base_name=pde_kernels.pde_octant_butterfly_scatter_batch.term.name,
        )
    _assert_all_obligations_decided(
        oracle,
        pde_kernels.pde_orbit_list1_batch_csr_cpu.specialize(tile_k=4),
        [
            pde_kernels.pde_orbit_list1_batch_csr_cpu_schedule(4),
            pde_kernels.pde_orbit_list1_batch_csr_cpu_schedule(
                8, val_dtype=np.float32
            ),
        ],
        checked,
        base_name=pde_kernels.pde_orbit_list1_batch_csr_cpu.term.name,
    )
    _assert_all_obligations_decided(
        oracle,
        pde_kernels.pde_orbit_list1_batch_csr_gpu.specialize(tile_k=4),
        [
            pde_kernels.pde_orbit_list1_batch_csr_gpu_schedule(4, 64),
            pde_kernels.pde_orbit_list1_batch_csr_gpu_schedule(
                8, 64, val_dtype=np.float32
            ),
        ],
        checked,
        base_name=pde_kernels.pde_orbit_list1_batch_csr_gpu.term.name,
    )
    _assert_all_obligations_decided(
        oracle,
        pde_kernels.pde_orbit_list1_batch_outer_gpu.specialize(
            tile_k=4, tile_h=2, wg_h=32, T_val=np.float64
        ),
        [
            pde_kernels.pde_orbit_list1_batch_outer_gpu_schedule(
                4, 2, 32, val_dtype=np.float64
            ),
            pde_kernels.pde_orbit_list1_batch_outer_gpu_schedule(
                8, 2, 32, val_dtype=np.float32
            ),
        ],
        checked,
        base_name=pde_kernels.pde_orbit_list1_batch_outer_gpu.term.name,
    )
    for kern, sched_fn in (
        (
            pde_kernels.pde_orbit_list1_batch_tiled,
            pde_kernels.pde_orbit_list1_batch_tiled_schedule,
        ),
        (
            pde_kernels.pde_orbit_list1_batch_svd_project,
            pde_kernels.pde_orbit_list1_batch_svd_project_schedule,
        ),
        (
            pde_kernels.pde_orbit_list1_batch_svd_reconstruct,
            pde_kernels.pde_orbit_list1_batch_svd_reconstruct_schedule,
        ),
        (
            pde_kernels.pde_stream_case_list1_batch_tiled,
            pde_kernels.pde_stream_case_list1_batch_tiled_schedule,
        ),
    ):
        _assert_all_obligations_decided(
            oracle,
            kern.specialize(tile_k=4),
            [sched_fn("cpu", 4), sched_fn("gpu", 4, 64)],
            checked,
            base_name=kern.term.name,
        )

    # 6. Layer 4B: volumential.dmk.ops
    _assert_all_obligations_decided(
        oracle,
        dmk_ops.split_optional_index_kernel,
        [
            dmk_ops.split_optional_index_schedule("cpu"),
            dmk_ops.split_optional_index_schedule("gpu", 16),
        ],
        checked,
    )
    _assert_all_obligations_decided(
        oracle,
        dmk_ops.scale_sog_mats_kernel,
        [
            dmk_ops.scale_sog_mats_schedule("cpu"),
            dmk_ops.scale_sog_mats_schedule("gpu", 8),
        ],
        checked,
    )
    for dim, kern in (
        (2, dmk_ops.box_dmk_sog_self_2d_fused_kernel),
        (3, dmk_ops.box_dmk_sog_self_3d_fused_kernel),
    ):
        for accum in (False, True):
            _assert_all_obligations_decided(
                oracle,
                kern.specialize(q_ord=6, accumulate=accum),
                [
                    dmk_ops.box_dmk_sog_self_fused_schedule(
                        dim, 6, accumulate=accum, transform_kind="cpu"
                    ),
                    dmk_ops.box_dmk_sog_self_fused_schedule(
                        dim, 6, accumulate=accum, transform_kind="gpu", wg_size=16
                    ),
                ],
                checked,
                base_name=kern.term.name,
            )
    for accum in (False, True):
        for kern, scheds in (
            (
                dmk_ops.pw_colleague_translate_2d_kernel,
                (
                    dmk_ops.pw_colleague_translate_schedule(2, "cpu"),
                    dmk_ops.pw_colleague_translate_schedule(2, "gpu", 16),
                    dmk_ops.pw_colleague_translate_schedule(2, "gpu", 4, 4),
                ),
            ),
            (
                dmk_ops.pw_colleague_translate_3d_kernel,
                (
                    dmk_ops.pw_colleague_translate_schedule(3, "cpu"),
                    dmk_ops.pw_colleague_translate_schedule(3, "gpu", 16),
                    dmk_ops.pw_colleague_translate_schedule(3, "gpu", 4, 4),
                ),
            ),
            (
                dmk_ops.pw_axis_shift_symbol_kernel,
                (
                    dmk_ops.pw_axis_shift_symbol_schedule("cpu"),
                    dmk_ops.pw_axis_shift_symbol_schedule("gpu", 16),
                    dmk_ops.pw_axis_shift_symbol_schedule("gpu", 4, 4),
                ),
            ),
            (
                dmk_ops.box_dmk_sog_reduce_kernel,
                (
                    dmk_ops.box_dmk_sog_reduce_schedule("cpu"),
                    dmk_ops.box_dmk_sog_reduce_schedule("gpu", 16),
                    dmk_ops.box_dmk_sog_reduce_schedule("gpu", 4, 4),
                ),
            ),
            (
                dmk_ops.box_dmk_sog_self_reduce_kernel,
                (
                    dmk_ops.box_dmk_sog_self_reduce_schedule("cpu"),
                    dmk_ops.box_dmk_sog_self_reduce_schedule("gpu", 16),
                    dmk_ops.box_dmk_sog_self_reduce_schedule("gpu", 4, 4),
                ),
            ),
            (
                dmk_ops.box_dmk_csr_sog_reduce_kernel,
                (
                    dmk_ops.box_dmk_csr_sog_reduce_schedule("cpu"),
                    dmk_ops.box_dmk_csr_sog_reduce_schedule("gpu", 16),
                    dmk_ops.box_dmk_csr_sog_reduce_schedule("gpu", 4, 4),
                ),
            ),
        ):
            _assert_all_obligations_decided(
                oracle,
                kern.specialize(accumulate=accum),
                [s.specialize(accumulate=accum) for s in scheds],
                checked,
                base_name=kern.term.name,
            )
    for kern, scheds in (
        (
            dmk_ops.pw_axis_shift_kernel,
            (
                dmk_ops.pw_axis_shift_schedule("cpu"),
                dmk_ops.pw_axis_shift_schedule("gpu", 16),
                dmk_ops.pw_axis_shift_schedule("gpu", 1, 16),
                dmk_ops.pw_axis_shift_schedule("gpu", 4, 4),
            ),
        ),
        (
            dmk_ops.pw_axis_shift_slice_kernel,
            (
                dmk_ops.pw_axis_shift_slice_schedule("cpu"),
                dmk_ops.pw_axis_shift_slice_schedule("gpu", 16),
                dmk_ops.pw_axis_shift_slice_schedule("gpu", 1, 16),
                dmk_ops.pw_axis_shift_slice_schedule("gpu", 4, 4),
            ),
        ),
        (
            dmk_ops.box_dmk_sog_sweep_first_kernel,
            (
                dmk_ops.box_dmk_sog_sweep_schedule("cpu", is_first=True),
                dmk_ops.box_dmk_sog_sweep_schedule("gpu", 16, is_first=True),
                dmk_ops.box_dmk_sog_sweep_schedule(
                    "gpu", 4, is_first=True, outer_wg_size=4
                ),
            ),
        ),
        (
            dmk_ops.box_dmk_sog_sweep_mid_kernel,
            (
                dmk_ops.box_dmk_sog_sweep_schedule("cpu", is_first=False),
                dmk_ops.box_dmk_sog_sweep_schedule("gpu", 16, is_first=False),
                dmk_ops.box_dmk_sog_sweep_schedule(
                    "gpu", 4, is_first=False, outer_wg_size=4
                ),
            ),
        ),
        (
            dmk_ops.box_dmk_sog_self_sweep_first_kernel,
            (
                dmk_ops.box_dmk_sog_self_sweep_schedule("cpu", is_first=True),
                dmk_ops.box_dmk_sog_self_sweep_schedule("gpu", 16, is_first=True),
                dmk_ops.box_dmk_sog_self_sweep_schedule(
                    "gpu", 4, is_first=True, outer_wg_size=4
                ),
            ),
        ),
        (
            dmk_ops.box_dmk_sog_self_sweep_mid_kernel,
            (
                dmk_ops.box_dmk_sog_self_sweep_schedule("cpu", is_first=False),
                dmk_ops.box_dmk_sog_self_sweep_schedule("gpu", 16, is_first=False),
                dmk_ops.box_dmk_sog_self_sweep_schedule(
                    "gpu", 4, is_first=False, outer_wg_size=4
                ),
            ),
        ),
        (
            dmk_ops.box_dmk_csr_sog_axis_first_kernel,
            (
                dmk_ops.box_dmk_csr_sog_axis_schedule("cpu", is_first=True),
                dmk_ops.box_dmk_csr_sog_axis_schedule("gpu", 16, is_first=True),
                dmk_ops.box_dmk_csr_sog_axis_schedule(
                    "gpu", 1, is_first=True, outer_wg_size=16
                ),
                dmk_ops.box_dmk_csr_sog_axis_schedule(
                    "gpu", 4, is_first=True, outer_wg_size=4
                ),
            ),
        ),
        (
            dmk_ops.box_dmk_csr_sog_axis_mid_kernel,
            (
                dmk_ops.box_dmk_csr_sog_axis_schedule("cpu", is_first=False),
                dmk_ops.box_dmk_csr_sog_axis_schedule("gpu", 16, is_first=False),
                dmk_ops.box_dmk_csr_sog_axis_schedule(
                    "gpu", 1, is_first=False, outer_wg_size=16
                ),
                dmk_ops.box_dmk_csr_sog_axis_schedule(
                    "gpu", 4, is_first=False, outer_wg_size=4
                ),
            ),
        ),
        (
            dmk_ops.box_dmk_laplacian_2d_self_kernel,
            (
                dmk_ops.box_dmk_laplacian_schedule(2, "cpu", add_self=True),
                dmk_ops.box_dmk_laplacian_schedule(2, "gpu", 16, add_self=True),
                dmk_ops.box_dmk_laplacian_schedule(
                    2, "gpu", 4, add_self=True, outer_wg_size=4
                ),
            ),
        ),
        (
            dmk_ops.box_dmk_laplacian_2d_step_kernel,
            (
                dmk_ops.box_dmk_laplacian_schedule(2, "cpu", add_self=False),
                dmk_ops.box_dmk_laplacian_schedule(2, "gpu", 16, add_self=False),
                dmk_ops.box_dmk_laplacian_schedule(
                    2, "gpu", 4, add_self=False, outer_wg_size=4
                ),
            ),
        ),
        (
            dmk_ops.box_dmk_laplacian_3d_self_kernel,
            (
                dmk_ops.box_dmk_laplacian_schedule(3, "cpu", add_self=True),
                dmk_ops.box_dmk_laplacian_schedule(3, "gpu", 16, add_self=True),
                dmk_ops.box_dmk_laplacian_schedule(
                    3, "gpu", 4, add_self=True, outer_wg_size=4
                ),
            ),
        ),
        (
            dmk_ops.box_dmk_laplacian_3d_step_kernel,
            (
                dmk_ops.box_dmk_laplacian_schedule(3, "cpu", add_self=False),
                dmk_ops.box_dmk_laplacian_schedule(3, "gpu", 16, add_self=False),
                dmk_ops.box_dmk_laplacian_schedule(
                    3, "gpu", 4, add_self=False, outer_wg_size=4
                ),
            ),
        ),
        (
            dmk_ops.box_dmk_scaled_add_kernel,
            (
                dmk_ops.box_dmk_scaled_add_schedule("cpu"),
                dmk_ops.box_dmk_scaled_add_schedule("gpu", 16),
                dmk_ops.box_dmk_scaled_add_schedule("gpu", 4, 4),
            ),
        ),
        (
            dmk_ops.dmk_verify_uniform_leaf_axis_kernel,
            (
                dmk_ops.dmk_verify_uniform_leaf_axis_schedule("cpu"),
                dmk_ops.dmk_verify_uniform_leaf_axis_schedule("gpu", 16),
            ),
        ),
        (
            dmk_ops.dmk_fill_uniform_leaf_gather_kernel,
            (
                dmk_ops.dmk_fill_uniform_leaf_gather_schedule("cpu"),
                dmk_ops.dmk_fill_uniform_leaf_gather_schedule("gpu", 16),
                dmk_ops.dmk_fill_uniform_leaf_gather_schedule("gpu", 4, 4),
            ),
        ),
        (
            dmk_ops.dmk_fill_contiguous_leaf_weights_kernel,
            (
                dmk_ops.dmk_fill_contiguous_leaf_weights_schedule("cpu"),
                dmk_ops.dmk_fill_contiguous_leaf_weights_schedule("gpu", 16),
                dmk_ops.dmk_fill_contiguous_leaf_weights_schedule("gpu", 4, 4),
            ),
        ),
        (
            dmk_ops.box_dmk_laplacian_2d_batch_self_kernel,
            (
                dmk_ops.box_dmk_laplacian_batch_schedule(2, "cpu", add_self=True),
                dmk_ops.box_dmk_laplacian_batch_schedule(
                    2, "gpu", 16, add_self=True
                ),
                dmk_ops.box_dmk_laplacian_batch_schedule(
                    2, "gpu", 4, add_self=True, outer_wg_size=4
                ),
            ),
        ),
        (
            dmk_ops.box_dmk_laplacian_2d_batch_step_kernel,
            (
                dmk_ops.box_dmk_laplacian_batch_schedule(2, "cpu", add_self=False),
                dmk_ops.box_dmk_laplacian_batch_schedule(
                    2, "gpu", 16, add_self=False
                ),
                dmk_ops.box_dmk_laplacian_batch_schedule(
                    2, "gpu", 4, add_self=False, outer_wg_size=4
                ),
            ),
        ),
        (
            dmk_ops.box_dmk_laplacian_3d_batch_self_kernel,
            (
                dmk_ops.box_dmk_laplacian_batch_schedule(3, "cpu", add_self=True),
                dmk_ops.box_dmk_laplacian_batch_schedule(
                    3, "gpu", 16, add_self=True
                ),
                dmk_ops.box_dmk_laplacian_batch_schedule(
                    3, "gpu", 4, add_self=True, outer_wg_size=4
                ),
            ),
        ),
        (
            dmk_ops.box_dmk_laplacian_3d_batch_step_kernel,
            (
                dmk_ops.box_dmk_laplacian_batch_schedule(3, "cpu", add_self=False),
                dmk_ops.box_dmk_laplacian_batch_schedule(
                    3, "gpu", 16, add_self=False
                ),
                dmk_ops.box_dmk_laplacian_batch_schedule(
                    3, "gpu", 4, add_self=False, outer_wg_size=4
                ),
            ),
        ),
        (
            dmk_ops.box_dmk_scaled_add_batch_kernel,
            (
                dmk_ops.box_dmk_scaled_add_batch_schedule("cpu"),
                dmk_ops.box_dmk_scaled_add_batch_schedule("gpu", 16),
                dmk_ops.box_dmk_scaled_add_batch_schedule("gpu", 4, 4),
            ),
        ),
        (
            dmk_ops.dmk_permute_channels_kernel,
            (
                dmk_ops.dmk_permute_channels_schedule("cpu"),
                dmk_ops.dmk_permute_channels_schedule("gpu", 16),
            ),
        ),
    ):
        _assert_all_obligations_decided(oracle, kern, scheds, checked)
    for accum in (False, True):
        for kern, scheds in (
            (
                dmk_ops.pw_colleague_translate_2d_batch_kernel,
                (
                    dmk_ops.pw_colleague_translate_batch_schedule(
                        2, "cpu"
                    ).specialize(accumulate=accum),
                    dmk_ops.pw_colleague_translate_batch_schedule(
                        2, "gpu", 16
                    ).specialize(accumulate=accum),
                    dmk_ops.pw_colleague_translate_batch_schedule(
                        2, "gpu", 4, 4
                    ).specialize(accumulate=accum),
                ),
            ),
            (
                dmk_ops.pw_colleague_translate_3d_batch_kernel,
                (
                    dmk_ops.pw_colleague_translate_batch_schedule(
                        3, "cpu"
                    ).specialize(accumulate=accum),
                    dmk_ops.pw_colleague_translate_batch_schedule(
                        3, "gpu", 16
                    ).specialize(accumulate=accum),
                    dmk_ops.pw_colleague_translate_batch_schedule(
                        3, "gpu", 4, 4
                    ).specialize(accumulate=accum),
                ),
            ),
            (
                dmk_ops.pw_axis_shift_symbol_batch_kernel,
                (
                    dmk_ops.pw_axis_shift_symbol_batch_schedule("cpu").specialize(
                        accumulate=accum
                    ),
                    dmk_ops.pw_axis_shift_symbol_batch_schedule(
                        "gpu", 16
                    ).specialize(accumulate=accum),
                    dmk_ops.pw_axis_shift_symbol_batch_schedule(
                        "gpu", 4, 4
                    ).specialize(accumulate=accum),
                ),
            ),
        ):
            _assert_all_obligations_decided(
                oracle,
                kern.specialize(accumulate=accum),
                scheds,
                checked,
                base_name=kern.term.name,
            )

    # Identity tables of a kernel family
    for name in family_kernels.__all__:
        schedule = family.kernel_schedule(name)
        assert schedule.buildable == (True, "")
        # a kernel run as written has no schedule facts
        _assert_all_obligations_decided(
            oracle, getattr(family_kernels, name),
            [schedule] if schedule.facts() else [], checked)

    # Exhaustiveness check: every @kernel in the 6 kernel modules must be covered.
    discovered: set[str] = set()
    for mod_name in _KERNEL_MODULES:
        mod = importlib.import_module(mod_name)
        for obj in vars(mod).values():
            if isinstance(obj, LooptyKernel):
                discovered.add(obj.term.name)
    missing = discovered - checked
    assert not missing, (
        "Loopty @kernel definitions missing from CI obligation gate: "
        f"{sorted(missing)}"
    )


def test_flagship_gpu_schedules_perf_budgets() -> None:
    """Gate Volumential's critical GPU schedules with ``assert_perf_budget``.

    Runs purely statically (no OpenCL GPU required) against ``loopty``'s
    ``generic_gpu`` profile so warp-coalescing, ``__local`` memory, register,
    barrier, or occupancy regressions fail fast in CI.
    """
    # 1. Dense List-1 cooperative __local GPU (q=64, f64): unit-stride coalesced
    rep = assert_perf_budget(
        tables_list1.list1_canon_local_gpu_schedule(
            64, 64, accumulate=False
        ).specialize(
            {"T_coef": np.float64, "T_mat": np.float64, "T_res": np.float64}
        ),
        device="generic_gpu",
        shape_hints={"n_q": 64, "n_tboxes": 1024, "n_pairs": 27},
        max_local_bytes=4096,
        max_private_bytes=64,
        min_occupancy_pct=50.0,
        max_strided_reads=0,
        max_strided_writes=0,
        max_barriers=2,
    )
    assert not [w for w in rep.warnings if w.severity == "high"], rep.warnings

    # 2. Dense List-1 CSR GPU fallback (wg=64, f64): zero warnings, coalesced.
    #    Under loopty>=0.16.2's sharper static register estimator (_tile_registers),
    #    this 12-argument indirect-CSR reduction intrinsically uses est_regs=54/item
    #    (8 base + 27 args + 2 CSR length temp + 2 seq inames + 15 reduction live
    #    loads/accumulator), capping generic_gpu at 65536 // (64 * 54) = 18 WGs/SM
    #    (56.25% occupancy).
    assert_perf_budget(
        tables_list1.list1_canon_csr_gpu_schedule("gpu", 64).specialize(
            {
                "T_coef": np.float64,
                "T_mat": np.float64,
                "T_res": np.float64,
                "accumulate": False,
            }
        ),
        device="generic_gpu",
        shape_hints={"n_q": 64, "n_tboxes": 1024},
        max_local_bytes=0,
        max_private_bytes=64,
        min_occupancy_pct=50.0,
        max_strided_reads=0,
        max_strided_writes=0,
        max_barriers=0,
        allow_warnings=False,
    )

    # 3. PDE-conforming compressed List-1 cooperative __local GPU (128x64, wg=32)
    rep = assert_perf_budget(
        pde_kernels.pde_compressed_list1_local_gpu_schedule(
            128, 64, 32
        ).specialize({"T_val": np.float64}),
        device="generic_gpu",
        shape_hints={"n_src": 128, "n_tgt": 64, "n_tboxes": 1024, "n_pairs": 27},
        max_local_bytes=4096,
        max_private_bytes=64,
        min_occupancy_pct=40.0,
        max_strided_reads=0,
        max_strided_writes=0,
        max_barriers=2,
    )
    assert not [w for w in rep.warnings if w.severity == "high"], rep.warnings

    # 4. PDE-conforming compressed List-1 register-tiled GPU (8/24-box f64 &
    #    4/12-box c128): zero __local, zero barriers, zero strided, zero warnings.
    for tile_b, wg_sz, max_priv, min_occ, dtype, hints in (
        (
            8,
            64,
            128,
            40.0,
            np.float64,
            {"n_src": 208, "n_tgt": 196, "n_groups": 128, "n_pairs": 27},
        ),
        (
            16,
            128,
            128,
            25.0,
            np.float64,
            {"n_src": 448, "n_tgt": 400, "n_groups": 128, "n_pairs": 27},
        ),
        (
            4,
            64,
            128,
            40.0,
            np.complex128,
            {"n_src": 160, "n_tgt": 140, "n_groups": 128, "n_pairs": 27},
        ),
        (
            8,
            128,
            128,
            25.0,
            np.complex128,
            {"n_src": 208, "n_tgt": 196, "n_groups": 128, "n_pairs": 27},
        ),
    ):
        assert_perf_budget(
            pde_kernels.pde_compressed_list1_gpu_tiled_schedule(
                tile_b, wg_sz, val_dtype=dtype
            ),
            device="generic_gpu",
            shape_hints=hints,
            max_local_bytes=0,
            max_private_bytes=max_priv,
            min_occupancy_pct=min_occ,
            max_strided_reads=0,
            max_strided_writes=0,
            max_barriers=0,
            allow_warnings=False,
        )

    # 5. PDE-conforming compressed List-1 CSR GPU fallback: zero warnings, coalesced.
    #    Under loopty>=0.19.0's 64-bit ragged CSR length temp (nl_pairs_ti: int64),
    #    this 10-argument indirect-CSR reduction uses est_regs=43/item
    #    (8 base + 19 args + 2 CSR length temp + 2 seq inames + 12 reduction live),
    #    capping generic_gpu at 65536 // (64 * 43) = 23 WGs/SM (71.9% occupancy).
    assert_perf_budget(
        pde_kernels.pde_compressed_list1_csr_schedule("gpu", 64, 1).specialize(
            {"T_val": np.float64}
        ),
        device="generic_gpu",
        shape_hints={"n_src": 128, "n_tgt": 128, "n_tboxes": 1024},
        max_local_bytes=0,
        max_private_bytes=64,
        min_occupancy_pct=70.0,
        max_strided_reads=0,
        max_strided_writes=0,
        max_barriers=0,
        allow_warnings=False,
    )

    # 5b. PDE-conforming streamed List-1 GPU register-tiled (8/16-box f64 &
    #     4/8-box c128), 2D __local K-tiled case-GEMM & dense orbit GEMM,
    #     flat fallback, and canonical weight check.
    for tile_b, wg_sz, max_priv, min_occ, dtype, hints in (
        (
            8,
            64,
            128,
            40.0,
            np.float64,
            {
                "n_g": 128,
                "n_src": 1000,
                "n_tgt": 784,
                "n_t_tgt": 784,
                "n_h": 784,
                "t_h_offset": 0,
                "u_h_offset": 0,
                "n_tboxes": 1024,
                "n_active_boxes": 1024,
            },
        ),
        (
            16,
            128,
            128,
            25.0,
            np.float64,
            {
                "n_g": 128,
                "n_src": 1000,
                "n_tgt": 784,
                "n_t_tgt": 784,
                "n_h": 784,
                "t_h_offset": 0,
                "u_h_offset": 0,
                "n_tboxes": 3072,
                "n_active_boxes": 3072,
            },
        ),
        (
            4,
            64,
            128,
            40.0,
            np.complex128,
            {
                "n_g": 128,
                "n_src": 448,
                "n_tgt": 400,
                "n_t_tgt": 400,
                "n_h": 400,
                "t_h_offset": 0,
                "u_h_offset": 0,
                "n_tboxes": 1024,
                "n_active_boxes": 1024,
            },
        ),
        (
            8,
            128,
            128,
            25.0,
            np.complex128,
            {
                "n_g": 128,
                "n_src": 1000,
                "n_tgt": 784,
                "n_t_tgt": 784,
                "n_h": 784,
                "t_h_offset": 0,
                "u_h_offset": 0,
                "n_tboxes": 2048,
                "n_active_boxes": 2048,
            },
        ),
    ):
        assert_perf_budget(
            pde_kernels.pde_stream_case_list1_tiled_schedule(
                tile_b, wg_sz, val_dtype=dtype
            ),
            device="generic_gpu",
            shape_hints=hints,
            max_local_bytes=0,
            max_private_bytes=max_priv,
            min_occupancy_pct=min_occ,
            max_strided_reads=0,
            max_strided_writes=0,
            max_barriers=0,
            allow_warnings=False,
        )
    for rm, wm, rn, wn, bk, dt, max_loc, max_priv, min_occ in (
        (4, 16, 4, 16, 16, np.float64, 18432, 256, 25.0),
        (2, 16, 2, 16, 8, np.complex128, 9216, 128, 35.0),
    ):
        rep_case = assert_perf_budget(
            pde_kernels.pde_stream_case_list1_gemm_schedule(
                rm, wm, rn, wn, bk, val_dtype=dt
            ),
            device="generic_gpu",
            shape_hints={
                "n_g": 64,
                "n_gh": 12,
                "n_gk": 28,
                "n_krem": 0,
                "n_src": 28 * bk,
                "n_tgt": 12 * rn * wn,
                "n_tboxes": 4096,
                "n_active_boxes": 4096,
            },
            max_local_bytes=max_loc,
            max_private_bytes=max_priv,
            min_occupancy_pct=min_occ,
            max_strided_reads=0,
            max_strided_writes=0,
            max_barriers=2,
        )
        assert not [w for w in rep_case.warnings if w.severity == "high"], (
            rep_case.warnings
        )
        rep_dense = assert_perf_budget(
            pde_kernels.pde_dense_gemm_gpu_schedule(
                rm, wm, rn, wn, bk, val_dtype=dt
            ),
            device="generic_gpu",
            shape_hints={
                "n_gm": 27,
                "n_gn": 14,
                "n_gk": 108,
                "m": 27 * rm * wm,
                "k": 108 * bk,
                "n": 14 * rn * wn,
            },
            max_local_bytes=max_loc,
            max_private_bytes=max_priv,
            min_occupancy_pct=min_occ,
            max_strided_reads=0,
            max_strided_writes=0,
            max_barriers=2,
        )
        assert not [w for w in rep_dense.warnings if w.severity == "high"], (
            rep_dense.warnings
        )
    assert_perf_budget(
        pde_kernels.pde_stream_case_list1_schedule("gpu", 64, 1).specialize(
            {"T_val": np.float64}
        ),
        device="generic_gpu",
        shape_hints={"n_b": 1024, "n_src": 1000, "n_tgt": 784, "n_tboxes": 1024},
        max_local_bytes=0,
        max_private_bytes=64,
        min_occupancy_pct=75.0,
        max_strided_reads=0,
        max_strided_writes=0,
        max_barriers=0,
        allow_warnings=False,
    )
    # Under loopty>=0.16.2's sharper static register estimator (_tile_registers),
    # pde_verify_canonical_weights uses est_regs=50 (float64 -> 20 WGs/SM = 62.5%)
    # and est_regs=54 (complex128 -> 18 WGs/SM = 56.25%) at wg=64 on generic_gpu.
    for is_complex, dt in ((False, np.float64), (True, np.complex128)):
        assert_perf_budget(
            pde_kernels.pde_verify_canonical_weights_schedule(
                "gpu", 64, is_complex=is_complex
            ).specialize({"T_val": dt}),
            device="generic_gpu",
            shape_hints={
                "n_active_boxes": 4194304,
                "n_b_iters": 16384,
                "b_off": 0,
                "t_off": 0,
                "n_q": 144,
                "n_t_iters": 2,
                "n_pts": 603979776,
                "n_slots": 256,
                "n_lanes": 64,
            },
            max_local_bytes=0,
            max_private_bytes=64,
            min_occupancy_pct=50.0,
            max_strided_reads=0,
            max_strided_writes=0,
            max_barriers=0,
            allow_warnings=False,
        )

    # 6. Cooperative __local-staged last-axis contraction GPU kernel (DMK s4/s6):
    #    100% occupancy, single barrier, zero strided accesses, zero warnings.
    for cap, wc, tb, n_in, n_out in ((64, 32, 8, 32, 32), (16, 16, 16, 16, 16)):
        assert_perf_budget(
            tensor_ops.contract_last_axis_gpu_schedule(cap, wc, tb).specialize(
                {
                    "T_x": np.float64,
                    "T_mat": np.float64,
                    "T_out": np.float64,
                    "take_real": False,
                    "accumulate": False,
                }
            ),
            device="generic_gpu",
            shape_hints={"outer": 4096, "n_in": n_in, "n_out": n_out},
            max_local_bytes=8192,
            max_private_bytes=64,
            min_occupancy_pct=75.0,
            max_strided_reads=0,
            max_strided_writes=0,
            max_barriers=1,
            allow_warnings=False,
        )

    # 7. Fused 2D DMK contractions (p2pw & pw2p): single barrier, coalesced batch
    #    reads/writes (at most 1 strided read from the tiny L1-resident 1D matrix).
    for s_in, s_out, x_dt, m_dt, o_dt in (
        ((9, 9), (13, 7), np.float64, np.complex128, np.complex128),
        ((13, 7), (9, 9), np.complex128, np.complex128, np.float64),
    ):
        sched = tensor_ops.fused_tensor_contract_schedule(
            2,
            s_in,
            s_out,
            x_dtype=x_dt,
            mat_dtype=m_dt,
            out_dtype=o_dt,
            transform_kind="gpu",
        )
        assert sched is not None
        assert_perf_budget(
            sched,
            device="generic_gpu",
            shape_hints={"nb": 1024},
            max_local_bytes=4096,
            max_private_bytes=64,
            min_occupancy_pct=70.0,
            max_strided_reads=1,
            max_strided_writes=0,
            max_barriers=1,
        )

    # 8. Fused 3D DMK forward __local contraction & 3D slab-fused p2pw/pw2p:
    #    bounded __local & __private, coalesced accesses, healthy occupancy.
    sched_3d_fwd = tensor_ops.fused_tensor_contract_schedule(
        3,
        (6, 6, 4),
        (4, 6, 6),
        x_dtype=np.float64,
        mat_dtype=np.float64,
        out_dtype=np.float64,
        transform_kind="gpu",
    )
    assert sched_3d_fwd is not None
    assert_perf_budget(
        sched_3d_fwd,
        device="generic_gpu",
        shape_hints={"nb": 1024},
        max_local_bytes=4096,
        max_private_bytes=64,
        min_occupancy_pct=40.0,
        max_strided_reads=1,
        max_strided_writes=0,
        max_barriers=2,
    )
    for s_in, s_out, x_dt, m_dt, o_dt in (
        ((9, 9, 9), (13, 13, 7), np.float64, np.complex128, np.complex128),
        ((12, 12, 12), (17, 17, 9), np.float64, np.complex128, np.complex128),
        ((16, 16, 16), (25, 25, 13), np.float64, np.complex128, np.complex128),
        ((13, 13, 7), (9, 9, 9), np.complex128, np.complex128, np.float64),
        ((17, 17, 9), (12, 12, 12), np.complex128, np.complex128, np.float64),
        ((25, 25, 13), (16, 16, 16), np.complex128, np.complex128, np.float64),
    ):
        sched_slab = tensor_ops.fused_3d_slab_contract_schedule(
            s_in,
            s_out,
            x_dtype=x_dt,
            mat_dtype=m_dt,
            out_dtype=o_dt,
            accumulate=False,
            local_mem_budget=49152,
        )
        assert sched_slab is not None
        assert_perf_budget(
            sched_slab,
            device="generic_gpu",
            shape_hints={"nb": 1024},
            max_local_bytes=16384,
            max_private_bytes=64,
            min_occupancy_pct=50.0,
            max_strided_reads=0,
            max_strided_writes=0,
            max_barriers=2,
            allow_warnings=False,
        )
    # 9. 1-WG-per-box zero-amplification 3D DMK p2pw/pw2p across q = 8..16:
    #    1x box grid (no gid(1) amplification), <= 8 KiB padded __local,
    #    <= 128 B unrolled private registers, 0 strided R/W, 0 high warnings.
    for s_in, s_out, x_dt, m_dt, o_dt in (
        ((9, 9, 9), (13, 13, 7), np.float64, np.complex128, np.complex128),
        ((12, 12, 12), (17, 17, 9), np.float64, np.complex128, np.complex128),
        ((14, 14, 14), (21, 21, 11), np.float64, np.complex128, np.complex128),
        ((16, 16, 16), (25, 25, 13), np.float64, np.complex128, np.complex128),
        ((13, 13, 7), (9, 9, 9), np.complex128, np.complex128, np.float64),
        ((17, 17, 9), (12, 12, 12), np.complex128, np.complex128, np.float64),
        ((21, 21, 11), (14, 14, 14), np.complex128, np.complex128, np.float64),
        ((25, 25, 13), (16, 16, 16), np.complex128, np.complex128, np.float64),
    ):
        plan_box = tensor_ops.fused_3d_box_contract_plan(
            s_in,
            s_out,
            x_dtype=x_dt,
            mat_dtype=m_dt,
            out_dtype=o_dt,
            accumulate=False,
            local_mem_budget=49152,
        )
        assert plan_box is not None
        sched_box, n_c0_val = plan_box
        rep_box = assert_perf_budget(
            sched_box,
            device="generic_gpu",
            shape_hints={"nb": 1024, "n_c0": n_c0_val},
            max_local_bytes=12288,
            max_private_bytes=128,
            min_occupancy_pct=22.0,
            max_strided_reads=0,
            max_strided_writes=0,
            max_barriers=2,
        )
        assert not [w for w in rep_box.warnings if w.severity == "high"], (
            s_in,
            s_out,
            rep_box.warnings,
        )

    # 8. Precision-adaptive FP32/Complex64 1-WG-per-box 3D contractions
    #    (2x wider register/shared-memory capacity: n_c0=1 through q=12!).
    for s_in, s_out, x_dt, m_dt, o_dt, exp_nc0 in (
        ((8, 8, 8), (13, 13, 7), np.float32, np.complex64, np.complex64, 1),
        ((13, 13, 7), (8, 8, 8), np.complex64, np.complex64, np.float32, 1),
        ((12, 12, 12), (19, 19, 10), np.float32, np.complex64, np.complex64, 1),
        ((19, 19, 10), (12, 12, 12), np.complex64, np.complex64, np.float32, 1),
        ((16, 16, 16), (25, 25, 13), np.float32, np.complex64, np.complex64, 3),
        ((25, 25, 13), (16, 16, 16), np.complex64, np.complex64, np.float32, 1),
    ):
        plan_f32 = tensor_ops.fused_3d_box_contract_plan(
            s_in,
            s_out,
            x_dtype=x_dt,
            mat_dtype=m_dt,
            out_dtype=o_dt,
            accumulate=False,
            local_mem_budget=49152,
        )
        assert plan_f32 is not None
        sched_f32, nc0_f32 = plan_f32
        assert nc0_f32 <= exp_nc0, (s_in, s_out, nc0_f32, exp_nc0)
        rep_f32 = assert_perf_budget(
            sched_f32,
            device="generic_gpu",
            shape_hints={"nb": 1024, "n_c0": nc0_f32},
            max_local_bytes=8192,
            max_private_bytes=128,
            min_occupancy_pct=24.0,
            max_strided_reads=0,
            max_strided_writes=0,
            max_barriers=2,
        )
        assert not [w for w in rep_f32.warnings if w.severity == "high"], (
            s_in,
            s_out,
            rep_f32.warnings,
        )

    # 9. Per-box rescaled IEEE-754 binary16 pack/unpack GPU schedules
    for sched_fp16, hints_fp16, max_loc, min_occ, max_bar in (
        (
            tensor_ops.per_box_absmax_schedule("gpu"),
            {"nb": 1024, "n_q": 512},
            6144,
            30.0,
            1,
        ),
        (
            tensor_ops.per_box_quantize_fp16_schedule("gpu", 64, 1),
            {"nb": 1024, "n_q": 512},
            0,
            50.0,
            0,
        ),
        (
            tensor_ops.per_box_unpack_fp16_schedule("gpu", 64, 1),
            {"nb": 1024, "n_q": 512},
            0,
            50.0,
            0,
        ),
        (
            tensor_ops.gather_unpack_fp16_boxes_schedule(
                "gpu", 64, 1, accumulate=False
            ),
            {"n_src": 1024, "n_sel": 512, "n_ch": 1, "n_q": 512},
            0,
            50.0,
            0,
        ),
        (
            tensor_ops.gather_unpack_fp16_boxes_schedule(
                "gpu", 64, 1, accumulate=True
            ),
            {"n_src": 1024, "n_sel": 512, "n_ch": 1, "n_q": 512},
            0,
            50.0,
            0,
        ),
    ):
        rep_fp16 = assert_perf_budget(
            sched_fp16,
            device="generic_gpu",
            shape_hints=hints_fp16,
            max_local_bytes=max_loc,
            max_private_bytes=64,
            min_occupancy_pct=min_occ,
            max_strided_reads=0,
            max_strided_writes=0,
            max_barriers=max_bar,
        )
        assert not [w for w in rep_fp16.warnings if w.severity == "high"], (
            rep_fp16.warnings
        )

    # 10. Precision-adaptive FP32/Complex64 & binary16-unpack PDE GPU schedules
    rep_unpack = assert_perf_budget(
        pde_kernels.pde_unpack_fp16_col_scaled_schedule("gpu", 64, 1),
        device="generic_gpu",
        shape_hints={"n_src": 448, "n_tgt": 841},
        max_local_bytes=0,
        max_private_bytes=64,
        min_occupancy_pct=50.0,
        max_strided_reads=0,
        max_strided_writes=0,
        max_barriers=0,
    )
    assert not [w for w in rep_unpack.warnings if w.severity == "high"], (
        rep_unpack.warnings
    )
    for dt_pde in (np.dtype(np.float32), np.dtype(np.complex64)):
        for sched_pde, hints_pde in (
            (
                pde_kernels.pde_stream_case_list1_tiled_schedule(
                    8, 64, val_dtype=dt_pde
                ),
                {
                    "n_tiles": 512,
                    "n_src": 208,
                    "n_tgt": 196,
                    "n_h": 196,
                },
            ),
            (
                pde_kernels.pde_list1_svd_project_schedule(
                    "gpu", 8, 64, val_dtype=dt_pde
                ),
                {"n_tiles": 512, "n_src": 208, "rank": 32},
            ),
            (
                pde_kernels.pde_list1_svd_reconstruct_schedule(
                    "gpu", 8, 64, val_dtype=dt_pde
                ),
                {"n_tiles": 512, "rank": 32, "n_tgt": 196},
            ),
        ):
            rep_pde = assert_perf_budget(
                sched_pde,
                device="generic_gpu",
                shape_hints=hints_pde,
                max_local_bytes=0,
                max_private_bytes=128,
                min_occupancy_pct=35.0,
                max_strided_reads=0,
                max_strided_writes=0,
                max_barriers=0,
            )
            assert not [w for w in rep_pde.warnings if w.severity == "high"], (
                dt_pde,
                rep_pde.warnings,
            )

    # 11. Wave-8h 2D outer-product register-blocked 3D PDE List 1 GPU schedules
    for sched_op in (
        pde_kernels.pde_compressed_list1_gpu_outer_schedule(
            4, 2, 64, val_dtype=np.float64
        ),
        pde_kernels.pde_compressed_list1_gpu_outer_schedule(
            4, 2, 32, val_dtype=np.float64
        ),
        pde_kernels.pde_compressed_list1_gpu_outer_schedule(
            2, 2, 64, val_dtype=np.complex128
        ),
        pde_kernels.pde_stream_case_list1_outer_gpu_schedule(
            4, 2, 64, val_dtype=np.float64
        ),
        pde_kernels.pde_stream_case_list1_outer_gpu_schedule(
            2, 2, 64, val_dtype=np.complex128
        ),
        pde_kernels.pde_list1_svd_project_outer_gpu_schedule(
            4, 2, 32, val_dtype=np.float64
        ),
        pde_kernels.pde_list1_svd_reconstruct_outer_gpu_schedule(
            4, 2, 32, val_dtype=np.float64
        ),
    ):
        rep_op = assert_perf_budget(
            sched_op,
            device="generic_gpu",
            max_local_bytes=0,
            max_private_bytes=64,
            min_occupancy_pct=25.0,
            max_strided_reads=0,
            max_strided_writes=0,
            max_barriers=0,
        )
        assert not [w for w in rep_op.warnings if w.severity == "high"], (
            sched_op,
            rep_op.warnings,
        )

    # 12. Wave-9d Part 2 orbit-resident PDE List 1 GPU schedules
    for sched_orb in (
        pde_kernels.pde_orbit_list1_tiled_schedule(
            "gpu", 8, 64, val_dtype=np.float64
        ),
        pde_kernels.pde_orbit_list1_outer_gpu_schedule(
            4, 2, 64, val_dtype=np.float64
        ),
        pde_kernels.pde_orbit_list1_outer_gpu_schedule(
            2, 2, 64, val_dtype=np.complex128
        ),
        pde_kernels.pde_orbit_list1_svd_project_schedule(
            "gpu", 8, 64, val_dtype=np.float64
        ),
        pde_kernels.pde_orbit_list1_svd_reconstruct_schedule(
            "gpu", 8, 64, val_dtype=np.float64
        ),
    ):
        rep_orb = assert_perf_budget(
            sched_orb,
            device="generic_gpu",
            max_local_bytes=0,
            max_private_bytes=64,
            min_occupancy_pct=25.0,
            max_strided_reads=0,
            max_strided_writes=0,
            max_barriers=0,
        )
        assert not [w for w in rep_orb.warnings if w.severity == "high"], (
            sched_orb,
            rep_orb.warnings,
        )
