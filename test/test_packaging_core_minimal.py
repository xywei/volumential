# SPDX-License-Identifier: MIT
"""Packaging metadata and core-only (no GPU/BIE extras) smoke tests.

Guards two invariants required to keep ``volumential`` PyPI-publishable
(``xywei/volumential#211``) while preserving first-class optional ecosystem
integration (``gpu``, ``bie``, ``inducer``, ``fmmlib``):

1. Both core ``[project].dependencies`` and ALL
   ``[project.optional-dependencies]`` in ``pyproject.toml`` contain zero
   ``git+`` direct references (and built wheel ``METADATA`` / sdist
   ``PKG-INFO`` contain zero ``git+`` / ``@`` direct URLs), while optional
   ``inducer`` Git pins live in ``[tool.uv.sources]``.
2. Core subpackages and pure-CPU/native solvers import and execute cleanly in
   an isolated subprocess where optional ``inducer`` GPU/BIE libraries are
   unavailable, while optional entry points emit actionable ``ImportError``
   hints naming the extra to install.
"""

from __future__ import annotations

import importlib.util
import re
import subprocess
import sys
import tarfile
import tomllib
from pathlib import Path

import pytest
from packaging.requirements import Requirement


_REPO_ROOT = Path(__file__).resolve().parents[1]
_PYPROJECT_PATH = _REPO_ROOT / "pyproject.toml"

# Only genuinely optional (non-core-PyPI) packages are blocked here.
# ``pymbolic``, ``loopy``, and ``pytools`` are mandatory transitive PyPI
# dependencies of core ``loopty>=0.21.0`` / ``modepy>=2026.1`` and are always
# present in a pure-PyPI core installation.
_BLOCKED_OPTIONAL_MODULES: tuple[str, ...] = (
    "pyopencl",
    "boxtree",
    "meshmode",
    "arraycontext",
    "pytential",
    "sumpy",
    "gmsh_interop",
    "pyfmmlib",
)

_CORE_AND_NATIVE_MODULES: tuple[str, ...] = (
    "volumential",
    "volumential.version",
    "volumential._native",
    "volumential._native.builder",
    "volumential._native.cli",
    "volumential._native.registry",
    "volumential.tree",
    "volumential.kernels",
    "volumential.kernels.gaussian",
    "volumential.kernels.greens",
    "volumential.kernels.special_functions",
    "volumential._runtime",
    "volumential._runtime.device",
    "volumential._runtime.host",
    "volumential._runtime.native_compile",
    "volumential._runtime.precision",
    "volumential.solvers",
    "volumential.solvers.mixed_precision",
    "volumential.dmk",
    "volumential.dmk.kernels",
    "volumential.dmk.splitting",
    "volumential.dmk._native_c",
    "volumential.dmk.ops",
    "volumential.dmk.fast_ops",
    "volumential.dmk.box_dmk",
    "volumential.dmk.solver",
    "volumential.dmk.volume_list1",
    "volumential.dmk.flatiron_bdmk",
    "volumential.dmk.pydmk_backend",
    "volumential.fmm",
    "volumential.fmm.adaptive_native_fmm",
    "volumential.fmm.classical_kernels_native",
    "volumential.fmm.wideband_helmholtz_2d",
    "volumential.fmm.wideband_helmholtz_3d",
    "volumential.fmm.octree_bie_multigrid",
    "volumential.fmm.fast_volume_pareto",
    "volumential.fmm.bbq_fast_eval",
    "volumential.fmm.universal_target_specific",
    "volumential.fmm.unified_boxcode",
    "volumential.fmm.unified_boxcode.windows",
    "volumential.fmm.unified_boxcode._local_ball_kernels",
    "volumential.fmm.unified_boxcode.kernels",
    "volumential.fmm.unified_boxcode.proxy_list1",
    "volumential.fmm.unified_boxcode.solver",
    "volumential.fmm.unified_boxcode.local_ball_layer",
    "volumential.fmm._exp_m2l_native_c",
    "volumential.fmm.pde_conforming",
    "volumential.fmm.pde_conforming.config",
    "volumential.fmm.pde_conforming.kernels",
    "volumential.fmm.pde_conforming._native_c",
    "volumential.fmm.taylor_m2l",
    "volumential.fmm.taylor_m2l.basis",
    "volumential.fmm.taylor_m2l.legendre_basis",
    "volumential.fmm.taylor_m2l.operators",
    "volumential.fmm.taylor_m2l.recurrence_basis",
    "volumential.fmm.taylor_m2l.rsr_m2m",
    "volumential.fmm.taylor_m2l.kernels",
    "volumential.fmm.taylor_m2l._native_c",
    "volumential.fmm.taylor_m2l._batch_native_c",
    "volumential.fmm.list1_fold",
    "volumential.fmm._list1_fold_kernels",
    "volumential.fmm._list1_fold_exec",
    "volumential.fmm.list1_sog_table",
    "volumential.fmm._list1_sog_kernels",
    # Wave 3: pure-CPU & lazy-OpenCL/Inducer modules across extensions, tables,
    # mesh, and FMM (list4, unequal_lists, flatiron, fast_native_fmm,
    # list1_factored_table, near_field_manager, native_driver, and BIE solvers).
    "volumential.extensions",
    "volumential.extensions.mixed_laplace",
    "volumential.extensions.source_extension_3d",
    "volumential.mesh",
    "volumential.mesh._tree_kernels",
    "volumential.mesh.tree",
    "volumential.mesh.meshgen",
    "volumential.tables",
    "volumential.tables.table",
    "volumential.tables.table._covariant",
    "volumential.tables.table._duffy_build",
    "volumential.tables.table._duffy_kernels",
    "volumential.tables.table._marshalling",
    "volumential.tables.table._nearfield_table",
    "volumential.tables.table._symmetry",
    "volumential.tables.orbit_kernels",
    "volumential.tables.mixed",
    "volumential.tables.list1",
    "volumential.tables.list1._batch_execute",
    "volumential.tables.list1._batch_kernels",
    "volumential.tables.list1._execute",
    "volumential.tables.list1._fused",
    "volumential.tables.list1._implicit_bd",
    "volumential.tables.list1._kernels",
    "volumential.tables.list1._orbits",
    "volumential.fmm.list4",
    "volumential.fmm.unequal_lists",
    "volumential.fmm.flatiron",
    "volumential.fmm.fast_native_fmm",
    "volumential.fmm.fast_native_fmm._host_hierarchy",
    "volumential.fmm.fast_native_fmm._loopty_ops",
    "volumential.fmm.fast_native_fmm._point_fmm",
    "volumential.fmm.fast_native_fmm._types",
    "volumential.fmm.fast_native_fmm._volume_fmm",
    "volumential.fmm.list1_factored_table",
    "volumential.fmm.list1_factored_table._serialization",
    "volumential.fmm.list1_factored_table._symmetry",
    "volumential.fmm.list1_factored_table._table",
    "volumential.fmm.list1_factored_table._types",
    "volumential.fmm.near_field_manager",
    "volumential.fmm.native_driver",
    "volumential.fmm.native_driver._helpers",
    "volumential.fmm.native_driver._m2l",
    "volumential.fmm.native_driver._near_lists",
    "volumential.fmm.native_driver.batch",
    "volumential.fmm.native_driver.driver",
    "volumential.fmm.native_driver.plan",
    "volumential.fmm.composite_ls_solver",
    "volumential.fmm.cutcell_high_order_bvp",
    "volumential.fmm.cutcell_local_fit",
    "volumential.fmm.fast_surface_bie",
    "volumential.fmm.recursive_3d_rcip",
    "volumential.fmm.unified_bbq",
    "volumential.fmm.vertex_rcip_hardening",
    # Wave 4: driver, exp_m2l, taylor_m2l (engine + _rsr_gpu + plans),
    # pde_conforming (basis, _projected_cache, engine including _base_setup),
    # singular_lifting, mesh.interpolation, and tables.{cache,windowed_rke}.
    "volumential.fmm._base",
    "volumential.fmm.driver",
    "volumential.fmm.driver._drive",
    "volumential.fmm.driver._factory",
    "volumential.fmm.driver._helpers",
    "volumential.fmm.driver._protocols",
    "volumential.fmm.exp_m2l",
    "volumential.fmm.exp_m2l._engine_downward",
    "volumential.fmm.exp_m2l._engine_far",
    "volumential.fmm.exp_m2l._engine_setup",
    "volumential.fmm.exp_m2l._engine_unequal",
    "volumential.fmm.exp_m2l.engine",
    "volumential.fmm.exp_m2l.kernels",
    "volumential.fmm.exp_m2l.pde_conforming",
    "volumential.fmm.exp_m2l.plans",
    "volumential.fmm.exp_m2l.rsr",
    "volumential.fmm.pde_conforming.basis",
    "volumential.fmm.pde_conforming._projected_cache",
    "volumential.fmm.pde_conforming.engine",
    "volumential.fmm.pde_conforming.engine._base",
    "volumential.fmm.pde_conforming.engine._base_eval",
    "volumential.fmm.pde_conforming.engine._base_native_c",
    "volumential.fmm.pde_conforming.engine._base_setup",
    "volumential.fmm.pde_conforming.engine._boxcode",
    "volumential.fmm.pde_conforming.engine._fmmlib",
    "volumential.fmm.pde_conforming.engine._helpers",
    "volumential.fmm.singular_lifting",
    "volumential.fmm.taylor_m2l._helmholtz_exp",
    "volumential.fmm.taylor_m2l._rsr_gpu",
    "volumential.fmm.taylor_m2l.plans",
    "volumential.fmm.taylor_m2l.engine",
    "volumential.fmm.taylor_m2l.engine._far_downward",
    "volumential.fmm.taylor_m2l.engine._far_engine",
    "volumential.fmm.taylor_m2l.engine._far_m2l_bessel",
    "volumential.fmm.taylor_m2l.engine._far_m2l_dispatch",
    "volumential.fmm.taylor_m2l.engine._far_m2l_monomial",
    "volumential.fmm.taylor_m2l.engine._far_setup",
    "volumential.fmm.taylor_m2l.engine._far_unequal",
    "volumential.fmm.taylor_m2l.engine._far_upward",
    "volumential.fmm.taylor_m2l.engine._pde_engine",
    "volumential.fmm.taylor_m2l.engine._schedules",
    "volumential.mesh.interpolation",
    "volumential.mesh.interpolation._helpers",
    "volumential.mesh.interpolation._kernels",
    "volumential.mesh.interpolation._meshmode",
    "volumential.mesh.interpolation._volume",
    "volumential.tables.cache",
    "volumential.tables.cache._manager",
    "volumential.tables.cache._payload",
    "volumential.tables.cache._routing_mixin",
    "volumential.tables.cache._sqlite_mixin",
    "volumential.tables.cache._types",
    "volumential.tables.windowed_rke",
)


def _normalize_pkg_name(requirement: str) -> str:
    """Extract and PEP 503-normalize the distribution name from a requirement."""
    match = re.match(r"^\s*([A-Za-z0-9][A-Za-z0-9._-]*)", requirement)
    assert match is not None, (
        f"Could not parse distribution name from {requirement!r}"
    )
    return re.sub(r"[-_.]+", "-", match.group(1)).lower()


def _load_pyproject() -> dict:
    """Load and parse the repository's ``pyproject.toml``."""
    return tomllib.loads(_PYPROJECT_PATH.read_text(encoding="utf-8"))


def test_pyproject_core_dependencies_pypi_clean() -> None:
    """Core ``dependencies`` must be PyPI-installable with zero ``git+`` URLs."""
    pyproject = _load_pyproject()
    core_deps: list[str] = pyproject["project"]["dependencies"]
    assert core_deps, "Expected non-empty [project].dependencies"

    for raw_req in core_deps:
        parsed = Requirement(raw_req)
        assert parsed.url is None and "git+" not in raw_req, (
            f"Core dependency contains direct URL: {raw_req!r}"
        )

    core_names = {_normalize_pkg_name(req) for req in core_deps}
    assert {"numpy", "scipy", "modepy", "loopty"}.issubset(core_names), (
        f"Expected core dependencies to include numpy, scipy, modepy, loopty; "
        f"got {sorted(core_names)}"
    )

    optional_only = {
        "pyopencl",
        "loopy",
        "boxtree",
        "meshmode",
        "arraycontext",
        "pytential",
        "sumpy",
        "pymbolic",
        "pytools",
        "gmsh-interop",
        "pyfmmlib",
    }
    leaked = core_names & optional_only
    assert not leaked, (
        f"Optional GPU/BIE/FMMLib packages must not appear in core dependencies: "
        f"{sorted(leaked)}"
    )


def test_pyproject_optional_extras_declared_cleanly() -> None:
    """Optional extras stay PyPI-clean; Git pins live in ``[tool.uv.sources]``."""
    pyproject = _load_pyproject()
    extras: dict[str, list[str]] = pyproject["project"]["optional-dependencies"]

    for expected in ("gpu", "bie", "inducer", "fmmlib", "benchmark", "test", "doc"):
        assert expected in extras, f"Missing optional extra {expected!r}"

    # Inducer extras must stay respectful and never use "legacy" naming.
    for extra_name in extras:
        assert "legacy" not in extra_name.lower(), (
            f"Optional extra name must not use 'legacy': {extra_name!r}"
        )

    # PyPI Warehouse rejects ANY git+ / direct URL in Requires-Dist, even
    # inside optional-dependencies.
    for extra_name, reqs in extras.items():
        for raw_req in reqs:
            parsed = Requirement(raw_req)
            assert parsed.url is None and "git+" not in raw_req, (
                f"Optional extra {extra_name!r} contains direct URL: {raw_req!r}"
            )

    gpu_names = {_normalize_pkg_name(req) for req in extras["gpu"]}
    expected_gpu = {"pyopencl", "loopy", "boxtree", "pymbolic", "pytools"}
    assert expected_gpu.issubset(gpu_names)

    bie_names = {_normalize_pkg_name(req) for req in extras["bie"]}
    assert {
        "meshmode",
        "arraycontext",
        "pytential",
        "sumpy",
        "pymbolic",
        "pytools",
        "gmsh-interop",
    }.issubset(bie_names)

    assert "volumential[gpu,bie]" in extras["inducer"]
    assert "volumential[inducer]" in extras["test"]
    assert "volumential[inducer]" in extras["doc"]

    # ``fmmlib`` resolves ``pyfmmlib>=2026.1`` cleanly from PyPI.
    assert extras["fmmlib"] == ["pyfmmlib>=2026.1"]

    # Development/CI Git pins for the optional inducer stack live in
    # [tool.uv.sources] (never emitted into wheel METADATA / sdist PKG-INFO).
    sources = pyproject.get("tool", {}).get("uv", {}).get("sources", {})
    expected_git_pins = {
        "arraycontext",
        "boxtree",
        "gmsh-interop",
        "loopy",
        "meshmode",
        "pymbolic",
        "pytential",
        "pytools",
        "sumpy",
    }
    normalized_sources = {_normalize_pkg_name(k): v for k, v in sources.items()}
    assert expected_git_pins.issubset(normalized_sources), (
        f"Missing [tool.uv.sources] Git pins: "
        f"{sorted(expected_git_pins - set(normalized_sources))}"
    )
    commit_re = re.compile(r"^[0-9a-f]{40}$")
    for pkg in expected_git_pins:
        entry = normalized_sources[pkg]
        assert isinstance(entry, dict) and "git" in entry, (
            f"[tool.uv.sources].{pkg} must specify a git URL: {entry!r}"
        )
        assert commit_re.match(entry.get("rev", "")), (
            f"[tool.uv.sources].{pkg} must pin a 40-char commit rev: {entry!r}"
        )


def _assert_metadata_pypi_clean(label: str, metadata_text: str) -> None:
    """Assert distribution METADATA/PKG-INFO has zero ``git+`` / direct URLs."""
    requires_dist = [
        line
        for line in metadata_text.splitlines()
        if line.startswith("Requires-Dist:")
    ]
    assert requires_dist, f"{label} had no Requires-Dist headers"
    bad: list[str] = []
    for line in requires_dist:
        raw = line.split(":", 1)[1].strip()
        parsed = Requirement(raw)
        if parsed.url is not None or "git+" in raw:
            bad.append(line)
    assert not bad, (
        f"{label} contains PyPI-rejected direct URL Requires-Dist lines:\n"
        + "\n".join(bad)
    )
    extras_headers = {
        line.split(":", 1)[1].strip()
        for line in metadata_text.splitlines()
        if line.startswith("Provides-Extra:")
    }
    assert {"gpu", "bie", "inducer", "fmmlib", "benchmark", "test", "doc"}.issubset(
        extras_headers
    ), f"{label} missing Provides-Extra entries: {sorted(extras_headers)}"


def test_built_wheel_and_sdist_metadata_have_zero_git_urls(
    tmp_path: Path,
) -> None:
    """Built wheel METADATA and sdist PKG-INFO contain zero ``@ git+`` lines."""
    import os

    from setuptools import build_meta

    meta_dir = tmp_path / "wheel_meta"
    sdist_dir = tmp_path / "sdist"
    meta_dir.mkdir()
    sdist_dir.mkdir()

    prev_cwd = Path.cwd()
    os.chdir(_REPO_ROOT)
    try:
        dist_info_name = build_meta.prepare_metadata_for_build_wheel(str(meta_dir))
        wheel_metadata = (meta_dir / dist_info_name / "METADATA").read_text(
            encoding="utf-8"
        )
        sdist_filename = build_meta.build_sdist(str(sdist_dir))
    finally:
        os.chdir(prev_cwd)

    _assert_metadata_pypi_clean(f"wheel/{dist_info_name}/METADATA", wheel_metadata)

    with tarfile.open(sdist_dir / sdist_filename, "r:gz") as tf:
        pkg_info_members = [
            m
            for m in tf.getmembers()
            if m.name.count("/") == 1 and m.name.endswith("/PKG-INFO")
        ]
        assert len(pkg_info_members) == 1, (
            f"Expected 1 top-level PKG-INFO in {sdist_filename}, "
            f"got {pkg_info_members}"
        )
        extracted = tf.extractfile(pkg_info_members[0])
        assert extracted is not None
        sdist_metadata = extracted.read().decode("utf-8")

    _assert_metadata_pypi_clean(f"sdist/{sdist_filename}/PKG-INFO", sdist_metadata)


def test_bump_git_pins_reads_uv_sources() -> None:
    """``.github/scripts/bump_git_pins.py`` parses ``[tool.uv.sources]`` cleanly."""
    script_path = _REPO_ROOT / ".github" / "scripts" / "bump_git_pins.py"
    if not script_path.is_file():
        pytest.skip(
            "Repository checkout required for .github/scripts/bump_git_pins.py"
        )
    spec = importlib.util.spec_from_file_location("bump_git_pins", script_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)

    pins = module.read_pins(_load_pyproject())
    assert {
        "arraycontext",
        "boxtree",
        "gmsh-interop",
        "loopy",
        "meshmode",
        "pymbolic",
        "pytential",
        "pytools",
        "sumpy",
    } == set(pins)


def test_pyproject_metadata_urls_cli_and_py_typed() -> None:
    """Distribution metadata declares PyPI URLs, CLI script, and PEP 561 marker."""
    pyproject = _load_pyproject()
    project = pyproject["project"]

    urls: dict[str, str] = project.get("urls", {})
    for key in ("Homepage", "Documentation", "Repository", "Issues", "Changelog"):
        assert key in urls and urls[key].startswith("https://"), (
            f"Missing or invalid [project.urls].{key!r}: {urls.get(key)!r}"
        )

    scripts: dict[str, str] = project.get("scripts", {})
    assert scripts.get("volumential") == "volumential._native.cli:main"

    py_typed = _REPO_ROOT / "volumential" / "py.typed"
    assert py_typed.is_file(), f"Missing PEP 561 marker: {py_typed}"


def test_core_only_subprocess_imports_and_hints() -> None:
    """Core modules and native solvers import with optional libs blocked."""
    script = f"""
import importlib
import sys

for mod_name in {_BLOCKED_OPTIONAL_MODULES!r}:
    sys.modules[mod_name] = None

for target in {_CORE_AND_NATIVE_MODULES!r}:
    importlib.import_module(target)

import volumential
import volumential._runtime.device as dev
import volumential.kernels as knl

assert volumential.VERSION_TEXT
assert callable(volumential.tree.build_adaptive_tree_numpy)
assert callable(knl.eval_scalar_sl_greens)

# CLI parser works without optional GPU/BIE libraries.
import volumential._native.cli as cli
parser = cli._build_parser()
assert "volumential" in parser.format_help()

# Optional GPU/BIE surfaces must raise actionable ImportError hints.
checks = (
    (
        "kernels.ConstantKernel",
        lambda: getattr(knl, "ConstantKernel"),
        "volumential[",
    ),
    (
        "kernels.symmetry",
        lambda: importlib.import_module("volumential.kernels.symmetry"),
        "volumential[",
    ),
    (
        "device.create_fp64_context",
        lambda: dev.create_fp64_context(),
        "volumential[gpu]",
    ),
    (
        "volumential.VolumePotentialSource",
        lambda: getattr(volumential, "VolumePotentialSource"),
        "volumential[",
    ),
    (
        "unified_boxcode.UnifiedBoxCodeSolver(backend='opencl')",
        lambda: importlib.import_module(
            "volumential.fmm.unified_boxcode"
        ).make_unified_boxcode_solver(None, dim=2, backend="opencl"),
        "volumential[gpu]",
    ),
    (
        "dmk.ops.dmk_permute_channels",
        lambda: importlib.import_module(
            "volumential.dmk.ops"
        ).dmk_permute_channels(None, None, None),
        "volumential[gpu]",
    ),
    (
        "_exp_m2l_native_c.run_exp_rsr_cyclic_m2m_opencl",
        lambda: importlib.import_module(
            "volumential.fmm._exp_m2l_native_c"
        ).run_exp_rsr_cyclic_m2m_opencl(None, None, None, None),
        "volumential[gpu]",
    ),
    (
        "list1_fold.List1FoldPlan.apply_opencl",
        lambda: importlib.import_module(
            "volumential.fmm.list1_fold"
        ).List1FoldPlan(
            [], [0], [0], n_sbox=1, n_tbox=1, dtype="float64"
        ).apply_opencl(None, None, None),
        "volumential[gpu]",
    ),
    (
        "pde_conforming.kernels.build_pde_list1_stream_plan",
        lambda: importlib.import_module(
            "volumential.fmm.pde_conforming.kernels"
        ).build_pde_list1_stream_plan(None, [0], [], [], []),
        "volumential[gpu]",
    ),
    (
        "taylor_m2l.kernels.launch_1d",
        lambda: importlib.import_module(
            "volumential.fmm.taylor_m2l.kernels"
        ).launch_1d(None, None, "auto", (), {{}}),
        "volumential[gpu]",
    ),
    (
        "extensions.compute_harmonic_extension",
        lambda: getattr(
            importlib.import_module("volumential.extensions"),
            "compute_harmonic_extension",
        ),
        "volumential[inducer]",
    ),
    (
        "tables.mixed.mixed_laplace_table",
        lambda: importlib.import_module(
            "volumential.tables.mixed"
        ).mixed_laplace_table(None, 0),
        "volumential[bie]",
    ),
    (
        "tables.orbit_kernels.fold_on_queue",
        lambda: importlib.import_module(
            "volumential.tables.orbit_kernels"
        ).fold_on_queue(None, None, None),
        "volumential[gpu]",
    ),
    (
        "tables.list1.upload_grouped_orbit_matrices",
        lambda: importlib.import_module(
            "volumential.tables.list1"
        ).upload_grouped_orbit_matrices(None, None),
        "volumential[gpu]",
    ),
    (
        "mesh.meshgen.make_uniform_cubic_grid",
        lambda: importlib.import_module(
            "volumential.mesh.meshgen"
        ).make_uniform_cubic_grid(2),
        "volumential[gpu]",
    ),
    (
        "mesh.meshgen.make_tree_of_boxes_root",
        lambda: getattr(
            importlib.import_module("volumential.mesh.meshgen"),
            "make_tree_of_boxes_root",
        ),
        "volumential[gpu]",
    ),
    (
        "fmm.native_driver._helpers._to_dev_if_queue",
        lambda: importlib.import_module(
            "volumential.fmm.native_driver._helpers"
        )._to_dev_if_queue([1.0], object()),
        "volumential[gpu]",
    ),
    (
        "fmm.driver.make_volume_fmm_wrangler",
        lambda: importlib.import_module(
            "volumential.fmm.driver"
        ).make_volume_fmm_wrangler(None, None, [], None, 2),
        "volumential[inducer]",
    ),
    (
        "fmm.exp_m2l.kernels._run_e2e_csr",
        lambda: importlib.import_module(
            "volumential.fmm.exp_m2l.kernels"
        )._run_e2e_csr(
            None, None, None, None, None, None, None, None, None, None,
            use_fp16_storage=False, transform="cpu", allocator=None,
        ),
        "volumential[gpu]",
    ),
    (
        "fmm.taylor_m2l._rsr_gpu.run_rsr_cyclic_m2m_opencl",
        lambda: importlib.import_module(
            "volumential.fmm.taylor_m2l._rsr_gpu"
        ).run_rsr_cyclic_m2m_opencl(None, None, None, None),
        "volumential[gpu]",
    ),
    (
        "fmm.taylor_m2l.engine._schedules._quantize_fp16_box_rows",
        lambda: importlib.import_module(
            "volumential.fmm.taylor_m2l.engine._schedules"
        )._quantize_fp16_box_rows(None, None, None),
        "volumential[gpu]",
    ),
    (
        "fmm.pde_conforming.engine._helpers._resolve_list1_traversal_arrays",
        lambda: importlib.import_module(
            "volumential.fmm.pde_conforming.engine._helpers"
        )._resolve_list1_traversal_arrays(None, None, None, "boxtree"),
        "volumential[gpu]",
    ),
    (
        "fmm.pde_conforming.engine._base_setup._require_sumpy_e2p",
        lambda: importlib.import_module(
            "volumential.fmm.pde_conforming.engine._base_setup"
        )._require_sumpy_e2p(),
        "volumential[bie]",
    ),
    (
        "fmm.pde_conforming.engine._base_setup._require_sumpy_local",
        lambda: importlib.import_module(
            "volumential.fmm.pde_conforming.engine._base_setup"
        )._require_sumpy_local(),
        "volumential[bie]",
    ),
    (
        "mesh.interpolation.ElementsToSourcesLookup",
        lambda: importlib.import_module(
            "volumential.mesh.interpolation"
        ).ElementsToSourcesLookup(),
        "volumential[inducer]",
    ),
    (
        "mesh.interpolation.interpolate_to_meshmode",
        lambda: importlib.import_module(
            "volumential.mesh.interpolation"
        ).interpolate_to_meshmode(None, None, None),
        "volumential[bie]",
    ),
    (
        "tables.cache.NearFieldInteractionTableManager.get_sumpy_kernel",
        lambda: importlib.import_module(
            "volumential.tables.cache"
        ).NearFieldInteractionTableManager.__new__(
            importlib.import_module(
                "volumential.tables.cache"
            ).NearFieldInteractionTableManager
        ).get_sumpy_kernel(3, "Laplace"),
        "volumential[bie]",
    ),
)
for label, fn, expected_hint in checks:
    try:
        fn()
    except ImportError as exc:
        msg = str(exc)
        assert expected_hint in msg, (
            f"{{label}} ImportError lacked {{expected_hint!r}}: {{msg!r}}"
        )
    else:
        raise AssertionError(
            f"{{label}} unexpectedly succeeded with optional deps blocked"
        )
"""
    proc = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, (
        f"Core-only import subprocess failed (rc={proc.returncode}):\n"
        f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )


def test_core_only_subprocess_3d_adaptive_fmm_and_omg_bie_smoke() -> None:
    """3D adaptive FMM + OMG-BIE smoke solves pass with optional libs blocked."""
    script = f"""
import sys

for mod_name in {_BLOCKED_OPTIONAL_MODULES!r}:
    sys.modules[mod_name] = None

import numpy as np

from volumential.fmm.adaptive_native_fmm import (
    adaptive_direct_eval,
    adaptive_fmm_eval,
)
from volumential.fmm.octree_bie_multigrid import (
    MultigridKernelSpec,
    OctreeMultigridConfig,
    TriangularSurfaceBIEOperator,
    eval_multigrid_dl_kernel,
    eval_multigrid_sl_kernel,
    make_icosphere_tri_mesh,
    solve_bie_gmres_mg,
)
from volumential.tree import AdaptiveTreeConfig

# 1. 3D Adaptive Laplace FMM smoke solve
rng = np.random.default_rng(2026)
n_pts = 256
pts = rng.uniform(-1.0, 1.0, size=(3, n_pts))
charges = rng.standard_normal(n_pts)

cfg_fmm = AdaptiveTreeConfig(max_leaf_size=24, backend="auto")
res = adaptive_fmm_eval(
    pts,
    charges=charges,
    kernel="laplace",
    tol=1e-6,
    config=cfg_fmm,
)
u_ref, _ = adaptive_direct_eval(
    pts,
    charges=charges,
    kernel="laplace",
    backend="auto",
)
rel_err_fmm = float(
    np.linalg.norm(res.pot - u_ref) / max(float(np.linalg.norm(u_ref)), 1e-30)
)
assert np.all(np.isfinite(res.pot)), "Adaptive FMM produced non-finite values"
assert rel_err_fmm < 1e-5, (
    f"Adaptive FMM relative L2 error too large: {{rel_err_fmm:.3e}}"
)

# 2. 3D OMG-BIE (Octree Multigrid BIE) smoke solve on triaxial icosphere
mesh = make_icosphere_tri_mesh(subdivisions=1, quad_order=4, axes=(1.0, 1.2, 1.5))
spec = MultigridKernelSpec(family="laplace", dim=3, param=0.0)
op = TriangularSurfaceBIEOperator(
    mesh,
    spec,
    alpha=-0.5,
    beta=1.0,
    gamma=0.0,
    n_duffy_gl=4,
    near_subdiv_gl=3,
)
x_ext = np.array([3.5, -2.5, 2.8], dtype=np.float64)
x_eval = np.array([[0.15, -0.2, 0.25]], dtype=np.float64)
rhs = eval_multigrid_sl_kernel(mesh.nodes, x_ext[None, :], spec)[:, 0]

mg_cfg = OctreeMultigridConfig(
    poly_degree=2,
    max_leaf_nodes=24,
    max_bottom_dofs=96,
    min_coarse_levels=2,
)
mg = op.build_multigrid(mg_cfg)
sol = solve_bie_gmres_mg(op.matvec, rhs, preconditioner=mg, tol=1e-7)
assert sol.converged, f"OMG-BIE GMRES did not converge: {{sol}}"
assert sol.n_iterations <= 10, f"Too many OMG-BIE iterations: {{sol.n_iterations}}"

sw = sol.solution * mesh.quad_weights
u_num = float(
    (eval_multigrid_dl_kernel(x_eval, mesh.nodes, mesh.normals, spec) @ sw)[0]
)
u_exact = float(eval_multigrid_sl_kernel(x_eval, x_ext[None, :], spec)[0, 0])
rel_err_bie = abs(u_num - u_exact) / max(abs(u_exact), 1e-30)
assert rel_err_bie < 5e-3, (
    f"OMG-BIE interior potential error too large: {{rel_err_bie:.3e}}"
)
print(
    f"SMOKE_OK fmm_err={{rel_err_fmm:.2e}} "
    f"bie_iters={{sol.n_iterations}} bie_err={{rel_err_bie:.2e}}"
)
"""
    proc = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, (
        f"Core-only smoke solve subprocess failed (rc={proc.returncode}):\n"
        f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )
    assert "SMOKE_OK" in proc.stdout


def test_core_only_subprocess_dmk_and_unified_boxcode_cpu_smoke() -> None:
    """Box-DMK and Unified Boxcode run CPU ``loopty-c`` without optional libs."""
    script = f"""
import itertools
import sys
from types import SimpleNamespace

for mod_name in {_BLOCKED_OPTIONAL_MODULES!r}:
    sys.modules[mod_name] = None

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.special import exp1

from volumential.dmk import LaplaceDMKKernel, make_box_dmk_solver
from volumential.fmm.unified_boxcode import (
    apply_direct_list1,
    apply_proxy_list1,
    build_box_partition,
    build_proxy_list1_plan,
    eval_free_space_kernel,
    make_unified_boxcode_solver,
)

# 1. Box-DMK 2D CPU loopty-c solve on a pure-NumPy uniform quadtree
dim = 2
nlevels = 2
q_order = 6
root_extent = 2.0
q_x, _ = leggauss(q_order)
q_grids = np.meshgrid(*([q_x] * dim), indexing="ij")
q_ref = np.stack([g.ravel() for g in q_grids], axis=0)
n_q = q_order ** dim

box_levels = []
box_centers = []
box_child_ids = []
box_source_starts = []
box_source_counts = []
sources_list = []

queue_boxes = [(0, np.zeros(dim, dtype=np.float64))]
idx = 0
while idx < len(queue_boxes):
    lev, ctr = queue_boxes[idx]
    box_levels.append(lev)
    box_centers.append(ctr)
    if lev < nlevels:
        h_child = root_extent * (0.5 ** (lev + 1))
        cids = []
        for bits in itertools.product((-0.5, 0.5), repeat=dim):
            c_idx = len(queue_boxes)
            c_ctr = ctr + np.array(bits, dtype=np.float64) * h_child
            queue_boxes.append((lev + 1, c_ctr))
            cids.append(c_idx)
        box_child_ids.append(cids)
        box_source_starts.append(0)
        box_source_counts.append(0)
    else:
        h = root_extent * (0.5 ** lev)
        start = len(sources_list) * n_q
        sources_list.append(ctr[:, None] + 0.5 * h * q_ref)
        box_child_ids.append([0] * (1 << dim))
        box_source_starts.append(start)
        box_source_counts.append(n_q)
    idx += 1

sources = np.concatenate(sources_list, axis=1)
n_pts = sources.shape[1]
tree = SimpleNamespace(
    root_extent=root_extent,
    box_levels=np.array(box_levels, dtype=np.int32),
    box_centers=np.stack(box_centers, axis=1),
    box_child_ids=np.array(box_child_ids, dtype=np.int32).T,
    box_source_starts=np.array(box_source_starts, dtype=np.int64),
    box_source_counts_nonchild=np.array(box_source_counts, dtype=np.int32),
    nsources=n_pts,
    sources=tuple(np.ascontiguousarray(sources[a]) for a in range(dim)),
    user_source_ids=np.arange(n_pts, dtype=np.int64),
    sorted_target_ids=np.arange(n_pts, dtype=np.int64),
)

a = 0.25
r2 = np.sum(sources ** 2, axis=0)
f = np.exp(-r2 / (a * a))
kernel = LaplaceDMKKernel(dim=dim)
dmk_solver = make_box_dmk_solver(
    None, tree, kernel, eps=1e-7, q_order=q_order, backend="loopty-c"
)
u_dmk = dmk_solver.evaluate(f)
u_exact = -(a * a / 4.0) * (np.log(r2) + exp1(r2 / (a * a)))
dmk_err = float(np.linalg.norm(u_dmk - u_exact) / np.linalg.norm(u_exact))
assert np.all(np.isfinite(u_dmk)), "Box-DMK produced non-finite values"
assert dmk_err < 5e-5, f"Box-DMK 2D CPU rel error too large: {{dmk_err:.3e}}"

# Verify Box-DMK OpenCL request raises actionable ImportError
try:
    make_box_dmk_solver(
        None, tree, kernel, eps=1e-7, q_order=q_order, backend="opencl"
    )
except ImportError as exc:
    assert "volumential[gpu]" in str(exc), f"Missing extra hint: {{exc}}"
else:
    raise AssertionError("Box-DMK backend='opencl' unexpectedly succeeded")

# 2. Unified Boxcode 2D CPU loopty-c solve (level=2 proxy_windowed + CPU far-field)
rng = np.random.default_rng(2026)
pts2 = rng.uniform(-1.0, 1.0, size=(160, 2))
w2 = rng.standard_normal(160)
diff = pts2[:, None, :] - pts2[None, :, :]
dist = np.linalg.norm(diff, axis=-1)
nz = dist > 1e-14
safe = np.where(nz, dist, 1.0)
u_ref2 = (
    np.where(
        nz,
        eval_free_space_kernel(safe, dim=2, kernel_type="laplace", param=0.0),
        0.0,
    )
    @ w2
)

ub_proxy = make_unified_boxcode_solver(
    None,
    dim=2,
    tol=1e-6,
    kernel_type="laplace",
    level=2,
    list1_mode="proxy_windowed",
    backend="loopty-c",
)
res_proxy = ub_proxy.solve_points(pts2, w2)
ub_proxy_err = float(
    np.linalg.norm(res_proxy.potential - u_ref2) / np.linalg.norm(u_ref2)
)
assert res_proxy.backend_used == "loopty-c"
assert ub_proxy_err < 5e-6, (
    f"Unified Boxcode 2D proxy_windowed rel error too large: {{ub_proxy_err:.3e}}"
)

ub_direct = make_unified_boxcode_solver(
    None,
    dim=2,
    tol=1e-6,
    kernel_type="laplace",
    level=1,
    list1_mode="direct_p2p",
    backend="loopty-c",
)
res_direct = ub_direct.solve_points(pts2, w2)
ub_direct_err = float(
    np.linalg.norm(res_direct.potential - u_ref2) / np.linalg.norm(u_ref2)
)
assert ub_direct_err < 1e-12, (
    f"Unified Boxcode 2D direct_p2p rel error too large: {{ub_direct_err:.3e}}"
)

# Verify Unified Boxcode OpenCL requests raise actionable ImportError
part = build_box_partition(
    pts2 + 1.04,
    level=1,
    domain_lo=np.zeros(2, dtype=np.float64),
    domain_width=2.08,
)
plan = build_proxy_list1_plan(part, tol=1e-6, kernel_type="laplace")
for label, fn in (
    (
        "make_unified_boxcode_solver(opencl)",
        lambda: make_unified_boxcode_solver(None, dim=2, backend="opencl"),
    ),
    (
        "apply_proxy_list1(opencl)",
        lambda: apply_proxy_list1(part, plan, w2[part.order], backend="opencl"),
    ),
    (
        "apply_direct_list1(opencl)",
        lambda: apply_direct_list1(part, w2[part.order], backend="opencl"),
    ),
):
    try:
        fn()
    except ImportError as exc:
        assert "volumential[gpu]" in str(exc), f"{{label}} missing hint: {{exc}}"
    else:
        raise AssertionError(f"{{label}} unexpectedly succeeded")

assert sys.modules.get("pyopencl") is None
print(
    f"DMK_UB_CPU_OK dmk_err={{dmk_err:.2e}} "
    f"ub_proxy_err={{ub_proxy_err:.2e}} ub_direct_err={{ub_direct_err:.2e}}"
)
"""
    proc = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, (
        f"Core-only DMK / Unified Boxcode CPU smoke failed (rc={proc.returncode}):\n"
        f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )
    assert "DMK_UB_CPU_OK" in proc.stdout


def test_core_only_subprocess_native_c_fmm_and_sog_fold_cpu_smoke() -> None:
    """Native-C FMM, List1SOGTable, and List1Fold run CPU Loopty-C sans GPU."""
    script = f"""
import sys

for mod_name in {_BLOCKED_OPTIONAL_MODULES!r}:
    sys.modules[mod_name] = None

import numpy as np

from volumential.fmm._exp_m2l_native_c import (
    all_exp_native_c_schedules,
    run_exp_rsr_cyclic_l2l_opencl,
)
from volumential.fmm.list1_fold import (
    FoldPattern,
    List1FoldPlan,
    parity_sign,
)
from volumential.fmm.list1_sog_table import (
    List1SOGConfig,
    build_list1_sog_table,
)
from volumential.fmm.pde_conforming._native_c import (
    run_extract_modes_native_c,
)
from volumential.fmm.taylor_m2l import (
    build_monomial_exp_operators,
    build_taylor_basis,
    build_taylor_octant_m2m,
)
from volumential.fmm.taylor_m2l._batch_native_c import (
    taylor_batch_p2m_tiled_cpu_kernel,
)
from volumential.fmm.taylor_m2l._native_c import (
    all_taylor_native_c_schedules,
)

# 1. List1SOGTable 3D Laplace CPU Loopty-C vs NumPy reference
rng = np.random.default_rng(2026)
sog_cfg = List1SOGConfig(
    quad_order=3, kernel="laplace", param=0.0, box_extent=1.0, tol=1e-6
)
sog_tbl = build_list1_sog_table(sog_cfg)
f_grid = rng.standard_normal((2, 2, 2, 27))
u_sog_c = sog_tbl.apply_grid(f_grid, backend="c")
u_sog_np = sog_tbl.apply_grid(f_grid, backend="numpy")
sog_err = float(np.max(np.abs(u_sog_c - u_sog_np)))
assert np.all(np.isfinite(u_sog_c)), "List1SOGTable C backend produced non-finite"
assert sog_err < 1e-12, f"List1SOGTable C vs NumPy diff too large: {{sog_err:.3e}}"

# 2. List1FoldPlan CPU Loopty-C vs exact direct reflection formula
n_s, n_t = 12, 10
src_par = np.arange(n_s, dtype=np.int64) & 7
tgt_par = np.arange(n_t, dtype=np.int64) & 7
mat = rng.standard_normal((n_s, n_t))
tbox = np.array([0, 0, 1, 1], dtype=np.int64)
sbox = np.array([0, 1, 0, 1], dtype=np.int64)
code = np.array([0, 3, 5, 6], dtype=np.int64)
scale = np.array([1.0, -0.5, 0.75, 1.25], dtype=np.float64)
plan = List1FoldPlan(
    [FoldPattern(matrix=mat, tbox=tbox, sbox=sbox, code=code, scale=scale)],
    src_par,
    tgt_par,
    n_sbox=2,
    n_tbox=2,
    dtype=np.float64,
)
x_fold = rng.standard_normal((2, n_s))
y_fold = plan.apply(x_fold)
y_ref = np.zeros((2, n_t), dtype=np.float64)
for tb, sb, cd, sc in zip(tbox, sbox, code, scale, strict=True):
    ds = parity_sign(cd, src_par)
    dt = parity_sign(cd, tgt_par)
    y_ref[tb] += sc * ((x_fold[sb] * ds) @ mat) * dt
fold_err = float(np.max(np.abs(y_fold - y_ref)))
assert fold_err < 1e-12, f"List1FoldPlan C vs ref diff too large: {{fold_err:.3e}}"

# 3. PDE-conforming Native-C mode extraction kernel
x_modes = rng.standard_normal((4, 16))
mode_idx = np.array([0, 3, 5, 9, 12, 15], dtype=np.int32)
box_scale = np.array([1.0, 2.0, -0.5, 0.25], dtype=np.float64)
out_modes = np.empty((4, mode_idx.size), dtype=np.float64)
run_extract_modes_native_c(x_modes, mode_idx, out_modes, box_scale=box_scale)
modes_ref = x_modes[:, mode_idx] * box_scale[:, None]
modes_err = float(np.max(np.abs(out_modes - modes_ref)))
assert modes_err < 1e-13, (
    f"PDE-conforming extract_modes diff too large: {{modes_err:.3e}}"
)

# 4. TaylorM2L + ExpM2L Native-C pure-CPU setup & kernel surfaces
basis = build_taylor_basis(3, dim=3)
m2m_op = build_taylor_octant_m2m(3, dim=3)
mexp_op = build_monomial_exp_operators(3, kind="laplace", tol=1e-4, dim=3)
assert basis.n_modes > 0 and m2m_op.shape == (basis.n_modes, basis.n_modes)
assert mexp_op.n_ch > 0 and mexp_op.basis.n_modes == basis.n_modes
assert callable(all_taylor_native_c_schedules)
assert callable(all_exp_native_c_schedules)
assert taylor_batch_p2m_tiled_cpu_kernel is not None

# Verify OpenCL helper raises actionable ImportError with pyopencl blocked
try:
    run_exp_rsr_cyclic_l2l_opencl(None, None, None, None)
except ImportError as exc:
    assert "volumential[gpu]" in str(exc), f"Missing extra hint: {{exc}}"
else:
    raise AssertionError("run_exp_rsr_cyclic_l2l_opencl unexpectedly succeeded")

assert sys.modules.get("pyopencl") is None
print(
    f"NATIVE_C_FMM_OK sog_err={{sog_err:.2e}} "
    f"fold_err={{fold_err:.2e}} modes_err={{modes_err:.2e}}"
)
"""
    proc = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, (
        f"Core-only native-C FMM / SOG / fold smoke failed "
        f"(rc={proc.returncode}):\n"
        f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )
    assert "NATIVE_C_FMM_OK" in proc.stdout


def test_core_only_subprocess_wave3_tables_mesh_list4_extension_smoke() -> None:
    """Wave 3 unlocked tables, mesh, list4, native_driver, and extensions on CPU."""
    script = f"""
import sys

for mod_name in {_BLOCKED_OPTIONAL_MODULES!r}:
    sys.modules[mod_name] = None

import numpy as np

from volumential.extensions import BoxFlag, CurvedBody, SourceExtension3D
from volumential.fmm.fast_native_fmm import FastNativeVolumeFMMConfig
from volumential.fmm.list1_factored_table import List1FactoredConfig
from volumential.fmm.list4 import (
    default_list4_upsampling,
    list4_upsampled_q_order,
    list4_upsampling_matrix,
)
from volumential.fmm.native_driver import validate_traversal_mode
from volumential.fmm.near_field_manager import NearFieldManager
from volumential.fmm.unequal_lists import check_unequal_lists_route
from volumential.tables.orbit_kernels import b2_transform_box_modes_schedule
from volumential.tables.table import DuffyBuildConfig, NearFieldInteractionTable

# 1. List 4 CPU upsampling operator (exact integral-weight preservation)
factor = default_list4_upsampling(3)
q_fine = list4_upsampled_q_order(3, factor)
ref_nodes, u_mat = list4_upsampling_matrix(3, q_fine, 2)
assert ref_nodes.shape == (2, q_fine ** 2) and u_mat.shape == (q_fine ** 2, 9)
assert np.allclose(u_mat.sum(axis=0), np.ones(9), atol=1e-13)
assert check_unequal_lists_route("symmetric") == "symmetric"

# 2. Pure-CPU NearFieldInteractionTable instantiation & DuffyBuildConfig
cfg = DuffyBuildConfig(regular_quad_order=8, radial_quad_order=17)
tbl = NearFieldInteractionTable(
    2,
    dim=2,
    dtype=np.float64,
    source_box_extent=1.0,
    kernel_func=lambda x, y: -np.log(np.hypot(x, y)) / (2.0 * np.pi),
    progress_bar=False,
)
assert tbl.dim == 2 and tbl.quad_order == 2 and cfg.regular_quad_order == 8

# 3. Orbit Loopty schedule, native_driver mode validator, configs, and 3D extension
sched = b2_transform_box_modes_schedule(3, "cpu")
assert sched is not None
assert (
    validate_traversal_mode("implicit_morton", allow_boxtree=False)
    == "implicit_morton"
)
assert FastNativeVolumeFMMConfig(tol=1e-6).tol == 1e-6
assert List1FactoredConfig(quad_order=4).quad_order == 4
assert NearFieldManager is not None
assert (
    len(list(BoxFlag)) > 0
    and CurvedBody is not None
    and SourceExtension3D is not None
)

assert sys.modules.get("pyopencl") is None
assert sys.modules.get("sumpy") is None
assert sys.modules.get("boxtree") is None
print("WAVE3_CPU_SMOKE_OK")
"""
    proc = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, (
        f"Core-only Wave 3 CPU smoke failed (rc={proc.returncode}):\n"
        f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )
    assert "WAVE3_CPU_SMOKE_OK" in proc.stdout


def test_core_only_subprocess_wave4_driver_m2l_interp_cache_smoke() -> None:
    """Wave 4 unlocked driver, exp_m2l, taylor_m2l, interpolation, and cache."""
    script = f"""
import sys
import tempfile
from pathlib import Path

for mod_name in {_BLOCKED_OPTIONAL_MODULES!r}:
    sys.modules[mod_name] = None

import numpy as np

from volumential.fmm.driver import (
    ExpansionWranglerInterface,
    TimingRecorder,
    WranglerProtocol,
)
from volumential.fmm.exp_m2l import (
    ExpM2LConfig,
    build_exp_m2l_quadrature,
    build_exp_rsr_m2m_operators,
    build_m2e_e2l_operators,
    resolve_exp_m2m_mode,
)
from volumential.fmm.pde_conforming.engine import (
    BasePDEConformingEngine,
    FMMLibPDEConformingEngine,
    PDEConformingBoxcodeEngine,
)
from volumential.fmm.taylor_m2l.engine import (
    TaylorM2LConfig,
    TaylorM2LFarFieldEngine,
    TaylorM2LPDEConformingEngine,
)
from volumential.mesh.interpolation import (
    compute_barycentric_lagrange_params,
    simplex_lookup_schedule,
)
from volumential.tables.cache import (
    NearFieldInteractionTableManager,
    TableRequest,
)

# 1. ExpM2L pure-CPU quadrature, M2E/E2L, and O(p^3) RSR operators
rule = build_exp_m2l_quadrature(1e-4, kappa_b=0.0)
ops = build_m2e_e2l_operators(4, rule)
rsr = build_exp_rsr_m2m_operators(4)
assert rule.n_lam > 0 and rule.max_mode_count > 0 and ops.n_ch > 0 and rsr.order == 4
assert resolve_exp_m2m_mode("auto", 12, backend="loopty-c") == "rotate_shift_rotate"
assert ExpM2LConfig(tol=1e-6).tol == 1e-6

# 2. TaylorM2L, driver, and PDE-conforming engine classes import cleanly
assert TaylorM2LConfig(tol=1e-6).tol == 1e-6
assert TaylorM2LFarFieldEngine is not None
assert TaylorM2LPDEConformingEngine is not None
assert BasePDEConformingEngine is not None
assert PDEConformingBoxcodeEngine is not None
assert FMMLibPDEConformingEngine is not None
rec = TimingRecorder()
rec.add("stage", lambda: 0.25)
assert rec.summarize() == {{"stage": 0.25}}
assert ExpansionWranglerInterface is not None and WranglerProtocol is not None

# 3. Mesh interpolation pure-CPU barycentric params & Loopty schedules
pts, wts = compute_barycentric_lagrange_params(4)
assert pts.shape == (4,) and wts.shape == (4,)
assert np.all(np.isfinite(wts)) and np.isclose(np.sum(wts), 0.0, atol=1e-12)
assert simplex_lookup_schedule(2, "cpu") is not None

# 4. SQLite NearFieldInteractionTableManager pure-CPU initialization
req = TableRequest.from_args(3, "Laplace", 3, 2)
assert req.dim == 3 and req.q_order == 3
with tempfile.TemporaryDirectory() as tmpdir:
    db_path = str(Path(tmpdir) / "wave4_smoke.sqlite")
    mgr = NearFieldInteractionTableManager(dataset_filename=db_path)
    assert mgr.filename == db_path and not mgr._read_only
    mgr.close()

assert sys.modules.get("pyopencl") is None
assert sys.modules.get("sumpy") is None
assert sys.modules.get("boxtree") is None
assert sys.modules.get("meshmode") is None
print("WAVE4_CPU_SMOKE_OK")
"""
    proc = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, (
        f"Core-only Wave 4 CPU smoke failed (rc={proc.returncode}):\n"
        f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )
    assert "WAVE4_CPU_SMOKE_OK" in proc.stdout
