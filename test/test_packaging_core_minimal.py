# SPDX-License-Identifier: MIT
"""Packaging metadata and core-only (no GPU/BIE extras) smoke tests.

Guards two invariants required to keep ``volumential`` PyPI-publishable
(``xywei/volumential#211``) while preserving first-class optional ecosystem
integration (``gpu``, ``bie``, ``inducer``, ``fmmlib``):

1. Core ``[project].dependencies`` in ``pyproject.toml`` contain zero ``git+``
   direct references and stay 100% PyPI-installable.
2. Core subpackages and pure-CPU/native solvers import and execute cleanly in
   an isolated subprocess where optional ``inducer`` GPU/BIE libraries are
   unavailable, while optional entry points emit actionable ``ImportError``
   hints naming the extra to install.
"""

from __future__ import annotations

import re
import subprocess
import sys
import tomllib
from pathlib import Path


_REPO_ROOT = Path(__file__).resolve().parents[1]
_PYPROJECT_PATH = _REPO_ROOT / "pyproject.toml"

# Only genuinely optional (non-core-PyPI) packages are blocked here.
# ``pymbolic``, ``loopy``, and ``pytools`` are mandatory transitive PyPI
# dependencies of core ``loopty>=0.19.0`` / ``modepy>=2026.1`` and are always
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
    "volumential.fmm",
    "volumential.fmm.adaptive_native_fmm",
    "volumential.fmm.classical_kernels_native",
    "volumential.fmm.wideband_helmholtz_2d",
    "volumential.fmm.wideband_helmholtz_3d",
    "volumential.fmm.octree_bie_multigrid",
    "volumential.fmm.fast_volume_pareto",
    "volumential.fmm.bbq_fast_eval",
    "volumential.fmm.universal_target_specific",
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

    for req in core_deps:
        assert "git+" not in req, (
            f"Core dependency contains git+ direct URL: {req!r}"
        )
        assert " @ " not in req, (
            f"Core dependency contains direct reference: {req!r}"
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
    """Optional extras ``gpu``, ``bie``, ``inducer``, ``fmmlib`` exist cleanly."""
    pyproject = _load_pyproject()
    extras: dict[str, list[str]] = pyproject["project"]["optional-dependencies"]

    for expected in ("gpu", "bie", "inducer", "fmmlib", "test", "doc"):
        assert expected in extras, f"Missing optional extra {expected!r}"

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

    # CI checks unpack a single pinned pyfmmlib requirement from ``fmmlib``.
    assert len(extras["fmmlib"]) == 1
    assert _normalize_pkg_name(extras["fmmlib"][0]) == "pyfmmlib"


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
