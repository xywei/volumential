# SPDX-License-Identifier: MIT
"""Wave-13 tests: Unified 1D/2D/3D Box-Code Engine (Proxy List 1 + TaylorM2L).

Covers:
1. Compact-support (``pswf0``, ``kb_i0``, ``kb_smooth``, ``kb_es``) and Gaussian
   windowed-RKE leaf-scale kernel splits across 1D, 2D, and 3D Laplace, Yukawa,
   and Helmholtz (exact compact support, purely real Helmholtz ``K_short``,
   and Horner polynomial envelope accuracy).
2. Adversarial ``1e-5 * h`` face-touching and near-coincident self-box accuracy.
3. Formal Loopty verification: ``IslOracle()`` (0 REFUTED across all 41
   ``@kernel`` definitions), ``lanky.check.check_path`` (0 REFUTED), and GPU
   ``assert_perf_budget`` (0 strided R/W, 0 barriers, 0 ``WARP_TAIL_WASTE``).
4. End-to-end 1D/2D/3D point clouds, 2D star-curve and 3D sphere-surface single-layer
   potentials, volume potentials, calibrated ``list1_mode="auto"`` crossover,
   and ``backend="loopty-c"`` vs ``backend="opencl"`` bit-level parity.
"""

from __future__ import annotations

import math
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from loopty.perf.tools import assert_perf_budget

import pyopencl as cl
from sumpy.array_context import PyOpenCLArrayContext

from volumential._runtime.native_c_backend import native_c_available
from volumential._runtime.schedule import specialize_schedule
from volumential.fmm.unified_boxcode import (
    KernelKind,
    UnifiedBoxCodeConfig,
    UnifiedBoxCodeSolver,
    WindowKind,
    apply_direct_list1,
    apply_proxy_list1,
    build_ball_modes,
    build_box_partition,
    build_proxy_list1_plan,
    build_window_split,
    canonical_bd_offset,
    eval_free_space_kernel,
    kernels as unified_kernels,
    make_unified_boxcode_solver,
    select_list1_mode,
    select_window_parameters,
)
from volumential.mesh.meshgen import MeshGen3D
from volumential.mesh.tree import build_particle_tree_from_box_tree


try:
    from _opencl_test_utils import create_fp64_context_or_skip
except ImportError:
    from test._opencl_test_utils import create_fp64_context_or_skip


_REPO_ROOT = Path(__file__).resolve().parent.parent
_KERNELS_DIR = _REPO_ROOT / "volumential" / "fmm" / "unified_boxcode" / "kernels"


@lru_cache(maxsize=1)
def _cl_ctx_queue() -> tuple[cl.Context, cl.CommandQueue]:
    """Create a module-shared FP64 OpenCL context and command queue."""
    ctx = create_fp64_context_or_skip()
    return ctx, cl.CommandQueue(ctx)


def _rel_l2(actual: np.ndarray, ref: np.ndarray) -> float:
    """Return relative L2 norm error ``||actual - ref||_2 / ||ref||_2``."""
    a = np.asarray(actual)
    r = np.asarray(ref)
    return float(np.linalg.norm(a - r) / max(float(np.linalg.norm(r)), 1e-30))


def _direct_exact(
    pts: np.ndarray,
    weights: np.ndarray,
    *,
    dim: int,
    kernel_type: KernelKind,
    param: float = 0.0,
) -> np.ndarray:
    """Exact O(N^2) direct summation reference excluding self-interaction."""
    diff = pts[:, None, :] - pts[None, :, :]
    dist = np.linalg.norm(diff, axis=-1)
    nz = dist > 1e-14
    safe = np.where(nz, dist, 1.0)
    k_mat = np.where(
        nz,
        eval_free_space_kernel(safe, dim=dim, kernel_type=kernel_type, param=param),
        0.0,
    )
    return k_mat @ weights


# ---------------------------------------------------------------------------
# 1. Pure Unit Tests: Window Splits, Compact Support, B_d Orbits & Crossover
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("dim", "kernel_type", "param", "window_kind"),
    [
        (1, "laplace", 0.0, "pswf0"),
        (1, "yukawa", 1.5, "kb_i0"),
        (1, "helmholtz", 1.5, "kb_smooth"),
        (2, "laplace", 0.0, "kb_es"),
        (2, "yukawa", 1.5, "gaussian"),
        (2, "helmholtz", 1.5, "pswf0"),
        (3, "laplace", 0.0, "pswf0"),
        (3, "laplace", 0.0, "kb_i0"),
        (3, "yukawa", 1.5, "kb_smooth"),
        (3, "yukawa", 1.5, "kb_es"),
        (3, "helmholtz", 1.5, "pswf0"),
        (3, "helmholtz", 1.5, "gaussian"),
    ],
)
def test_window_split_identity_and_compact_support(
    dim: int,
    kernel_type: KernelKind,
    param: float,
    window_kind: WindowKind,
) -> None:
    """Verify K_smooth + K_short == K_full, compact support, and Horner accuracy."""
    r_cut = 0.75
    beta = 3.55 if window_kind == "gaussian" else 13.5
    spec = build_window_split(
        dim=dim,
        kernel_type=kernel_type,
        r_cut=r_cut,
        window_kind=window_kind,
        beta=beta,
        param=param,
        poly_deg=14,
    )
    # Interior points inside (0, r_cut)
    r_in = np.linspace(0.05 * r_cut, 0.95 * r_cut, 32)
    full_in = spec.eval_full(r_in)
    recon_in = spec.eval_smooth(r_in) + spec.eval_short(r_in)
    assert _rel_l2(recon_in, full_in) < 1e-12

    # Exterior points r >= r_cut: K_short must be identically zero!
    r_out = np.linspace(r_cut, 2.5 * r_cut, 24)
    assert np.all(spec.eval_short(r_out) == 0.0)
    if window_kind != "gaussian":
        # Exact zero tail leakage for compact radial mollifiers!
        assert _rel_l2(spec.eval_smooth(r_out), spec.eval_full(r_out)) < 1e-13

    # Purely real K_short even for complex Helmholtz!
    assert not np.iscomplexobj(spec.eval_short(r_in))
    assert spec.horner_err < 1e-5


def test_bd_orbits_ball_modes_and_auto_crossover() -> None:
    """Verify B_d canonicalization, ball mode counts, and List-1 auto crossover."""
    for dim in (1, 2, 3):
        modes = build_ball_modes(dim, 8)
        assert modes.shape[1] == dim
        if dim == 3:
            assert len(modes) < 8**3  # Euclidean ball cuts ~2x modes

    # 3D canonical orbits cover all 27 offsets in exactly 4 canonical representatives
    canons = set()
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for dz in (-1, 0, 1):
                c, perm, signs = canonical_bd_offset((dx, dy, dz))
                off = (dx, dy, dz)
                for a in range(3):
                    assert off[perm[a]] * signs[a] == c[a]
                canons.add(c)
    assert canons == {(0, 0, 0), (1, 0, 0), (1, 1, 0), (1, 1, 1)}

    # Honest SOTA-SIMD auto crossover (recalibrated with 3D Chebyshev direct P2P):
    # - 3D Laplace/Yukawa/Helmholtz route to zero-gather SIMD direct_p2p across
    #   normal densities (s <= 256) and switch to proxy_windowed on very dense
    #   leaves (s >= 384..512 at tol=1e-3, s >= 1024 at tol=1e-6).
    # - 2D Helmholtz routes to proxy_windowed from s >= 48..96.
    assert select_list1_mode(3, 64.0, 1e-6, kernel_type="laplace") == "direct_p2p"
    assert select_list1_mode(3, 256.0, 1e-6, kernel_type="laplace") == "direct_p2p"
    assert (
        select_list1_mode(3, 512.0, 1e-3, kernel_type="laplace") == "proxy_windowed"
    )
    assert select_list1_mode(3, 256.0, 1e-6, kernel_type="yukawa") == "direct_p2p"
    assert (
        select_list1_mode(3, 512.0, 1e-3, kernel_type="yukawa") == "proxy_windowed"
    )
    assert (
        select_list1_mode(3, 1024.0, 1e-6, kernel_type="yukawa") == "proxy_windowed"
    )
    assert (
        select_list1_mode(3, 256.0, 1e-6, kernel_type="helmholtz") == "direct_p2p"
    )
    assert (
        select_list1_mode(3, 512.0, 1e-3, kernel_type="helmholtz")
        == "proxy_windowed"
    )
    assert (
        select_list1_mode(3, 1024.0, 1e-6, kernel_type="helmholtz")
        == "proxy_windowed"
    )
    assert (
        select_list1_mode(2, 64.0, 1e-3, kernel_type="helmholtz") == "proxy_windowed"
    )
    assert select_list1_mode(2, 32.0, 1e-6, kernel_type="helmholtz") == "direct_p2p"

    # Parameter selection monotonicity
    p3 = select_window_parameters(3, 1e-3)
    p6 = select_window_parameters(3, 1e-6)
    p9 = select_window_parameters(3, 1e-9)
    assert p3.q_ord < p6.q_ord < p9.q_ord
    assert p3.poly_deg < p6.poly_deg < p9.poly_deg


# ---------------------------------------------------------------------------
# 2. Formal Loopty Proofs (IslOracle, lanky check) & GPU assert_perf_budget
# ---------------------------------------------------------------------------


def test_loopty_formal_verification_and_gpu_perf_budget() -> None:
    """Prove 0 REFUTED under IslOracle/lanky and 0 warnings under GPU perf budget."""
    from lanky.check import check_path
    from lanky.ledger import Status
    from loopty import IslOracle, decided_facts

    all_kernels = [
        getattr(unified_kernels, name)
        for name in unified_kernels.__all__
        if name.endswith("_kernel")
    ]
    assert len(all_kernels) == 41

    oracle = IslOracle()
    for knl in all_kernels:
        term_facts = decided_facts(knl.term)
        assert term_facts, f"expected facts for {knl.term.name}"
        for fact in term_facts:
            assert fact.status is not Status.REFUTED, f"{knl.term.name}: {fact}"
            if fact.status is Status.ASSUMED and fact.term is not None:
                verdict = oracle.decide(fact.term)
                assert verdict.ok, f"{knl.term.name} undecided: {fact}"

    kernel_files = sorted(_KERNELS_DIR.glob("*.py"))
    assert kernel_files, f"No kernel modules found under {_KERNELS_DIR}"
    total_facts = 0
    for kernel_file in kernel_files:
        report = check_path(kernel_file)
        total_facts += len(list(report))
        refuted = list(report.by_status(Status.REFUTED))
        assert not refuted, (
            f"lanky refuted facts in {kernel_file.name}: {refuted[:5]}"
        )
    assert total_facts > 0, f"Expected lanky facts across {_KERNELS_DIR}"

    # Static GPU performance budget gate (0 strided R/W, 0 barriers, 0 tail waste)
    gpu_schedules = [
        ("gather", unified_kernels.unified_orbit_gather_schedule("gpu", 32, 1)),
        ("scatter", unified_kernels.unified_orbit_scatter_schedule("gpu", 32, 1)),
        ("gemm", unified_kernels.unified_dense_gemm_schedule("gpu", 32, 1)),
        ("ant1d", unified_kernels.unified_anterpolate_schedule(1, 6, "gpu", 32)),
        ("ant2d", unified_kernels.unified_anterpolate_schedule(2, 6, "gpu", 32)),
        ("ant3d", unified_kernels.unified_anterpolate_schedule(3, 6, "gpu", 32)),
        ("int1d", unified_kernels.unified_interpolate_schedule(1, 6, "gpu", 32)),
        ("int2d", unified_kernels.unified_interpolate_schedule(2, 6, "gpu", 32)),
        ("int3d", unified_kernels.unified_interpolate_schedule(3, 6, "gpu", 32)),
        (
            "mic1d",
            unified_kernels.unified_microcore_short_schedule(1, 13, "gpu", 32),
        ),
        (
            "mic2d",
            unified_kernels.unified_microcore_short_schedule(2, 13, "gpu", 32),
        ),
        (
            "mic3d",
            unified_kernels.unified_microcore_short_schedule(3, 13, "gpu", 32),
        ),
        ("dir1d", unified_kernels.unified_direct_p2p_schedule(1, 0, "gpu", 32)),
        ("dir2d", unified_kernels.unified_direct_p2p_schedule(2, 0, "gpu", 32)),
        ("dir2d_poly", unified_kernels.unified_direct_p2p_schedule(2, 2, "gpu", 32)),
        ("dir3d", unified_kernels.unified_direct_p2p_schedule(3, 0, "gpu", 32)),
        (
            "dir3d_yuk_poly",
            unified_kernels.unified_direct_p2p_schedule(
                3, 1, "gpu", 32, deg_p1=9, n_sq=1, use_poly=True
            ),
        ),
        (
            "dir3d_helm_poly",
            unified_kernels.unified_direct_p2p_schedule(
                3, 2, "gpu", 32, deg_p1=7, use_range_reduce=0, use_poly=True
            ),
        ),
        (
            "dir3d_helm_rr",
            unified_kernels.unified_direct_p2p_schedule(
                3, 2, "gpu", 32, deg_p1=9, use_range_reduce=1, use_poly=True
            ),
        ),
    ]
    for name, sched in gpu_schedules:
        sp = specialize_schedule(sched, ("T_val", np.float64))
        rep = assert_perf_budget(
            sp,
            device="generic_gpu",
            max_strided_reads=0,
            max_strided_writes=0,
            max_barriers=0,
        )
        bad = [
            w
            for w in rep.warnings
            if "WARP_TAIL_WASTE" in str(w) or getattr(w, "severity", "") == "high"
        ]
        assert not bad, f"{name}: GPU perf budget warnings: {bad}"


# ---------------------------------------------------------------------------
# 3. Adversarial 1e-5*h Face-Touching & Self-Box Accuracy (1D / 2D / 3D)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("dim", "kernel_type", "param"),
    [
        (1, "laplace", 0.0),
        (1, "yukawa", 1.5),
        (2, "yukawa", 1.5),
        (2, "helmholtz", 1.5),
        (3, "laplace", 0.0),
        (3, "helmholtz", 1.5),
    ],
)
def test_adversarial_face_touching_list1_accuracy(
    dim: int,
    kernel_type: KernelKind,
    param: float,
) -> None:
    """Verify < tol accuracy on adversarial 1e-5*h face-touching & self pairs."""
    rng = np.random.default_rng(100 + dim)
    # Two touching boxes on [0, 2] x [0, 1]^(d-1) inside [0, 2]^d (h = 1.0)
    h = 1.0
    n_rand = 28
    p0 = rng.uniform(0.02, 0.98, size=(n_rand, dim))
    p1 = rng.uniform(0.02, 0.98, size=(n_rand, dim))
    p1[:, 0] += h

    # 8 adversarial face-touching pairs separated by 1e-5 * h across x = 1.0
    n_adv = 8
    if dim == 1:
        p0_face = np.full((n_adv, 1), 1.0 - 0.5e-5 * h)
        p1_face = np.full((n_adv, 1), 1.0 + 0.5e-5 * h)
        # Offset slightly so pairs are distinct
        offsets = np.linspace(0.0, 2e-3, n_adv)[:, None]
        p0_face = p0_face - offsets
        p1_face = p1_face + offsets
        p0_face[0, 0] = 1.0 - 0.5e-5 * h
        p1_face[0, 0] = 1.0 + 0.5e-5 * h
    else:
        y_adv = rng.uniform(0.05, 0.95, size=(n_adv, dim - 1))
        p0_face = np.column_stack([np.full(n_adv, 1.0 - 0.5e-5 * h), y_adv])
        p1_face = np.column_stack([np.full(n_adv, 1.0 + 0.5e-5 * h), y_adv])

    pts = np.vstack([p0, p0_face, p1, p1_face])
    w = rng.standard_normal(len(pts))

    part = build_box_partition(
        pts, level=1, domain_lo=np.zeros(dim), domain_width=2.0
    )
    w_s = np.ascontiguousarray(w[part.order])
    u_ref = _direct_exact(
        part.pts_sorted, w_s, dim=dim, kernel_type=kernel_type, param=param
    )

    tol = 1e-3 if dim == 3 else 1e-6
    plan = build_proxy_list1_plan(
        part, tol=tol, kernel_type=kernel_type, param=param, window_kind="pswf0"
    )
    backend: Any = "loopty-c" if native_c_available() else "opencl"
    queue = None if backend == "loopty-c" else _cl_ctx_queue()[1]
    u_proxy, _ = apply_proxy_list1(part, plan, w_s, backend=backend, queue=queue)

    assert _rel_l2(u_proxy, u_ref) < tol

    # Cross-check direct_p2p matches exact reference to machine precision
    u_dir, _ = apply_direct_list1(
        part, w_s, kernel_type=kernel_type, param=param, backend=backend, queue=queue
    )
    assert _rel_l2(u_dir, u_ref) < 1e-12


# ---------------------------------------------------------------------------
# 4. End-to-End Unified Solver: 1D / 2D / 3D Points, Layer & Volume + Parity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("dim", "list1_mode"),
    [
        (1, "proxy_windowed"),
        (2, "proxy_windowed"),
        (2, "direct_p2p"),
        (3, "proxy_windowed"),
        (3, "direct_p2p"),
    ],
)
def test_unified_point_fmm_1d_2d_3d_accuracy_and_backend_parity(
    fp64_queue,
    dim: int,
    list1_mode: str,
) -> None:
    """Verify 1D/2D/3D point FMM accuracy and OpenCL vs loopty-c parity."""
    queue = fp64_queue
    rng = np.random.default_rng(2026 + dim)
    n_pts = {1: 80, 2: 96, 3: 192}[dim]
    pts = rng.uniform(-0.45, 0.45, size=(n_pts, dim))
    weights = rng.standard_normal(n_pts)

    # In 1D use Yukawa (supported by monomial_exp & svd); in 2D/3D use Laplace
    k_type: KernelKind = "yukawa" if dim == 1 else "laplace"
    kappa = 2.0 if dim == 1 else 0.0
    tol = 1e-3

    u_ref = _direct_exact(pts, weights, dim=dim, kernel_type=k_type, param=kappa)

    solver_ocl = make_unified_boxcode_solver(
        queue,
        dim=dim,
        tol=tol,
        kernel_type=k_type,
        kappa=kappa,
        list1_mode=list1_mode,  # type: ignore[arg-type]
        precision="fp64",
        backend="opencl",
        level=2,
    )
    res_ocl = solver_ocl.solve_points(pts, weights)
    assert res_ocl.backend_used == "opencl"
    assert res_ocl.list1_mode_used == list1_mode
    assert _rel_l2(res_ocl.potential, u_ref) < 2.0 * tol

    if native_c_available():
        solver_c = make_unified_boxcode_solver(
            queue,
            dim=dim,
            tol=tol,
            kernel_type=k_type,
            kappa=kappa,
            list1_mode=list1_mode,  # type: ignore[arg-type]
            precision="fp64",
            backend="loopty-c",
            level=2,
        )
        res_c = solver_c.solve_points(pts, weights)
        assert res_c.backend_used == "loopty-c"
        assert _rel_l2(res_c.potential, u_ref) < 2.0 * tol
        assert _rel_l2(res_c.potential, res_ocl.potential) < 1e-12


@pytest.mark.parametrize(
    ("kernel_type", "kappa", "helm_k"),
    [
        ("laplace", 0.0, 0.0),
        ("yukawa", 1.5, 0.0),
        ("helmholtz", 0.0, 1.5),
    ],
)
def test_unified_2d_star_and_3d_sphere_layer_potentials(
    fp64_queue,
    kernel_type: KernelKind,
    kappa: float,
    helm_k: float,
) -> None:
    """Verify 2D star-curve and 3D sphere-surface single-layer potentials."""
    queue = fp64_queue
    backend: Any = "loopty-c" if native_c_available() else "opencl"
    param = kappa if kernel_type == "yukawa" else helm_k

    # 2D smooth star curve
    n_2d = 160
    theta = np.linspace(0.0, 2.0 * math.pi, n_2d, endpoint=False)
    rad = 0.34 * (1.0 + 0.25 * np.cos(5.0 * theta))
    drad = 0.34 * (-1.25 * np.sin(5.0 * theta))
    nodes_2d = np.column_stack([rad * np.cos(theta), rad * np.sin(theta)])
    ds_2d = np.sqrt(rad**2 + drad**2) * (2.0 * math.pi / n_2d)
    dens_2d = np.cos(3.0 * theta) + 0.5 * np.sin(2.0 * theta) + 0.3
    u_ref_2d = _direct_exact(
        nodes_2d, dens_2d * ds_2d, dim=2, kernel_type=kernel_type, param=param
    )

    solver_2d = make_unified_boxcode_solver(
        queue,
        dim=2,
        tol=1e-3,
        kernel_type=kernel_type,
        kappa=kappa,
        helmholtz_k=helm_k,
        list1_mode="proxy_windowed",
        backend=backend,
        level=2,
    )
    res_2d = solver_2d.solve_layer(nodes_2d, dens_2d, ds_2d)
    assert res_2d.metrics["potential_type"] == "layer"
    assert _rel_l2(res_2d.potential, u_ref_2d) < 1e-3

    # 3D sphere surface
    n_th, n_ph = 10, 20
    mu_gl, w_gl = np.polynomial.legendre.leggauss(n_th)
    phi = np.linspace(0.0, 2.0 * math.pi, n_ph, endpoint=False)
    dphi = 2.0 * math.pi / n_ph
    r_sph = 0.38
    mu_m, phi_m = np.meshgrid(mu_gl, phi, indexing="ij")
    w_th = np.broadcast_to(w_gl[:, None], mu_m.shape)
    sin_th = np.sqrt(np.maximum(0.0, 1.0 - mu_m * mu_m))
    nodes_3d = np.column_stack(
        [
            (r_sph * sin_th * np.cos(phi_m)).ravel(),
            (r_sph * sin_th * np.sin(phi_m)).ravel(),
            (r_sph * mu_m).ravel(),
        ]
    )
    da_3d = (r_sph * r_sph) * w_th.ravel() * dphi
    dens_3d = (3.0 * nodes_3d[:, 2] ** 2 - r_sph * r_sph) / (r_sph * r_sph) + 0.4
    u_ref_3d = _direct_exact(
        nodes_3d, dens_3d * da_3d, dim=3, kernel_type=kernel_type, param=param
    )

    solver_3d = make_unified_boxcode_solver(
        queue,
        dim=3,
        tol=1e-3,
        kernel_type=kernel_type,
        kappa=kappa,
        helmholtz_k=helm_k,
        list1_mode="proxy_windowed",
        backend=backend,
        level=2,
    )
    res_3d = solver_3d.solve_layer(nodes_3d, dens_3d, da_3d)
    assert _rel_l2(res_3d.potential, u_ref_3d) < 1e-3


def test_unified_volume_and_auto_mode_dispatch(
    fp64_queue, shared_table_cache
) -> None:
    """Verify solve_volume (quadrature & native tree paths) and list1_mode='auto'."""
    queue = fp64_queue
    actx = PyOpenCLArrayContext(queue)
    backend: Any = "loopty-c" if native_c_available() else "opencl"

    mesh = MeshGen3D(4, 3, a=-0.5, b=0.5, queue=queue)
    q_pts_h = mesh.get_q_points()
    q_pts = np.asarray(q_pts_h, dtype=np.float64)
    if q_pts.ndim == 2 and q_pts.shape[0] == 3 and q_pts.shape[1] != 3:
        q_pts = q_pts.T
    q_w = np.asarray(mesh.get_q_weights(), dtype=np.float64).ravel()
    density = np.exp(-6.0 * np.sum(q_pts * q_pts, axis=1))
    box_w = density * q_w

    # 1. Quadrature-node unified path: list1_mode='auto' on 3D Laplace
    #    (64 pts/leaf -> honestly routes to zero-gather SIMD direct_p2p)
    cfg = UnifiedBoxCodeConfig(
        dim=3,
        tol=1e-3,
        kernel_type="laplace",
        list1_mode="auto",
        backend=backend,
        level=2,
    )
    solver = UnifiedBoxCodeSolver(queue, cfg)
    res_quad = solver.solve_volume(box_w, points=q_pts)
    assert res_quad.list1_mode_used == "direct_p2p"
    assert res_quad.metrics["potential_type"] == "volume_quadrature"

    # Compare against exact direct sum on 64 sample points
    sample = np.arange(0, len(q_pts), max(1, len(q_pts) // 64))
    diff = q_pts[sample, None, :] - q_pts[None, :, :]
    dist = np.linalg.norm(diff, axis=-1)
    nz = dist > 1e-14
    u_ref_sample = (
        np.where(nz, 1.0 / (4.0 * math.pi * np.where(nz, dist, 1.0)), 0.0) @ box_w
    )
    assert _rel_l2(res_quad.potential[sample], u_ref_sample) < 1e-3

    # 2. Native TaylorM2L volume tree path: rejects missing near_field_table,
    #    and numerically matches volume potential when a real table is supplied.
    tree = build_particle_tree_from_box_tree(actx, mesh.boxtree, q_pts_h)
    with pytest.raises(ValueError, match="near_field_table"):
        solver.solve_volume(box_w, tree=tree, quad_order=4, near_field_table=None)

    tbl = shared_table_cache(3, "Laplace", q_order=4, root_extent=1.0, queue=queue)
    res_native = solver.solve_volume(
        box_w, src_func=density, tree=tree, quad_order=4, near_field_table=tbl
    )
    assert res_native.metrics["potential_type"] == "volume_native"
    assert res_native.potential.shape == box_w.shape
    assert np.all(np.isfinite(res_native.potential))
    # Volume integral with Duffy near-field matches quadrature reference closely
    assert _rel_l2(res_native.potential[sample], u_ref_sample) < 5e-2


@pytest.mark.parametrize(
    ("dim", "kernel_type", "param"),
    [
        (2, "laplace", 0.0),
        (2, "helmholtz", 2.0),
        (3, "yukawa", 1.5),
        (3, "helmholtz", 2.0),
    ],
)
def test_zero_gather_simd_fp32_and_multi_rhs_list1(
    dim: int,
    kernel_type: KernelKind,
    param: float,
) -> None:
    """Verify zero-gather SIMD FP32 and multi-RHS (K=4) List-1 accuracy."""
    if not native_c_available():
        pytest.skip("Native C compiler not available")
    rng = np.random.default_rng(700 + dim)
    n_pts = 96
    pts = rng.uniform(0.05, 0.95, size=(n_pts, dim))
    part = build_box_partition(
        pts, level=1, domain_lo=np.zeros(dim), domain_width=1.0
    )
    w4 = rng.standard_normal((n_pts, 4))
    u_ref4 = _direct_exact(
        part.pts_sorted, w4, dim=dim, kernel_type=kernel_type, param=param
    )

    # Multi-RHS Direct P2P (FP64)
    u_dir4, _ = apply_direct_list1(
        part, w4, kernel_type=kernel_type, param=param, backend="loopty-c"
    )
    assert _rel_l2(u_dir4, u_ref4) < 1e-11

    # Multi-RHS Proxy List-1 (FP64, tol=1e-6)
    plan6 = build_proxy_list1_plan(
        part, tol=1e-6, kernel_type=kernel_type, param=param
    )
    u_prx4, _ = apply_proxy_list1(part, plan6, w4, backend="loopty-c")
    assert _rel_l2(u_prx4, u_ref4) < 2e-6

    # Single-RHS FP32 Direct & Proxy List-1 (tol=1e-3, finite and accurate)
    w1 = np.ascontiguousarray(w4[:, 0])
    u_ref1 = u_ref4[:, 0]
    u_dir32, _ = apply_direct_list1(
        part,
        w1,
        kernel_type=kernel_type,
        param=param,
        backend="loopty-c",
        precision="fp32",
    )
    assert np.all(np.isfinite(u_dir32))
    assert _rel_l2(u_dir32, u_ref1) < 1e-4

    plan3 = build_proxy_list1_plan(
        part, tol=1e-3, kernel_type=kernel_type, param=param
    )
    u_prx32, _ = apply_proxy_list1(
        part, plan3, w1, backend="loopty-c", precision="fp32"
    )
    assert np.all(np.isfinite(u_prx32))
    assert _rel_l2(u_prx32, u_ref1) < 3e-3


def test_review_edge_cases_and_invariants() -> None:
    """Regression tests for domain scale, FP32 pairs, complex charges, and guards."""
    _, queue = _cl_ctx_queue()
    backend: Any = "loopty-c" if native_c_available() else "opencl"

    # 1. Tiny domain (1e-9): 2D Helmholtz padded sources must not overflow Horner
    #    and sub-cell stencil must stay non-empty.
    tiny_pts = np.array([[1e-10, 1e-10], [5e-10, 4e-10]], dtype=np.float64)
    tiny_w = np.array([1.0, -0.5], dtype=np.float64)
    tiny_part = build_box_partition(
        tiny_pts, level=0, domain_lo=np.zeros(2), domain_width=1e-9
    )
    u_tiny_ref = _direct_exact(
        tiny_part.pts_sorted, tiny_w, dim=2, kernel_type="helmholtz", param=1.0
    )
    u_tiny_dir, _ = apply_direct_list1(
        tiny_part,
        tiny_w,
        kernel_type="helmholtz",
        param=1.0,
        backend=backend,
        queue=queue,
    )
    assert np.all(np.isfinite(u_tiny_dir))
    assert _rel_l2(u_tiny_dir, u_tiny_ref) < 1e-10
    tiny_plan = build_proxy_list1_plan(
        tiny_part, tol=1e-3, kernel_type="laplace", param=0.0
    )
    assert tiny_plan.subcell.stencil_len >= 1

    # 2. Close FP32 pair (0,0,0) & (5e-7,0,0) must not be dropped by eps_r2
    if native_c_available():
        close_pts = np.array(
            [[0.0, 0.0, 0.0], [5e-7, 0.0, 0.0]], dtype=np.float64
        )
        close_w = np.array([1.0, 1.0], dtype=np.float64)
        close_part = build_box_partition(
            close_pts, level=0, domain_lo=np.full(3, -1e-5), domain_width=2e-5
        )
        u_c32, _ = apply_direct_list1(
            close_part,
            close_w,
            kernel_type="laplace",
            backend="loopty-c",
            precision="fp32",
        )
        u_c64, _ = apply_direct_list1(
            close_part,
            close_w,
            kernel_type="laplace",
            backend="loopty-c",
            precision="fp64",
        )
        assert _rel_l2(u_c32, u_c64) < 1e-5

    # 3. Complex charges with real Laplace kernel must preserve imaginary part
    pts_1d = np.array([[0.0], [1.0]], dtype=np.float64)
    w_cplx = np.array([1j, 1j], dtype=np.complex128)
    s_cplx = make_unified_boxcode_solver(
        queue,
        dim=1,
        tol=1e-6,
        kernel_type="laplace",
        list1_mode="direct_p2p",
        backend=backend,
        level=2,
    )
    res_cplx = s_cplx.solve_points(pts_1d, w_cplx)
    assert _rel_l2(res_cplx.potential, np.array([-0.5j, -0.5j])) < 1e-6

    # 4. 1D Yukawa exclude_self=False must include finite self value 1/(2*kappa)
    for l1m in ("direct_p2p", "proxy_windowed"):
        s_self = make_unified_boxcode_solver(
            queue,
            dim=1,
            tol=1e-6,
            kernel_type="yukawa",
            kappa=1.0,
            list1_mode=l1m,  # type: ignore[arg-type]
            backend=backend,
            level=2,
            exclude_self=False,
        )
        res_self = s_self.solve_points(np.array([[0.5]]), np.array([1.0]))
        assert abs(float(res_self.potential[0]) - 0.5) < 1e-6

    # 5. Validation guards: tol > 0.1, r_cut_ratio > 1, oversized q_ord**dim
    with pytest.raises(ValueError, match="tol"):
        UnifiedBoxCodeConfig(tol=0.2)
    with pytest.raises(ValueError, match="r_cut_ratio"):
        UnifiedBoxCodeConfig(r_cut_ratio=1.5)
    with pytest.raises(ValueError, match="r_cut_ratio"):
        build_proxy_list1_plan(tiny_part, tol=1e-3, r_cut_ratio=1.5)
    with pytest.raises(ValueError, match="MAX_PROXY_NODAL_POINTS"):
        build_proxy_list1_plan(
            build_box_partition(
                np.array([[0.1, 0.1, 0.1], [0.2, 0.2, 0.2]]),
                level=0,
                domain_lo=np.zeros(3),
                domain_width=1.0,
            ),
            tol=1e-6,
            q_ord=30,
        )

    # 6. High-frequency 1D Helmholtz kb_i0 parameter selection must honor cap < 0.35
    sel_hf = select_window_parameters(
        1,
        1e-6,
        kernel_type="helmholtz",
        param_h=39.6020618305838,
        window_kind="kb_i0",
    )
    assert sel_hf.r_cut_ratio < 0.35
    spec_hf = build_window_split(
        dim=1,
        kernel_type="helmholtz",
        r_cut=sel_hf.r_cut_ratio,
        window_kind="kb_i0",
        beta=sel_hf.beta,
        param=39.6020618305838,
        poly_deg=sel_hf.poly_deg,
    )
    assert np.isfinite(spec_hf.k_smooth_zero)


@pytest.mark.parametrize(
    ("kernel_type", "param", "tols"),
    [
        ("yukawa", 2.0, (1e-6, None)),
        ("yukawa", 18.0, (1e-3, None)),
        ("helmholtz", 4.0, (1e-6, None)),
        ("helmholtz", 24.0, (1e-9, None)),
    ],
)
def test_3d_cheb_direct_p2p_accuracy_regimes_and_zero_transcendental(
    fp64_queue,
    kernel_type: KernelKind,
    param: float,
    tols: tuple[float | None, ...],
) -> None:
    """Verify 3D Chebyshev/Estrin direct P2P accuracy, regimes, and C99 audit."""
    if not native_c_available():
        pytest.skip("Native C compiler not available")
    rng = np.random.default_rng(1303 + int(param))
    pts = rng.uniform(0.05, 0.95, size=(64, 3))
    part = build_box_partition(pts, level=1, domain_lo=np.zeros(3), domain_width=1.0)
    w1 = rng.standard_normal(len(pts))
    w4 = rng.standard_normal((len(pts), 4))
    u_ref1 = _direct_exact(
        part.pts_sorted, w1, dim=3, kernel_type=kernel_type, param=param
    )
    u_ref4 = _direct_exact(
        part.pts_sorted, w4, dim=3, kernel_type=kernel_type, param=param
    )

    for tol in tols:
        u_c, _ = apply_direct_list1(
            part,
            w1,
            kernel_type=kernel_type,
            param=param,
            backend="loopty-c",
            tol=tol,
        )
        assert np.all(np.isfinite(u_c))
        bound = 1e-12 if tol is None else 0.5 * tol
        assert _rel_l2(u_c, u_ref1) < bound

    # Multi-RHS FP64 and single-RHS FP32
    u_mrhs, _ = apply_direct_list1(
        part, w4, kernel_type=kernel_type, param=param, backend="loopty-c"
    )
    assert _rel_l2(u_mrhs, u_ref4) < 1e-12

    u_f32, _ = apply_direct_list1(
        part,
        w1,
        kernel_type=kernel_type,
        param=param,
        backend="loopty-c",
        precision="fp32",
        tol=1e-3,
    )
    assert np.all(np.isfinite(u_f32))
    assert _rel_l2(u_f32, u_ref1) < 5e-4

    # Emitted C99 source must contain ZERO exp()/cos()/sin() calls
    if kernel_type == "yukawa":
        knl_c = unified_kernels.compile_direct_p2p_3d_yukawa_poly_c(
            9, 0 if param < 10.0 else 2, 32, "float64"
        )
    else:
        knl_c = unified_kernels.compile_direct_p2p_3d_helmholtz_poly_c(
            9, 0 if param < 10.0 else 1, 32, "float64"
        )
    for bad_call in ("exp(", "expf(", "cos(", "cosf(", "sin(", "sinf("):
        assert bad_call not in knl_c.c_source

    # Tiny domain (1e-9) padded-slot safety (no NaN/Inf)
    tiny_pts = np.array(
        [[1e-10, 1e-10, 1e-10], [5e-10, 4e-10, 3e-10]], dtype=np.float64
    )
    tiny_w = np.array([1.0, -0.5], dtype=np.float64)
    tiny_part = build_box_partition(
        tiny_pts, level=0, domain_lo=np.zeros(3), domain_width=1e-9
    )
    u_tiny_ref = _direct_exact(
        tiny_part.pts_sorted, tiny_w, dim=3, kernel_type=kernel_type, param=param
    )
    u_tiny, _ = apply_direct_list1(
        tiny_part,
        tiny_w,
        kernel_type=kernel_type,
        param=param,
        backend="loopty-c",
    )
    assert np.all(np.isfinite(u_tiny))
    assert _rel_l2(u_tiny, u_tiny_ref) < 1e-12

    # OpenCL vs loopty-c parity with identical Chebyshev/Estrin polynomial
    if param >= 10.0:
        queue = fp64_queue
        u_c6, _ = apply_direct_list1(
            part,
            w1,
            kernel_type=kernel_type,
            param=param,
            backend="loopty-c",
            tol=1e-6,
        )
        u_ocl6, _ = apply_direct_list1(
            part,
            w1,
            kernel_type=kernel_type,
            param=param,
            backend="opencl",
            queue=queue,
            tol=1e-6,
        )
        assert _rel_l2(u_c6, u_ocl6) < 1e-12


def test_3d_cheb_direct_p2p_edge_guards() -> None:
    """Verify negative-param, 77-bit Cody--Waite high-k, and fit-error fallbacks."""
    if not native_c_available():
        pytest.skip("Native C compiler not available")

    # 1. Negative param must stay on generic path and preserve sign
    pair_pts = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=np.float64)
    pair_w = np.array([1.0, 1.0], dtype=np.float64)
    pair_part = build_box_partition(
        pair_pts, level=0, domain_lo=np.full(3, -0.1), domain_width=1.2
    )
    for ktype in ("yukawa", "helmholtz"):
        u_neg, _ = apply_direct_list1(
            pair_part,
            pair_w,
            kernel_type=ktype,
            param=-1.0,
            backend="loopty-c",
        )
        u_ref_neg = _direct_exact(
            pair_part.pts_sorted, pair_w, dim=3, kernel_type=ktype, param=-1.0
        )
        assert _rel_l2(u_neg, u_ref_neg) < 1e-13

    # 2. High-phase Helmholtz (k = 40000) preserves < 1e-13 accuracy via 77-bit split
    hi_part = build_box_partition(
        pair_pts, level=1, domain_lo=np.zeros(3), domain_width=1.2
    )
    u_hi, _ = apply_direct_list1(
        hi_part,
        pair_w,
        kernel_type="helmholtz",
        param=40000.0,
        backend="loopty-c",
    )
    u_hi_ref = _direct_exact(
        hi_part.pts_sorted, pair_w, dim=3, kernel_type="helmholtz", param=40000.0
    )
    assert _rel_l2(u_hi, u_hi_ref) < 1e-12

    # 3. Extreme Yukawa screening (u_max ~ 499, tol=None) falls back cleanly
    u_ext, _ = apply_direct_list1(
        hi_part,
        pair_w,
        kernel_type="yukawa",
        param=240.0,
        backend="loopty-c",
    )
    u_ext_ref = _direct_exact(
        hi_part.pts_sorted, pair_w, dim=3, kernel_type="yukawa", param=240.0
    )
    assert _rel_l2(u_ext, u_ext_ref) < 1e-13
