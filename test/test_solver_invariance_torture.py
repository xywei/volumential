# SPDX-License-Identifier: MIT
"""Fast pure-CPU invariance torture suite across Volumential's core solvers.

Exercises six core pure-CPU solvers (``fast_native_fmm``, ``box_dmk``,
``volume_fmm``, ``pde_conforming``, ``bbq``, and ``omg``) across seven
invariance axes that historically expose silent numerical and caching bugs:

1. **Translation invariance**: shift domain/geometry by ``[+1e3, -2e3, +5e2]``.
2. **Scale invariance**: scale domain/geometry by ``R in {1e-3, 1.0, 1e5}``.
3. **Tiny & huge source densities**: ``scale in {1e-32, 1.0, 1e32}``.
4. **Constant ``f = 1`` & narrow-peak RHS** across orders/tolerances.
5. **Near-node / near-boundary target sweep**:
   ``dist in {0, 1e-8 h, 1e-5 h, 1e-2 h}``.
6. **Multi-object GC-reuse loop**: 5 distinct problems created, solved, deleted,
   and ``gc.collect()``-ed to catch stale ``id()``-keyed caches.
7. **Limit±1 boundary checks**: clean behavior across order, tolerance, and
   tree-leaf boundary transitions.
"""

from __future__ import annotations

import gc
import types
from dataclasses import replace
from typing import Any

import numpy as np
import pytest
from numpy.polynomial.legendre import leggauss

from volumential.fmm.bbq_fast_eval import (
    BallLocalExpansionBBQ,
    FastBBQOperatorSpec,
    TargetSpecificBBQ,
)
from volumential.fmm.compressed_bbq import (
    BBQKernelSpec,
    CompressedBBQConfig,
    CompressedBBQOperator,
    IntrinsicPatchSurface,
    build_intrinsic_patch_surface,
    greens_boundary_data_3d,
    make_sphere_patch_surface,
)
from volumential.fmm.fast_native_fmm import (
    FastNativePointFMM,
    FastNativeVolumeFMM,
    FastNativeVolumeFMMConfig,
    direct_sum_3d,
)
from volumential.fmm.octree_bie_multigrid import (
    MultigridKernelSpec,
    OctreeMultigridConfig,
    TriangularSurfaceBIEOperator,
    TriangularSurfaceMesh,
    eval_multigrid_dl_kernel,
    eval_multigrid_sl_kernel,
    make_icosphere_tri_mesh,
    solve_bie_gmres_mg,
)
from volumential.mesh.lagrange import evaluate_lagrange_basis_1d_all


_SHIFT_3D = np.array([1.0e3, -2.0e3, 5.0e2], dtype=np.float64)
_SHIFT_2D = np.array([1.0e3, -2.0e3], dtype=np.float64)
_SCALES = (1.0e-3, 1.0, 1.0e5)
_DENSITY_SCALES = (1.0e-32, 1.0, 1.0e32)


def _rel_l2(a: np.ndarray, b: np.ndarray) -> float:
    """Return relative L2 error ``||a - b||_2 / max(||b||_2, 1e-300)``."""
    denom = float(np.linalg.norm(b))
    if denom == 0.0:
        return float(np.linalg.norm(a - b))
    return float(np.linalg.norm(a - b) / denom)


def _rel_linf(a: np.ndarray, b: np.ndarray) -> float:
    """Return relative Linf error ``||a - b||_inf / max(||b||_inf, 1e-300)``."""
    denom = float(np.max(np.abs(b)))
    if denom == 0.0:
        return float(np.max(np.abs(a - b)))
    return float(np.max(np.abs(a - b)) / denom)


def _gaussian_zero_charge(
    pts: np.ndarray,
    *,
    center: np.ndarray,
    radius: float,
    alpha: float,
    dim: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(f, u)`` for ``u(x) = exp(-alpha |x - c|^2 / R^2)`` on ``R^d``.

    Because ``u`` decays below machine precision before the domain boundary,
    the total source integral vanishes and ``G_Laplace * f == u`` holds with
    zero logarithmic additive constant even in 2D across arbitrary shifts and
    scales ``R``.
    """
    d_scaled = (pts - center) / float(radius)
    r2_s = np.sum(d_scaled * d_scaled, axis=-1)
    u = np.exp(-alpha * r2_s)
    f = ((2.0 * dim * alpha - 4.0 * alpha * alpha * r2_s) / (radius * radius)) * u
    return np.ascontiguousarray(f, dtype=np.float64), np.ascontiguousarray(
        u, dtype=np.float64
    )


def _make_uniform_2d_host_tree(
    q: int, level: int, a: Any, b: Any
) -> tuple[Any, np.ndarray, np.ndarray]:
    """Build a pure-NumPy uniform 2D quadtree for host-only Box-DMK."""
    a_arr = np.broadcast_to(np.asarray(a, dtype=np.float64), (2,))
    b_arr = np.broadcast_to(np.asarray(b, dtype=np.float64), (2,))
    root_extent = float(b_arr[0] - a_arr[0])
    max_lev = level - 1
    n_by_lev = [4**lev for lev in range(max_lev + 1)]
    offsets = np.cumsum([0, *n_by_lev])
    total = int(offsets[-1])

    box_levels = np.empty(total, dtype=np.int32)
    box_centers = np.empty((2, total), dtype=np.float64)
    box_child_ids = np.zeros((4, total), dtype=np.int32)
    box_source_starts = np.zeros(total, dtype=np.int64)
    box_source_counts_nonchild = np.zeros(total, dtype=np.int32)

    box_levels[0] = 0
    box_centers[:, 0] = 0.5 * (a_arr + b_arr)
    for lev in range(max_lev):
        h_child = root_extent * (0.5 ** (lev + 1))
        for p_local in range(n_by_lev[lev]):
            pid = int(offsets[lev] + p_local)
            pc = box_centers[:, pid]
            for child in range(4):
                cid = int(offsets[lev + 1] + 4 * p_local + child)
                box_child_ids[child, pid] = cid
                box_levels[cid] = lev + 1
                dx = -0.5 * h_child if (child & 1) == 0 else 0.5 * h_child
                dy = -0.5 * h_child if (child & 2) == 0 else 0.5 * h_child
                box_centers[0, cid] = pc[0] + dx
                box_centers[1, cid] = pc[1] + dy

    xi, wi = leggauss(q)
    h_leaf = root_extent * (0.5**max_lev)
    n_leaves = n_by_lev[max_lev]
    n_q = q * q
    sx = np.empty(n_leaves * n_q, dtype=np.float64)
    sy = np.empty(n_leaves * n_q, dtype=np.float64)
    w_all = np.empty(n_leaves * n_q, dtype=np.float64)
    w2d_f = ((0.5 * h_leaf * wi)[:, None] * (0.5 * h_leaf * wi)[None, :]).ravel()
    xx, yy = np.meshgrid(0.5 * h_leaf * xi, 0.5 * h_leaf * xi, indexing="ij")
    xx_f, yy_f = xx.ravel(), yy.ravel()
    for i in range(n_leaves):
        bid = int(offsets[max_lev] + i)
        box_source_starts[bid] = i * n_q
        box_source_counts_nonchild[bid] = n_q
        sx[i * n_q : (i + 1) * n_q] = box_centers[0, bid] + xx_f
        sy[i * n_q : (i + 1) * n_q] = box_centers[1, bid] + yy_f
        w_all[i * n_q : (i + 1) * n_q] = w2d_f

    n_pts = n_leaves * n_q
    idx = np.arange(n_pts, dtype=np.int32)
    tree = types.SimpleNamespace(
        dimensions=2,
        root_extent=root_extent,
        nsources=n_pts,
        ntargets=n_pts,
        sources=(sx, sy),
        targets=(sx, sy),
        box_levels=box_levels,
        box_centers=box_centers,
        box_child_ids=box_child_ids,
        box_source_starts=box_source_starts,
        box_source_counts_nonchild=box_source_counts_nonchild,
        user_source_ids=idx,
        sorted_target_ids=idx,
    )
    return tree, np.stack([sx, sy], axis=1), w_all


def _transform_patch_surface(
    surf: IntrinsicPatchSurface,
    *,
    scale: float = 1.0,
    shift: np.ndarray | None = None,
) -> IntrinsicPatchSurface:
    """Return a rigidly shifted and uniformly scaled ``IntrinsicPatchSurface``."""
    offset = (
        np.zeros(3, dtype=np.float64)
        if shift is None
        else np.asarray(shift, dtype=np.float64)
    )
    new_nodes = surf.panel_nodes * float(scale) + offset[None, None, :]
    return build_intrinsic_patch_surface(
        new_nodes,
        surf.quad_order,
        name=f"{surf.name}_s{scale:g}",
    )


def _transform_tri_mesh(
    mesh: TriangularSurfaceMesh,
    *,
    scale: float = 1.0,
    shift: np.ndarray | None = None,
) -> TriangularSurfaceMesh:
    """Return a rigidly shifted and uniformly scaled ``TriangularSurfaceMesh``."""
    s = float(scale)
    offset = (
        np.zeros(3, dtype=np.float64)
        if shift is None
        else np.asarray(shift, dtype=np.float64)
    )
    base_eval = mesh.eval_curved_tri

    def _eval_transformed(
        t_idx: int, uv: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        x, n, jac = base_eval(t_idx, uv)
        return x * s + offset[None, :], n, jac * (s * s)

    return replace(
        mesh,
        name=f"{mesh.name}_s{s:g}",
        vertices=mesh.vertices * s + offset[None, :],
        nodes=mesh.nodes * s + offset[None, :],
        quad_weights=mesh.quad_weights * (s * s),
        eval_curved_tri=_eval_transformed,
    )


@pytest.fixture(scope="module")
def _laplace_ti_2d(fp64_queue: Any) -> Any:
    """Shared 2D Laplace Sumpy tree-independent data to avoid recompilation."""
    import sumpy.expansion.local as sel
    import sumpy.expansion.multipole as sem
    import sumpy.kernel as sk

    from volumential.fmm import FPNDSumpyTreeIndependentDataForWrangler

    knl = sk.LaplaceKernel(2)
    return FPNDSumpyTreeIndependentDataForWrangler(
        fp64_queue.context,
        multipole_expansion_factory=lambda o, use_rscale=True: (
            sem.LinearPDEConformingVolumeTaylorMultipoleExpansion(
                knl, o, use_rscale=use_rscale
            )
        ),
        local_expansion_factory=lambda o, use_rscale=True: (
            sel.LinearPDEConformingVolumeTaylorLocalExpansion(
                knl, o, use_rscale=use_rscale
            )
        ),
        target_kernels=[knl],
    )


def _make_laplace_2d_bundle(
    ctx: Any,
    queue: Any,
    shared_table_cache: Any,
    ti: Any,
    *,
    q: int,
    level: int,
    a: Any,
    b: Any,
    p_fmm: int = 6,
) -> tuple[np.ndarray, np.ndarray, Any, Any, Any, Any]:
    """Build one shared 2D mesh/tree plus Box-DMK, volume-FMM, and PDE wranglers."""
    from volumential.fmm import (
        FPNDSumpyExpansionWrangler,
        PDEConformingConfig,
    )
    from volumential.mesh.meshgen import MeshGen2D, build_geometry_info

    mesh = MeshGen2D(q, level, a=a, b=b, queue=queue)
    q_pts, q_w, tree, trav = build_geometry_info(ctx, queue, 2, q, mesh, a=a, b=b)
    pts_np = np.stack([q_pts[d].get(queue) for d in range(2)], axis=1)
    w_np = q_w.get(queue)
    # Reuse a single unit-extent Laplace table across all scales/shifts;
    # infer_kernel_scaling=True rescales both Jacobian and 2D log displacement.
    tbl = shared_table_cache(2, "Laplace", q, root_extent=1.0, queue=queue)

    def _l2o(_k: Any, _o: Any, _t: Any, _lev: int) -> int:
        return p_fmm

    w_vol = FPNDSumpyExpansionWrangler(
        ti,
        queue,
        trav,
        np.float64,
        _l2o,
        tbl,
        q,
        list1_extra_kwargs={"infer_kernel_scaling": True},
        pde_conforming=False,
    )
    w_pde = FPNDSumpyExpansionWrangler(
        ti,
        queue,
        trav,
        np.float64,
        _l2o,
        tbl,
        q,
        list1_extra_kwargs={"infer_kernel_scaling": True},
        pde_conforming=PDEConformingConfig(
            source_truncation="max",
            strip_muted=False,
            truncate_l2p=False,
            use_native_c=True,
        ),
    )
    return pts_np, w_np, tree, trav, w_vol, w_pde


@pytest.fixture(scope="module")
def _unit_laplace_2d_q5_bundle(
    fp64_queue: Any, shared_table_cache: Any, _laplace_ti_2d: Any
) -> tuple[np.ndarray, np.ndarray, Any, Any, Any, Any]:
    """Shared unit-domain ``[-0.5, 0.5]^2, q=5, level=4`` bundle across axes."""
    return _make_laplace_2d_bundle(
        fp64_queue.context,
        fp64_queue,
        shared_table_cache,
        _laplace_ti_2d,
        q=5,
        level=4,
        a=-0.5,
        b=0.5,
        p_fmm=6,
    )


# ---------------------------------------------------------------------------
# Axis 1: Translation Invariance ([+1e3, -2e3, +5e2])
# ---------------------------------------------------------------------------


def test_axis1_translation_invariance_fast_native_bbq_omg() -> None:
    """Shift geometry by ``[+1e3, -2e3, +5e2]`` on native FMM, BBQ, and OMG."""
    # 1. FastNativePointFMM (Laplace & Yukawa)
    rng = np.random.default_rng(101)
    pts = rng.uniform(-1.0, 1.0, size=(3, 384))
    q = rng.standard_normal(384)
    for kern, kap in (("laplace", 0.0), ("yukawa", 1.5)):
        u0 = FastNativePointFMM(
            pts, kernel=kern, kappa=kap, tol=1e-6, level=2, precision="fp64"
        ).evaluate(q)
        u1 = FastNativePointFMM(
            pts + _SHIFT_3D[:, None],
            kernel=kern,
            kappa=kap,
            tol=1e-6,
            level=2,
            precision="fp64",
        ).evaluate(q)
        assert np.all(np.isfinite(u1))
        assert _rel_l2(u1, u0) < 2e-6, f"FastNativePointFMM {kern} shift drift"

    # Verify direct_sum_3d Yukawa translation invariance (catches tile-padding NaN)
    u_dir_0 = direct_sum_3d(pts, q, kernel="yukawa", kappa=1.5)
    u_dir_1 = direct_sum_3d(pts + _SHIFT_3D[:, None], q, kernel="yukawa", kappa=1.5)
    assert np.all(np.isfinite(u_dir_1))
    assert _rel_l2(u_dir_1, u_dir_0) < 1e-11

    # 2. BBQ (BallLocalExpansionBBQ & TargetSpecificBBQ)
    surf0 = make_sphere_patch_surface(
        panels_per_face_side=1, quad_order=6, radius=1.0
    )
    surf1 = _transform_patch_surface(surf0, shift=_SHIFT_3D)
    src_ext = np.array([3.2, -2.5, 2.1], dtype=np.float64)
    u_bd, dudn_bd = greens_boundary_data_3d(
        surf1.nodes,
        surf1.normals,
        BBQKernelSpec("laplace", "single", 0.0),
        src_ext + _SHIFT_3D,
    )
    spec_dl = FastBBQOperatorSpec(
        "laplace", 0.0, alpha=0.0, beta_dl=1.0, gamma_sl=0.0
    )
    spec_sl = FastBBQOperatorSpec(
        "laplace", 0.0, alpha=0.0, beta_dl=0.0, gamma_sl=1.0
    )
    for cls in (BallLocalExpansionBBQ, TargetSpecificBBQ):
        op_dl = cls(surf1, spec_dl, tol=1e-6, n_threads=1)
        op_sl = cls(surf1, spec_sl, tol=1e-6, n_threads=1)
        err = _rel_l2(op_dl.apply(u_bd) - op_sl.apply(dudn_bd), -0.5 * u_bd)
        assert err < 5e-4, f"{cls.__name__} shifted Green err={err:.3e}"

    # 3. OMG (TriangularSurfaceBIEOperator + OctreeBIEMultigrid)
    ico0 = make_icosphere_tri_mesh(subdivisions=1, quad_order=2)
    ico1 = _transform_tri_mesh(ico0, shift=_SHIFT_3D)
    kspec = MultigridKernelSpec(family="laplace", dim=3, param=0.0)
    op1 = TriangularSurfaceBIEOperator(
        ico1, kspec, alpha=-0.5, beta=1.0, n_duffy_gl=4, near_subdiv_gl=3
    )
    rhs1 = eval_multigrid_sl_kernel(
        ico1.nodes, (src_ext + _SHIFT_3D)[None, :], kspec
    )[:, 0]
    mg1 = op1.build_multigrid(
        OctreeMultigridConfig(
            poly_degree=2,
            max_leaf_nodes=32,
            max_bottom_dofs=128,
            min_coarse_levels=2,
        )
    )
    res1 = solve_bie_gmres_mg(op1.matvec, rhs1, preconditioner=mg1, tol=1e-7)
    assert res1.converged
    x_eval = np.array([[0.15, -0.2, 0.25]]) + _SHIFT_3D[None, :]
    u_num = eval_multigrid_dl_kernel(x_eval, ico1.nodes, ico1.normals, kspec) @ (
        res1.solution * ico1.quad_weights
    )
    u_ex = eval_multigrid_sl_kernel(
        x_eval, (src_ext + _SHIFT_3D)[None, :], kspec
    )[:, 0]
    assert abs(u_num[0] - u_ex[0]) / abs(u_ex[0]) < 2e-2


def test_axis1_translation_invariance_box_dmk_volume_fmm_pde_conforming(
    fp64_queue: Any,
    shared_table_cache: Any,
    _laplace_ti_2d: Any,
    _unit_laplace_2d_q5_bundle: tuple[np.ndarray, np.ndarray, Any, Any, Any, Any],
) -> None:
    """Shift 2D box domain by ``[+1e3, -2e3]`` on Box-DMK, volume FMM, PDE-conf."""
    import pyopencl.array as cla

    from volumential.dmk import LaplaceDMKKernel, make_box_dmk_solver
    from volumential.fmm.driver import drive_volume_fmm

    queue = fp64_queue
    ctx = queue.context

    def _eval_bundle(
        bundle: tuple[np.ndarray, np.ndarray, Any, Any, Any, Any],
        center: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        pts_np, w_np, tree, trav, w_vol, w_pde = bundle
        f_np, u_ex = _gaussian_zero_charge(
            pts_np, center=center, radius=1.0, alpha=110.0, dim=2
        )
        dmk = make_box_dmk_solver(
            queue, tree, LaplaceDMKKernel(2), eps=1e-7, q_order=5, use_native_c=True
        )
        u_dmk = dmk.evaluate(f_np, q_weights=w_np, transform="cpu")
        f_dev = cla.to_device(queue, f_np)
        sw_dev = cla.to_device(queue, f_np * w_np)
        u_vol = drive_volume_fmm(trav, w_vol, sw_dev, f_dev)[0].get(queue)
        u_pde = drive_volume_fmm(trav, w_pde, sw_dev, f_dev)[0].get(queue)
        return u_ex, u_dmk, u_vol, u_pde

    u_ex0, u_dmk0, u_vol0, u_pde0 = _eval_bundle(
        _unit_laplace_2d_q5_bundle, np.zeros(2, dtype=np.float64)
    )
    shifted_bundle = _make_laplace_2d_bundle(
        ctx,
        queue,
        shared_table_cache,
        _laplace_ti_2d,
        q=5,
        level=4,
        a=_SHIFT_2D - 0.5,
        b=_SHIFT_2D + 0.5,
        p_fmm=6,
    )
    u_ex1, u_dmk1, u_vol1, u_pde1 = _eval_bundle(shifted_bundle, _SHIFT_2D)

    # Accuracy against analytic solution
    assert _rel_linf(u_dmk1, u_ex1) < 5e-4
    assert _rel_linf(u_vol1, u_ex1) < 5e-4
    assert _rel_linf(u_pde1, u_ex1) < 5e-4
    # Default harm_deg = 2*q - 3 harmonic compression accuracy vs plain volume FMM
    assert _rel_linf(u_pde1, u_vol1) < 1e-4
    # Strict shift invariance (unshifted vs shifted by [+1e3, -2e3])
    assert _rel_linf(u_dmk1, u_dmk0) < 1e-10
    assert _rel_linf(u_vol1, u_vol0) < 1e-10
    assert _rel_linf(u_pde1, u_pde0) < 1e-10
    assert _rel_linf(u_ex1, u_ex0) < 1e-12
    gc.collect()


# ---------------------------------------------------------------------------
# Axis 2: Scale Invariance (R in {1e-3, 1.0, 1e5})
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("radius", _SCALES)
def test_axis2_scale_invariance_fast_native_bbq_omg(radius: float) -> None:
    """Scale geometry by ``R in {1e-3, 1.0, 1e5}`` on native FMM, BBQ, and OMG."""
    # 1. FastNativePointFMM: Laplace scales as 1/R
    rng = np.random.default_rng(202)
    pts_u = rng.uniform(-1.0, 1.0, size=(3, 256))
    q = rng.standard_normal(256)
    u_lap_dir = direct_sum_3d(pts_u * radius, q, kernel="laplace")
    u_lap_fmm = FastNativePointFMM(
        pts_u * radius, kernel="laplace", tol=1e-6, level=2, precision="fp64"
    ).evaluate(q)
    assert np.all(np.isfinite(u_lap_fmm))
    assert _rel_l2(u_lap_fmm, u_lap_dir) < 2e-6

    # 2. FastNativeVolumeFMM: uniform 3D cube [-R, R]^3
    vfmm = FastNativeVolumeFMM(
        FastNativeVolumeFMMConfig(
            level=2,
            quad_order=4,
            kernel="laplace",
            tol=1e-6,
            domain=(-radius, radius),
            precision="fp64",
        )
    )
    gp = vfmm.grid_points()
    f_grid, u_exact = _gaussian_zero_charge(
        gp, center=np.zeros(3), radius=radius, alpha=16.0, dim=3
    )
    u_vol = vfmm.solve(f_grid)
    assert np.all(np.isfinite(u_vol))
    assert _rel_linf(u_vol, u_exact) < 2e-2

    # 3. BBQ on sphere of radius R (scale-invariant Green's identity)
    surf = make_sphere_patch_surface(
        panels_per_face_side=1, quad_order=6, radius=radius
    )
    src_ext = np.array([3.2, -2.5, 2.1], dtype=np.float64) * radius
    u_bd, dudn_bd = greens_boundary_data_3d(
        surf.nodes,
        surf.normals,
        BBQKernelSpec("laplace", "single", 0.0),
        src_ext,
    )
    op_dl = BallLocalExpansionBBQ(
        surf,
        FastBBQOperatorSpec("laplace", 0.0, alpha=0.0, beta_dl=1.0, gamma_sl=0.0),
        tol=1e-6,
        n_threads=1,
    )
    op_sl = BallLocalExpansionBBQ(
        surf,
        FastBBQOperatorSpec("laplace", 0.0, alpha=0.0, beta_dl=0.0, gamma_sl=1.0),
        tol=1e-6,
        n_threads=1,
    )
    err_bbq = _rel_l2(op_dl.apply(u_bd) - op_sl.apply(dudn_bd), -0.5 * u_bd)
    assert err_bbq < 5e-4, f"BBQ R={radius:g} err={err_bbq:.3e}"

    # 4. OMG on scaled icosphere of radius R
    ico = _transform_tri_mesh(
        make_icosphere_tri_mesh(subdivisions=1, quad_order=2), scale=radius
    )
    kspec = MultigridKernelSpec(family="laplace", dim=3, param=0.0)
    op_omg = TriangularSurfaceBIEOperator(
        ico, kspec, alpha=-0.5, beta=1.0, n_duffy_gl=4, near_subdiv_gl=3
    )
    rhs = eval_multigrid_sl_kernel(ico.nodes, src_ext[None, :], kspec)[:, 0]
    mg = op_omg.build_multigrid(
        OctreeMultigridConfig(
            poly_degree=2,
            max_leaf_nodes=32,
            max_bottom_dofs=128,
            min_coarse_levels=2,
        )
    )
    res = solve_bie_gmres_mg(op_omg.matvec, rhs, preconditioner=mg, tol=1e-7)
    assert res.converged
    x_eval = np.array([[0.15, -0.2, 0.25]]) * radius
    u_num = eval_multigrid_dl_kernel(x_eval, ico.nodes, ico.normals, kspec) @ (
        res.solution * ico.quad_weights
    )
    u_ex = eval_multigrid_sl_kernel(x_eval, src_ext[None, :], kspec)[:, 0]
    assert abs(u_num[0] - u_ex[0]) / abs(u_ex[0]) < 2e-2


@pytest.mark.parametrize("radius", _SCALES)
def test_axis2_scale_invariance_box_dmk_volume_fmm_pde_conforming(
    fp64_queue: Any,
    shared_table_cache: Any,
    _laplace_ti_2d: Any,
    _unit_laplace_2d_q5_bundle: tuple[np.ndarray, np.ndarray, Any, Any, Any, Any],
    radius: float,
) -> None:
    """Scale 2D domain by ``R in {1e-3, 1.0, 1e5}`` on Box-DMK & volume FMM."""
    import pyopencl.array as cla

    from volumential.dmk import LaplaceDMKKernel, make_box_dmk_solver
    from volumential.dmk.kernels import _cached_root_radial_quad
    from volumential.fmm.driver import drive_volume_fmm

    # Regression lock: root radial quadrature node count must be scale-invariant
    _, r_nodes_sc, _ = _cached_root_radial_quad(
        ("laplace",), 2, 0.2 * radius, 1.5 * radius, 8, 0.0
    )
    assert r_nodes_sc.size < 2048, (
        f"DMK radial quad blew up at R={radius:g}: {r_nodes_sc.size} nodes"
    )

    queue = fp64_queue
    ctx = queue.context
    if radius == 1.0:
        pts_np, w_np, tree, trav, w_vol, w_pde = _unit_laplace_2d_q5_bundle
    else:
        a = np.array([-0.5 * radius, -0.5 * radius], dtype=np.float64)
        b = np.array([0.5 * radius, 0.5 * radius], dtype=np.float64)
        pts_np, w_np, tree, trav, w_vol, w_pde = _make_laplace_2d_bundle(
            ctx,
            queue,
            shared_table_cache,
            _laplace_ti_2d,
            q=5,
            level=4,
            a=a,
            b=b,
            p_fmm=6,
        )
    f_np, u_ex = _gaussian_zero_charge(
        pts_np, center=np.zeros(2), radius=radius, alpha=110.0, dim=2
    )
    dmk = make_box_dmk_solver(
        queue, tree, LaplaceDMKKernel(2), eps=1e-7, q_order=5, use_native_c=True
    )
    u_dmk = dmk.evaluate(f_np, q_weights=w_np, transform="cpu")
    assert np.all(np.isfinite(u_dmk))
    assert _rel_linf(u_dmk, u_ex) < 5e-4

    f_dev = cla.to_device(queue, f_np)
    sw_dev = cla.to_device(queue, f_np * w_np)
    u_vol = drive_volume_fmm(trav, w_vol, sw_dev, f_dev)[0].get(queue)
    u_pde = drive_volume_fmm(trav, w_pde, sw_dev, f_dev)[0].get(queue)
    assert np.all(np.isfinite(u_vol)) and np.all(np.isfinite(u_pde))
    assert _rel_linf(u_vol, u_ex) < 5e-4
    assert _rel_linf(u_pde, u_ex) < 5e-4
    assert _rel_linf(u_pde, u_vol) < 1e-4
    gc.collect()


# ---------------------------------------------------------------------------
# Axis 3: Tiny & Huge Source Densities (scale in {1e-32, 1.0, 1e32})
# ---------------------------------------------------------------------------


def test_axis3_density_scaling_linearity_all_solvers(
    fp64_queue: Any,
    _unit_laplace_2d_q5_bundle: tuple[np.ndarray, np.ndarray, Any, Any, Any, Any],
) -> None:
    """Verify exact linearity with zero underflow/overflow at 1e-32 & 1e32."""
    import pyopencl.array as cla

    from volumential.dmk import LaplaceDMKKernel, make_box_dmk_solver
    from volumential.fmm.driver import drive_volume_fmm

    # 1. FastNativePointFMM: FP64 multilevel + FP32-auto dynamic-range guard
    rng = np.random.default_rng(303)
    pts = rng.uniform(-1.0, 1.0, size=(3, 256))
    q_base = rng.standard_normal(256)
    pt_fp64 = FastNativePointFMM(
        pts, kernel="laplace", tol=1e-6, level=2, precision="fp64"
    )
    u_pt_1 = pt_fp64.evaluate(q_base)
    pt_auto = FastNativePointFMM(
        pts[:, :96], kernel="laplace", tol=1e-3, level=1, precision="auto"
    )
    u_auto_1 = pt_auto.evaluate(q_base[:96])
    for sc in _DENSITY_SCALES:
        u_sc = pt_fp64.evaluate(q_base * sc)
        assert np.all(np.isfinite(u_sc))
        assert _rel_l2(u_sc, u_pt_1 * sc) < 1e-13
        u_asc = pt_auto.evaluate(q_base[:96] * sc)
        assert np.all(np.isfinite(u_asc))
        assert _rel_l2(u_asc, u_auto_1 * sc) < 1e-5

    # 2. FastNativeVolumeFMM
    vfmm = FastNativeVolumeFMM(
        FastNativeVolumeFMMConfig(
            level=2, quad_order=4, kernel="laplace", tol=1e-6, precision="fp64"
        )
    )
    f_grid, _ = _gaussian_zero_charge(
        vfmm.grid_points(), center=np.zeros(3), radius=1.0, alpha=20.0, dim=3
    )
    u_vf_1 = vfmm.solve(f_grid)
    for sc in _DENSITY_SCALES:
        u_sc = vfmm.solve(f_grid * sc)
        assert np.all(np.isfinite(u_sc))
        assert _rel_linf(u_sc, u_vf_1 * sc) < 1e-12

    # 3. BBQ
    surf = make_sphere_patch_surface(
        panels_per_face_side=1, quad_order=6, radius=1.0
    )
    op_bbq = BallLocalExpansionBBQ(
        surf,
        FastBBQOperatorSpec("laplace", 0.0, alpha=0.0, beta_dl=1.0, gamma_sl=0.0),
        tol=1e-6,
        n_threads=1,
    )
    sig_base = np.cos(surf.nodes[:, 0]) + 0.5 * surf.nodes[:, 1]
    y_bbq_1 = op_bbq.apply(sig_base)
    for sc in _DENSITY_SCALES:
        y_sc = op_bbq.apply(sig_base * sc)
        assert np.all(np.isfinite(y_sc))
        assert _rel_l2(y_sc, y_bbq_1 * sc) < 1e-13

    # 4. OMG
    ico = make_icosphere_tri_mesh(subdivisions=1, quad_order=2)
    kspec = MultigridKernelSpec(family="laplace", dim=3, param=0.0)
    op_omg = TriangularSurfaceBIEOperator(
        ico, kspec, alpha=-0.5, beta=1.0, n_duffy_gl=4, near_subdiv_gl=3
    )
    mg = op_omg.build_multigrid(
        OctreeMultigridConfig(
            poly_degree=2,
            max_leaf_nodes=32,
            max_bottom_dofs=128,
            min_coarse_levels=2,
        )
    )
    rhs_base = eval_multigrid_sl_kernel(
        ico.nodes, np.array([[3.0, -2.5, 2.0]]), kspec
    )[:, 0]
    sol_1 = solve_bie_gmres_mg(op_omg.matvec, rhs_base, preconditioner=mg, tol=1e-8)
    for sc in _DENSITY_SCALES:
        sol_sc = solve_bie_gmres_mg(
            op_omg.matvec, rhs_base * sc, preconditioner=mg, tol=1e-8
        )
        assert sol_sc.converged and np.all(np.isfinite(sol_sc.solution))
        assert _rel_l2(sol_sc.solution, sol_1.solution * sc) < 1e-6

    # 5. Box-DMK, volume FMM, and PDE-conforming (2D, reusing module bundle)
    queue = fp64_queue
    pts_np, w_np, tree, trav, w_vol, w_pde = _unit_laplace_2d_q5_bundle
    f_np, _ = _gaussian_zero_charge(
        pts_np, center=np.zeros(2), radius=1.0, alpha=110.0, dim=2
    )
    dmk = make_box_dmk_solver(
        queue, tree, LaplaceDMKKernel(2), eps=1e-7, q_order=5, use_native_c=True
    )
    u_dmk_1 = dmk.evaluate(f_np, q_weights=w_np, transform="cpu")
    u_v1 = drive_volume_fmm(
        trav, w_vol, cla.to_device(queue, f_np * w_np), cla.to_device(queue, f_np)
    )[0].get(queue)
    u_p1 = drive_volume_fmm(
        trav, w_pde, cla.to_device(queue, f_np * w_np), cla.to_device(queue, f_np)
    )[0].get(queue)
    for sc in _DENSITY_SCALES:
        u_ds = dmk.evaluate(f_np * sc, q_weights=w_np, transform="cpu")
        u_vs = drive_volume_fmm(
            trav,
            w_vol,
            cla.to_device(queue, f_np * w_np * sc),
            cla.to_device(queue, f_np * sc),
        )[0].get(queue)
        u_ps = drive_volume_fmm(
            trav,
            w_pde,
            cla.to_device(queue, f_np * w_np * sc),
            cla.to_device(queue, f_np * sc),
        )[0].get(queue)
        assert np.all(np.isfinite(u_ds))
        assert np.all(np.isfinite(u_vs)) and np.all(np.isfinite(u_ps))
        assert _rel_linf(u_ds, u_dmk_1 * sc) < 1e-12
        assert _rel_linf(u_vs, u_v1 * sc) < 1e-12
        assert _rel_linf(u_ps, u_p1 * sc) < 1e-12


# ---------------------------------------------------------------------------
# Axis 4: Constant f=1 & Narrow-Peak RHS Across Orders/Tolerances
# ---------------------------------------------------------------------------


def test_axis4_constant_and_narrow_peak_rhs(
    fp64_queue: Any,
    _unit_laplace_2d_q5_bundle: tuple[np.ndarray, np.ndarray, Any, Any, Any, Any],
) -> None:
    """Verify constant ``f = 1`` and narrow-peak RHS across orders/tolerances."""
    import pyopencl.array as cla

    from volumential.dmk import LaplaceDMKKernel, make_box_dmk_solver
    from volumential.fmm.driver import drive_volume_fmm

    # 1. FastNativeVolumeFMM: constant f=1 symmetry & spectral convergence on peak
    errs_peak: dict[int, float] = {}
    for q_ord in (4, 6):
        vfmm = FastNativeVolumeFMM(
            FastNativeVolumeFMMConfig(
                level=2,
                quad_order=q_ord,
                kernel="laplace",
                tol=1e-6,
                precision="fp64",
            )
        )
        gp = vfmm.grid_points()
        # Constant f = 1 on [-1, 1]^3 has positive, symmetric potential
        u_const = vfmm.solve(np.ones(gp.shape[:-1], dtype=np.float64))
        assert np.all(np.isfinite(u_const))
        assert float(np.min(u_const)) > 0.0
        nb = u_const.shape[0]
        u_flip = (
            u_const.reshape(nb, nb, nb, q_ord, q_ord, q_ord)[
                ::-1, ::-1, ::-1, ::-1, ::-1, ::-1
            ]
            .reshape(u_const.shape)
        )
        assert _rel_linf(u_const, u_flip) < 1e-7

        f_pk, u_pk = _gaussian_zero_charge(
            gp, center=np.zeros(3), radius=1.0, alpha=24.0, dim=3
        )
        errs_peak[q_ord] = _rel_linf(vfmm.solve(f_pk), u_pk)
    assert errs_peak[6] < 0.25 * errs_peak[4]

    # 2. BBQ: exact constant-density DLP identity D[1] == -0.5 on smooth sphere
    surf = make_sphere_patch_surface(
        panels_per_face_side=1, quad_order=6, radius=1.0
    )
    for tol in (1e-6, 1e-9):
        op_dl = BallLocalExpansionBBQ(
            surf,
            FastBBQOperatorSpec(
                "laplace", 0.0, alpha=0.0, beta_dl=1.0, gamma_sl=0.0
            ),
            tol=tol,
            n_threads=1,
        )
        y_const = op_dl.apply(np.ones(surf.n_nodes, dtype=np.float64))
        err_c = float(np.max(np.abs(y_const + 0.5)))
        assert err_c < 5e-4, f"BBQ D[1]+0.5 err={err_c:.3e}"

    # 3. Volume FMM vs PDE-conforming vs Box-DMK on constant f=1 & narrow peak
    queue = fp64_queue
    _pts_np, w_np, tree, trav, w_vol, w_pde = _unit_laplace_2d_q5_bundle
    f_ones = np.ones(len(w_np), dtype=np.float64)
    fw_dev = cla.to_device(queue, f_ones * w_np)
    f_dev = cla.to_device(queue, f_ones)
    u_vol_1 = drive_volume_fmm(trav, w_vol, fw_dev, f_dev)[0].get(queue)
    u_pde_1 = drive_volume_fmm(trav, w_pde, fw_dev, f_dev)[0].get(queue)
    assert _rel_linf(u_pde_1, u_vol_1) < 1e-4

    dmk_q5 = make_box_dmk_solver(
        queue, tree, LaplaceDMKKernel(2), eps=1e-7, q_order=5, use_native_c=True
    )
    u_dmk_1 = dmk_q5.evaluate(f_ones, q_weights=w_np, transform="cpu")
    assert _rel_linf(u_dmk_1, u_vol_1) < 1e-4

    # Narrow-peak convergence across polynomial orders (q=4 vs q=5) on pure-host DMK
    dmk_peak_err: dict[int, float] = {}
    for q_ord in (4, 5):
        h_tree, h_pts, h_w = _make_uniform_2d_host_tree(q_ord, 4, -0.5, 0.5)
        h_dmk = make_box_dmk_solver(
            None,
            h_tree,
            LaplaceDMKKernel(2),
            eps=1e-7,
            q_order=q_ord,
            use_native_c=True,
        )
        f_pk, u_pk = _gaussian_zero_charge(
            h_pts, center=np.zeros(2), radius=1.0, alpha=140.0, dim=2
        )
        u_pk_num = h_dmk.evaluate(f_pk, q_weights=h_w, transform="cpu")
        dmk_peak_err[q_ord] = _rel_linf(u_pk_num, u_pk)
    assert dmk_peak_err[4] < 5e-3
    assert dmk_peak_err[5] < 1e-3
    assert dmk_peak_err[5] < 0.5 * dmk_peak_err[4]


# ---------------------------------------------------------------------------
# Axis 5: Near-Node / Near-Boundary Target Sweep (dist in {0, 1e-8h, 1e-5h, 1e-2h})
# ---------------------------------------------------------------------------


def test_axis5_near_node_and_near_boundary_target_sweep() -> None:
    """Evaluate at ``dist in {0, 1e-8 h, 1e-5 h, 1e-2 h}`` from nodes/surfaces."""
    # 1. 1D Barycentric Lagrange basis sweep around interior Gauss-Legendre nodes
    gl_nodes, _ = np.polynomial.legendre.leggauss(8)
    h_node = float(np.min(np.diff(gl_nodes)))
    for frac in (0.0, 1e-8, 1e-5, 1e-2):
        xq = gl_nodes + frac * h_node
        vals = evaluate_lagrange_basis_1d_all(gl_nodes, xq)
        assert np.all(np.isfinite(vals))
        assert float(np.max(np.abs(np.sum(vals, axis=0) - 1.0))) < 1e-13
        if frac == 0.0:
            assert float(np.max(np.abs(vals - np.eye(8)))) == 0.0

    # 2. FastNativePointFMM near-coincident target sweep against direct_sum_3d
    rng = np.random.default_rng(505)
    base_pts = rng.uniform(-1.0, 1.0, size=(3, 128))
    h_box = 0.5
    for frac in (0.0, 1e-8, 1e-5, 1e-2):
        extra = base_pts[:, :16].copy()
        extra[0] += frac * h_box
        pts = np.concatenate([base_pts, extra], axis=1)
        q = rng.standard_normal(pts.shape[1])
        u_dir = direct_sum_3d(pts, q, kernel="laplace")
        u_fmm = FastNativePointFMM(
            pts, kernel="laplace", tol=1e-6, level=2, precision="fp64"
        ).evaluate(q)
        assert np.all(np.isfinite(u_fmm))
        assert _rel_l2(u_fmm, u_dir) < 2e-6, f"near-node frac={frac:g} failed"

    # 3. BBQ off-surface & on-surface sweep along inward normal of unit sphere
    surf = make_sphere_patch_surface(
        panels_per_face_side=1, quad_order=6, radius=1.0
    )
    h_surf = float(np.mean(surf.panel_widths))
    ones = np.ones(surf.n_nodes, dtype=np.float64)
    # On-surface (dist == 0): exact DLP constant-density identity D[1] == -0.5
    op_dl = BallLocalExpansionBBQ(
        surf,
        FastBBQOperatorSpec("laplace", 0.0, alpha=0.0, beta_dl=1.0, gamma_sl=0.0),
        tol=1e-6,
        n_threads=1,
    )
    assert float(np.max(np.abs(op_dl.apply(ones) + 0.5))) < 5e-4

    # Near-boundary off-surface sweep (dist in {1e-8 h, 1e-5 h, 1e-2 h}):
    # exact interior DLP constant-density identity D[1](x_in) == -1.0
    comp_dl = CompressedBBQOperator(
        surf,
        CompressedBBQConfig(
            kernel=BBQKernelSpec("laplace", "double", 0.0),
            tol=1e-5,
            windowed_dmk=False,
        ),
    )
    probe_idx = np.linspace(0, surf.n_nodes - 1, 4, dtype=np.int64)
    off_errs: dict[float, float] = {}
    for frac in (1e-8, 1e-5, 1e-2):
        targets = surf.nodes[probe_idx] - (frac * h_surf) * surf.normals[probe_idx]
        u_eval = comp_dl.evaluate_off_surface(targets, ones)
        assert np.all(np.isfinite(u_eval))
        err = float(np.max(np.abs(u_eval + 1.0)))
        assert err < 5e-3, f"BBQ near-boundary frac={frac:g} err={err:.3e}"
        off_errs[frac] = err
    # Verify near-boundary limit is stable (no cancellation blow-up at 1e-8 h)
    assert abs(off_errs[1e-8] - off_errs[1e-5]) < 1e-4
    del comp_dl, op_dl
    gc.collect()


# ---------------------------------------------------------------------------
# Axis 6: Multi-Object GC-Reuse Loop (5 distinct problems + gc.collect())
# ---------------------------------------------------------------------------


def test_axis6_multi_object_gc_reuse_loop() -> None:
    """Construct, solve, delete, ``gc.collect()`` 5 distinct problems in a loop."""
    from volumential.dmk import LaplaceDMKKernel, make_box_dmk_solver

    # 1. FastNativePointFMM (5 distinct point clouds)
    for k in range(5):
        rng = np.random.default_rng(600 + k)
        pts = rng.uniform(-1.0, 1.0, size=(3, 128)) + (k * 3.0)
        q = rng.standard_normal(128)
        solver = FastNativePointFMM(
            pts, kernel="laplace", tol=1e-6, level=2, precision="fp64"
        )
        u_fmm = solver.evaluate(q)
        u_dir = direct_sum_3d(pts, q, kernel="laplace")
        assert _rel_l2(u_fmm, u_dir) < 2e-6
        del solver, pts, q, u_fmm, u_dir
        gc.collect()

    # 2. BBQ (5 distinct sphere radii/centers)
    spec_dl = FastBBQOperatorSpec(
        "laplace", 0.0, alpha=0.0, beta_dl=1.0, gamma_sl=0.0
    )
    for k in range(5):
        rad = 0.7 + 0.3 * k
        ctr = np.array([k * 2.0, -k * 1.5, k * 0.5], dtype=np.float64)
        surf = _transform_patch_surface(
            make_sphere_patch_surface(
                panels_per_face_side=1, quad_order=6, radius=rad
            ),
            shift=ctr,
        )
        op_dl = BallLocalExpansionBBQ(surf, spec_dl, tol=1e-6, n_threads=1)
        y = op_dl.apply(np.ones(surf.n_nodes, dtype=np.float64))
        assert float(np.max(np.abs(y + 0.5))) < 5e-4
        del surf, op_dl, y
        gc.collect()

    # 3. OMG (5 distinct triaxial icospheres)
    kspec = MultigridKernelSpec(family="laplace", dim=3, param=0.0)
    mg_cfg = OctreeMultigridConfig(
        poly_degree=2, max_leaf_nodes=32, max_bottom_dofs=128, min_coarse_levels=2
    )
    for k in range(5):
        axes = (1.0, 1.0 + 0.15 * k, 1.0 + 0.25 * k)
        ico = make_icosphere_tri_mesh(subdivisions=1, quad_order=2, axes=axes)
        op = TriangularSurfaceBIEOperator(
            ico, kspec, alpha=-0.5, beta=1.0, n_duffy_gl=3, near_subdiv_gl=2
        )
        src_ext = np.array([4.0, -3.0, 3.5], dtype=np.float64)
        rhs = eval_multigrid_sl_kernel(ico.nodes, src_ext[None, :], kspec)[:, 0]
        mg = op.build_multigrid(mg_cfg)
        res = solve_bie_gmres_mg(op.matvec, rhs, preconditioner=mg, tol=1e-7)
        assert res.converged
        del ico, op, mg, rhs, res
        gc.collect()

    # 4. Box-DMK (5 distinct shifted/scaled 2D domains, pure-host native C)
    for k in range(5):
        rad = 0.5 + 0.5 * k
        ctr = np.array([float(k), -2.0 * k], dtype=np.float64)
        tree, pts, w = _make_uniform_2d_host_tree(
            4, 4, ctr - 0.5 * rad, ctr + 0.5 * rad
        )
        f_src, u_ex = _gaussian_zero_charge(
            pts, center=ctr, radius=rad, alpha=110.0, dim=2
        )
        dmk = make_box_dmk_solver(
            None, tree, LaplaceDMKKernel(2), eps=1e-7, q_order=4, use_native_c=True
        )
        u_dmk = dmk.evaluate(f_src, q_weights=w, transform="cpu")
        assert _rel_linf(u_dmk, u_ex) < 2e-3
        del tree, dmk, pts, w, f_src, u_ex, u_dmk
        gc.collect()


# ---------------------------------------------------------------------------
# Axis 7: Limit±1 Boundary Checks Across Orders, Tolerances, & Tree Leaves
# ---------------------------------------------------------------------------


def test_axis7_limit_plus_minus_one_boundary_checks() -> None:
    """Verify clean behavior at order, tolerance, and leaf-cap boundary values."""
    from volumential.dmk import LaplaceDMKKernel, make_box_dmk_solver

    # 1. FastNativePointFMM: tiny N = 1, 2, 7, 8, 9 & levels 0, 1, 2
    rng = np.random.default_rng(707)
    for n_pts in (1, 2, 7, 8, 9):
        pts = rng.uniform(-1.0, 1.0, size=(3, n_pts))
        q = rng.standard_normal(n_pts)
        u_dir = direct_sum_3d(pts, q, kernel="laplace")
        for lev in (0, 1, 2):
            u_fmm = FastNativePointFMM(
                pts, kernel="laplace", tol=1e-6, level=lev, precision="fp64"
            ).evaluate(q)
            assert np.all(np.isfinite(u_fmm))
            assert _rel_l2(u_fmm, u_dir) < 2e-6

    # 2. FastNativeVolumeFMM: quad_order in (3, 4, 5) around folding/PDE thresholds
    for q_ord in (3, 4, 5):
        vfmm = FastNativeVolumeFMM(
            FastNativeVolumeFMMConfig(
                level=1,
                quad_order=q_ord,
                kernel="laplace",
                tol=1e-6,
                precision="fp64",
            )
        )
        f_g, _ = _gaussian_zero_charge(
            vfmm.grid_points(), center=np.zeros(3), radius=1.0, alpha=10.0, dim=3
        )
        u_v = vfmm.solve(f_g)
        assert u_v.shape == f_g.shape and np.all(np.isfinite(u_v))

    # 3. Box-DMK: order & tolerance boundary transitions (q in {3, 4, 5}, eps)
    for q_ord, eps in ((3, 1e-5), (4, 1e-5), (4, 1e-7), (5, 1e-9)):
        tree, pts, w = _make_uniform_2d_host_tree(q_ord, 4, -0.5, 0.5)
        f_src, u_ex = _gaussian_zero_charge(
            pts, center=np.zeros(2), radius=1.0, alpha=110.0, dim=2
        )
        dmk = make_box_dmk_solver(
            None,
            tree,
            LaplaceDMKKernel(2),
            eps=eps,
            q_order=q_ord,
            use_native_c=True,
        )
        u_dmk = dmk.evaluate(f_src, q_weights=w, transform="cpu")
        assert np.all(np.isfinite(u_dmk))
        assert _rel_linf(u_dmk, u_ex) < (2e-2 if q_ord == 3 else 2e-3)

    # 4. OMG: max_leaf_nodes at n_nodes - 1, n_nodes, n_nodes + 1
    ico = make_icosphere_tri_mesh(subdivisions=1, quad_order=2)
    kspec = MultigridKernelSpec(family="laplace", dim=3, param=0.0)
    op = TriangularSurfaceBIEOperator(
        ico, kspec, alpha=-0.5, beta=1.0, n_duffy_gl=4, near_subdiv_gl=3
    )
    rhs = eval_multigrid_sl_kernel(
        ico.nodes, np.array([[3.5, -2.5, 2.5]]), kspec
    )[:, 0]
    n_tot = ico.n_nodes
    for cap in (n_tot - 1, n_tot, n_tot + 1):
        mg = op.build_multigrid(
            OctreeMultigridConfig(
                poly_degree=2,
                max_leaf_nodes=cap,
                max_bottom_dofs=max(128, cap),
                min_coarse_levels=1,
            )
        )
        res = solve_bie_gmres_mg(op.matvec, rhs, preconditioner=mg, tol=1e-7)
        assert res.converged and np.all(np.isfinite(res.solution))
