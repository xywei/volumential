# SPDX-License-Identifier: MIT
"""End-to-end tests for Wave-9c boxtree-free native FMM driver."""

from __future__ import annotations

import ast
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import boxtree.fmm
import boxtree.translation_classes
import boxtree.traversal
import pyopencl as cl
import pyopencl.array as cla
import sumpy.expansion as se
import sumpy.expansion.local as sel
import sumpy.expansion.multipole as sem
import sumpy.kernel as sk
from sumpy.array_context import PyOpenCLArrayContext
from sumpy.fmm import (
    SumpyExpansionWrangler,
    SumpyTreeIndependentDataForWrangler,
)

from volumential._runtime.traversal import (
    build_traversal_plan,
    build_uniform_tree_geometry,
)
from volumential.fmm import (
    FMMLibPDEConformingEngine,
    FPNDFMMLibExpansionWrangler,
    FPNDSumpyExpansionWrangler,
    NativeFMMPlan,
    NativeTraversalAdapter,
    PDEConformingBoxcodeEngine,
    PDEConformingConfig,
    build_native_fmm_plan,
    build_native_traversal,
    drive_native_fmm,
    drive_volume_fmm,
    make_volume_fmm_wrangler,
)
from volumential.mesh.meshgen import MeshGen2D, MeshGen3D, build_geometry_info
from volumential.mesh.tree import build_particle_tree_from_box_tree
from volumential.tables.cache import NearFieldInteractionTableManager
from volumential.tables.table import DuffyBuildConfig


_REPO_ROOT = Path(__file__).resolve().parent.parent
_NATIVE_DRIVER_PATH = _REPO_ROOT / "volumential" / "fmm" / "native_driver.py"


@lru_cache(maxsize=1)
def _cl_ctx_queue() -> tuple[cl.Context, cl.CommandQueue]:
    """Create a cached non-interactive OpenCL context and command queue."""
    ctx = cl.create_some_context(interactive=False)
    return ctx, cl.CommandQueue(ctx)


def _rel_l2(actual: np.ndarray, ref: np.ndarray) -> float:
    """Return relative L2 error ``||actual - ref||_2 / max(||ref||_2, 1e-30)``."""
    a = np.asarray(actual)
    r = np.asarray(ref)
    denom = max(float(np.linalg.norm(r)), 1e-30)
    return float(np.linalg.norm(a - r) / denom)


def _smooth_density(
    dim: int, pts: np.ndarray, *, complex_val: bool = False
) -> np.ndarray:
    """Smooth interior Gaussian density for volume/particle FMM tests."""
    r2 = np.sum(pts * pts, axis=0)
    f = np.exp(-12.0 * r2) * (1.0 + 0.35 * pts[0] - 0.2 * pts[1])
    if complex_val:
        f = f + 1j * (0.25 * np.exp(-10.0 * r2) * np.cos(2.0 * pts[0]))
    return f


def _build_mesh(
    queue: cl.CommandQueue,
    *,
    dim: int,
    q: int,
    level: int,
    adaptive: bool,
) -> Any:
    """Build a uniform or 2:1-balanced adaptive box mesh."""
    mesh_cls = MeshGen2D if dim == 2 else MeshGen3D
    mesh = mesh_cls(q, level, a=-1.0, b=1.0, queue=queue)
    if adaptive:
        n_refine = 2 if dim == 2 else 1
        for _ in range(n_refine):
            ctrs = mesh.get_cell_centers()
            r = np.linalg.norm(ctrs, axis=1)
            mesh.update_mesh(
                -r, top_fraction_of_cells=0.25, bottom_fraction_of_cells=0.0
            )
    return mesh


def _build_table(
    queue: cl.CommandQueue,
    tmp_path: Path,
    *,
    dim: int,
    q: int,
    knl_name: str,
    helmholtz_k: float | None = None,
    nlevels: int = 5,
) -> Any:
    """Build a fast near-field interaction table for Laplace or Helmholtz."""
    is_helm = knl_name == "Helmholtz"
    tm = NearFieldInteractionTableManager(
        str(tmp_path / f"nft_w9c_{dim}d_q{q}_{knl_name}.sqlite"),
        root_extent=2.0,
        dtype=np.complex128 if is_helm else np.float64,
        queue=queue,
    )
    cfg = DuffyBuildConfig(
        radial_rule="tanh-sinh-fast",
        regular_quad_order=12 if dim == 2 else 6,
        radial_quad_order=25 if dim == 2 else 12,
    )
    if is_helm:
        assert helmholtz_k is not None
        base = sk.HelmholtzKernel(dim)
        return [
            tm.get_table(
                dim,
                "Helmholtz",
                q_order=q,
                source_box_level=lv,
                queue=queue,
                sumpy_knl=base,
                build_config=cfg,
                k=helmholtz_k,
            )[0]
            for lv in range(nlevels)
        ]
    tbl, _ = tm.get_table(dim, knl_name, q_order=q, queue=queue, build_config=cfg)
    return tbl


def _make_sumpy_point_wrangler(
    queue: cl.CommandQueue,
    traversal: Any,
    knl: Any,
    *,
    order: int,
    dtype: Any,
    kernel_extra_kwargs: dict[str, Any] | None = None,
    translation_classes_data: Any = None,
) -> SumpyExpansionWrangler:
    """Build a standard point-to-point ``sumpy.fmm.SumpyExpansionWrangler``."""
    actx = PyOpenCLArrayContext(queue)
    ef = se.DefaultExpansionFactory()
    mp_cls = ef.get_multipole_expansion_class(knl)
    loc_cls = ef.get_local_expansion_class(knl)
    tree_indep = SumpyTreeIndependentDataForWrangler(
        actx,
        lambda o, use_rscale=True: mp_cls(knl, o, use_rscale=use_rscale),
        lambda o, use_rscale=True: loc_cls(knl, o, use_rscale=use_rscale),
        [knl],
        exclude_self=True,
    )
    self_extra = {
        "target_to_source": actx.from_numpy(
            np.arange(int(traversal.tree.ntargets), dtype=np.int32)
        )
    }
    return SumpyExpansionWrangler(
        tree_indep,
        traversal,
        dtype=dtype,
        fmm_level_to_order=lambda _k, _ka, _t, _lev: order,
        kernel_extra_kwargs=kernel_extra_kwargs or {},
        self_extra_kwargs=self_extra,
        translation_classes_data=translation_classes_data,
    )


# {{{ 1. Static decoupling & zero-boxtree-call monkeypatch proofs


def test_native_driver_zero_boxtree_and_loopy_imports() -> None:
    """``native_driver.py`` has zero imports of ``boxtree`` or raw ``loopy``."""
    src = _NATIVE_DRIVER_PATH.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(_NATIVE_DRIVER_PATH))
    forbidden = {"boxtree", "loopy"}
    violations: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root in forbidden:
                    violations.append(f"line {node.lineno}: import {alias.name}")
        elif isinstance(node, ast.ImportFrom) and node.module:
            root = node.module.split(".")[0]
            if root in forbidden:
                violations.append(
                    f"line {node.lineno}: from {node.module} import ..."
                )
    assert not violations, "Forbidden imports in native_driver.py:\n" + "\n".join(
        violations
    )


@pytest.mark.parametrize(
    "mode", ["implicit_morton", "dual_tree", "explicit_csr", "auto"]
)
@pytest.mark.parametrize("out_of_core", [False, True])
def test_monkeypatch_proves_boxtree_traversal_and_drive_fmm_never_called(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    mode: str,
    out_of_core: bool,
) -> None:
    """Prove boxtree traversal, drive_fmm, and TranslationClasses never run."""
    _, queue = _cl_ctx_queue()
    dim, q, level = 2, 3, 3
    mesh = _build_mesh(queue, dim=dim, q=q, level=level, adaptive=True)
    q_pts_h = mesh.get_q_points()
    q_w_h = mesh.get_q_weights()
    actx = PyOpenCLArrayContext(queue)

    # Build ONLY the particle tree (NO boxtree.traversal!).
    tree = build_particle_tree_from_box_tree(actx, mesh.boxtree, q_pts_h)
    tbl = _build_table(queue, tmp_path, dim=dim, q=q, knl_name="Laplace")

    def _forbid(*_args: Any, **_kwargs: Any) -> Any:
        pytest.fail(
            "boxtree.traversal / drive_fmm MUST NOT be called in native mode!"
        )

    monkeypatch.setattr(boxtree.traversal.FMMTraversalBuilder, "__call__", _forbid)
    monkeypatch.setattr(boxtree.fmm, "drive_fmm", _forbid)
    monkeypatch.setattr(
        boxtree.translation_classes.TranslationClassesBuilder, "__call__", _forbid
    )

    knl = sk.LaplaceKernel(dim)
    plan = build_native_fmm_plan(
        tree,
        traversal_mode=mode,  # type: ignore[arg-type]
        queue=queue,
        out_of_core=out_of_core,
    )
    wrangler = make_volume_fmm_wrangler(
        queue,
        plan,
        knl,
        tbl,
        quad_order=q,
        fmm_order=8,
        pde_conforming=PDEConformingConfig(traversal_mode=mode),  # type: ignore[arg-type]
        traversal_mode=mode,  # type: ignore[arg-type]
    )
    assert isinstance(wrangler.traversal, NativeTraversalAdapter)
    assert isinstance(wrangler._pde_conforming_engine, PDEConformingBoxcodeEngine)

    pts_np = q_pts_h.T
    f_np = _smooth_density(dim, pts_np)
    f_dev = cla.to_device(queue, np.ascontiguousarray(f_np, dtype=np.float64))
    w_dev = cla.to_device(
        queue, np.ascontiguousarray(f_np * q_w_h, dtype=np.float64)
    )

    mem_stats: dict[str, Any] = {}
    pot = drive_native_fmm(
        plan,
        wrangler,
        w_dev,
        f_dev,
        traversal_mode=mode,  # type: ignore[arg-type]
        out_of_core=out_of_core,
        memory_stats=mem_stats,
    )
    pot_np = pot[0].get(queue) if isinstance(pot, np.ndarray) else pot.get(queue)
    assert np.all(np.isfinite(pot_np))
    assert float(np.linalg.norm(pot_np)) > 0.0
    if mode in ("implicit_morton", "dual_tree"):
        assert mem_stats["materialized_csr_bytes"] == 0
    if out_of_core:
        assert mem_stats["out_of_core"] is True
        assert mem_stats["ooc_stats"] is not None
        assert mem_stats["ooc_stats"].n_chunks >= 2


# }}}


# {{{ 2. End-to-end potential parity vs boxtree.fmm.drive_fmm (Point-to-Point Sumpy)


@pytest.mark.parametrize("dim", [2, 3])
@pytest.mark.parametrize("adaptive", [False, True])
@pytest.mark.parametrize("kernel_kind", ["laplace", "helmholtz"])
@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_point_fmm_parity_vs_boxtree_drive_fmm(
    dim: int,
    adaptive: bool,
    kernel_kind: str,
    precision: str,
) -> None:
    """Parity vs ``boxtree.fmm.drive_fmm`` across 2D/3D, Laplace/Helmholtz."""
    ctx, queue = _cl_ctx_queue()
    q = 2
    level = 3 if dim == 2 else 2
    mesh = _build_mesh(queue, dim=dim, q=q, level=level, adaptive=adaptive)
    q_pts, q_w, tree, bt_trav = build_geometry_info(
        ctx, queue, dim, q, mesh, a=-1.0, b=1.0
    )
    pts_np = np.stack([q_pts[d].get(queue) for d in range(dim)], axis=0)
    w_np = q_w.get(queue)

    is_helm = kernel_kind == "helmholtz"
    if precision == "fp64":
        dtype = np.complex128 if is_helm else np.float64
        tol = 1e-12
    else:
        dtype = np.complex64 if is_helm else np.float32
        tol = 1e-5

    knl = sk.HelmholtzKernel(dim) if is_helm else sk.LaplaceKernel(dim)
    kkw = {"k": 1.5} if is_helm else {}
    f_np = _smooth_density(dim, pts_np, complex_val=is_helm)
    weights_np = np.ascontiguousarray(f_np * w_np, dtype=dtype)
    weights_dev = cla.to_device(queue, weights_np)

    # Reference via upstream boxtree.fmm.drive_fmm!
    actx = PyOpenCLArrayContext(queue)
    bt_wrangler = _make_sumpy_point_wrangler(
        queue,
        bt_trav,
        knl,
        order=6 if dim == 3 else 8,
        dtype=dtype,
        kernel_extra_kwargs=kkw,
    )
    ref_raw = boxtree.fmm.drive_fmm(actx, bt_wrangler, [weights_dev])
    ref_np = (
        ref_raw[0].get(queue)
        if isinstance(ref_raw, (list, tuple, np.ndarray))
        else ref_raw.get(queue)
    )

    # Check ALL 4 native modes + out_of_core=True!
    modes_and_ooc: list[tuple[str, bool]] = [
        ("implicit_morton", False),
        ("dual_tree", False),
        ("explicit_csr", False),
        ("auto", False),
        ("implicit_morton", True),
    ]
    for mode, ooc in modes_and_ooc:
        plan = build_native_fmm_plan(
            tree,
            traversal_mode=mode,  # type: ignore[arg-type]
            queue=queue,
            out_of_core=ooc,
            m2l_chunk_boxes=8,  # force multi-chunk streaming M2L too!
        )
        nt_wrangler = _make_sumpy_point_wrangler(
            queue,
            plan.traversal,
            knl,
            order=6 if dim == 3 else 8,
            dtype=dtype,
            kernel_extra_kwargs=kkw,
            translation_classes_data=plan.build_translation_classes_data(
                queue=queue
            ),
        )
        out = drive_native_fmm(
            plan,
            nt_wrangler,
            weights_dev,
            traversal_mode=mode,  # type: ignore[arg-type]
            out_of_core=ooc,
        )
        out_np = (
            out[0].get(queue)
            if isinstance(out, (list, tuple, np.ndarray))
            else out.get(queue)
        )
        err = _rel_l2(out_np, ref_np)
        assert err < tol, (
            f"Parity failed for dim={dim} adaptive={adaptive} {kernel_kind} "
            f"{precision} mode={mode} ooc={ooc}: rel_l2={err:.3e} >= {tol}"
        )


@pytest.mark.parametrize("kernel_kind", ["laplace", "helmholtz"])
@pytest.mark.parametrize(
    ("chunk_boxes", "work_bytes"), [(1 << 20, None), (1 << 20, 1), (8, None)]
)
def test_native_m2l_buffers_match_sumpy_fft(
    kernel_kind: str, chunk_boxes: int, work_bytes: int | None
) -> None:
    """Native M2L on a raw Sumpy wrangler agrees for whole levels and chunks.

    Sumpy decides whether real data go through real-to-complex FFTs; the
    driver allocates the work arrays, in each of its three paths.
    """
    ctx, queue = _cl_ctx_queue()
    dim, q = 2, 2
    mesh = _build_mesh(queue, dim=dim, q=q, level=4, adaptive=False)
    q_pts, q_w, tree, bt_trav = build_geometry_info(
        ctx, queue, dim, q, mesh, a=-1.0, b=1.0
    )
    is_helm = kernel_kind == "helmholtz"
    knl = sk.HelmholtzKernel(dim) if is_helm else sk.LaplaceKernel(dim)
    dtype = np.complex128 if is_helm else np.float64
    pts_np = np.stack([q_pts[d].get(queue) for d in range(dim)], axis=0)
    f_np = _smooth_density(dim, pts_np, complex_val=is_helm)
    weights = cla.to_device(
        queue, np.ascontiguousarray(f_np * q_w.get(queue), dtype=dtype)
    )
    kwargs: dict[str, Any] = {
        "order": 6,
        "dtype": dtype,
        "kernel_extra_kwargs": {"k": 1.5} if is_helm else {},
    }

    ref = boxtree.fmm.drive_fmm(
        PyOpenCLArrayContext(queue),
        _make_sumpy_point_wrangler(queue, bt_trav, knl, **kwargs),
        [weights],
    )
    plan = build_native_fmm_plan(
        tree,
        traversal_mode="implicit_morton",
        queue=queue,
        m2l_chunk_boxes=chunk_boxes,
    )
    wrangler: Any = _make_sumpy_point_wrangler(
        queue,
        plan.traversal,
        knl,
        translation_classes_data=plan.build_translation_classes_data(queue=queue),
        **kwargs,
    )
    if work_bytes is not None:
        wrangler._resolve_m2l_max_work_bytes = lambda: work_bytes
    out = drive_native_fmm(
        plan, wrangler, weights, traversal_mode="implicit_morton"
    )
    assert _rel_l2(out[0].get(queue), ref[0].get(queue)) < 1e-12


# }}}


# {{{ 3. Volume FMM parity (PDE-conforming + plain tables + drive_volume_fmm)


@pytest.mark.parametrize("dim", [2, 3])
@pytest.mark.parametrize("adaptive", [False, True])
@pytest.mark.parametrize("pde_conf", [True, False])
def test_volume_fmm_laplace_parity_all_modes_and_ooc(
    tmp_path: Path,
    dim: int,
    adaptive: bool,
    pde_conf: bool,
) -> None:
    """Volume FMM parity (FP64 < 1e-12) across 2D/3D, PDE-conforming & plain."""
    ctx, queue = _cl_ctx_queue()
    q = 3 if dim == 2 else 4 if pde_conf else 3
    level = 3 if dim == 2 else 2
    mesh = _build_mesh(queue, dim=dim, q=q, level=level, adaptive=adaptive)
    q_pts, q_w, tree, bt_trav = build_geometry_info(
        ctx, queue, dim, q, mesh, a=-1.0, b=1.0
    )
    pts_np = np.stack([q_pts[d].get(queue) for d in range(dim)], axis=0)
    w_np = q_w.get(queue)
    tbl = _build_table(queue, tmp_path, dim=dim, q=q, knl_name="Laplace")
    knl = sk.LaplaceKernel(dim)
    order = 8 if dim == 2 else 6

    f_np = _smooth_density(dim, pts_np)
    f_dev = cla.to_device(queue, np.ascontiguousarray(f_np, dtype=np.float64))
    w_dev = cla.to_device(queue, np.ascontiguousarray(f_np * w_np, dtype=np.float64))

    bt_wrangler = make_volume_fmm_wrangler(
        queue,
        bt_trav,
        knl,
        tbl,
        quad_order=q,
        fmm_order=order,
        pde_conforming=pde_conf,
        traversal_mode="boxtree",
    )
    ref_pot = drive_volume_fmm(bt_trav, bt_wrangler, w_dev, f_dev)
    ref_np = (
        ref_pot[0].get(queue)
        if isinstance(ref_pot, np.ndarray)
        else ref_pot.get(queue)
    )

    for mode, ooc in (
        ("implicit_morton", False),
        ("dual_tree", False),
        ("explicit_csr", False),
        ("auto", False),
        ("implicit_morton", True),
    ):
        pde_arg: Any = (
            PDEConformingConfig(traversal_mode=mode)  # type: ignore[arg-type]
            if pde_conf
            else False
        )
        nt_wrangler = make_volume_fmm_wrangler(
            queue,
            tree,
            knl,
            tbl,
            quad_order=q,
            fmm_order=order,
            pde_conforming=pde_arg,
            traversal_mode=mode,  # type: ignore[arg-type]
        )
        assert isinstance(nt_wrangler, FPNDSumpyExpansionWrangler)
        assert isinstance(nt_wrangler.traversal, NativeTraversalAdapter)
        mem_stats: dict[str, Any] = {}
        pot = drive_volume_fmm(
            nt_wrangler.traversal,
            nt_wrangler,
            w_dev,
            f_dev,
            traversal_mode=mode,  # type: ignore[arg-type]
            out_of_core=ooc,
            memory_stats=mem_stats,
        )
        pot_np = pot[0].get(queue) if isinstance(pot, np.ndarray) else pot.get(queue)
        err = _rel_l2(pot_np, ref_np)
        assert err < 1e-12, (
            f"Volume FMM Laplace parity failed: dim={dim} adaptive={adaptive} "
            f"pde={pde_conf} mode={mode} ooc={ooc}: rel_l2={err:.3e}"
        )
        if mode in ("implicit_morton", "dual_tree"):
            assert mem_stats["materialized_csr_bytes"] == 0


def test_volume_fmm_helmholtz_and_fp32_parity(tmp_path: Path) -> None:
    """Volume FMM parity for 2D adaptive Helmholtz FP64 and 2D Laplace FP32."""
    ctx, queue = _cl_ctx_queue()
    dim, q, level = 2, 3, 3
    mesh = _build_mesh(queue, dim=dim, q=q, level=level, adaptive=True)
    q_pts, q_w, tree, bt_trav = build_geometry_info(
        ctx, queue, dim, q, mesh, a=-1.0, b=1.0
    )
    pts_np = np.stack([q_pts[d].get(queue) for d in range(dim)], axis=0)
    w_np = q_w.get(queue)

    # --- 1) 2D Adaptive Helmholtz (complex128, FP64 < 1e-12) ---
    k_val = 2.0
    helm_knl = sk.HelmholtzKernel(dim)
    helm_tbl = _build_table(
        queue,
        tmp_path,
        dim=dim,
        q=q,
        knl_name="Helmholtz",
        helmholtz_k=k_val,
        nlevels=int(tree.nlevels),
    )
    f_c = _smooth_density(dim, pts_np, complex_val=True).astype(np.complex128)
    f_c_dev = cla.to_device(queue, f_c)
    w_c_dev = cla.to_device(queue, (f_c * w_np).astype(np.complex128))

    bt_helm = make_volume_fmm_wrangler(
        queue,
        bt_trav,
        helm_knl,
        helm_tbl,
        quad_order=q,
        fmm_order=8,
        kernel_extra_kwargs={"k": k_val},
        pde_conforming=True,
    )
    ref_helm = drive_volume_fmm(bt_trav, bt_helm, w_c_dev, f_c_dev)[0].get(queue)

    for mode, ooc in (
        ("implicit_morton", False),
        ("dual_tree", False),
        ("auto", True),
    ):
        nt_helm = make_volume_fmm_wrangler(
            queue,
            tree,
            helm_knl,
            helm_tbl,
            quad_order=q,
            fmm_order=8,
            kernel_extra_kwargs={"k": k_val},
            pde_conforming=PDEConformingConfig(traversal_mode=mode),  # type: ignore[arg-type]
            traversal_mode=mode,  # type: ignore[arg-type]
        )
        pot_helm = drive_native_fmm(
            nt_helm.traversal,
            nt_helm,
            w_c_dev,
            f_c_dev,
            traversal_mode=mode,  # type: ignore[arg-type]
            out_of_core=ooc,
        )[0].get(queue)
        assert _rel_l2(pot_helm, ref_helm) < 1e-12

    # --- 2) 2D Adaptive Laplace FP32 (< 1e-5 vs FP64 reference) ---
    lap_knl = sk.LaplaceKernel(dim)
    lap_tbl = _build_table(queue, tmp_path, dim=dim, q=q, knl_name="Laplace")
    f_r = _smooth_density(dim, pts_np).astype(np.float64)
    f64_dev = cla.to_device(queue, f_r)
    w64_dev = cla.to_device(queue, f_r * w_np)
    bt_lap64 = make_volume_fmm_wrangler(
        queue,
        bt_trav,
        lap_knl,
        lap_tbl,
        quad_order=q,
        fmm_order=8,
        pde_conforming=True,
    )
    ref_lap64 = drive_volume_fmm(bt_trav, bt_lap64, w64_dev, f64_dev)[0].get(queue)

    f32_dev = cla.to_device(queue, f_r.astype(np.float32))
    w32_dev = cla.to_device(queue, (f_r * w_np).astype(np.float32))
    for mode, ooc in (
        ("implicit_morton", False),
        ("explicit_csr", False),
        ("auto", True),
    ):
        nt_lap32 = make_volume_fmm_wrangler(
            queue,
            tree,
            lap_knl,
            lap_tbl,
            quad_order=q,
            fmm_order=8,
            dtype=np.float32,
            pde_conforming=PDEConformingConfig(
                precision="fp32", traversal_mode=mode
            ),  # type: ignore[arg-type]
            traversal_mode=mode,  # type: ignore[arg-type]
        )
        pot32 = drive_native_fmm(
            nt_lap32.traversal,
            nt_lap32,
            w32_dev,
            f32_dev,
            traversal_mode=mode,  # type: ignore[arg-type]
            out_of_core=ooc,
        )[0].get(queue)
        assert _rel_l2(pot32.astype(np.float64), ref_lap64) < 1e-5


# }}}


# {{{ 4. FMMLib + FMMLibPDEConformingEngine parity


def test_fmmlib_pde_conforming_native_driver_parity(tmp_path: Path) -> None:
    """Verify FMMLib + ``FMMLibPDEConformingEngine`` via ``drive_native_fmm``."""
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "_test_fmmlib_pde_mod",
        _REPO_ROOT / "test" / "test_fmmlib_pde_conforming.py",
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    analytic_tree_indep_cls = mod._AnalyticFMMLibTreeIndep

    ctx, queue = _cl_ctx_queue()
    dim, q, level = 2, 3, 3
    mesh = _build_mesh(queue, dim=dim, q=q, level=level, adaptive=True)
    q_pts, q_w, tree, bt_trav = build_geometry_info(
        ctx, queue, dim, q, mesh, a=-1.0, b=1.0
    )
    pts_np = np.stack([q_pts[d].get(queue) for d in range(dim)], axis=0)
    w_np = q_w.get(queue)
    tbl = _build_table(queue, tmp_path, dim=dim, q=q, knl_name="Laplace")
    knl = sk.LaplaceKernel(dim)

    tree_indep = analytic_tree_indep_cls(
        ctx,
        lambda o: sem.VolumeTaylorMultipoleExpansion(knl, o),
        lambda o: sel.VolumeTaylorLocalExpansion(knl, o),
        [knl],
    )
    f_np = _smooth_density(dim, pts_np).astype(np.float64)
    w_arr = np.ascontiguousarray(f_np * w_np, dtype=np.float64)

    bt_wrangler = FPNDFMMLibExpansionWrangler(
        tree_indep=tree_indep,
        queue=queue,
        tree=tree,
        traversal=bt_trav,
        near_field_table=tbl,
        dtype=np.float64,
        fmm_level_to_order=lambda _k, _ka, _t, _lev: 8,
        quad_order=q,
        pde_conforming=True,
    )
    ref_pot = np.asarray(drive_volume_fmm(bt_trav, bt_wrangler, w_arr, f_np))

    for mode, ooc in (
        ("implicit_morton", False),
        ("dual_tree", False),
        ("explicit_csr", False),
        ("implicit_morton", True),
    ):
        adapter_host = build_native_traversal(
            tree,
            traversal_mode=mode,
            queue=queue,  # type: ignore[arg-type]
        ).get(queue)
        nt_wrangler = FPNDFMMLibExpansionWrangler(
            tree_indep=tree_indep,
            queue=queue,
            tree=tree,
            traversal=adapter_host,
            near_field_table=tbl,
            dtype=np.float64,
            fmm_level_to_order=lambda _k, _ka, _t, _lev: 8,
            quad_order=q,
            pde_conforming=PDEConformingConfig(traversal_mode=mode),  # type: ignore[arg-type]
        )
        assert isinstance(
            nt_wrangler._pde_conforming_engine, FMMLibPDEConformingEngine
        )
        pot = np.asarray(
            drive_native_fmm(
                adapter_host,
                nt_wrangler,
                w_arr,
                f_np,
                traversal_mode=mode,  # type: ignore[arg-type]
                out_of_core=ooc,
            )
        )
        err = _rel_l2(pot, ref_pot)
        assert err < 1e-12, (
            f"FMMLib native parity failed mode={mode} ooc={ooc}: {err:.3e}"
        )


# }}}


# {{{ 5. Interaction-list VRAM accounting test


def test_interaction_list_vram_accounting_reduction() -> None:
    """Prove implicit_morton & dual_tree cut interaction-list VRAM vs CSR."""
    # 3D uniform L4: 4,681 boxes, 4,096 leaves -> explicit List 1+2 CSR is large!
    geom3 = build_uniform_tree_geometry(3, n_levels=5)
    plan_exp = build_traversal_plan(geom3, mode="explicit_csr")
    plan_imp = build_traversal_plan(geom3, mode="implicit_morton")
    plan_dtt = build_traversal_plan(geom3, mode="dual_tree")

    class _DummyTree:
        """Minimal duck-typed tree wrapper for VRAM accounting verification."""

        def __init__(self, g: Any) -> None:
            self.nboxes = g.n_boxes
            self.nlevels = g.n_levels
            self.dimensions = g.dim
            self.sources_are_targets = True
            self.nsources = g.n_leaves
            self.ntargets = g.n_leaves

    dummy_tree = _DummyTree(geom3)
    ad_exp = NativeTraversalAdapter(dummy_tree, plan_exp, queue=None)
    ad_imp = NativeTraversalAdapter(dummy_tree, plan_imp, queue=None)
    ad_dtt = NativeTraversalAdapter(dummy_tree, plan_dtt, queue=None)

    exp_bytes = ad_exp.resident_interaction_list_bytes
    imp_bytes = ad_imp.resident_interaction_list_bytes
    dtt_bytes = ad_dtt.resident_interaction_list_bytes

    assert ad_imp.materialized_csr_bytes == 0
    assert ad_dtt.materialized_csr_bytes == 0
    assert exp_bytes > 0
    # In 3D L4, explicit CSR (~2.4 MB) vs Morton hash (~196 KB) -> >10x reduction!
    assert exp_bytes / max(1, imp_bytes) > 8.0, (
        f"Expected >8x VRAM reduction for implicit_morton vs explicit_csr, "
        f"got exp={exp_bytes} B vs imp={imp_bytes} B"
    )
    assert exp_bytes / max(1, dtt_bytes) > 8.0, (
        f"Expected >8x VRAM reduction for dual_tree vs explicit_csr, "
        f"got exp={exp_bytes} B vs dtt={dtt_bytes} B"
    )

    # Also verify NativeFMMPlan.memory_report exposes the exact same reduction.
    plan_obj = NativeFMMPlan(
        traversal=ad_imp,
        traversal_plan=plan_imp,
        geometry=geom3,
    )
    rep = plan_obj.memory_report
    assert rep.resolved_mode == "implicit_morton"
    assert rep.materialized_csr_bytes == 0
    assert rep.vram_reduction_vs_explicit > 8.0


def test_traversal_mode_validation() -> None:
    """Invalid ``traversal_mode`` strings fail fast with ``ValueError``."""
    with pytest.raises(ValueError, match="unknown traversal_mode"):
        PDEConformingConfig(traversal_mode="not_a_mode")  # type: ignore[arg-type]

    geom = build_uniform_tree_geometry(2, n_levels=3)
    plan = build_traversal_plan(geom, mode="implicit_morton")
    with pytest.raises(ValueError, match="unknown traversal_mode"):
        build_native_fmm_plan(plan, traversal_mode="boxtree")  # type: ignore[arg-type]


def test_list1_plan_cache_immune_to_cl_mem_aba_reuse(tmp_path: Path) -> None:
    """Identical ``cl_mem`` pointers across transient chunks must not collide.

    Deterministic regression test for out-of-core List 1 ``plan_cache`` ABA:
    when chunk 0's transient ``target_boxes`` / CSR device arrays are freed and
    chunk 1 recycles the exact same ``cl_mem`` buffer handles with identical
    shapes, chunk 1 must rebuild its plan rather than reusing chunk 0's plan.
    """
    import gc

    ctx, queue = _cl_ctx_queue()
    dim, q, level = 2, 3, 2
    mesh = _build_mesh(queue, dim=dim, q=q, level=level, adaptive=False)
    q_pts, _q_w, _tree, bt_trav = build_geometry_info(
        ctx, queue, dim, q, mesh, a=-1.0, b=1.0
    )
    pts_np = np.stack([q_pts[d].get(queue) for d in range(dim)], axis=0)
    tbl = _build_table(queue, tmp_path, dim=dim, q=q, knl_name="Laplace")
    knl = sk.LaplaceKernel(dim)
    f_np = _smooth_density(dim, pts_np)
    f_dev = cla.to_device(queue, np.ascontiguousarray(f_np, dtype=np.float64))

    wrangler = make_volume_fmm_wrangler(
        queue,
        bt_trav,
        knl,
        tbl,
        quad_order=q,
        fmm_order=6,
        pde_conforming=False,
        traversal_mode="boxtree",
    )
    ref_pot, _ = wrangler.eval_direct(
        bt_trav.target_boxes,
        bt_trav.neighbor_source_boxes_starts,
        bt_trav.neighbor_source_boxes_lists,
        f_dev,
    )
    ref_np = ref_pot[0].get(queue)

    all_t = bt_trav.target_boxes.get(queue)
    all_st = bt_trav.neighbor_source_boxes_starts.get(queue)
    all_ls = bt_trav.neighbor_source_boxes_lists.get(queue)
    mid = all_t.size // 2
    chunks = []
    for sl in (slice(0, mid), slice(mid, all_t.size)):
        tb_h = np.ascontiguousarray(all_t[sl], dtype=np.int32)
        st_sub = all_st[sl.start : sl.stop + 1]
        ls_h = np.ascontiguousarray(all_ls[st_sub[0] : st_sub[-1]], dtype=np.int32)
        st_h = np.ascontiguousarray(st_sub - st_sub[0], dtype=np.int32)
        chunks.append((tb_h, st_h, ls_h))

    assert chunks[0][0].shape == chunks[1][0].shape
    assert chunks[0][1].shape == chunks[1][1].shape
    assert chunks[0][2].shape == chunks[1][2].shape

    # Pre-allocate shared cl.Buffers so chunk 0 and chunk 1 produce identical
    # _array_layout_cache_token int_ptr tuples once chunk 0's Arrays are freed.
    tb_buf = cl.Buffer(ctx, cl.mem_flags.READ_WRITE, size=chunks[0][0].nbytes)
    st_buf = cl.Buffer(ctx, cl.mem_flags.READ_WRITE, size=chunks[0][1].nbytes)
    ls_buf = cl.Buffer(ctx, cl.mem_flags.READ_WRITE, size=chunks[0][2].nbytes)

    combined = np.zeros_like(ref_np)
    for tb_h, st_h, ls_h in chunks:
        cl.enqueue_copy(queue, tb_buf, tb_h, is_blocking=True)
        cl.enqueue_copy(queue, st_buf, st_h, is_blocking=True)
        cl.enqueue_copy(queue, ls_buf, ls_h, is_blocking=True)
        tb_dev = cla.Array(queue, tb_h.shape, tb_h.dtype, data=tb_buf)
        st_dev = cla.Array(queue, st_h.shape, st_h.dtype, data=st_buf)
        ls_dev = cla.Array(queue, ls_h.shape, ls_h.dtype, data=ls_buf)
        chunk_pot, _ = wrangler.eval_direct(tb_dev, st_dev, ls_dev, f_dev)
        combined += chunk_pot[0].get(queue)
        del tb_dev, st_dev, ls_dev
        gc.collect()

    err = _rel_l2(combined, ref_np)
    assert err < 1e-13, f"List 1 plan_cache ABA reuse mismatch: rel_l2={err:.3e}"
    for payload in wrangler._nearfield_device_payload_cache.values():
        plans = payload.get("list1_loopy_plans")
        if plans is not None:
            # Only the live traversal plan (if still alive) may remain; dead
            # chunk plans must have been evicted immediately on GC.
            assert len(plans) <= 1


def test_native_fmm_ooc_reuses_driver_across_mutated_densities(
    tmp_path: Path,
) -> None:
    """``drive_native_fmm(out_of_core=True)`` reuses OOC driver with zero ABA."""
    ctx, queue = _cl_ctx_queue()
    dim, q, level = 2, 3, 3
    mesh = _build_mesh(queue, dim=dim, q=q, level=level, adaptive=False)
    q_pts, q_w, tree, _ = build_geometry_info(
        ctx, queue, dim, q, mesh, a=-1.0, b=1.0
    )
    pts_np = np.stack([q_pts[d].get(queue) for d in range(dim)], axis=0)
    w_np = q_w.get(queue)
    tbl = _build_table(queue, tmp_path, dim=dim, q=q, knl_name="Laplace")
    knl = sk.LaplaceKernel(dim)

    f1_np = _smooth_density(dim, pts_np)
    f2_np = np.ascontiguousarray(
        f1_np * (-1.7) + 0.35 * np.exp(-8.0 * np.sum((pts_np - 0.15) ** 2, axis=0)),
        dtype=np.float64,
    )
    f1_dev = cla.to_device(queue, np.ascontiguousarray(f1_np, dtype=np.float64))
    w1_dev = cla.to_device(
        queue, np.ascontiguousarray(f1_np * w_np, dtype=np.float64)
    )
    f2_dev = cla.to_device(queue, np.ascontiguousarray(f2_np, dtype=np.float64))
    w2_dev = cla.to_device(
        queue, np.ascontiguousarray(f2_np * w_np, dtype=np.float64)
    )

    plan_res = build_native_fmm_plan(
        tree, traversal_mode="implicit_morton", queue=queue, out_of_core=False
    )
    w_res = make_volume_fmm_wrangler(
        queue,
        plan_res,
        knl,
        tbl,
        quad_order=q,
        fmm_order=8,
        pde_conforming=False,
        traversal_mode="implicit_morton",
    )
    ref1 = drive_native_fmm(
        plan_res, w_res, w1_dev, f1_dev, traversal_mode="implicit_morton"
    )[0].get(queue)
    ref2 = drive_native_fmm(
        plan_res, w_res, w2_dev, f2_dev, traversal_mode="implicit_morton"
    )[0].get(queue)

    plan_ooc = build_native_fmm_plan(
        tree, traversal_mode="implicit_morton", queue=queue, out_of_core=True
    )
    w_ooc = make_volume_fmm_wrangler(
        queue,
        plan_ooc,
        knl,
        tbl,
        quad_order=q,
        fmm_order=8,
        pde_conforming=False,
        traversal_mode="implicit_morton",
    )
    mem1: dict[str, Any] = {}
    out1 = drive_native_fmm(
        plan_ooc,
        w_ooc,
        w1_dev,
        f1_dev,
        traversal_mode="implicit_morton",
        out_of_core=True,
        memory_stats=mem1,
    )[0].get(queue)
    assert len(plan_ooc._ooc_runtime_cache) == 1
    first_drv = next(iter(plan_ooc._ooc_runtime_cache.values()))[2]

    mem2: dict[str, Any] = {}
    out2 = drive_native_fmm(
        plan_ooc,
        w_ooc,
        w2_dev,
        f2_dev,
        traversal_mode="implicit_morton",
        out_of_core=True,
        memory_stats=mem2,
    )[0].get(queue)
    assert len(plan_ooc._ooc_runtime_cache) == 1
    second_drv = next(iter(plan_ooc._ooc_runtime_cache.values()))[2]
    assert second_drv is first_drv
    assert mem1["ooc_stats"].zero_outputs_used is False
    assert mem2["ooc_stats"].zero_outputs_used is False
    assert _rel_l2(out1, ref1) < 1e-12
    assert _rel_l2(out2, ref2) < 1e-12
