# SPDX-License-Identifier: MIT
"""QBX-equivalent reference baseline for validating local-ball layer evaluations."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from itertools import product
from typing import TYPE_CHECKING, Any, cast

import numpy as np
from loopty import Rows
from numpy.polynomial.legendre import leggauss

from volumential.fmm.unified_boxcode._local_ball_kernels import (
    compile_qbx_p2qbxl_c,
    compile_qbx_p2qbxl_mrhs_c,
)
from volumential.fmm.unified_boxcode.local_ball_layer.far_field import (
    SparseSurfaceFarFieldBridge,
)
from volumential.fmm.unified_boxcode.local_ball_layer.meshes import (
    CurvePanelMesh2D,
    LayerKernelKind,
    SurfacePanelMesh3D,
)
from volumential.fmm.unified_boxcode.local_ball_layer.quadrature import (
    _lagrange_matrix_1d,
)
from volumential.fmm.unified_boxcode.proxy_list1 import build_box_partition
from volumential.fmm.unified_boxcode.windows import (
    KernelKind,
    select_window_parameters,
)


if TYPE_CHECKING:
    import pyopencl as cl

@dataclass(frozen=True)
class QBXReferenceResult:
    """Measured wall-clock breakdown for the QBX-equivalent reference model.

    Clearly labeled as ``model_label = "qbx_equivalent_reference"``: measures
    real compiled AVX-512 wall-clock cost of ``stage-2-quad`` (:math:`4\\times`
    panel upsampling), ``P2QBXL + QBXL2P`` across List-1 at the QBX-constrained
    tree depth :math:`L_{\\mathrm{qbx}}`, and ``TaylorM2L`` far-field FMM.
    """

    model_label: str
    level_qbx: int
    level_qbx_max: int
    p_qbx: int
    stage2_factor: int
    n_stage2_sources: int
    timing_ms: dict[str, float]
    metrics: dict[str, Any]


def qbx_max_allowed_level(
    mesh: CurvePanelMesh2D | SurfacePanelMesh3D,
    *,
    clearance_factor: float = 1.5,
) -> int:
    """Return maximum uniform tree depth permitted by QBX ball clearance.

    Under standard GIGAQBX expansion-ball clearance (:math:`r_{\\mathrm{qbx}}
    = \\tfrac{1}{2} h_{\\mathrm{pan}}`), leaf box width satisfies
    :math:`h \\ge c_{\\mathrm{clear}} h_{\\mathrm{pan}}`.
    """
    pts = mesh.nodes
    span = float(np.max(pts.max(axis=0) - pts.min(axis=0)))
    width = max(span * 1.04, 1e-6)
    h_min = clearance_factor * mesh.max_panel_h
    lev = math.floor(math.log2(max(width / max(h_min, 1e-12), 1.0)))
    return max(0, lev)


def evaluate_qbx_equivalent_reference(
    queue: cl.CommandQueue,
    mesh: CurvePanelMesh2D | SurfacePanelMesh3D,
    density: np.ndarray,
    *,
    kernel_type: LayerKernelKind = "laplace",
    param: float = 0.0,
    tol: float = 1e-6,
    level: int | None = None,
    stage2_factor: int = 4,
    n_repeats: int = 3,
) -> QBXReferenceResult:
    """Measure AVX-512 wall-clock cost of a synthetic QBX cost model.

    Times three compiled phases on the exact same geometry, tolerance, and RHS
    count (labeled ``"qbx_synthetic_arithmetic_model"``):

    1. ``stage2_upsample_ms``: real panel-local Lagrange upsampling of source
       weights from :math:`N` stage-1 nodes to :math:`4N` stage-2 nodes.
    2. ``p2qbxl_list1_ms``: synthetic AVX-512 Loopty-C arithmetic and
       memory-bandwidth model matching the mode count (:math:`2(p_{\\mathrm{qbx}}+1)`
       in 2D, :math:`(p_{\\mathrm{qbx}}+1)^2` in 3D) and real stage-2 List-1 CSR
       traversal of ``P2QBXL + QBXL2P`` (10 in 2D / 8 in 3D at ``tol=1e-6``;
       14 in 2D / 12 in 3D at ``tol=1e-9``; 2 channels for complex Helmholtz;
       4 Laplace channels for 3D Stokeslet). Because Yukawa/Helmholtz QBX
       requires additional Bessel/Hankel recurrences, this serves as a
       lower-bound arithmetic cost model for non-Laplace kernels.
    3. ``far_field_fmm_ms``: real ``TaylorM2L`` far-field FMM on the occupied
       tree at the QBX-constrained depth :math:`L_{\\mathrm{qbx}}`.
    """
    dim = mesh.dim
    l_max = qbx_max_allowed_level(mesh)
    if l_max < 2:
        raise ValueError(
            f"Mesh {mesh.name!r} has qbx_max_allowed_level={l_max} < 2 and "
            "cannot satisfy QBX ball clearance at any multi-level FMM depth."
        )
    if level is None:
        eff_level = l_max
    else:
        eff_level = int(level)
        if eff_level < 2 or eff_level > l_max:
            raise ValueError(
                f"Requested QBX level {eff_level} violates clearance bounds "
                f"[2, {l_max}] for mesh {mesh.name!r}."
            )
    p_qbx = (
        (14 if dim == 2 else 12)
        if tol < 1e-7
        else (10 if dim == 2 else 8)
    )

    is_stokes = kernel_type == "stokeslet"
    is_cplx_k = kernel_type == "helmholtz"
    scalar_k: KernelKind = (
        "laplace" if is_stokes else cast(KernelKind, kernel_type)
    )
    eff_param = 0.0 if is_stokes else float(param)

    dens = np.asarray(density)
    if is_stokes:
        n_rhs = int(dens.shape[2]) if dens.ndim == 3 else 1
        n_channels = (dim + 1) * n_rhs
    else:
        n_rhs = int(dens.shape[1]) if dens.ndim == 2 else 1
        n_channels = (2 if is_cplx_k else 1) * n_rhs

    # Build stage-1 partition & stage-2 (4x upsampled) source cloud
    pts = mesh.nodes
    lo_raw = pts.min(axis=0)
    hi_raw = pts.max(axis=0)
    width = max(float(np.max(hi_raw - lo_raw)) * 1.04, 1e-6)
    origin = 0.5 * (lo_raw + hi_raw) - 0.5 * width
    pts_shifted = np.ascontiguousarray(pts - origin[None, :], dtype=np.float64)
    part_t = build_box_partition(
        pts_shifted,
        level=eff_level,
        domain_lo=np.zeros(dim, dtype=np.float64),
        domain_width=width,
    )

    # Off-surface QBX expansion centers c_i = x_i + r_qbx * n_i
    r_qbx = 0.5 * mesh.min_panel_h
    centers_s = (pts_shifted + r_qbx * mesh.normals)[part_t.order]
    disp_s = (-r_qbx * mesh.normals)[part_t.order]

    # Build stage-2 upsampling matrix (4x per panel: 4*q in 2D, (2q)x(2q) in 3D)
    n_p = mesh.n_panels
    if dim == 2:
        assert isinstance(mesh, CurvePanelMesh2D)
        q = mesh.quad_order
        q_s2 = stage2_factor * q
        gl1, _ = leggauss(q)
        gl2, _ = leggauss(q_s2)
        up_mat = _lagrange_matrix_1d(gl1, gl2)  # (4q, q)
        p_pts = pts_shifted.reshape(n_p, q, 2)
        s2_pts = np.einsum("ab,pbd->pad", up_mat, p_pts).reshape(-1, 2)
    else:
        assert isinstance(mesh, SurfacePanelMesh3D)
        q = mesh.quad_order
        f1d = round(math.sqrt(stage2_factor))
        q_s2_1d = f1d * q
        gl1, _ = leggauss(q)
        gl2, _ = leggauss(q_s2_1d)
        up_1d = _lagrange_matrix_1d(gl1, gl2)  # (2q, q)
        up_mat = np.kron(up_1d, up_1d)  # (4*q^2, q^2)
        p_pts = pts_shifted.reshape(n_p, q * q, 3)
        s2_pts = np.einsum("ab,pbd->pad", up_mat, p_pts).reshape(-1, 3)

    part_s2 = build_box_partition(
        s2_pts,
        level=eff_level,
        domain_lo=np.zeros(dim, dtype=np.float64),
        domain_width=width,
    )

    # Map each target chunk in part_t to neighbor source chunks in part_s2
    blk = 32
    cg_t = part_t.direct_chunks
    if cg_t.blk != blk:
        blk = cg_t.blk

    # Pack target centers & displacements into (n_t_chunks, blk)
    tc_axes = [
        np.full((cg_t.n_chunks, blk), -100.0 * width, dtype=np.float64)
        for _ in range(dim)
    ]
    td_axes = [
        np.zeros((cg_t.n_chunks, blk), dtype=np.float64) for _ in range(dim)
    ]
    c_idx_t = cg_t.pt_to_slot // blk
    l_idx_t = cg_t.pt_to_slot % blk
    for a in range(dim):
        tc_axes[a][c_idx_t, l_idx_t] = centers_s[:, a]
        td_axes[a][c_idx_t, l_idx_t] = disp_s[:, a]

    # Pack stage-2 sources into (n_s_chunks, blk) with matching blk
    n_s2 = len(s2_pts)
    n_sb = part_s2.n_boxes
    s_offs = part_s2.box_offsets
    s_counts = np.diff(s_offs)
    n_scb = np.where(s_counts > 0, (s_counts + blk - 1) // blk, 0).astype(np.int32)
    sb_cstart = np.zeros(n_sb + 1, dtype=np.int32)
    sb_cstart[1:] = np.cumsum(n_scb)
    n_s_chunks = int(sb_cstart[-1])
    s_axes = [
        np.full((n_s_chunks, blk), -100.0 * width, dtype=np.float64)
        for _ in range(dim)
    ]
    s_pt_to_slot = np.empty(n_s2, dtype=np.int32)
    for b in range(n_sb):
        p0, p1 = int(s_offs[b]), int(s_offs[b + 1])
        c0 = int(sb_cstart[b])
        for ci in range(int(n_scb[b])):
            cid = c0 + ci
            i0 = p0 + ci * blk
            i1 = min(p1, i0 + blk)
            ln = i1 - i0
            for a in range(dim):
                s_axes[a][cid, :ln] = part_s2.pts_sorted[i0:i1, a]
            s_pt_to_slot[i0:i1] = cid * blk + np.arange(ln, dtype=np.int32)

    # Build target-chunk -> List-1 stage-2 source-chunk CSR
    n_side = part_t.n_side
    strides = np.array([n_side ** (dim - 1 - a) for a in range(dim)], dtype=np.int64)
    s2_flat = part_s2.box_ijk.astype(np.int64) @ strides
    s2_lookup = {int(f): i for i, f in enumerate(s2_flat)}

    t_counts = np.diff(part_t.box_offsets)
    n_tcb = np.where(t_counts > 0, (t_counts + blk - 1) // blk, 0).astype(np.int32)
    tb_cstart = np.zeros(part_t.n_boxes + 1, dtype=np.int32)
    tb_cstart[1:] = np.cumsum(n_tcb)

    cnbr_list: list[np.ndarray] = []
    cnbr_cnt = np.empty(cg_t.n_chunks, dtype=np.int32)
    for tb in range(part_t.n_boxes):
        c0, c1 = int(tb_cstart[tb]), int(tb_cstart[tb + 1])
        if c0 == c1:
            continue
        t_ijk = part_t.box_ijk[tb].astype(np.int64)
        sc_parts: list[np.ndarray] = []
        for off in product((-1, 0, 1), repeat=dim):
            nb_ijk = t_ijk + np.array(off, dtype=np.int64)
            if np.any(nb_ijk < 0) or np.any(nb_ijk >= n_side):
                continue
            sb = s2_lookup.get(int(nb_ijk @ strides), -1)
            if sb >= 0 and sb_cstart[sb + 1] > sb_cstart[sb]:
                sc_parts.append(
                    np.arange(
                        int(sb_cstart[sb]), int(sb_cstart[sb + 1]), dtype=np.int32
                    )
                )
        cand = (
            np.concatenate(sc_parts) if sc_parts else np.empty(0, dtype=np.int32)
        )
        for tc in range(c0, c1):
            cnbr_list.append(cand)
            cnbr_cnt[tc] = len(cand)
    cnbr_offs = np.zeros(cg_t.n_chunks + 1, dtype=np.int32)
    cnbr_offs[1:] = np.cumsum(cnbr_cnt)
    cnbr_rows = Rows(
        np.ascontiguousarray(np.concatenate(cnbr_list), dtype=np.int32)
        if cnbr_list
        else np.empty(0, dtype=np.int32),
        offsets=cnbr_offs,
    )

    # Prepare stage-1 weight channels for timing
    n_p_nodes = mesh.quad_order if dim == 2 else mesh.quad_order * mesh.quad_order
    w_s1 = np.ones((mesh.n_nodes, n_channels), dtype=np.float64)
    w_s1_pan = np.ascontiguousarray(w_s1.reshape(n_p, n_p_nodes, n_channels))
    up_t = np.ascontiguousarray(up_mat.T, dtype=np.float64)

    # Build far-field bridge at level_qbx
    sel = select_window_parameters(
        dim, tol, kernel_type=scalar_k, param_h=abs(eff_param) * part_t.h
    )
    grad_pad = 2 if is_stokes else 0
    far_bridge = SparseSurfaceFarFieldBridge(
        queue,
        part_t,
        q_far=sel.q_far + grad_pad,
        tol=tol,
        kernel_type=scalar_k,
        param=eff_param,
    )

    # Compile QBX P2QBXL kernel (batched by up to 8 channels for register fit)
    mrhs_tile = min(n_channels, 8)
    if mrhs_tile == 1:
        fn_qbx = compile_qbx_p2qbxl_c(dim, p_qbx, blk, "float64")
    else:
        fn_qbx = compile_qbx_p2qbxl_mrhs_c(dim, p_qbx, mrhs_tile, blk, "float64")

    # Warmup + timed repeats
    up_times: list[float] = []
    l1_times: list[float] = []
    far_times: list[float] = []

    c_idx_s = s_pt_to_slot // blk
    l_idx_s = s_pt_to_slot % blk
    eps_r2 = np.float64(1e-28)
    one = np.float64(1.0)
    zero = np.float64(0.0)

    # For far-field FMM: n_rhs for scalar, (dim+1)*n_rhs for Stokeslet
    w_far_cols = np.ascontiguousarray(
        np.ones(
            (mesh.n_nodes, (dim + 1) * n_rhs if is_stokes else n_rhs),
            dtype=np.float64,
        )[part_t.order]
    )

    for rep in range(n_repeats + 1):
        # 1. Stage-2 upsampling
        t0 = time.perf_counter()
        s2_w_list = np.einsum("ab,pbc->pac", up_mat, w_s1_pan).reshape(
            n_s2, n_channels
        )
        s2_w_sorted = s2_w_list[part_s2.order]
        t_up = (time.perf_counter() - t0) * 1e3

        # 2. P2QBXL + QBXL2P on List-1
        t1 = time.perf_counter()
        if mrhs_tile == 1:
            sw_2d = np.zeros((n_s_chunks, blk), dtype=np.float64)
            sw_2d[c_idx_s, l_idx_s] = s2_w_sorted[:, 0]
            pot_2d = np.empty((cg_t.n_chunks, blk), dtype=np.float64)
            if dim == 2:
                fn_qbx(
                    tc_axes[0],
                    tc_axes[1],
                    td_axes[0],
                    td_axes[1],
                    s_axes[0],
                    s_axes[1],
                    sw_2d,
                    cnbr_rows,
                    eps_r2,
                    one,
                    zero,
                    pot_2d,
                )
            else:
                fn_qbx(
                    tc_axes[0],
                    tc_axes[1],
                    tc_axes[2],
                    td_axes[0],
                    td_axes[1],
                    td_axes[2],
                    s_axes[0],
                    s_axes[1],
                    s_axes[2],
                    sw_2d,
                    cnbr_rows,
                    eps_r2,
                    one,
                    zero,
                    pot_2d,
                )
        else:
            for c_start in range(0, n_channels, mrhs_tile):
                c_end = min(n_channels, c_start + mrhs_tile)
                sw_3d = np.zeros((n_s_chunks, mrhs_tile, blk), dtype=np.float64)
                sw_3d[c_idx_s, : c_end - c_start, l_idx_s] = s2_w_sorted[
                    :, c_start:c_end
                ]
                pot_3d = np.empty(
                    (cg_t.n_chunks, mrhs_tile, blk), dtype=np.float64
                )
                if dim == 2:
                    fn_qbx(
                        tc_axes[0],
                        tc_axes[1],
                        td_axes[0],
                        td_axes[1],
                        s_axes[0],
                        s_axes[1],
                        sw_3d,
                        cnbr_rows,
                        eps_r2,
                        one,
                        zero,
                        pot_3d,
                    )
                else:
                    fn_qbx(
                        tc_axes[0],
                        tc_axes[1],
                        tc_axes[2],
                        td_axes[0],
                        td_axes[1],
                        td_axes[2],
                        s_axes[0],
                        s_axes[1],
                        s_axes[2],
                        sw_3d,
                        cnbr_rows,
                        eps_r2,
                        one,
                        zero,
                        pot_3d,
                    )
        t_l1 = (time.perf_counter() - t1) * 1e3

        # 3. Far-field FMM at QBX-constrained depth
        if is_stokes:
            _, _, t_far = far_bridge.evaluate_values_and_grads(part_t, w_far_cols)
        else:
            _, t_far = far_bridge.evaluate_values(part_t, w_far_cols)

        if rep > 0:  # discard warmup
            up_times.append(t_up)
            l1_times.append(t_l1)
            far_times.append(t_far)

    med_up = float(np.median(up_times))
    med_l1 = float(np.median(l1_times))
    med_far = float(np.median(far_times))
    _ = up_t  # keep reference alive
    return QBXReferenceResult(
        model_label="qbx_synthetic_arithmetic_model",
        level_qbx=eff_level,
        level_qbx_max=l_max,
        p_qbx=p_qbx,
        stage2_factor=int(stage2_factor),
        n_stage2_sources=n_s2,
        timing_ms={
            "stage2_upsample_ms": med_up,
            "p2qbxl_list1_ms": med_l1,
            "far_field_fmm_ms": med_far,
            "total_ms": med_up + med_l1 + med_far,
        },
        metrics={
            "dim": dim,
            "geometry": mesh.name,
            "kernel_type": kernel_type,
            "n_nodes": mesh.n_nodes,
            "n_rhs": n_rhs,
            "n_channels": n_channels,
            "n_boxes": part_t.n_boxes,
            "avg_leaf_density_stage1": part_t.avg_leaf_density,
            "avg_leaf_density_stage2": part_s2.avg_leaf_density,
            "h_qbx": part_t.h,
            "max_panel_h": mesh.max_panel_h,
            "n_qbx_modes": (
                2 * (p_qbx + 1) if dim == 2 else (p_qbx + 1) * (p_qbx + 1)
            ),
        },
    )

