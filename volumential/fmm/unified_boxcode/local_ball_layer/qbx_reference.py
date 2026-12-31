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

from volumential.fmm.unified_boxcode import _local_ball_kernels as _lbk
from volumential.fmm.unified_boxcode.local_ball_layer import (
    far_field as _ff,
    local_ball as _lb,
)
from volumential.fmm.unified_boxcode.local_ball_layer.meshes import (
    CurvePanelMesh2D,
    LayerKernelKind,
    SurfacePanelMesh3D,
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
    """Measured wall-clock breakdown for the QBX-equivalent reference model."""

    model_label: str
    level_qbx: int
    level_qbx_max: int
    p_qbx: int
    stage2_factor: int
    n_stage2_sources: int
    timing_ms: dict[str, float]
    metrics: dict[str, Any]


def _box_chunk_starts(
    offsets: np.ndarray, blk: int
) -> tuple[np.ndarray, np.ndarray]:
    """Return per-box chunk counts and prefix chunk starts for *offsets*."""
    cnt = np.diff(offsets)
    n_cb = np.where(cnt > 0, (cnt + blk - 1) // blk, 0)
    return n_cb, np.concatenate([[0], np.cumsum(n_cb, dtype=np.int32)])


def qbx_max_allowed_level(
    mesh: CurvePanelMesh2D | SurfacePanelMesh3D, *,
    clearance_factor: float = 1.5,
) -> int:
    """Return maximum uniform tree depth permitted by QBX ball clearance."""
    pts = mesh.nodes
    width = max(float(np.max(pts.max(axis=0) - pts.min(axis=0))) * 1.04, 1e-6)
    h_min = clearance_factor * mesh.max_panel_h
    return max(0, math.floor(math.log2(max(width / max(h_min, 1e-12), 1.0))))


def evaluate_qbx_equivalent_reference(
    queue: cl.CommandQueue,
    mesh: CurvePanelMesh2D | SurfacePanelMesh3D,
    density: np.ndarray, *,
    kernel_type: LayerKernelKind = "laplace",
    param: float = 0.0, tol: float = 1e-6, level: int | None = None,
    stage2_factor: int = 4, n_repeats: int = 3,
) -> QBXReferenceResult:
    """Measure AVX-512 wall-clock cost of a synthetic QBX cost model."""
    dim, l_max = mesh.dim, qbx_max_allowed_level(mesh)
    if l_max < 2:
        raise ValueError(
            f"Mesh {mesh.name!r} has qbx_max_allowed_level={l_max} < 2 and "
            "cannot satisfy QBX ball clearance at any multi-level FMM depth."
        )
    eff_level = l_max if level is None else int(level)
    if eff_level < 2 or eff_level > l_max:
        raise ValueError(
            f"Requested QBX level {eff_level} violates clearance bounds "
            f"[2, {l_max}] for mesh {mesh.name!r}."
        )
    p_qbx = (14 if dim == 2 else 12) if tol < 1e-7 else (10 if dim == 2 else 8)
    is_stokes = kernel_type == "stokeslet"
    scalar_k: KernelKind = "laplace" if is_stokes else cast(KernelKind, kernel_type)
    eff_param, dens = (0.0 if is_stokes else float(param)), np.asarray(density)
    if is_stokes:
        n_rhs = int(dens.shape[2]) if dens.ndim == 3 else 1
        n_ch = (dim + 1) * n_rhs
    else:
        n_rhs = int(dens.shape[1]) if dens.ndim == 2 else 1
        n_ch = (2 if kernel_type == "helmholtz" else 1) * n_rhs

    pts_s, width, part_t = _ff._shifted_box_partition(mesh.nodes, eff_level)
    r_qbx = 0.5 * mesh.min_panel_h
    centers_s = (pts_s + r_qbx * mesh.normals)[part_t.order]
    disp_s = (-r_qbx * mesh.normals)[part_t.order]

    n_p, q = mesh.n_panels, mesh.quad_order
    gl1 = leggauss(q)[0]
    if dim == 2:
        up_mat = _lb._lagrange_matrix_1d(gl1, leggauss(stage2_factor * q)[0])
        n_pnodes = q
    else:
        u1 = _lb._lagrange_matrix_1d(
            gl1, leggauss(round(math.sqrt(stage2_factor)) * q)[0]
        )
        up_mat, n_pnodes = np.kron(u1, u1), q * q
    s2_pts = np.einsum(
        "ab,pbd->pad", up_mat, pts_s.reshape(n_p, n_pnodes, dim)
    ).reshape(-1, dim)
    part_s2 = build_box_partition(
        s2_pts, level=eff_level, domain_lo=np.zeros(dim), domain_width=width
    )

    cg_t, blk = part_t.direct_chunks, part_t.direct_chunks.blk
    tc_xyz = np.full((cg_t.n_chunks, dim, blk), -100.0 * width)
    td_xyz = np.zeros((cg_t.n_chunks, dim, blk))
    ct, lt = cg_t.pt_to_slot // blk, cg_t.pt_to_slot % blk
    tc_xyz[ct, :, lt], td_xyz[ct, :, lt] = centers_s, disp_s

    n_s2, s_offs = len(s2_pts), part_s2.box_offsets
    n_scb, sb_cs = _box_chunk_starts(s_offs, blk)
    n_sc = int(sb_cs[-1])
    s_xyz = np.full((n_sc, dim, blk), -100.0 * width)
    s_slot = np.empty(n_s2, dtype=np.int32)
    for b in range(part_s2.n_boxes):
        p0, p1, c0 = int(s_offs[b]), int(s_offs[b + 1]), int(sb_cs[b])
        for ci in range(int(n_scb[b])):
            cid, i0 = c0 + ci, p0 + ci * blk
            i1 = min(p1, i0 + blk)
            ln = i1 - i0
            s_xyz[cid, :, :ln] = part_s2.pts_sorted[i0:i1].T
            s_slot[i0:i1] = cid * blk + np.arange(ln, dtype=np.int32)

    n_side = part_t.n_side
    st = np.array([n_side ** (dim - 1 - a) for a in range(dim)], np.int64)
    s2_map = {int(f): i for i, f in enumerate(part_s2.box_ijk.astype(np.int64) @ st)}
    _, tb_cs = _box_chunk_starts(part_t.box_offsets, blk)
    cnbr_list: list[np.ndarray] = []
    cnbr_cnt = np.empty(cg_t.n_chunks, dtype=np.int32)
    offs_st = np.array(list(product((-1, 0, 1), repeat=dim)), np.int64)
    for tb in range(part_t.n_boxes):
        c0, c1 = int(tb_cs[tb]), int(tb_cs[tb + 1])
        if c0 == c1:
            continue
        nbs = part_t.box_ijk[tb].astype(np.int64)[None] + offs_st
        valid = nbs[np.all((nbs >= 0) & (nbs < n_side), axis=1)]
        sc_p = [
            np.arange(int(sb_cs[sb]), int(sb_cs[sb + 1]), dtype=np.int32)
            for sb in (s2_map.get(int(f), -1) for f in valid @ st)
            if sb >= 0 and sb_cs[sb + 1] > sb_cs[sb]
        ]
        cand = np.concatenate(sc_p) if sc_p else np.empty(0, np.int32)
        cnbr_list.extend([cand] * (c1 - c0))
        cnbr_cnt[c0:c1] = len(cand)
    cnbr_rows = Rows(
        np.ascontiguousarray(np.concatenate(cnbr_list), np.int32)
        if cnbr_list else np.empty(0, np.int32),
        offsets=np.concatenate([[0], np.cumsum(cnbr_cnt, dtype=np.int32)]),
    )

    sel = select_window_parameters(
        dim, tol, kernel_type=scalar_k, param_h=abs(eff_param) * part_t.h
    )
    far_b = _ff.SparseSurfaceFarFieldBridge(
        queue, part_t, q_far=sel.q_far + (2 if is_stokes else 0),
        tol=tol, kernel_type=scalar_k, param=eff_param,
    )
    tile = min(n_ch, 8)
    fn_qbx = _lbk.compile_qbx_p2qbxl_mrhs_c(dim, p_qbx, tile, blk, "float64")
    w_s1 = np.ones((n_p, n_pnodes, n_ch))
    w_far = np.ascontiguousarray(
        np.ones((mesh.n_nodes, (dim + 1) * n_rhs if is_stokes else n_rhs))[
            part_t.order
        ]
    )
    cs, ls = s_slot // blk, s_slot % blk
    recs: list[tuple[float, float, float]] = []
    for rep in range(n_repeats + 1):
        t0 = time.perf_counter()
        s2_w = np.einsum("ab,pbc->pac", up_mat, w_s1).reshape(n_s2, n_ch)[
            part_s2.order
        ]
        t_up = (time.perf_counter() - t0) * 1e3
        t1 = time.perf_counter()
        for c_s in range(0, n_ch, tile):
            c_e = min(n_ch, c_s + tile)
            sw_3d, pot_3d = np.zeros((n_sc, tile, blk)), np.empty(
                (cg_t.n_chunks, tile, blk)
            )
            sw_3d[cs, : c_e - c_s, ls] = s2_w[:, c_s:c_e]
            fn_qbx(
                tc_xyz, td_xyz, s_xyz, sw_3d, cnbr_rows,
                np.float64(1e-28), np.float64(1.0), np.float64(0.0), pot_3d,
            )
        t_l1 = (time.perf_counter() - t1) * 1e3
        t_far = (
            far_b.evaluate_values_and_grads(part_t, w_far)[2]
            if is_stokes else far_b.evaluate_values(part_t, w_far)[1]
        )
        if rep > 0:
            recs.append((t_up, t_l1, t_far))
    m_up, m_l1, m_far = (float(np.median([r[i] for r in recs])) for i in range(3))
    return QBXReferenceResult(
        model_label="qbx_synthetic_arithmetic_model",
        level_qbx=eff_level, level_qbx_max=l_max, p_qbx=p_qbx,
        stage2_factor=int(stage2_factor), n_stage2_sources=n_s2,
        timing_ms={
            "stage2_upsample_ms": m_up, "p2qbxl_list1_ms": m_l1,
            "far_field_fmm_ms": m_far, "total_ms": m_up + m_l1 + m_far,
        },
        metrics={
            "dim": dim, "geometry": mesh.name, "kernel_type": kernel_type,
            "n_nodes": mesh.n_nodes, "n_rhs": n_rhs, "n_channels": n_ch,
            "n_boxes": part_t.n_boxes,
            "avg_leaf_density_stage1": part_t.avg_leaf_density,
            "avg_leaf_density_stage2": part_s2.avg_leaf_density,
            "h_qbx": part_t.h, "max_panel_h": mesh.max_panel_h,
            "n_qbx_modes": 2 * (p_qbx + 1) if dim == 2 else (p_qbx + 1) ** 2,
        },
    )
