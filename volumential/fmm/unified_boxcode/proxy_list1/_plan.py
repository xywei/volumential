# SPDX-License-Identifier: MIT
"""Proxy-volume List-1 plan builder and canonical smooth-orbit GEMM operators."""

from __future__ import annotations

import time
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
from numpy.polynomial.chebyshev import chebpts1
from scipy.spatial.distance import cdist

from volumential._runtime.device import to_host
from volumential.fmm.unified_boxcode.kernels import (
    compile_dense_gemm_c,
    compile_orbit_gather_c,
    compile_orbit_scatter_c,
    compile_tiled_gemm_c,
    launch_opencl_2d,
    to_cl,
    unified_dense_gemm_schedule,
    unified_orbit_gather_schedule,
    unified_orbit_scatter_schedule,
)
from volumential.fmm.unified_boxcode.proxy_list1._geometry import (
    _build_subcell_grid,
    _mode_perm_and_signs,
    _project_nodal_to_modes,
    build_ball_modes,
    canonical_bd_offset,
)
from volumential.fmm.unified_boxcode.proxy_list1._types import (
    MAX_PROXY_NODAL_POINTS,
    BoxPartition,
    ProxyWindowedList1Plan,
    _require_pyopencl,
)
from volumential.fmm.unified_boxcode.windows import (
    KernelKind,
    WindowKind,
    build_window_split,
    select_window_parameters,
)


if TYPE_CHECKING:
    import pyopencl as cl


def _pack_orbit_real_block(
    t_mat: np.ndarray,
    par_slices: list[tuple[int, int]],
    *,
    is_self: bool,
    svd_tol: float,
) -> dict[str, Any]:
    """Pack a single canonical orbit matrix (self parity blocks or Orbit-SVD)."""
    n_m = t_mat.shape[0]
    if is_self:
        blocks = []
        for s0, s1 in par_slices:
            bsz = s1 - s0
            n_pad = ((bsz + 15) // 16) * 16
            b_pad = np.zeros((bsz, n_pad), dtype=np.float64)
            b_pad[:, :bsz] = t_mat[s0:s1, s0:s1].T
            blocks.append((bsz, n_pad, np.ascontiguousarray(b_pad)))
        return {"kind": "parity_self", "slices": par_slices, "blocks_t": blocks}

    u_mat, s_vals, vt_mat = np.linalg.svd(t_mat, full_matrices=False)
    s0_val = float(s_vals[0]) if len(s_vals) > 0 and s_vals[0] > 0.0 else 1.0
    rank = max(1, int(np.sum(s_vals > svd_tol * s0_val)))
    r_pad = ((rank + 15) // 16) * 16
    m_pad = ((n_m + 15) // 16) * 16
    v_pad = np.zeros((n_m, r_pad), dtype=np.float64)
    v_pad[:, :rank] = vt_mat[:rank, :].T
    us_pad = np.zeros((r_pad, m_pad), dtype=np.float64)
    us_pad[:rank, :n_m] = (u_mat[:, :rank] * s_vals[None, :rank]).T
    return {
        "kind": "svd",
        "rank": rank,
        "r_pad": r_pad,
        "m_pad": m_pad,
        "V_pad": np.ascontiguousarray(v_pad),
        "US_pad": np.ascontiguousarray(us_pad),
    }


def build_proxy_list1_plan(
    partition: BoxPartition,
    *,
    tol: float = 1e-6,
    kernel_type: KernelKind = "laplace",
    param: float = 0.0,
    window_kind: WindowKind = "pswf0",
    r_cut_ratio: float | None = None,
    q_ord: int | None = None,
    beta: float | None = None,
    poly_deg: int | None = None,
    sub_div: int = 2,
) -> ProxyWindowedList1Plan:
    """Build :math:`B_d` Orbit-SVD smooth tables and micro-core sub-cells."""
    t0 = time.perf_counter()
    dim = partition.dim
    h = partition.h
    sel = select_window_parameters(
        dim,
        tol,
        kernel_type=kernel_type,
        param_h=abs(param) * h,
        window_kind=window_kind,
    )
    eff_rcut_ratio = sel.r_cut_ratio if r_cut_ratio is None else float(r_cut_ratio)
    if not (0.0 < eff_rcut_ratio <= 1.0):
        raise ValueError(
            f"r_cut_ratio must lie in (0, 1] to fit inside List 1, "
            f"got {eff_rcut_ratio!r}"
        )
    eff_q = sel.q_ord if q_ord is None else int(q_ord)
    if eff_q < 1:
        raise ValueError(f"q_ord must be >= 1, got {eff_q!r}")
    if eff_q**dim > MAX_PROXY_NODAL_POINTS:
        raise ValueError(
            f"Proxy nodal grid q_ord**dim={eff_q**dim} exceeds "
            f"MAX_PROXY_NODAL_POINTS={MAX_PROXY_NODAL_POINTS}; "
            f"use list1_mode='direct_p2p' or refine the tree level"
        )
    eff_beta = sel.beta if beta is None else float(beta)
    eff_deg = sel.poly_deg if poly_deg is None else int(poly_deg)
    r_cut = eff_rcut_ratio * h

    win = build_window_split(
        dim=dim,
        kernel_type=kernel_type,
        r_cut=r_cut,
        window_kind=window_kind,
        beta=eff_beta,
        param=param,
        poly_deg=eff_deg,
    )

    modes = build_ball_modes(dim, eff_q)
    mode_axes = tuple(
        np.ascontiguousarray(modes[:, a], dtype=np.int32) for a in range(dim)
    )

    par = np.zeros(len(modes), dtype=np.int64)
    for a in range(dim):
        par = (par << 1) | (modes[:, a] & 1)
    par_slices: list[tuple[int, int]] = []
    for p in range(1 << dim):
        idx = np.where(par == p)[0]
        if len(idx) > 0:
            par_slices.append((int(idx[0]), int(idx[-1]) + 1))

    # Canonical B_d orbits: (0,..0), (1,0,..), ..., (1,..1) -> only d + 1 orbits!
    canon_reps = [tuple([1] * k + [0] * (dim - k)) for k in range(dim + 1)]
    zero_off = (0,) * dim
    canon_groups: dict[tuple[int, ...], list[dict[str, Any]]] = {
        c: [] for c in canon_reps if c != zero_off
    }
    for off, (s_idx, t_idx) in partition.offset_pairs.items():
        if off == zero_off or len(s_idx) == 0:
            continue
        canon, perm, signs = canonical_bd_offset(off)
        fp, fs, ip, isg = _mode_perm_and_signs(modes, perm, signs)
        canon_groups[canon].append(
            {
                "off": off,
                "s_idx": s_idx,
                "t_idx": t_idx,
                "fwd_perm": fp,
                "fwd_sgn": fs,
                "inv_perm": ip,
                "inv_sgn": isg,
            }
        )

    nodes_1d = np.asarray(chebpts1(eff_q), dtype=np.float64)
    meshes = np.meshgrid(*([nodes_1d] * dim), indexing="ij")
    grid0 = 0.5 * h * np.stack([m.ravel() for m in meshes], axis=-1)

    svd_tol = 0.25 * tol
    canon_ops: dict[tuple[int, ...], dict[str, Any]] = {}
    for canon in canon_reps:
        is_self = canon == zero_off
        if not is_self and not canon_groups[canon]:
            continue
        grid1 = grid0 + h * np.array(canon, dtype=np.float64)[None, :]
        dist = cdist(grid0, grid1)
        t_nodal = win.eval_smooth(dist)
        if win.is_complex:
            t_re = _project_nodal_to_modes(np.real(t_nodal), dim, eff_q, modes)
            t_im = _project_nodal_to_modes(np.imag(t_nodal), dim, eff_q, modes)
            canon_ops[canon] = {
                "is_complex": True,
                "re": _pack_orbit_real_block(
                    t_re, par_slices, is_self=is_self, svd_tol=svd_tol
                ),
                "im": _pack_orbit_real_block(
                    t_im, par_slices, is_self=is_self, svd_tol=svd_tol
                ),
            }
        else:
            t_re = _project_nodal_to_modes(
                np.asarray(t_nodal, dtype=np.float64), dim, eff_q, modes
            )
            canon_ops[canon] = {
                "is_complex": False,
                "re": _pack_orbit_real_block(
                    t_re, par_slices, is_self=is_self, svd_tol=svd_tol
                ),
            }

    subcell = _build_subcell_grid(partition, r_cut=r_cut, sub_div=sub_div)
    setup_ms = (time.perf_counter() - t0) * 1e3

    return ProxyWindowedList1Plan(
        dim=dim,
        tol=float(tol),
        r_cut=float(r_cut),
        q_ord=int(eff_q),
        window=win,
        modes=modes,
        mode_axes=mode_axes,
        canon_ops=canon_ops,
        canon_groups=canon_groups,
        subcell=subcell,
        setup_ms=setup_ms,
    )


def _run_gemm_c(mat_a: np.ndarray, mat_b: np.ndarray, mat_c: np.ndarray) -> None:
    """Execute register-tiled AVX-512 Loopty GEMM with clean tail fallback."""
    m_rows, k_cols = mat_a.shape
    _, n_cols = mat_b.shape
    tm, tn = 6, 16
    if m_rows >= tm and n_cols >= tn and (n_cols % tn == 0):
        n_g = m_rows // tm
        m_main = n_g * tm
        n_gn = n_cols // tn
        compile_tiled_gemm_c("float64", tm, tn)(
            n_gn,
            mat_a[:m_main].reshape(n_g, tm, k_cols),
            mat_b,
            mat_c[:m_main].reshape(n_g, tm, n_cols),
        )
        if m_main < m_rows:
            compile_dense_gemm_c("float64")(mat_a[m_main:], mat_b, mat_c[m_main:])
    else:
        compile_dense_gemm_c("float64")(mat_a, mat_b, mat_c)


def _run_gemm_opencl(
    queue: cl.CommandQueue, transform: str, mat_a: np.ndarray, mat_b: np.ndarray
) -> np.ndarray:
    """Execute Loopty OpenCL dense GEMM on *queue*."""
    _, cla = _require_pyopencl()
    m_rows, _ = mat_a.shape
    _, n_cols = mat_b.shape
    a_dev = to_cl(queue, mat_a)
    b_dev = to_cl(queue, mat_b)
    c_dev = cla.empty(queue, (m_rows, n_cols), dtype=np.float64)
    evt = launch_opencl_2d(
        unified_dense_gemm_schedule,
        queue,
        transform,
        n_cols,
        m_rows,
        np.dtype(np.float64),
        {"mat_a": a_dev, "mat_b": b_dev, "mat_c": c_dev},
    )
    evt.wait()
    return np.asarray(to_host(queue, c_dev), dtype=np.float64)


def _apply_real_smooth_orbits(
    q_modes: np.ndarray,
    plan: ProxyWindowedList1Plan,
    op_key: Literal["re", "im"],
    *,
    backend: Literal["loopty-c", "opencl"],
    queue: cl.CommandQueue | None,
    transform: str,
) -> np.ndarray:
    """Apply all canonical :math:`B_d` smooth List-1 orbits to a real modal array."""
    n_boxes, n_m = q_modes.shape
    u_modes = np.zeros((n_boxes, n_m), dtype=np.float64)
    zero_off = (0,) * plan.dim
    self_op = plan.canon_ops[zero_off][op_key]

    if backend == "loopty-c":
        for (s0, s1), (bsz, n_pad, blk_pad) in zip(
            self_op["slices"], self_op["blocks_t"], strict=False
        ):
            q_sub = np.ascontiguousarray(q_modes[:, s0:s1])
            u_pad = np.empty((n_boxes, n_pad), dtype=np.float64)
            _run_gemm_c(q_sub, blk_pad, u_pad)
            u_modes[:, s0:s1] += u_pad[:, :bsz]

        gather_c = compile_orbit_gather_c("float64")
        scatter_c = compile_orbit_scatter_c("float64")
        for canon, ops in plan.canon_groups.items():
            if not ops:
                continue
            cop = plan.canon_ops[canon][op_key]
            tot_pairs = sum(len(op["s_idx"]) for op in ops)
            x_panel = np.empty((tot_pairs, n_m), dtype=np.float64)
            off_p = 0
            slices_p = []
            for op in ops:
                np_i = len(op["s_idx"])
                gather_c(
                    q_modes,
                    op["s_idx"],
                    op["fwd_perm"],
                    op["fwd_sgn"],
                    x_panel[off_p : off_p + np_i],
                )
                slices_p.append((off_p, off_p + np_i, op))
                off_p += np_i
            z_panel = np.empty((tot_pairs, cop["r_pad"]), dtype=np.float64)
            y_panel = np.empty((tot_pairs, cop["m_pad"]), dtype=np.float64)
            _run_gemm_c(x_panel, cop["V_pad"], z_panel)
            _run_gemm_c(z_panel, cop["US_pad"], y_panel)
            y_unpad = np.ascontiguousarray(y_panel[:, :n_m])
            for p0, p1, op in slices_p:
                scatter_c(
                    y_unpad[p0:p1],
                    op["t_idx"],
                    op["inv_perm"],
                    op["inv_sgn"],
                    u_modes,
                )
        return u_modes

    # backend == "opencl"
    assert queue is not None
    dt = np.dtype(np.float64)
    for (s0, s1), (bsz, _, blk_pad) in zip(
        self_op["slices"], self_op["blocks_t"], strict=False
    ):
        q_sub = np.ascontiguousarray(q_modes[:, s0:s1])
        u_pad = _run_gemm_opencl(queue, transform, q_sub, blk_pad)
        u_modes[:, s0:s1] += u_pad[:, :bsz]

    _, cla = _require_pyopencl()
    q_dev = to_cl(queue, q_modes)
    u_dev = to_cl(queue, u_modes)
    for canon, ops in plan.canon_groups.items():
        if not ops:
            continue
        cop = plan.canon_ops[canon][op_key]
        v_dev = to_cl(queue, cop["V_pad"])
        us_dev = to_cl(queue, cop["US_pad"])
        for op in ops:
            np_i = len(op["s_idx"])
            x_dev = cla.empty(queue, (np_i, n_m), dtype=dt)
            e1 = launch_opencl_2d(
                unified_orbit_gather_schedule,
                queue,
                transform,
                n_m,
                np_i,
                dt,
                {
                    "q_in": q_dev,
                    "sbox_idx": to_cl(queue, op["s_idx"]),
                    "perm": to_cl(queue, op["fwd_perm"]),
                    "sgn": to_cl(queue, op["fwd_sgn"]),
                    "x_pack": x_dev,
                },
            )
            e1.wait()
            z_dev = cla.empty(queue, (np_i, cop["r_pad"]), dtype=dt)
            e2 = launch_opencl_2d(
                unified_dense_gemm_schedule,
                queue,
                transform,
                cop["r_pad"],
                np_i,
                dt,
                {"mat_a": x_dev, "mat_b": v_dev, "mat_c": z_dev},
            )
            e2.wait()
            y_dev = cla.empty(queue, (np_i, cop["m_pad"]), dtype=dt)
            e3 = launch_opencl_2d(
                unified_dense_gemm_schedule,
                queue,
                transform,
                cop["m_pad"],
                np_i,
                dt,
                {"mat_a": z_dev, "mat_b": us_dev, "mat_c": y_dev},
            )
            e3.wait()
            y_unpad = to_cl(queue, np.asarray(to_host(queue, y_dev))[:, :n_m])
            e4 = launch_opencl_2d(
                unified_orbit_scatter_schedule,
                queue,
                transform,
                n_m,
                np_i,
                dt,
                {
                    "y_pack": y_unpad,
                    "tbox_idx": to_cl(queue, op["t_idx"]),
                    "inv_perm": to_cl(queue, op["inv_perm"]),
                    "inv_sgn": to_cl(queue, op["inv_sgn"]),
                    "u_out": u_dev,
                },
            )
            e4.wait()
    return np.asarray(to_host(queue, u_dev), dtype=np.float64)


def _apply_real_smooth_orbits_mrhs(
    q_all: np.ndarray,
    plan: ProxyWindowedList1Plan,
    op_key: Literal["re", "im"],
    *,
    backend: Literal["loopty-c", "opencl"],
    queue: cl.CommandQueue | None,
    transform: str,
) -> np.ndarray:
    """Apply canonical :math:`B_d` smooth orbits to ``(n_rhs, n_boxes, n_m)``."""
    n_rhs, n_boxes, n_m = q_all.shape
    if backend != "loopty-c":
        return np.stack(
            [
                _apply_real_smooth_orbits(
                    q_all[r],
                    plan,
                    op_key,
                    backend=backend,
                    queue=queue,
                    transform=transform,
                )
                for r in range(n_rhs)
            ],
            axis=0,
        )

    u_all = np.zeros((n_rhs, n_boxes, n_m), dtype=np.float64)
    zero_off = (0,) * plan.dim
    self_op = plan.canon_ops[zero_off][op_key]
    q_flat = q_all.reshape(n_rhs * n_boxes, n_m)
    u_flat = u_all.reshape(n_rhs * n_boxes, n_m)
    for (s0, s1), (bsz, n_pad, blk_pad) in zip(
        self_op["slices"], self_op["blocks_t"], strict=True
    ):
        q_sub = np.ascontiguousarray(q_flat[:, s0:s1])
        u_pad = np.empty((n_rhs * n_boxes, n_pad), dtype=np.float64)
        _run_gemm_c(q_sub, blk_pad, u_pad)
        u_flat[:, s0:s1] += u_pad[:, :bsz]

    gather_c = compile_orbit_gather_c("float64")
    scatter_c = compile_orbit_scatter_c("float64")
    for canon, ops in plan.canon_groups.items():
        if not ops:
            continue
        cop = plan.canon_ops[canon][op_key]
        tot_pairs_1 = sum(len(op["s_idx"]) for op in ops)
        x_panel = np.empty((n_rhs * tot_pairs_1, n_m), dtype=np.float64)
        off_p = 0
        slices_p = []
        for r in range(n_rhs):
            q_r = q_all[r]
            for op in ops:
                np_i = len(op["s_idx"])
                gather_c(
                    q_r,
                    op["s_idx"],
                    op["fwd_perm"],
                    op["fwd_sgn"],
                    x_panel[off_p : off_p + np_i],
                )
                slices_p.append((r, off_p, off_p + np_i, op))
                off_p += np_i
        z_panel = np.empty((n_rhs * tot_pairs_1, cop["r_pad"]), dtype=np.float64)
        y_panel = np.empty((n_rhs * tot_pairs_1, cop["m_pad"]), dtype=np.float64)
        _run_gemm_c(x_panel, cop["V_pad"], z_panel)
        _run_gemm_c(z_panel, cop["US_pad"], y_panel)
        y_unpad = np.ascontiguousarray(y_panel[:, :n_m])
        for r, p0, p1, op in slices_p:
            scatter_c(
                y_unpad[p0:p1],
                op["t_idx"],
                op["inv_perm"],
                op["inv_sgn"],
                u_all[r],
            )
    return u_all
