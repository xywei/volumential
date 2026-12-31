# SPDX-License-Identifier: MIT
"""Proxy-volume List-1 plan builder, orbit GEMMs, and windowed List-1 evaluator."""

from __future__ import annotations

import math
import time
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
from loopty import Rows
from numpy.polynomial.chebyshev import chebpts1
from scipy.spatial.distance import cdist

from volumential._runtime.device import to_host
from volumential.fmm.unified_boxcode.kernels import (
    _require_pyopencl,
    compile_anterpolate_tab_c,
    compile_cheb_table_c,
    compile_dense_gemm_c,
    compile_interpolate_tab_c,
    compile_microcore_short_c,
    compile_orbit_gather_c,
    compile_orbit_scatter_c,
    compile_tiled_gemm_c,
    launch_opencl_1d,
    launch_opencl_2d,
    to_cl,
    unified_anterpolate_schedule,
    unified_dense_gemm_schedule,
    unified_interpolate_schedule,
    unified_microcore_short_schedule,
    unified_orbit_gather_schedule,
    unified_orbit_scatter_schedule,
)
from volumential.fmm.unified_boxcode.kernels._compile_and_launch import _pad3_stack
from volumential.fmm.unified_boxcode.proxy_list1._geometry import (
    MAX_PROXY_NODAL_POINTS,
    BoxPartition,
    ProxyWindowedList1Plan,
    _build_subcell_grid,
    _mode_perm_and_signs,
    _project_nodal_to_modes,
    build_ball_modes,
    canonical_bd_offset,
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
    r_pad, m_pad = ((rank + 15) // 16) * 16, ((n_m + 15) // 16) * 16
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
    dim, h = partition.dim, partition.h
    sel = select_window_parameters(
        dim,
        tol,
        kernel_type=kernel_type,
        param_h=abs(param) * h,
        window_kind=window_kind,
    )
    eff_rcut_ratio = sel.r_cut_ratio if r_cut_ratio is None else float(r_cut_ratio)
    if not (0.0 < eff_rcut_ratio <= 1.0):
        raise ValueError(f"r_cut_ratio must lie in (0, 1], got {eff_rcut_ratio!r}")
    eff_q = sel.q_ord if q_ord is None else int(q_ord)
    if eff_q < 1:
        raise ValueError(f"q_ord must be >= 1, got {eff_q!r}")
    if eff_q**dim > MAX_PROXY_NODAL_POINTS:
        raise ValueError(
            f"Proxy nodal grid q_ord**dim={eff_q**dim} exceeds "
            f"MAX_PROXY_NODAL_POINTS={MAX_PROXY_NODAL_POINTS}; "
            "use list1_mode='direct_p2p' or refine the tree level"
        )
    r_cut = eff_rcut_ratio * h
    win = build_window_split(
        dim=dim,
        kernel_type=kernel_type,
        r_cut=r_cut,
        window_kind=window_kind,
        beta=sel.beta if beta is None else float(beta),
        param=param,
        poly_deg=sel.poly_deg if poly_deg is None else int(poly_deg),
    )

    modes = build_ball_modes(dim, eff_q)
    mode_axes = tuple(
        np.ascontiguousarray(modes[:, a], dtype=np.int32) for a in range(dim)
    )
    par = np.zeros(len(modes), dtype=np.int64)
    for a in range(dim):
        par = (par << 1) | (modes[:, a] & 1)
    par_slices = [
        (int(idx[0]), int(idx[-1]) + 1)
        for p in range(1 << dim)
        if len(idx := np.where(par == p)[0]) > 0
    ]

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
        t_nodal = win.eval_smooth(
            cdist(grid0, grid0 + h * np.array(canon, dtype=np.float64)[None, :])
        )
        t_re = _project_nodal_to_modes(
            np.asarray(np.real(t_nodal), dtype=np.float64), dim, eff_q, modes
        )
        entry: dict[str, Any] = {
            "is_complex": win.is_complex,
            "re": _pack_orbit_real_block(
                t_re, par_slices, is_self=is_self, svd_tol=svd_tol
            ),
        }
        if win.is_complex:
            t_im = _project_nodal_to_modes(np.imag(t_nodal), dim, eff_q, modes)
            entry["im"] = _pack_orbit_real_block(
                t_im, par_slices, is_self=is_self, svd_tol=svd_tol
            )
        canon_ops[canon] = entry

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
        subcell=_build_subcell_grid(partition, r_cut=r_cut, sub_div=sub_div),
        setup_ms=(time.perf_counter() - t0) * 1e3,
    )


def _run_gemm_c(mat_a: np.ndarray, mat_b: np.ndarray, mat_c: np.ndarray) -> None:
    """Execute register-tiled AVX-512 Loopty GEMM with clean tail fallback."""
    m_rows, k_cols = mat_a.shape
    _, n_cols = mat_b.shape
    tm, tn = 6, 16
    if m_rows >= tm and n_cols >= tn and (n_cols % tn == 0):
        n_g, m_main = m_rows // tm, (m_rows // tm) * tm
        compile_tiled_gemm_c("float64", tm, tn)(
            n_cols // tn,
            mat_a[:m_main].reshape(n_g, tm, k_cols),
            mat_b,
            mat_c[:m_main].reshape(n_g, tm, n_cols),
        )
        if m_main < m_rows:
            compile_dense_gemm_c("float64")(mat_a[m_main:], mat_b, mat_c[m_main:])
    else:
        compile_dense_gemm_c("float64")(mat_a, mat_b, mat_c)


def _run_gemm_dense(
    mat_a: np.ndarray,
    mat_b: np.ndarray,
    *,
    backend: Literal["loopty-c", "opencl"],
    queue: cl.CommandQueue | None = None,
    transform: str = "auto",
) -> np.ndarray:
    """Execute dense GEMM via ``loopty-c`` or ``opencl``."""
    a64 = np.ascontiguousarray(mat_a, dtype=np.float64)
    b64 = np.ascontiguousarray(mat_b, dtype=np.float64)
    m_rows, n_cols = a64.shape[0], b64.shape[1]
    if backend == "loopty-c":
        out = np.empty((m_rows, n_cols), dtype=np.float64)
        compile_dense_gemm_c("float64")(a64, b64, out)
        return out
    assert queue is not None
    _, cla = _require_pyopencl()
    c_dev = cla.empty(queue, (m_rows, n_cols), dtype=np.float64)
    launch_opencl_2d(
        unified_dense_gemm_schedule,
        queue,
        transform,
        n_cols,
        m_rows,
        np.dtype(np.float64),
        {"mat_a": to_cl(queue, a64), "mat_b": to_cl(queue, b64), "mat_c": c_dev},
    ).wait()
    return np.asarray(to_host(queue, c_dev), dtype=np.float64)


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
    u_all = np.zeros((n_rhs, n_boxes, n_m), dtype=np.float64)
    self_op = plan.canon_ops[(0,) * plan.dim][op_key]

    if backend == "loopty-c":
        q_flat, u_flat = (
            q_all.reshape(n_rhs * n_boxes, n_m),
            u_all.reshape(n_rhs * n_boxes, n_m),
        )
        for (s0, s1), (bsz, n_pad, blk_pad) in zip(
            self_op["slices"], self_op["blocks_t"], strict=True
        ):
            u_pad = np.empty((n_rhs * n_boxes, n_pad), dtype=np.float64)
            _run_gemm_c(np.ascontiguousarray(q_flat[:, s0:s1]), blk_pad, u_pad)
            u_flat[:, s0:s1] += u_pad[:, :bsz]
        gather_c, scatter_c = (
            compile_orbit_gather_c("float64"),
            compile_orbit_scatter_c("float64"),
        )
        for canon, ops in plan.canon_groups.items():
            if not ops:
                continue
            cop = plan.canon_ops[canon][op_key]
            tot_pairs = n_rhs * sum(len(op["s_idx"]) for op in ops)
            x_panel = np.empty((tot_pairs, n_m), dtype=np.float64)
            off_p, slices_p = 0, []
            for r in range(n_rhs):
                for op in ops:
                    np_i = len(op["s_idx"])
                    gather_c(
                        q_all[r],
                        op["s_idx"],
                        op["fwd_perm"],
                        op["fwd_sgn"],
                        x_panel[off_p : off_p + np_i],
                    )
                    slices_p.append((r, off_p, off_p + np_i, op))
                    off_p += np_i
            z_panel = np.empty((tot_pairs, cop["r_pad"]), dtype=np.float64)
            y_panel = np.empty((tot_pairs, cop["m_pad"]), dtype=np.float64)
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

    assert queue is not None
    _, cla = _require_pyopencl()
    dt = np.dtype(np.float64)

    def _ocl_gemm(a_dev: Any, b_dev: Any, m_r: int, n_c: int) -> Any:
        out_dev = cla.empty(queue, (m_r, n_c), dtype=dt)
        launch_opencl_2d(
            unified_dense_gemm_schedule,
            queue,
            transform,
            n_c,
            m_r,
            dt,
            {"mat_a": a_dev, "mat_b": b_dev, "mat_c": out_dev},
        ).wait()
        return out_dev

    for r in range(n_rhs):
        q_modes, u_modes = q_all[r], u_all[r]
        for (s0, s1), (bsz, _, blk_pad) in zip(
            self_op["slices"], self_op["blocks_t"], strict=False
        ):
            u_modes[:, s0:s1] += _run_gemm_dense(
                q_modes[:, s0:s1],
                blk_pad,
                backend="opencl",
                queue=queue,
                transform=transform,
            )[:, :bsz]
        q_dev, u_dev = to_cl(queue, q_modes), to_cl(queue, u_modes)
        for canon, ops in plan.canon_groups.items():
            if not ops:
                continue
            cop = plan.canon_ops[canon][op_key]
            v_dev, us_dev = to_cl(queue, cop["V_pad"]), to_cl(queue, cop["US_pad"])
            for op in ops:
                np_i = len(op["s_idx"])
                x_dev = cla.empty(queue, (np_i, n_m), dtype=dt)
                launch_opencl_2d(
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
                ).wait()
                y_dev = _ocl_gemm(
                    _ocl_gemm(x_dev, v_dev, np_i, cop["r_pad"]),
                    us_dev,
                    np_i,
                    cop["m_pad"],
                )
                y_unpad = to_cl(queue, np.asarray(to_host(queue, y_dev))[:, :n_m])
                launch_opencl_2d(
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
                ).wait()
        u_all[r] = np.asarray(to_host(queue, u_dev), dtype=np.float64)
    return u_all


def _apply_real_smooth_orbits(
    q_modes: np.ndarray,
    plan: ProxyWindowedList1Plan,
    op_key: Literal["re", "im"],
    *,
    backend: Literal["loopty-c", "opencl"],
    queue: cl.CommandQueue | None,
    transform: str,
) -> np.ndarray:
    """Apply canonical :math:`B_d` smooth orbits to a single-RHS modal array."""
    return _apply_real_smooth_orbits_mrhs(
        q_modes[None],
        plan,
        op_key,
        backend=backend,
        queue=queue,
        transform=transform,
    )[0]


def build_cheb_tables_c(
    partition: BoxPartition, q_ord: int
) -> tuple[np.ndarray, ...]:
    """Evaluate per-axis 1D Chebyshev tables ``T_0..T_{q-1}`` once per point."""
    n_pts = len(partition.pts_sorted)
    inv_hh, one, two = (
        np.float64(2.0 / partition.h),
        np.float64(1.0),
        np.float64(2.0),
    )
    fn_tab = compile_cheb_table_c(q_ord, "float64")
    tables: list[np.ndarray] = []
    for a in range(partition.dim):
        t_ax = np.empty((n_pts, q_ord), dtype=np.float64)
        c_ax = np.ascontiguousarray(partition.box_centers[:, a], dtype=np.float64)
        fn_tab(partition.pts_axes[a], c_ax, partition.pt_box, inv_hh, one, two, t_ax)
        tables.append(t_ax)
    return tuple(tables)


def _ocl_cheb_common_args(
    queue: cl.CommandQueue,
    partition: BoxPartition,
    mode_axes: tuple[np.ndarray, ...],
    w_real: np.ndarray,
) -> tuple[dict[str, Any], Any]:
    """Build shared OpenCL arguments for dim-generic anterp/interp kernels."""
    offs_dev = to_cl(queue, partition.box_offsets)
    dim = partition.dim
    ctrs_3 = np.zeros((3, partition.n_boxes), dtype=np.float64)
    ctrs_3[:dim, :] = partition.box_centers.T
    args: dict[str, Any] = {
        "pts": to_cl(queue, _pad3_stack(partition.pts_axes, dtype=np.float64)),
        "weights": Rows(to_cl(queue, w_real), offsets=offs_dev),
        "box_pids": Rows(
            to_cl(queue, np.asarray(partition.box_pids.values)), offsets=offs_dev
        ),
        "box_centers": to_cl(queue, ctrs_3),
        "modes": to_cl(queue, _pad3_stack(mode_axes, dtype=np.int32)),
        "inv_half_h": np.float64(2.0 / partition.h),
    }
    return args, offs_dev


def _run_anterp_modes(
    partition: BoxPartition,
    mode_axes: tuple[np.ndarray, ...],
    q_ord: int,
    w_real: np.ndarray,
    *,
    backend: Literal["loopty-c", "opencl"],
    queue: cl.CommandQueue | None,
    transform: str,
    cheb_tables: tuple[np.ndarray, ...] | None = None,
) -> np.ndarray:
    """Anterpolate a real point-weight array onto Chebyshev modes *mode_axes*."""
    dim, n_boxes, n_m = partition.dim, partition.n_boxes, len(mode_axes[0])
    if backend == "loopty-c":
        tabs = (
            build_cheb_tables_c(partition, q_ord)
            if cheb_tables is None
            else cheb_tables
        )
        q_out = np.empty((n_boxes, n_m), dtype=np.float64)
        w_rows = Rows(
            np.ascontiguousarray(w_real, dtype=np.float64),
            offsets=partition.box_offsets,
        )
        compile_anterpolate_tab_c(dim, "float64")(
            *tabs[:dim],
            w_rows,
            partition.box_pids,
            *mode_axes[:dim],
            np.float64(0.0),
            q_out,
        )
        return q_out

    assert queue is not None
    _, cla = _require_pyopencl()
    dt = np.dtype(np.float64)
    q_dev = cla.empty(queue, (n_boxes, n_m), dtype=dt)
    args, _ = _ocl_cheb_common_args(queue, partition, mode_axes, w_real)
    args["q_out"] = q_dev
    launch_opencl_2d(
        lambda tk, wg=32, owg=1: unified_anterpolate_schedule(
            dim, q_ord, tk, wg, owg
        ),
        queue,
        transform,
        n_m,
        n_boxes,
        dt,
        args,
    ).wait()
    return np.asarray(to_host(queue, q_dev), dtype=np.float64)


def _run_interp_modes(
    partition: BoxPartition,
    mode_axes: tuple[np.ndarray, ...],
    q_ord: int,
    w_real: np.ndarray,
    u_modes: np.ndarray,
    k_zero: float,
    *,
    backend: Literal["loopty-c", "opencl"],
    queue: cl.CommandQueue | None,
    transform: str,
    cheb_tables: tuple[np.ndarray, ...] | None = None,
) -> np.ndarray:
    """Interpolate Chebyshev modal potentials *u_modes* back to points."""
    dim, n_pts = partition.dim, len(w_real)
    if backend == "loopty-c":
        tabs = (
            build_cheb_tables_c(partition, q_ord)
            if cheb_tables is None
            else cheb_tables
        )
        pot_out = np.empty(n_pts, dtype=np.float64)
        w_rows = Rows(
            np.ascontiguousarray(w_real, dtype=np.float64),
            offsets=partition.box_offsets,
        )
        p_rows = Rows(pot_out, offsets=partition.box_offsets)
        compile_interpolate_tab_c(dim, "float64")(
            *tabs[:dim],
            w_rows,
            partition.box_pids,
            *mode_axes[:dim],
            np.float64(k_zero),
            np.ascontiguousarray(u_modes, dtype=np.float64),
            p_rows,
        )
        return pot_out

    assert queue is not None
    _, cla = _require_pyopencl()
    dt = np.dtype(np.float64)
    pot_dev = cla.empty(queue, (n_pts,), dtype=dt)
    args, offs_dev = _ocl_cheb_common_args(queue, partition, mode_axes, w_real)
    args.update(
        k_smooth_zero=np.float64(k_zero),
        u_modes_t=to_cl(queue, np.ascontiguousarray(u_modes.T, dtype=np.float64)),
        pot_out=Rows(pot_dev, offsets=offs_dev),
    )
    tk = "cpu" if transform == "auto" else transform
    launch_opencl_1d(
        unified_interpolate_schedule(dim, q_ord, transform=tk), queue, dt, args
    ).wait()
    return np.asarray(to_host(queue, pot_dev), dtype=np.float64)


def _run_anterp_real(
    partition: BoxPartition,
    plan: ProxyWindowedList1Plan,
    w_real: np.ndarray,
    *,
    backend: Literal["loopty-c", "opencl"],
    queue: cl.CommandQueue | None,
    transform: str,
    cheb_tables: tuple[np.ndarray, ...] | None = None,
) -> np.ndarray:
    """Anterpolate real point weights onto *plan* Chebyshev modes."""
    return _run_anterp_modes(
        partition,
        plan.mode_axes,
        plan.q_ord,
        w_real,
        backend=backend,
        queue=queue,
        transform=transform,
        cheb_tables=cheb_tables,
    )


def _run_interp_real(
    partition: BoxPartition,
    plan: ProxyWindowedList1Plan,
    w_real: np.ndarray,
    u_modes: np.ndarray,
    k_zero: float,
    *,
    backend: Literal["loopty-c", "opencl"],
    queue: cl.CommandQueue | None,
    transform: str,
    cheb_tables: tuple[np.ndarray, ...] | None = None,
) -> np.ndarray:
    """Interpolate *plan* Chebyshev modal potentials back to points."""
    return _run_interp_modes(
        partition,
        plan.mode_axes,
        plan.q_ord,
        w_real,
        u_modes,
        k_zero,
        backend=backend,
        queue=queue,
        transform=transform,
        cheb_tables=cheb_tables,
    )


def _run_microcore_real(
    plan: ProxyWindowedList1Plan,
    w_real: np.ndarray,
    pot_in: np.ndarray,
    *,
    backend: Literal["loopty-c", "opencl"],
    queue: cl.CommandQueue | None,
    transform: str,
    precision: Literal["fp64", "fp32"] = "fp64",
) -> np.ndarray:
    """Add purely real short-range :math:`r < r_{\\mathrm{cut}}` Horner P2P."""
    sc, dim, r_cut = plan.subcell, plan.dim, plan.r_cut
    cg = sc.micro_chunks
    blk, deg_p1 = cg.blk, len(plan.window.poly_coeffs)
    is_mrhs = w_real.ndim == 2
    dt_str = (
        "float32" if (precision == "fp32" and backend == "loopty-c") else "float64"
    )
    dt = np.dtype(dt_str)
    eps_r2 = (
        max(1e-36, min(1e-28, (1e-6 * r_cut) ** 2))
        if dt_str == "float32"
        else max(1e-300, min(1e-28, (1e-12 * r_cut) ** 2))
    )
    inv_sc = 1.0 / (r_cut * r_cut) if dim == 2 else 1.0 / r_cut
    pre_sc = (-1.0 if dim == 2 else 1.0) / (4.0 * math.pi)
    params = np.array([r_cut * r_cut, inv_sc, pre_sc, eps_r2, 1.0, 0.0], dtype=dt)
    pts3 = _pad3_stack(cg.chunk_axes, dtype=dt)
    poly_a = np.ascontiguousarray(plan.window.poly_coeffs, dtype=dt)
    poly_b = (
        np.ascontiguousarray(plan.window.poly_coeffs_aux, dtype=dt)
        if plan.window.poly_coeffs_aux is not None
        else poly_a
    )
    poly2 = np.ascontiguousarray(np.stack([poly_a, poly_b], axis=0), dtype=dt)

    if backend == "loopty-c":
        w_2d = w_real if is_mrhs else w_real[:, None]
        pot_2d = pot_in if is_mrhs else pot_in[:, None]
        n_rhs = w_2d.shape[1]
        c_idx, l_idx = cg.pt_to_slot // blk, cg.pt_to_slot % blk
        cw = np.zeros((cg.n_chunks, n_rhs, blk), dtype=dt)
        cpot = np.zeros((cg.n_chunks, n_rhs, blk), dtype=dt)
        cw[c_idx, :, l_idx] = np.ascontiguousarray(w_2d[sc.order_c], dtype=dt)
        cpot[c_idx, :, l_idx] = np.ascontiguousarray(pot_2d[sc.order_c], dtype=dt)
        compile_microcore_short_c(dim, deg_p1, blk, dt_str)(
            pts3, cw, cg.chunk_nbrs, poly2, params, cpot
        )
        out_c = cpot[c_idx, :, l_idx].astype(np.float64, copy=False)[sc.inv_order_c]
        return np.ascontiguousarray(
            out_c if is_mrhs else out_c[:, 0], dtype=np.float64
        )

    if is_mrhs:
        return np.ascontiguousarray(
            np.column_stack(
                [
                    _run_microcore_real(
                        plan,
                        np.ascontiguousarray(w_real[:, r], dtype=np.float64),
                        np.ascontiguousarray(pot_in[:, r], dtype=np.float64),
                        backend=backend,
                        queue=queue,
                        transform=transform,
                        precision=precision,
                    )
                    for r in range(w_real.shape[1])
                ]
            ),
            dtype=np.float64,
        )

    assert queue is not None
    cw_flat = np.zeros(cg.n_chunks * blk, dtype=dt)
    cpot_flat = np.zeros(cg.n_chunks * blk, dtype=dt)
    cw_flat[cg.pt_to_slot] = np.ascontiguousarray(w_real[sc.order_c], dtype=dt)
    cpot_flat[cg.pt_to_slot] = np.ascontiguousarray(pot_in[sc.order_c], dtype=dt)
    pot_dev = to_cl(queue, cpot_flat.reshape(cg.n_chunks, blk))
    cnbr_dev = Rows(
        to_cl(queue, np.asarray(cg.chunk_nbrs.values)),
        offsets=to_cl(queue, np.asarray(cg.chunk_nbrs.offsets)),
    )
    launch_opencl_2d(
        lambda tk, wg=32, owg=1: unified_microcore_short_schedule(
            dim, deg_p1, tk, wg, owg
        ),
        queue,
        transform,
        blk,
        cg.n_chunks,
        dt,
        {
            "pts": to_cl(queue, pts3),
            "cw": to_cl(queue, cw_flat.reshape(cg.n_chunks, blk)),
            "cnbrs": cnbr_dev,
            "poly": to_cl(queue, poly2),
            "params": to_cl(queue, params),
            "pot_io": pot_dev,
        },
    ).wait()
    pot_host = np.asarray(to_host(queue, pot_dev), dtype=np.float64).ravel()
    return np.ascontiguousarray(
        pot_host[cg.pt_to_slot][sc.inv_order_c], dtype=np.float64
    )


def apply_proxy_list1(
    partition: BoxPartition,
    plan: ProxyWindowedList1Plan,
    weights_sorted: np.ndarray,
    *,
    backend: Literal["loopty-c", "opencl"] = "loopty-c",
    queue: cl.CommandQueue | None = None,
    transform: str = "auto",
    exclude_self: bool = True,
    precision: Literal["fp64", "fp32"] = "fp64",
) -> tuple[np.ndarray, dict[str, float]]:
    """Evaluate List-1 potentials via proxy-volume + micro-core short P2P."""
    if backend == "opencl":
        _require_pyopencl()
        if queue is None:
            raise ValueError(
                "apply_proxy_list1(backend='opencl') requires an OpenCL queue."
            )
    is_mrhs = weights_sorted.ndim == 2
    w_2d = weights_sorted if is_mrhs else weights_sorted[:, None]
    n_rhs = w_2d.shape[1]
    is_cplx_w, is_cplx_k = bool(np.iscomplexobj(w_2d)), plan.window.is_complex
    k_zero_val = plan.window.k_smooth_zero if exclude_self else 0.0

    t0 = time.perf_counter()
    w_re = np.ascontiguousarray(np.real(w_2d), dtype=np.float64)
    w_im = (
        np.ascontiguousarray(np.imag(w_2d), dtype=np.float64) if is_cplx_w else None
    )
    tabs = (
        build_cheb_tables_c(partition, plan.q_ord) if backend == "loopty-c" else None
    )

    def _anterp_all(w_arr: np.ndarray) -> np.ndarray:
        return np.stack(
            [
                _run_anterp_real(
                    partition,
                    plan,
                    np.ascontiguousarray(w_arr[:, r]),
                    backend=backend,
                    queue=queue,
                    transform=transform,
                    cheb_tables=tabs,
                )
                for r in range(n_rhs)
            ],
            axis=0,
        )

    q_re = _anterp_all(w_re)
    q_im = _anterp_all(w_im) if w_im is not None else None
    t1 = time.perf_counter()

    def _orbits(q_arr: np.ndarray, key: Literal["re", "im"]) -> np.ndarray:
        return _apply_real_smooth_orbits_mrhs(
            q_arr, plan, key, backend=backend, queue=queue, transform=transform
        )

    u_re = _orbits(q_re, "re")
    u_im = _orbits(q_re, "im") if is_cplx_k else None
    if q_im is not None:
        u_im_r = _orbits(q_im, "re")
        u_im = u_im_r if u_im is None else (u_im + u_im_r)
        if is_cplx_k:
            u_re = u_re - _orbits(q_im, "im")
    t2 = time.perf_counter()

    kz_re, kz_im = float(np.real(k_zero_val)), float(np.imag(k_zero_val))

    def _interp_all(w_arr: np.ndarray, u_arr: np.ndarray, kz: float) -> np.ndarray:
        return np.column_stack(
            [
                _run_interp_real(
                    partition,
                    plan,
                    np.ascontiguousarray(w_arr[:, r]),
                    u_arr[r],
                    kz,
                    backend=backend,
                    queue=queue,
                    transform=transform,
                    cheb_tables=tabs,
                )
                for r in range(n_rhs)
            ]
        )

    pot_re = _interp_all(w_re, u_re, kz_re)
    if w_im is not None and kz_im != 0.0:
        pot_re = pot_re + kz_im * w_im
    pot_im: np.ndarray | None = None
    if u_im is not None:
        pot_im = _interp_all(
            w_re if w_im is None else w_im, u_im, kz_im if w_im is None else kz_re
        )
        if w_im is not None and kz_im != 0.0:
            pot_im = pot_im - kz_im * w_re
    t3 = time.perf_counter()

    def _micro(w_arr: np.ndarray, p_arr: np.ndarray) -> np.ndarray:
        return _run_microcore_real(
            plan,
            w_arr if is_mrhs else np.ascontiguousarray(w_arr[:, 0]),
            p_arr if is_mrhs else np.ascontiguousarray(p_arr[:, 0]),
            backend=backend,
            queue=queue,
            transform=transform,
            precision=precision,
        )

    pot_re_out = _micro(w_re, pot_re)
    pot_im_out: np.ndarray | None = (
        None
        if pot_im is None
        else (
            _micro(w_im, pot_im)
            if w_im is not None
            else (pot_im if is_mrhs else np.ascontiguousarray(pot_im[:, 0]))
        )
    )
    t4 = time.perf_counter()

    pot = (pot_re_out + 1j * pot_im_out) if pot_im_out is not None else pot_re_out
    if not exclude_self:
        if plan.dim == 1:
            pot = (
                pot
                + float(np.real(plan.window.eval_short(np.array([0.0]))[0]))
                * weights_sorted
            )
        else:
            raise ValueError(
                "exclude_self=False is only defined for finite self-kernels "
                "(dim=1); 2D/3D point kernels are singular at r=0"
            )
    return pot, {
        "anterp_ms": (t1 - t0) * 1e3,
        "smooth_orbit_ms": (t2 - t1) * 1e3,
        "interp_ms": (t3 - t2) * 1e3,
        "micro_p2p_ms": (t4 - t3) * 1e3,
        "total_list1_ms": (t4 - t0) * 1e3,
    }
