# SPDX-License-Identifier: MIT
"""Windowed proxy-volume List-1 execution (anterp, orbits, interp, micro-core)."""

from __future__ import annotations

import math
import time
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
from loopty import Rows

from volumential._runtime.device import to_host
from volumential.fmm.unified_boxcode.kernels import (
    compile_anterpolate_tab_c,
    compile_cheb_table_c,
    compile_interpolate_tab_c,
    compile_microcore_short_c,
    compile_microcore_short_mrhs_c,
    launch_opencl_1d,
    launch_opencl_2d,
    to_cl,
    unified_anterpolate_schedule,
    unified_interpolate_schedule,
    unified_microcore_short_schedule,
)
from volumential.fmm.unified_boxcode.proxy_list1._plan import (
    _apply_real_smooth_orbits,
    _apply_real_smooth_orbits_mrhs,
)
from volumential.fmm.unified_boxcode.proxy_list1._types import (
    BoxPartition,
    ProxyWindowedList1Plan,
    _require_pyopencl,
)


if TYPE_CHECKING:
    import pyopencl as cl


def build_cheb_tables_c(
    partition: BoxPartition, q_ord: int
) -> tuple[np.ndarray, ...]:
    """Evaluate per-axis 1D Chebyshev tables ``T_0..T_{q-1}`` once per point."""
    n_pts = len(partition.pts_sorted)
    inv_hh = np.float64(2.0 / partition.h)
    one = np.float64(1.0)
    two = np.float64(2.0)
    fn_tab = compile_cheb_table_c(q_ord, "float64")
    tables: list[np.ndarray] = []
    for a in range(partition.dim):
        t_ax = np.empty((n_pts, q_ord), dtype=np.float64)
        c_ax = np.ascontiguousarray(partition.box_centers[:, a], dtype=np.float64)
        fn_tab(partition.pts_axes[a], c_ax, partition.pt_box, inv_hh, one, two, t_ax)
        tables.append(t_ax)
    return tuple(tables)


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
    """Anterpolate a real point-weight array onto leaf Chebyshev modes."""
    dim = partition.dim
    n_boxes = partition.n_boxes
    n_m = len(plan.modes)
    inv_hh = 2.0 / partition.h
    q_out = np.empty((n_boxes, n_m), dtype=np.float64)

    if backend == "loopty-c":
        tabs = (
            build_cheb_tables_c(partition, plan.q_ord)
            if cheb_tables is None
            else cheb_tables
        )
        fn = compile_anterpolate_tab_c(dim, "float64")
        w_rows = Rows(w_real, offsets=partition.box_offsets)
        zero = np.float64(0.0)
        if dim == 1:
            fn(tabs[0], w_rows, partition.box_pids, plan.mode_axes[0], zero, q_out)
        elif dim == 2:
            fn(
                tabs[0],
                tabs[1],
                w_rows,
                partition.box_pids,
                plan.mode_axes[0],
                plan.mode_axes[1],
                zero,
                q_out,
            )
        else:
            fn(
                tabs[0],
                tabs[1],
                tabs[2],
                w_rows,
                partition.box_pids,
                plan.mode_axes[0],
                plan.mode_axes[1],
                plan.mode_axes[2],
                zero,
                q_out,
            )
        return q_out

    _, cla = _require_pyopencl()
    assert queue is not None
    dt = np.dtype(np.float64)
    offs_dev = to_cl(queue, partition.box_offsets)
    q_dev = cla.empty(queue, (n_boxes, n_m), dtype=dt)
    args: dict[str, Any] = {
        "pts_x": Rows(to_cl(queue, partition.pts_axes[0]), offsets=offs_dev),
        "weights": Rows(to_cl(queue, w_real), offsets=offs_dev),
        "box_centers": to_cl(queue, partition.box_centers),
        "mode_ix": to_cl(queue, plan.mode_axes[0]),
        "inv_half_h": np.float64(inv_hh),
        "q_out": q_dev,
    }
    if dim >= 2:
        args["pts_y"] = Rows(to_cl(queue, partition.pts_axes[1]), offsets=offs_dev)
        args["mode_iy"] = to_cl(queue, plan.mode_axes[1])
    if dim == 3:
        args["pts_z"] = Rows(to_cl(queue, partition.pts_axes[2]), offsets=offs_dev)
        args["mode_iz"] = to_cl(queue, plan.mode_axes[2])
    evt = launch_opencl_2d(
        lambda tk, wg=32, owg=1: unified_anterpolate_schedule(
            dim, plan.q_ord, tk, wg, owg
        ),
        queue,
        transform,
        n_m,
        n_boxes,
        dt,
        args,
    )
    evt.wait()
    return np.asarray(to_host(queue, q_dev), dtype=np.float64)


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
    """Interpolate real leaf Chebyshev modal potentials back to points."""
    dim = partition.dim
    n_pts = len(w_real)
    inv_hh = 2.0 / partition.h
    pot_out = np.empty(n_pts, dtype=np.float64)

    if backend == "loopty-c":
        tabs = (
            build_cheb_tables_c(partition, plan.q_ord)
            if cheb_tables is None
            else cheb_tables
        )
        fn = compile_interpolate_tab_c(dim, "float64")
        w_rows = Rows(w_real, offsets=partition.box_offsets)
        p_rows = Rows(pot_out, offsets=partition.box_offsets)
        u_contig = np.ascontiguousarray(u_modes, dtype=np.float64)
        kz = np.float64(k_zero)
        if dim == 1:
            fn(
                tabs[0],
                w_rows,
                partition.box_pids,
                plan.mode_axes[0],
                kz,
                u_contig,
                p_rows,
            )
        elif dim == 2:
            fn(
                tabs[0],
                tabs[1],
                w_rows,
                partition.box_pids,
                plan.mode_axes[0],
                plan.mode_axes[1],
                kz,
                u_contig,
                p_rows,
            )
        else:
            fn(
                tabs[0],
                tabs[1],
                tabs[2],
                w_rows,
                partition.box_pids,
                plan.mode_axes[0],
                plan.mode_axes[1],
                plan.mode_axes[2],
                kz,
                u_contig,
                p_rows,
            )
        return pot_out

    u_modes_t = np.ascontiguousarray(u_modes.T, dtype=np.float64)
    c_axes = [
        np.ascontiguousarray(partition.box_centers[:, a], dtype=np.float64)
        for a in range(dim)
    ]

    _, cla = _require_pyopencl()
    assert queue is not None
    dt = np.dtype(np.float64)
    offs_dev = to_cl(queue, partition.box_offsets)
    pot_dev = cla.empty(queue, (n_pts,), dtype=dt)
    args: dict[str, Any] = {
        "pts_x": Rows(to_cl(queue, partition.pts_axes[0]), offsets=offs_dev),
        "weights": Rows(to_cl(queue, w_real), offsets=offs_dev),
        "box_cx": to_cl(queue, c_axes[0]),
        "mode_ix": to_cl(queue, plan.mode_axes[0]),
        "inv_half_h": np.float64(inv_hh),
        "k_smooth_zero": np.float64(k_zero),
        "u_modes_t": to_cl(queue, u_modes_t),
        "pot_out": Rows(pot_dev, offsets=offs_dev),
    }
    if dim >= 2:
        args["pts_y"] = Rows(to_cl(queue, partition.pts_axes[1]), offsets=offs_dev)
        args["box_cy"] = to_cl(queue, c_axes[1])
        args["mode_iy"] = to_cl(queue, plan.mode_axes[1])
    if dim == 3:
        args["pts_z"] = Rows(to_cl(queue, partition.pts_axes[2]), offsets=offs_dev)
        args["box_cz"] = to_cl(queue, c_axes[2])
        args["mode_iz"] = to_cl(queue, plan.mode_axes[2])
    tk = "cpu" if transform == "auto" else transform
    sched = unified_interpolate_schedule(dim, plan.q_ord, transform=tk)
    evt = launch_opencl_1d(sched, queue, dt, args)
    evt.wait()
    return np.asarray(to_host(queue, pot_dev), dtype=np.float64)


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
    sc = plan.subcell
    cg = sc.micro_chunks
    dim = plan.dim
    blk = cg.blk
    r_cut = plan.r_cut
    deg_p1 = len(plan.window.poly_coeffs)
    is_mrhs = w_real.ndim == 2
    dt_str = (
        "float32" if (precision == "fp32" and backend == "loopty-c") else "float64"
    )
    dt = np.dtype(dt_str)
    if dt_str == "float32":
        eps_r2_val = max(1e-36, min(1e-28, (1e-6 * r_cut) ** 2))
    else:
        eps_r2_val = max(1e-300, min(1e-28, (1e-12 * r_cut) ** 2))
    eps_r2 = dt.type(eps_r2_val)
    one = dt.type(1.0)
    zero = dt.type(0.0)
    c_axes = [
        np.ascontiguousarray(a, dtype=dt) if a.dtype != dt else a
        for a in cg.chunk_axes
    ]

    if is_mrhs:
        n_rhs = w_real.shape[1]
        w_c = np.ascontiguousarray(w_real[sc.order_c], dtype=dt)
        pot_c = np.ascontiguousarray(pot_in[sc.order_c], dtype=dt)
        cw = np.zeros((cg.n_chunks, n_rhs, blk), dtype=dt)
        cpot = np.zeros((cg.n_chunks, n_rhs, blk), dtype=dt)
        c_idx = cg.pt_to_slot // blk
        l_idx = cg.pt_to_slot % blk
        cw[c_idx, :, l_idx] = w_c
        cpot[c_idx, :, l_idx] = pot_c

        if backend == "loopty-c" and dim in (2, 3):
            fn = compile_microcore_short_mrhs_c(dim, deg_p1, blk, dt_str)
            if dim == 2:
                assert plan.window.poly_coeffs_aux is not None
                fn(
                    c_axes[0],
                    c_axes[1],
                    cw,
                    cg.chunk_nbrs,
                    np.ascontiguousarray(plan.window.poly_coeffs, dtype=dt),
                    np.ascontiguousarray(plan.window.poly_coeffs_aux, dtype=dt),
                    dt.type(r_cut * r_cut),
                    dt.type(1.0 / (r_cut * r_cut)),
                    dt.type(-1.0 / (4.0 * math.pi)),
                    eps_r2,
                    one,
                    zero,
                    cpot,
                )
            else:
                fn(
                    c_axes[0],
                    c_axes[1],
                    c_axes[2],
                    cw,
                    cg.chunk_nbrs,
                    np.ascontiguousarray(plan.window.poly_coeffs, dtype=dt),
                    dt.type(r_cut * r_cut),
                    dt.type(1.0 / r_cut),
                    dt.type(1.0 / (4.0 * math.pi)),
                    eps_r2,
                    one,
                    zero,
                    cpot,
                )
            out_c = cpot[c_idx, :, l_idx].astype(np.float64, copy=False)
            return np.ascontiguousarray(out_c[sc.inv_order_c], dtype=np.float64)

        out_cols = [
            _run_microcore_real(
                plan,
                np.ascontiguousarray(w_real[:, r], dtype=np.float64),
                np.ascontiguousarray(pot_in[:, r], dtype=np.float64),
                backend=backend,
                queue=queue,
                transform=transform,
                precision=precision,
            )
            for r in range(n_rhs)
        ]
        return np.ascontiguousarray(np.column_stack(out_cols), dtype=np.float64)

    w_c = np.ascontiguousarray(w_real[sc.order_c], dtype=dt)
    pot_c = np.ascontiguousarray(pot_in[sc.order_c], dtype=dt)
    cw_flat = np.zeros(cg.n_chunks * blk, dtype=dt)
    cpot_flat = np.zeros(cg.n_chunks * blk, dtype=dt)
    cw_flat[cg.pt_to_slot] = w_c
    cpot_flat[cg.pt_to_slot] = pot_c
    cw_2d = cw_flat.reshape(cg.n_chunks, blk)
    cpot_2d = cpot_flat.reshape(cg.n_chunks, blk)

    if backend == "loopty-c":
        fn = compile_microcore_short_c(dim, deg_p1, blk, dt_str)
        if dim == 1:
            fn(
                c_axes[0],
                cw_2d,
                cg.chunk_nbrs,
                np.ascontiguousarray(plan.window.poly_coeffs, dtype=dt),
                dt.type(r_cut * r_cut),
                dt.type(1.0 / r_cut),
                eps_r2,
                one,
                zero,
                cpot_2d,
            )
        elif dim == 2:
            assert plan.window.poly_coeffs_aux is not None
            fn(
                c_axes[0],
                c_axes[1],
                cw_2d,
                cg.chunk_nbrs,
                np.ascontiguousarray(plan.window.poly_coeffs, dtype=dt),
                np.ascontiguousarray(plan.window.poly_coeffs_aux, dtype=dt),
                dt.type(r_cut * r_cut),
                dt.type(1.0 / (r_cut * r_cut)),
                dt.type(-1.0 / (4.0 * math.pi)),
                eps_r2,
                one,
                zero,
                cpot_2d,
            )
        else:
            fn(
                c_axes[0],
                c_axes[1],
                c_axes[2],
                cw_2d,
                cg.chunk_nbrs,
                np.ascontiguousarray(plan.window.poly_coeffs, dtype=dt),
                dt.type(r_cut * r_cut),
                dt.type(1.0 / r_cut),
                dt.type(1.0 / (4.0 * math.pi)),
                eps_r2,
                one,
                zero,
                cpot_2d,
            )
        out_c = cpot_flat[cg.pt_to_slot].astype(np.float64, copy=False)
        return np.ascontiguousarray(out_c[sc.inv_order_c], dtype=np.float64)

    assert queue is not None
    cnbr_dev = Rows(
        to_cl(queue, np.asarray(cg.chunk_nbrs.values)),
        offsets=to_cl(queue, np.asarray(cg.chunk_nbrs.offsets)),
    )
    pot_dev = to_cl(queue, cpot_2d)
    cx_dev = [to_cl(queue, a) for a in c_axes]
    args: dict[str, Any] = {
        "cx": cx_dev[0],
        "cw": to_cl(queue, cw_2d),
        "cnbrs": cnbr_dev,
        "r_cut2": dt.type(r_cut * r_cut),
        "eps_r2": eps_r2,
        "one": one,
        "zero": zero,
        "pot_io": pot_dev,
    }
    if dim == 1:
        args["poly_c"] = to_cl(
            queue, np.ascontiguousarray(plan.window.poly_coeffs, dtype=dt)
        )
        args["inv_rcut"] = dt.type(1.0 / r_cut)
    elif dim == 2:
        assert plan.window.poly_coeffs_aux is not None
        args["cy"] = cx_dev[1]
        args["poly_log"] = to_cl(
            queue, np.ascontiguousarray(plan.window.poly_coeffs, dtype=dt)
        )
        args["poly_reg"] = to_cl(
            queue, np.ascontiguousarray(plan.window.poly_coeffs_aux, dtype=dt)
        )
        args["inv_rcut2"] = dt.type(1.0 / (r_cut * r_cut))
        args["neg_inv_4pi"] = dt.type(-1.0 / (4.0 * math.pi))
    else:
        args["cy"] = cx_dev[1]
        args["cz"] = cx_dev[2]
        args["poly_c"] = to_cl(
            queue, np.ascontiguousarray(plan.window.poly_coeffs, dtype=dt)
        )
        args["inv_rcut"] = dt.type(1.0 / r_cut)
        args["inv_4pi"] = dt.type(1.0 / (4.0 * math.pi))
    evt = launch_opencl_2d(
        lambda tk, wg=32, owg=1: unified_microcore_short_schedule(
            dim, deg_p1, tk, wg, owg
        ),
        queue,
        transform,
        blk,
        cg.n_chunks,
        dt,
        args,
    )
    evt.wait()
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
    """Evaluate List-1 potentials via Windowed Proxy-Volume + Micro-Core Short P2P.

    Handles both real (Laplace/Yukawa) and complex (Helmholtz or complex
    weights) problems, and both single-RHS ``(n_pts,)`` and multi-RHS
    ``(n_pts, n_rhs)`` weight arrays.  Even for complex Helmholtz, the
    short-range micro-core kernel is purely real.
    """
    if backend == "opencl":
        _require_pyopencl()
        if queue is None:
            raise ValueError(
                "apply_proxy_list1(backend='opencl') requires an OpenCL queue."
            )
    is_mrhs = weights_sorted.ndim == 2
    is_cplx_w = bool(np.iscomplexobj(weights_sorted))
    is_cplx_k = plan.window.is_complex
    k_zero_val = plan.window.k_smooth_zero if exclude_self else 0.0

    t0 = time.perf_counter()
    w_re = np.ascontiguousarray(np.real(weights_sorted), dtype=np.float64)
    w_im = (
        np.ascontiguousarray(np.imag(weights_sorted), dtype=np.float64)
        if is_cplx_w
        else None
    )
    cheb_tabs = (
        build_cheb_tables_c(partition, plan.q_ord)
        if backend == "loopty-c"
        else None
    )

    if not is_mrhs:
        q_re = _run_anterp_real(
            partition,
            plan,
            w_re,
            backend=backend,
            queue=queue,
            transform=transform,
            cheb_tables=cheb_tabs,
        )
        q_im = (
            _run_anterp_real(
                partition,
                plan,
                w_im,
                backend=backend,
                queue=queue,
                transform=transform,
                cheb_tables=cheb_tabs,
            )
            if w_im is not None
            else None
        )
        t1 = time.perf_counter()

        u_re = _apply_real_smooth_orbits(
            q_re, plan, "re", backend=backend, queue=queue, transform=transform
        )
        u_im: np.ndarray | None = None
        if is_cplx_k:
            u_im = _apply_real_smooth_orbits(
                q_re, plan, "im", backend=backend, queue=queue, transform=transform
            )
        if q_im is not None:
            u_im_from_re = _apply_real_smooth_orbits(
                q_im, plan, "re", backend=backend, queue=queue, transform=transform
            )
            u_im = u_im_from_re if u_im is None else (u_im + u_im_from_re)
            if is_cplx_k:
                u_re = u_re - _apply_real_smooth_orbits(
                    q_im,
                    plan,
                    "im",
                    backend=backend,
                    queue=queue,
                    transform=transform,
                )
        t2 = time.perf_counter()

        kz_re = float(np.real(k_zero_val))
        kz_im = float(np.imag(k_zero_val))
        pot_re = _run_interp_real(
            partition,
            plan,
            w_re,
            u_re,
            kz_re,
            backend=backend,
            queue=queue,
            transform=transform,
            cheb_tables=cheb_tabs,
        )
        if w_im is not None and kz_im != 0.0:
            pot_re = pot_re + kz_im * w_im

        pot_im: np.ndarray | None = None
        if u_im is not None:
            pot_im = _run_interp_real(
                partition,
                plan,
                w_re if w_im is None else w_im,
                u_im,
                kz_im if w_im is None else kz_re,
                backend=backend,
                queue=queue,
                transform=transform,
                cheb_tables=cheb_tabs,
            )
            if w_im is not None and kz_im != 0.0:
                pot_im = pot_im - kz_im * w_re
        t3 = time.perf_counter()

        pot_re = _run_microcore_real(
            plan,
            w_re,
            pot_re,
            backend=backend,
            queue=queue,
            transform=transform,
            precision=precision,
        )
        if w_im is not None:
            assert pot_im is not None
            pot_im = _run_microcore_real(
                plan,
                w_im,
                pot_im,
                backend=backend,
                queue=queue,
                transform=transform,
                precision=precision,
            )
        t4 = time.perf_counter()
    else:
        n_rhs = w_re.shape[1]
        q_re = np.stack(
            [
                _run_anterp_real(
                    partition,
                    plan,
                    np.ascontiguousarray(w_re[:, r]),
                    backend=backend,
                    queue=queue,
                    transform=transform,
                    cheb_tables=cheb_tabs,
                )
                for r in range(n_rhs)
            ],
            axis=0,
        )
        q_im = (
            np.stack(
                [
                    _run_anterp_real(
                        partition,
                        plan,
                        np.ascontiguousarray(w_im[:, r]),
                        backend=backend,
                        queue=queue,
                        transform=transform,
                        cheb_tables=cheb_tabs,
                    )
                    for r in range(n_rhs)
                ],
                axis=0,
            )
            if w_im is not None
            else None
        )
        t1 = time.perf_counter()

        u_re = _apply_real_smooth_orbits_mrhs(
            q_re, plan, "re", backend=backend, queue=queue, transform=transform
        )
        u_im = None
        if is_cplx_k:
            u_im = _apply_real_smooth_orbits_mrhs(
                q_re, plan, "im", backend=backend, queue=queue, transform=transform
            )
        if q_im is not None:
            u_im_from_re = _apply_real_smooth_orbits_mrhs(
                q_im, plan, "re", backend=backend, queue=queue, transform=transform
            )
            u_im = u_im_from_re if u_im is None else (u_im + u_im_from_re)
            if is_cplx_k:
                u_re = u_re - _apply_real_smooth_orbits_mrhs(
                    q_im,
                    plan,
                    "im",
                    backend=backend,
                    queue=queue,
                    transform=transform,
                )
        t2 = time.perf_counter()

        kz_re = float(np.real(k_zero_val))
        kz_im = float(np.imag(k_zero_val))
        pot_re = np.column_stack(
            [
                _run_interp_real(
                    partition,
                    plan,
                    np.ascontiguousarray(w_re[:, r]),
                    u_re[r],
                    kz_re,
                    backend=backend,
                    queue=queue,
                    transform=transform,
                    cheb_tables=cheb_tabs,
                )
                for r in range(n_rhs)
            ]
        )
        if w_im is not None and kz_im != 0.0:
            pot_re = pot_re + kz_im * w_im

        pot_im = None
        if u_im is not None:
            pot_im = np.column_stack(
                [
                    _run_interp_real(
                        partition,
                        plan,
                        np.ascontiguousarray(
                            w_re[:, r] if w_im is None else w_im[:, r]
                        ),
                        u_im[r],
                        kz_im if w_im is None else kz_re,
                        backend=backend,
                        queue=queue,
                        transform=transform,
                        cheb_tables=cheb_tabs,
                    )
                    for r in range(n_rhs)
                ]
            )
            if w_im is not None and kz_im != 0.0:
                pot_im = pot_im - kz_im * w_re
        t3 = time.perf_counter()

        pot_re = _run_microcore_real(
            plan,
            w_re,
            pot_re,
            backend=backend,
            queue=queue,
            transform=transform,
            precision=precision,
        )
        if w_im is not None:
            assert pot_im is not None
            pot_im = _run_microcore_real(
                plan,
                w_im,
                pot_im,
                backend=backend,
                queue=queue,
                transform=transform,
                precision=precision,
            )
        t4 = time.perf_counter()

    pot = (pot_re + 1j * pot_im) if pot_im is not None else pot_re
    if not exclude_self:
        if plan.dim == 1:
            k_short_zero = float(
                np.real(plan.window.eval_short(np.array([0.0]))[0])
            )
            pot = pot + k_short_zero * weights_sorted
        else:
            raise ValueError(
                "exclude_self=False is only defined for finite self-kernels "
                "(dim=1); 2D/3D point kernels are singular at r=0"
            )
    stages = {
        "anterp_ms": (t1 - t0) * 1e3,
        "smooth_orbit_ms": (t2 - t1) * 1e3,
        "interp_ms": (t3 - t2) * 1e3,
        "micro_p2p_ms": (t4 - t3) * 1e3,
        "total_list1_ms": (t4 - t0) * 1e3,
    }
    return pot, stages
