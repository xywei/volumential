# SPDX-License-Identifier: MIT
"""Direct and proxy-windowed List-1 evaluators for layer potentials."""

from __future__ import annotations

import math
import time

import numpy as np
from scipy.spatial import KDTree as cKDTree

from volumential.fmm.unified_boxcode._local_ball_kernels import (
    compile_direct_p2p_2d_laplace_mrhs_c,
    compile_direct_p2p_2d_stokeslet_c,
    compile_direct_p2p_2d_stokeslet_mrhs_c,
    compile_direct_p2p_3d_stokeslet_c,
    compile_direct_p2p_3d_stokeslet_mrhs_c,
    compile_direct_p2p_dl_3d_c,
    compile_microcore_short_2d_stokeslet_c,
    compile_microcore_short_2d_stokeslet_mrhs_c,
    compile_microcore_short_3d_stokeslet_c,
    compile_microcore_short_3d_stokeslet_mrhs_c,
)
from volumential.fmm.unified_boxcode.local_ball_layer.far_field import (
    _interp_cheb_grad_c,
)
from volumential.fmm.unified_boxcode.local_ball_layer.local_ball import (
    _eval_dl_kernel_2d,
)
from volumential.fmm.unified_boxcode.proxy_list1 import (
    BoxPartition,
    ProxyWindowedList1Plan,
    _apply_real_smooth_orbits_mrhs,
    _run_anterp_real,
)
from volumential.fmm.unified_boxcode.windows import KernelKind


def _apply_direct_2d_laplace_mrhs(
    partition: BoxPartition,
    w_sorted: np.ndarray,
    *,
    min_r: float | None = None,
) -> tuple[np.ndarray, float]:
    """Zero-gather AVX-512 2D Laplace multi-RHS direct List-1 P2P."""
    t0 = time.perf_counter()
    cg = partition.direct_chunks
    blk = cg.blk
    n_rhs = w_sorted.shape[1]
    c_idx = cg.pt_to_slot // blk
    l_idx = cg.pt_to_slot % blk
    eps_r2 = max(1e-28, 0.0 if min_r is None else float(min_r) * float(min_r))

    def _run_real(wr: np.ndarray) -> np.ndarray:
        cw = np.zeros((cg.n_chunks, n_rhs, blk), dtype=np.float64)
        cw[c_idx, :, l_idx] = wr
        out_c = np.empty((cg.n_chunks, n_rhs, blk), dtype=np.float64)
        compile_direct_p2p_2d_laplace_mrhs_c(blk, "float64")(
            cg.chunk_axes[0],
            cg.chunk_axes[1],
            cw,
            cg.chunk_nbrs,
            np.float64(-1.0 / (4.0 * math.pi)),
            np.float64(eps_r2),
            np.float64(1.0),
            np.float64(0.0),
            out_c,
        )
        return np.ascontiguousarray(out_c[c_idx, :, l_idx], dtype=np.float64)

    p_re = _run_real(np.ascontiguousarray(np.real(w_sorted), dtype=np.float64))
    if np.iscomplexobj(w_sorted):
        p_im = _run_real(np.ascontiguousarray(np.imag(w_sorted), dtype=np.float64))
        pot: np.ndarray = p_re + 1j * p_im
    else:
        pot = p_re
    return pot, (time.perf_counter() - t0) * 1e3


def _apply_direct_stokeslet_list1(
    partition: BoxPartition,
    f_sorted: np.ndarray,
    *,
    min_r: float | None = None,
) -> tuple[np.ndarray, float]:
    """Zero-gather AVX-512 2D/3D Stokeslet direct List-1 P2P with ``r_ball`` mask."""
    t0 = time.perf_counter()
    dim = partition.dim
    cg = partition.direct_chunks
    blk = cg.blk
    eps_r2 = max(1e-28, 0.0 if min_r is None else float(min_r) * float(min_r))
    c_idx = cg.pt_to_slot // blk
    l_idx = cg.pt_to_slot % blk

    if dim == 2:
        if f_sorted.ndim == 3:
            n_rhs = int(f_sorted.shape[2])
            cfx = np.zeros((cg.n_chunks, n_rhs, blk), dtype=np.float64)
            cfy = np.zeros((cg.n_chunks, n_rhs, blk), dtype=np.float64)
            cfx[c_idx, :, l_idx] = f_sorted[:, 0, :]
            cfy[c_idx, :, l_idx] = f_sorted[:, 1, :]
            ux = np.empty((cg.n_chunks, n_rhs, blk), dtype=np.float64)
            uy = np.empty((cg.n_chunks, n_rhs, blk), dtype=np.float64)
            compile_direct_p2p_2d_stokeslet_mrhs_c(blk, "float64")(
                cg.chunk_axes[0],
                cg.chunk_axes[1],
                cfx,
                cfy,
                cg.chunk_nbrs,
                np.float64(1.0 / (4.0 * math.pi)),
                np.float64(-0.5),
                np.float64(eps_r2),
                np.float64(1.0),
                np.float64(0.0),
                ux,
                uy,
            )
            out = np.empty_like(f_sorted, dtype=np.float64)
            out[:, 0, :] = ux[c_idx, :, l_idx]
            out[:, 1, :] = uy[c_idx, :, l_idx]
            return out, (time.perf_counter() - t0) * 1e3

        cfx_f = np.zeros(cg.n_chunks * blk, dtype=np.float64)
        cfy_f = np.zeros(cg.n_chunks * blk, dtype=np.float64)
        cfx_f[cg.pt_to_slot] = f_sorted[:, 0]
        cfy_f[cg.pt_to_slot] = f_sorted[:, 1]
        ux_2d = np.empty((cg.n_chunks, blk), dtype=np.float64)
        uy_2d = np.empty((cg.n_chunks, blk), dtype=np.float64)
        compile_direct_p2p_2d_stokeslet_c(blk, "float64")(
            cg.chunk_axes[0],
            cg.chunk_axes[1],
            cfx_f.reshape(cg.n_chunks, blk),
            cfy_f.reshape(cg.n_chunks, blk),
            cg.chunk_nbrs,
            np.float64(1.0 / (4.0 * math.pi)),
            np.float64(-0.5),
            np.float64(eps_r2),
            np.float64(1.0),
            np.float64(0.0),
            ux_2d,
            uy_2d,
        )
        out = np.empty_like(f_sorted, dtype=np.float64)
        out[:, 0] = ux_2d.ravel()[cg.pt_to_slot]
        out[:, 1] = uy_2d.ravel()[cg.pt_to_slot]
        return out, (time.perf_counter() - t0) * 1e3

    if f_sorted.ndim == 3:
        n_rhs = int(f_sorted.shape[2])
        cfx = np.zeros((cg.n_chunks, n_rhs, blk), dtype=np.float64)
        cfy = np.zeros((cg.n_chunks, n_rhs, blk), dtype=np.float64)
        cfz = np.zeros((cg.n_chunks, n_rhs, blk), dtype=np.float64)
        cfx[c_idx, :, l_idx] = f_sorted[:, 0, :]
        cfy[c_idx, :, l_idx] = f_sorted[:, 1, :]
        cfz[c_idx, :, l_idx] = f_sorted[:, 2, :]
        ux = np.empty((cg.n_chunks, n_rhs, blk), dtype=np.float64)
        uy = np.empty((cg.n_chunks, n_rhs, blk), dtype=np.float64)
        uz = np.empty((cg.n_chunks, n_rhs, blk), dtype=np.float64)
        compile_direct_p2p_3d_stokeslet_mrhs_c(blk, "float64")(
            cg.chunk_axes[0],
            cg.chunk_axes[1],
            cg.chunk_axes[2],
            cfx,
            cfy,
            cfz,
            cg.chunk_nbrs,
            np.float64(1.0 / (8.0 * math.pi)),
            np.float64(eps_r2),
            np.float64(1.0),
            np.float64(0.0),
            ux,
            uy,
            uz,
        )
        out = np.empty_like(f_sorted, dtype=np.float64)
        out[:, 0, :] = ux[c_idx, :, l_idx]
        out[:, 1, :] = uy[c_idx, :, l_idx]
        out[:, 2, :] = uz[c_idx, :, l_idx]
        return out, (time.perf_counter() - t0) * 1e3

    cfx_f = np.zeros(cg.n_chunks * blk, dtype=np.float64)
    cfy_f = np.zeros(cg.n_chunks * blk, dtype=np.float64)
    cfz_f = np.zeros(cg.n_chunks * blk, dtype=np.float64)
    cfx_f[cg.pt_to_slot] = f_sorted[:, 0]
    cfy_f[cg.pt_to_slot] = f_sorted[:, 1]
    cfz_f[cg.pt_to_slot] = f_sorted[:, 2]
    ux_2d = np.empty((cg.n_chunks, blk), dtype=np.float64)
    uy_2d = np.empty((cg.n_chunks, blk), dtype=np.float64)
    uz_2d = np.empty((cg.n_chunks, blk), dtype=np.float64)
    compile_direct_p2p_3d_stokeslet_c(blk, "float64")(
        cg.chunk_axes[0],
        cg.chunk_axes[1],
        cg.chunk_axes[2],
        cfx_f.reshape(cg.n_chunks, blk),
        cfy_f.reshape(cg.n_chunks, blk),
        cfz_f.reshape(cg.n_chunks, blk),
        cg.chunk_nbrs,
        np.float64(1.0 / (8.0 * math.pi)),
        np.float64(eps_r2),
        np.float64(1.0),
        np.float64(0.0),
        ux_2d,
        uy_2d,
        uz_2d,
    )
    out = np.empty_like(f_sorted, dtype=np.float64)
    out[:, 0] = ux_2d.ravel()[cg.pt_to_slot]
    out[:, 1] = uy_2d.ravel()[cg.pt_to_slot]
    out[:, 2] = uz_2d.ravel()[cg.pt_to_slot]
    return out, (time.perf_counter() - t0) * 1e3


def _apply_proxy_stokeslet_list1(
    partition: BoxPartition,
    plan: ProxyWindowedList1Plan,
    f_sorted: np.ndarray,
    val_tabs: tuple[np.ndarray, ...],
    deriv_tabs: tuple[np.ndarray, ...],
) -> tuple[np.ndarray, float]:
    """Evaluate 2D/3D Stokeslet List-1 via ``(d+1)``-Laplace proxy + micro-core."""
    t0 = time.perf_counter()
    dim = partition.dim
    pts = partition.pts_sorted
    is_mrhs = f_sorted.ndim == 3
    n_pts = len(pts)
    n_rhs = int(f_sorted.shape[2]) if is_mrhs else 1
    f_3d = f_sorted[:, :, None] if not is_mrhs else f_sorted  # (N, dim, K)
    n_ch_per_rhs = dim + 1

    # 1. Build (d+1) scalar Laplace channels per RHS: (f_0, ..., f_{d-1}, y . f)
    ydotf = np.zeros((n_pts, n_rhs), dtype=np.float64)
    for a in range(dim):
        ydotf += pts[:, a : a + 1] * f_3d[:, a, :]
    ch_w = np.empty((n_pts, n_ch_per_rhs * n_rhs), dtype=np.float64)
    for r in range(n_rhs):
        for a in range(dim):
            ch_w[:, n_ch_per_rhs * r + a] = f_3d[:, a, r]
        ch_w[:, n_ch_per_rhs * r + dim] = ydotf[:, r]

    # 2. Smooth proxy-volume List-1 orbits on all (d+1)*K scalar Laplace channels
    q_all = np.stack(
        [
            _run_anterp_real(
                partition,
                plan,
                np.ascontiguousarray(ch_w[:, c]),
                backend="loopty-c",
                queue=None,
                transform="cpu",
                cheb_tables=val_tabs,
            )
            for c in range(n_ch_per_rhs * n_rhs)
        ],
        axis=0,
    )
    u_modes = _apply_real_smooth_orbits_mrhs(
        q_all, plan, "re", backend="loopty-c", queue=None, transform="cpu"
    )

    # 3. Recombine exact smooth Stokeslet from (d+1)-Laplace values & gradients:
    #    u_a^smooth = 0.5*(Phi_a - k0*f_a) - 0.5*sum_b x_b d_a Phi_b + 0.5*d_a Psi
    k0 = float(np.real(plan.window.k_smooth_zero))
    u_smooth = np.empty((n_pts, dim, n_rhs), dtype=np.float64)
    for r in range(n_rhs):
        vals_phi: list[np.ndarray] = []
        grads_phi: list[tuple[np.ndarray, ...]] = []
        for b in range(dim):
            vb, gb = _interp_cheb_grad_c(
                partition,
                plan.mode_axes,
                u_modes[n_ch_per_rhs * r + b],
                val_tabs,
                deriv_tabs,
            )
            vals_phi.append(vb)
            grads_phi.append(gb)
        _, g_psi = _interp_cheb_grad_c(
            partition,
            plan.mode_axes,
            u_modes[n_ch_per_rhs * r + dim],
            val_tabs,
            deriv_tabs,
        )
        for a in range(dim):
            x_dot_g = sum(pts[:, b] * grads_phi[b][a] for b in range(dim))
            u_smooth[:, a, r] = 0.5 * (
                (vals_phi[a] - k0 * f_3d[:, a, r]) - x_dot_g + g_psi[a]
            )

    sc = plan.subcell
    cg = sc.micro_chunks
    blk = cg.blk
    c_idx = cg.pt_to_slot // blk
    l_idx = cg.pt_to_slot % blk

    # 4a. 2D short-range r < r_cut Stokeslet micro-core Horner P2P (zero sqrt)
    if dim == 2:
        assert plan.window.poly_coeffs_aux is not None
        poly_reg = np.ascontiguousarray(
            plan.window.poly_coeffs_aux, dtype=np.float64
        )
        deg_p1 = len(poly_reg)
        poly_dreg = np.zeros(deg_p1, dtype=np.float64)
        poly_dreg[:-1] = poly_reg[1:] * np.arange(1, deg_p1, dtype=np.float64)
        if is_mrhs:
            f_c = np.ascontiguousarray(f_3d[sc.order_c], dtype=np.float64)
            u_c = np.ascontiguousarray(u_smooth[sc.order_c], dtype=np.float64)
            cfx = np.zeros((cg.n_chunks, n_rhs, blk), dtype=np.float64)
            cfy = np.zeros((cg.n_chunks, n_rhs, blk), dtype=np.float64)
            ux = np.zeros((cg.n_chunks, n_rhs, blk), dtype=np.float64)
            uy = np.zeros((cg.n_chunks, n_rhs, blk), dtype=np.float64)
            cfx[c_idx, :, l_idx] = f_c[:, 0, :]
            cfy[c_idx, :, l_idx] = f_c[:, 1, :]
            ux[c_idx, :, l_idx] = u_c[:, 0, :]
            uy[c_idx, :, l_idx] = u_c[:, 1, :]
            compile_microcore_short_2d_stokeslet_mrhs_c(deg_p1, blk, "float64")(
                cg.chunk_axes[0],
                cg.chunk_axes[1],
                cfx,
                cfy,
                cg.chunk_nbrs,
                poly_reg,
                poly_dreg,
                np.float64(plan.r_cut * plan.r_cut),
                np.float64(1.0 / (plan.r_cut * plan.r_cut)),
                np.float64(1.0 / (4.0 * math.pi)),
                np.float64(0.5),
                np.float64(1e-28),
                np.float64(1.0),
                np.float64(0.0),
                ux,
                uy,
            )
            out_c = np.empty_like(u_c)
            out_c[:, 0, :] = ux[c_idx, :, l_idx]
            out_c[:, 1, :] = uy[c_idx, :, l_idx]
            return (
                np.ascontiguousarray(out_c[sc.inv_order_c], dtype=np.float64),
                (time.perf_counter() - t0) * 1e3,
            )

        f_c1 = np.ascontiguousarray(f_3d[sc.order_c, :, 0], dtype=np.float64)
        u_c1 = np.ascontiguousarray(u_smooth[sc.order_c, :, 0], dtype=np.float64)
        cfx_f = np.zeros(cg.n_chunks * blk, dtype=np.float64)
        cfy_f = np.zeros(cg.n_chunks * blk, dtype=np.float64)
        ux_f = np.zeros(cg.n_chunks * blk, dtype=np.float64)
        uy_f = np.zeros(cg.n_chunks * blk, dtype=np.float64)
        cfx_f[cg.pt_to_slot] = f_c1[:, 0]
        cfy_f[cg.pt_to_slot] = f_c1[:, 1]
        ux_f[cg.pt_to_slot] = u_c1[:, 0]
        uy_f[cg.pt_to_slot] = u_c1[:, 1]
        ux_2d = ux_f.reshape(cg.n_chunks, blk)
        uy_2d = uy_f.reshape(cg.n_chunks, blk)
        compile_microcore_short_2d_stokeslet_c(deg_p1, blk, "float64")(
            cg.chunk_axes[0],
            cg.chunk_axes[1],
            cfx_f.reshape(cg.n_chunks, blk),
            cfy_f.reshape(cg.n_chunks, blk),
            cg.chunk_nbrs,
            poly_reg,
            poly_dreg,
            np.float64(plan.r_cut * plan.r_cut),
            np.float64(1.0 / (plan.r_cut * plan.r_cut)),
            np.float64(1.0 / (4.0 * math.pi)),
            np.float64(0.5),
            np.float64(1e-28),
            np.float64(1.0),
            np.float64(0.0),
            ux_2d,
            uy_2d,
        )
        out_c1 = np.empty((n_pts, 2), dtype=np.float64)
        out_c1[:, 0] = ux_2d.ravel()[cg.pt_to_slot]
        out_c1[:, 1] = uy_2d.ravel()[cg.pt_to_slot]
        return (
            np.ascontiguousarray(out_c1[sc.inv_order_c], dtype=np.float64),
            (time.perf_counter() - t0) * 1e3,
        )

    # 4b. 3D short-range r < r_cut Stokeslet micro-core Horner P2P:
    #    P(u) = poly_coeffs, Q(u) = P(u) - u * P'(u)
    poly_p = np.ascontiguousarray(plan.window.poly_coeffs, dtype=np.float64)
    deg_p1 = len(poly_p)
    poly_q = poly_p.copy()
    for d in range(1, deg_p1):
        poly_q[d] = (1.0 - float(d)) * poly_p[d]

    if is_mrhs:
        f_c = np.ascontiguousarray(f_3d[sc.order_c], dtype=np.float64)
        u_c = np.ascontiguousarray(u_smooth[sc.order_c], dtype=np.float64)
        cfx = np.zeros((cg.n_chunks, n_rhs, blk), dtype=np.float64)
        cfy = np.zeros((cg.n_chunks, n_rhs, blk), dtype=np.float64)
        cfz = np.zeros((cg.n_chunks, n_rhs, blk), dtype=np.float64)
        ux = np.zeros((cg.n_chunks, n_rhs, blk), dtype=np.float64)
        uy = np.zeros((cg.n_chunks, n_rhs, blk), dtype=np.float64)
        uz = np.zeros((cg.n_chunks, n_rhs, blk), dtype=np.float64)
        cfx[c_idx, :, l_idx] = f_c[:, 0, :]
        cfy[c_idx, :, l_idx] = f_c[:, 1, :]
        cfz[c_idx, :, l_idx] = f_c[:, 2, :]
        ux[c_idx, :, l_idx] = u_c[:, 0, :]
        uy[c_idx, :, l_idx] = u_c[:, 1, :]
        uz[c_idx, :, l_idx] = u_c[:, 2, :]
        compile_microcore_short_3d_stokeslet_mrhs_c(deg_p1, blk, "float64")(
            cg.chunk_axes[0],
            cg.chunk_axes[1],
            cg.chunk_axes[2],
            cfx,
            cfy,
            cfz,
            cg.chunk_nbrs,
            poly_p,
            poly_q,
            np.float64(plan.r_cut * plan.r_cut),
            np.float64(1.0 / plan.r_cut),
            np.float64(1.0 / (8.0 * math.pi)),
            np.float64(1e-28),
            np.float64(1.0),
            np.float64(0.0),
            ux,
            uy,
            uz,
        )
        out_c = np.empty_like(u_c)
        out_c[:, 0, :] = ux[c_idx, :, l_idx]
        out_c[:, 1, :] = uy[c_idx, :, l_idx]
        out_c[:, 2, :] = uz[c_idx, :, l_idx]
        return (
            np.ascontiguousarray(out_c[sc.inv_order_c], dtype=np.float64),
            (time.perf_counter() - t0) * 1e3,
        )

    f_c1 = np.ascontiguousarray(f_3d[sc.order_c, :, 0], dtype=np.float64)
    u_c1 = np.ascontiguousarray(u_smooth[sc.order_c, :, 0], dtype=np.float64)
    cfx_f = np.zeros(cg.n_chunks * blk, dtype=np.float64)
    cfy_f = np.zeros(cg.n_chunks * blk, dtype=np.float64)
    cfz_f = np.zeros(cg.n_chunks * blk, dtype=np.float64)
    ux_f = np.zeros(cg.n_chunks * blk, dtype=np.float64)
    uy_f = np.zeros(cg.n_chunks * blk, dtype=np.float64)
    uz_f = np.zeros(cg.n_chunks * blk, dtype=np.float64)
    cfx_f[cg.pt_to_slot] = f_c1[:, 0]
    cfy_f[cg.pt_to_slot] = f_c1[:, 1]
    cfz_f[cg.pt_to_slot] = f_c1[:, 2]
    ux_f[cg.pt_to_slot] = u_c1[:, 0]
    uy_f[cg.pt_to_slot] = u_c1[:, 1]
    uz_f[cg.pt_to_slot] = u_c1[:, 2]
    ux_2d = ux_f.reshape(cg.n_chunks, blk)
    uy_2d = uy_f.reshape(cg.n_chunks, blk)
    uz_2d = uz_f.reshape(cg.n_chunks, blk)
    compile_microcore_short_3d_stokeslet_c(deg_p1, blk, "float64")(
        cg.chunk_axes[0],
        cg.chunk_axes[1],
        cg.chunk_axes[2],
        cfx_f.reshape(cg.n_chunks, blk),
        cfy_f.reshape(cg.n_chunks, blk),
        cfz_f.reshape(cg.n_chunks, blk),
        cg.chunk_nbrs,
        poly_p,
        poly_q,
        np.float64(plan.r_cut * plan.r_cut),
        np.float64(1.0 / plan.r_cut),
        np.float64(1.0 / (8.0 * math.pi)),
        np.float64(1e-28),
        np.float64(1.0),
        np.float64(0.0),
        ux_2d,
        uy_2d,
        uz_2d,
    )
    out_c1 = np.empty((n_pts, 3), dtype=np.float64)
    out_c1[:, 0] = ux_2d.ravel()[cg.pt_to_slot]
    out_c1[:, 1] = uy_2d.ravel()[cg.pt_to_slot]
    out_c1[:, 2] = uz_2d.ravel()[cg.pt_to_slot]
    return (
        np.ascontiguousarray(out_c1[sc.inv_order_c], dtype=np.float64),
        (time.perf_counter() - t0) * 1e3,
    )


def _apply_direct_dl_list1(
    partition: BoxPartition,
    dipole_sorted: np.ndarray,
    *,
    kernel_type: KernelKind,
    param: float,
    min_r: float | None = None,
) -> tuple[np.ndarray, float]:
    """Evaluate off-ball double-layer List-1 direct P2P in 2D or 3D."""
    t0 = time.perf_counter()
    dim = partition.dim
    cg = partition.direct_chunks
    blk = cg.blk
    eps_r2 = max(1e-28, 0.0 if min_r is None else float(min_r) * float(min_r))
    is_cplx_d = bool(np.iscomplexobj(dipole_sorted))
    is_cplx_k = kernel_type == "helmholtz"

    if dim == 3:
        kid = {"laplace": 0, "yukawa": 1, "helmholtz": 2}[kernel_type]

        def _run_3d_real(d_real: np.ndarray) -> tuple[np.ndarray, np.ndarray | None]:
            cdx = np.zeros(cg.n_chunks * blk, dtype=np.float64)
            cdy = np.zeros(cg.n_chunks * blk, dtype=np.float64)
            cdz = np.zeros(cg.n_chunks * blk, dtype=np.float64)
            cdx[cg.pt_to_slot] = d_real[:, 0]
            cdy[cg.pt_to_slot] = d_real[:, 1]
            cdz[cg.pt_to_slot] = d_real[:, 2]
            pre = np.empty((cg.n_chunks, blk), dtype=np.float64)
            pim = np.empty((cg.n_chunks, blk), dtype=np.float64)
            compile_direct_p2p_dl_3d_c(kid, blk, "float64")(
                cg.chunk_axes[0],
                cg.chunk_axes[1],
                cg.chunk_axes[2],
                cdx.reshape(cg.n_chunks, blk),
                cdy.reshape(cg.n_chunks, blk),
                cdz.reshape(cg.n_chunks, blk),
                cg.chunk_nbrs,
                np.float64(param),
                np.float64(1.0 / (4.0 * math.pi)),
                np.float64(eps_r2),
                np.float64(1.0),
                np.float64(0.0),
                pre,
                pim,
            )
            ore = np.ascontiguousarray(pre.ravel()[cg.pt_to_slot], dtype=np.float64)
            oim = (
                np.ascontiguousarray(pim.ravel()[cg.pt_to_slot], dtype=np.float64)
                if is_cplx_k
                else None
            )
            return ore, oim

        p_re, p_im = _run_3d_real(np.ascontiguousarray(np.real(dipole_sorted)))
        if is_cplx_d:
            q_re, q_im = _run_3d_real(np.ascontiguousarray(np.imag(dipole_sorted)))
            if p_im is not None and q_im is not None:
                out: np.ndarray = (p_re - q_im) + 1j * (p_im + q_re)
            else:
                out = p_re + 1j * q_re
        else:
            out = (p_re + 1j * p_im) if p_im is not None else p_re
        return out, (time.perf_counter() - t0) * 1e3

    # 2D double-layer direct List-1 over box pairs
    pts = partition.pts_sorted
    n_pts = len(pts)
    dt_out = np.complex128 if (is_cplx_k or is_cplx_d) else np.float64
    out_2d = np.zeros(n_pts, dtype=dt_out)
    offs = partition.box_offsets
    for s_arr, t_arr in partition.offset_pairs.values():
        for sb, tb in zip(s_arr, t_arr, strict=True):
            s0, s1 = int(offs[sb]), int(offs[sb + 1])
            t0_i, t1_i = int(offs[tb]), int(offs[tb + 1])
            dx = pts[t0_i:t1_i, None, 0] - pts[None, s0:s1, 0]
            dy = pts[t0_i:t1_i, None, 1] - pts[None, s0:s1, 1]
            r2 = dx * dx + dy * dy
            d_sub = dipole_sorted[s0:s1]
            k_mat = _eval_dl_kernel_2d(
                dx,
                dy,
                d_sub[None, :, 0],
                d_sub[None, :, 1],
                kernel_type=kernel_type,
                param=param,
            )
            out_2d[t0_i:t1_i] += np.sum(np.where(r2 > eps_r2, k_mat, 0.0), axis=1)
    return out_2d, (time.perf_counter() - t0) * 1e3


def _apply_proxy_dl_list1(
    partition: BoxPartition,
    plan: ProxyWindowedList1Plan,
    dipole_sorted: np.ndarray,
    val_tabs: tuple[np.ndarray, ...],
    deriv_tabs: tuple[np.ndarray, ...],
) -> tuple[np.ndarray, float]:
    """Evaluate double-layer List-1 via dipole proxy-windowed smooth + micro-core."""
    t0 = time.perf_counter()
    dim = partition.dim
    n_pts = len(partition.pts_sorted)
    is_cplx_k = plan.window.is_complex
    is_cplx_d = bool(np.iscomplexobj(dipole_sorted))
    is_cplx = is_cplx_k or is_cplx_d

    # 1. Smooth proxy-volume List-1: -sum_a d/dx_a (K_smooth * dipole_a)
    d_re = np.ascontiguousarray(np.real(dipole_sorted), dtype=np.float64)
    q_re = np.stack(
        [
            _run_anterp_real(
                partition,
                plan,
                np.ascontiguousarray(d_re[:, a]),
                backend="loopty-c",
                queue=None,
                transform="cpu",
                cheb_tables=val_tabs,
            )
            for a in range(dim)
        ],
        axis=0,
    )
    u_re = _apply_real_smooth_orbits_mrhs(
        q_re, plan, "re", backend="loopty-c", queue=None, transform="cpu"
    )
    u_im: np.ndarray | None = None
    if is_cplx_k:
        u_im = _apply_real_smooth_orbits_mrhs(
            q_re, plan, "im", backend="loopty-c", queue=None, transform="cpu"
        )
    if is_cplx_d:
        d_im = np.ascontiguousarray(np.imag(dipole_sorted), dtype=np.float64)
        q_im = np.stack(
            [
                _run_anterp_real(
                    partition,
                    plan,
                    np.ascontiguousarray(d_im[:, a]),
                    backend="loopty-c",
                    queue=None,
                    transform="cpu",
                    cheb_tables=val_tabs,
                )
                for a in range(dim)
            ],
            axis=0,
        )
        add_im = _apply_real_smooth_orbits_mrhs(
            q_im, plan, "re", backend="loopty-c", queue=None, transform="cpu"
        )
        u_im = add_im if u_im is None else (u_im + add_im)
        if is_cplx_k:
            u_re = u_re - _apply_real_smooth_orbits_mrhs(
                q_im, plan, "im", backend="loopty-c", queue=None, transform="cpu"
            )

    pot_re = np.zeros(n_pts, dtype=np.float64)
    pot_im = np.zeros(n_pts, dtype=np.float64) if is_cplx else None
    for a in range(dim):
        _, ga_re = _interp_cheb_grad_c(
            partition, plan.mode_axes, u_re[a], val_tabs, deriv_tabs
        )
        pot_re -= ga_re[a]
        if pot_im is not None and u_im is not None:
            _, ga_im = _interp_cheb_grad_c(
                partition, plan.mode_axes, u_im[a], val_tabs, deriv_tabs
            )
            pot_im -= ga_im[a]

    pot_smooth: np.ndarray = (
        (pot_re + 1j * pot_im) if pot_im is not None else pot_re
    )

    # 2. Exact short-range r < r_cut double-layer correction via subcell pairs:
    #    d/dn_y K_short = -K'_short(r) * ((x - y) . n(y)) / r
    sc = plan.subcell
    r_cut = plan.r_cut
    pts_c = np.column_stack(sc.pts_axes)
    d_c = dipole_sorted[sc.order_c]
    tree = cKDTree(pts_c)
    pairs = tree.query_pairs(r=r_cut, output_type="ndarray")
    if len(pairs) > 0:
        # Process both directions (i, j) and (j, i)
        i_all = np.concatenate([pairs[:, 0], pairs[:, 1]])
        j_all = np.concatenate([pairs[:, 1], pairs[:, 0]])
        diff = pts_c[i_all] - pts_c[j_all]
        r2 = np.sum(diff * diff, axis=1)
        valid = (r2 > 1e-28) & (r2 < r_cut * r_cut)
        i_v = i_all[valid]
        j_v = j_all[valid]
        diff_v = diff[valid]
        r_v = np.sqrt(r2[valid])
        ndot = np.sum(diff_v * d_c[j_v], axis=1)

        if dim == 3:
            # K_short = P(u)/(4*pi*r) => -K'_short/r = (P(u) - u P'(u))/(4*pi*r^3)
            u = r_v / r_cut
            p_c = plan.window.poly_coeffs
            p_val = np.polynomial.polynomial.polyval(u, p_c)
            dp_c = p_c[1:] * np.arange(1, len(p_c), dtype=np.float64)
            u_dp = u * np.polynomial.polynomial.polyval(u, dp_c)
            k_sh_dl = ((p_val - u_dp) / (4.0 * math.pi * r_v * r_v * r_v)) * ndot
        else:
            # 2D: K_short(r) = -1/(4*pi) log(s) P_log(s) + P_reg(s), s = r^2/r_cut^2
            # dK/dr = (2r / r_cut^2) dK/ds => -K'_short/r = -(2/r_cut^2) dK/ds
            s = (r_v * r_v) / (r_cut * r_cut)
            pl = plan.window.poly_coeffs
            pr = plan.window.poly_coeffs_aux
            assert pr is not None
            pl_val = np.polynomial.polynomial.polyval(s, pl)
            dpl = np.polynomial.polynomial.polyval(
                s, pl[1:] * np.arange(1, len(pl), dtype=np.float64)
            )
            dpr = np.polynomial.polynomial.polyval(
                s, pr[1:] * np.arange(1, len(pr), dtype=np.float64)
            )
            dk_ds = (
                (-1.0 / (4.0 * math.pi)) * (pl_val / s + np.log(s) * dpl) + dpr
            )
            k_sh_dl = (-2.0 / (r_cut * r_cut)) * dk_ds * ndot

        add_c = np.zeros(n_pts, dtype=pot_smooth.dtype)
        np.add.at(add_c, i_v, k_sh_dl)
        pot_smooth = pot_smooth + add_c[sc.inv_order_c]

    return pot_smooth, (time.perf_counter() - t0) * 1e3

