# SPDX-License-Identifier: MIT
"""Direct :math:`3^d`-box List-1 P2P evaluator (zero-gather SIMD & OpenCL)."""

from __future__ import annotations

import math
import time
from typing import TYPE_CHECKING, Literal

import numpy as np
from loopty import Rows

from volumential._runtime.device import to_host
from volumential.fmm.unified_boxcode.kernels import (
    _require_pyopencl,
    compile_direct_p2p_c,
    launch_opencl_2d,
    to_cl,
    unified_direct_p2p_schedule,
)
from volumential.fmm.unified_boxcode.kernels._compile_and_launch import _pad3_stack
from volumential.fmm.unified_boxcode.proxy_list1._geometry import (
    BoxPartition,
    _fit_2d_bessel_poly,
    _fit_3d_helmholtz_poly,
    _fit_3d_yukawa_poly,
)
from volumential.fmm.unified_boxcode.windows import (
    KernelKind,
    eval_free_space_kernel,
)


if TYPE_CHECKING:
    import pyopencl as cl


def _eval_2d_highfreq_fallback(
    partition: BoxPartition,
    weights_sorted: np.ndarray,
    *,
    kernel_type: KernelKind,
    param: float,
    min_r: float | None,
) -> np.ndarray:
    """Direct SciPy Bessel fallback for extreme high-frequency 2D List-1."""
    cg = partition.direct_chunks
    blk, n_pts = cg.blk, weights_sorted.shape[0]
    is_cplx = bool(np.iscomplexobj(weights_sorted)) or kernel_type == "helmholtz"
    out_shape = (
        (n_pts, weights_sorted.shape[1]) if weights_sorted.ndim == 2 else (n_pts,)
    )
    pot = np.zeros(out_shape, dtype=np.complex128 if is_cplx else np.float64)
    pts = partition.pts_sorted
    cnbr_vals = np.asarray(cg.chunk_nbrs.values)
    cnbr_offs = np.asarray(cg.chunk_nbrs.offsets)
    slot_to_pt = np.full(cg.n_chunks * blk, -1, dtype=np.int32)
    slot_to_pt[cg.pt_to_slot] = np.arange(n_pts, dtype=np.int32)
    r_min_eff = max(1e-14, 0.0 if min_r is None else float(min_r))
    for tc in range(cg.n_chunks):
        t_pts = slot_to_pt[tc * blk : (tc + 1) * blk]
        t_pts = t_pts[t_pts >= 0]
        if len(t_pts) == 0:
            continue
        nbr_c = cnbr_vals[int(cnbr_offs[tc]) : int(cnbr_offs[tc + 1])]
        s_list = [slot_to_pt[sc * blk : (sc + 1) * blk] for sc in nbr_c]
        s_pts = np.concatenate(s_list) if s_list else np.empty(0, dtype=np.int32)
        s_pts = s_pts[s_pts >= 0]
        if len(s_pts) == 0:
            continue
        dist = np.linalg.norm(pts[t_pts, None, :] - pts[None, s_pts, :], axis=-1)
        nz = dist > r_min_eff
        k_mat = np.where(
            nz,
            eval_free_space_kernel(
                np.where(nz, dist, 1.0), dim=2, kernel_type=kernel_type, param=param
            ),
            0.0,
        )
        pot[t_pts] = k_mat @ weights_sorted[s_pts]
    return pot


def apply_direct_list1(
    partition: BoxPartition,
    weights_sorted: np.ndarray,
    *,
    kernel_type: KernelKind = "laplace",
    param: float = 0.0,
    backend: Literal["loopty-c", "opencl"] = "loopty-c",
    queue: cl.CommandQueue | None = None,
    transform: str = "auto",
    precision: Literal["fp64", "fp32"] = "fp64",
    exclude_self: bool = True,
    tol: float | None = None,
    use_cheb_poly: bool = True,
    min_r: float | None = None,
) -> tuple[np.ndarray, float]:
    """Evaluate exact direct :math:`3^d`-box List-1 P2P via zero-gather SIMD."""
    if backend == "opencl":
        _require_pyopencl()
        if queue is None:
            raise ValueError(
                "apply_direct_list1(backend='opencl') requires an OpenCL queue."
            )
    t0 = time.perf_counter()
    dim = partition.dim
    if min_r is not None and min_r < 0.0:
        raise ValueError(f"min_r must be non-negative, got {min_r!r}")
    if not exclude_self and dim != 1:
        raise ValueError(
            "exclude_self=False is only defined for finite self-kernels "
            "(dim=1); 2D/3D point kernels are singular at r=0"
        )
    cg, is_mrhs = partition.direct_chunks, weights_sorted.ndim == 2
    blk, is_cplx_w = cg.blk, bool(np.iscomplexobj(weights_sorted))
    kernel_id = {"laplace": 0, "yukawa": 1, "helmholtz": 2}[kernel_type]

    r_max_2d = 2.0 * math.sqrt(2.0) * partition.h * 1.001
    use_2d_poly = dim == 2 and kernel_id in (1, 2)
    poly_a = np.zeros(1, dtype=np.float64)
    poly_b = np.zeros(1, dtype=np.float64)
    if use_2d_poly:
        z_max = abs(param) * r_max_2d
        if z_max > 9.0:
            pot = _eval_2d_highfreq_fallback(
                partition,
                weights_sorted,
                kernel_type=kernel_type,
                param=param,
                min_r=min_r,
            )
            return pot, (time.perf_counter() - t0) * 1e3
        deg_2d = 16 if z_max <= 3.5 else 24
        poly_a, poly_b = _fit_2d_bessel_poly(
            "yukawa" if kernel_id == 1 else "helmholtz",
            float(param),
            r_max_2d,
            deg_2d,
        )

    dt_str = (
        "float32"
        if (precision == "fp32" and backend == "loopty-c" and not use_2d_poly)
        else "float64"
    )
    dt = np.dtype(dt_str)

    r_max_3d = 2.0 * math.sqrt(3.0) * partition.h * 1.001
    r_max2_3d = r_max_3d * r_max_3d
    u_max_3d = float(param) * r_max_3d
    yuk_n_sq, helm_use_rr, use_poly_3d = 0, 0, 0
    if (
        dim == 3
        and use_cheb_poly
        and (
            (kernel_id == 1 and 0.0 < u_max_3d <= 500.0)
            or (
                kernel_id == 2
                and 0.0 < u_max_3d <= (200.0 if dt_str == "float32" else 1e5)
            )
        )
    ):
        floor_err = 1e-5 if dt_str == "float32" else 1e-13
        poly_target = max(
            min(0.05 * float(tol), 1e-4) if tol is not None else floor_err, floor_err
        )
        if kernel_id == 1:
            pa, yuk_n_sq, err = _fit_3d_yukawa_poly(
                float(param), r_max_3d, poly_target
            )
            if err <= poly_target:
                poly_a, poly_b, use_poly_3d = pa, pa, 1
        else:
            pc, ps, helm_use_rr, err = _fit_3d_helmholtz_poly(
                float(param), r_max_3d, poly_target
            )
            if err <= poly_target:
                poly_a, poly_b, use_poly_3d = pc, ps, 1

    if dt_str == "float32":
        cw_c1 = math.ldexp(round(math.ldexp(2.0 * math.pi, 9)), -9)
        cw_c2 = 2.0 * math.pi - cw_c1
    else:
        cw_c1, cw_c2 = 6.2831854820251465, -1.748455600074497e-07

    eps_r2_base = (
        max(1e-36, min(1e-28, (1e-6 * partition.h) ** 2))
        if dt_str == "float32"
        else max(1e-300, min(1e-28, (1e-12 * partition.h) ** 2))
    )
    eps_r2 = (
        eps_r2_base
        if min_r is None
        else max(eps_r2_base, float(min_r) * float(min_r))
    )
    p1 = (
        (1.0 / (2.0 * param) if abs(param) > 1e-15 else 0.0)
        if dim == 1
        else (1.0 / (r_max_2d * r_max_2d))
    )
    p3 = (
        0.25
        if dim == 2
        else (
            (2.0 / r_max_3d)
            if (kernel_id == 1)
            else ((2.0 / (math.pi * math.pi)) if helm_use_rr else (2.0 / r_max2_3d))
        )
    )
    pre_sc = (
        -0.5
        if dim == 1
        else (-1.0 / (4.0 * math.pi) if dim == 2 else 1.0 / (4.0 * math.pi))
    )
    params = np.array(
        [
            param,
            p1,
            r_max2_3d,
            p3,
            1.0 / (2.0 * math.pi),
            cw_c1,
            cw_c2,
            pre_sc,
            eps_r2,
            1.0,
            0.0,
        ],
        dtype=dt,
    )
    pts3 = _pad3_stack(cg.chunk_axes, dtype=dt)
    poly2 = np.ascontiguousarray(np.stack([poly_a, poly_b], axis=0), dtype=dt)
    deg_p1 = poly2.shape[1]
    c_idx, l_idx = cg.pt_to_slot // blk, cg.pt_to_slot % blk

    def _run_real_w(w_real: np.ndarray) -> tuple[np.ndarray, np.ndarray | None]:
        has_im = kernel_id == 2
        if backend == "loopty-c":
            w_2d = w_real if is_mrhs else w_real[:, None]
            n_rhs = w_2d.shape[1]
            cw = np.zeros((cg.n_chunks, n_rhs, blk), dtype=dt)
            cw[c_idx, :, l_idx] = w_2d.astype(dt, copy=False)
            pre = np.empty((cg.n_chunks, n_rhs, blk), dtype=dt)
            pim = np.empty((cg.n_chunks, n_rhs, blk), dtype=dt)
            compile_direct_p2p_c(
                dim,
                kernel_id,
                blk,
                dt_str,
                deg_p1=deg_p1,
                n_sq=yuk_n_sq,
                use_range_reduce=helm_use_rr,
                use_poly=use_poly_3d,
            )(pts3, cw, cg.chunk_nbrs, poly2, params, pre, pim)
            out_re = pre[c_idx, :, l_idx]
            out_im = pim[c_idx, :, l_idx] if has_im else None
            return (
                np.ascontiguousarray(
                    out_re if is_mrhs else out_re[:, 0], dtype=np.float64
                ),
                np.ascontiguousarray(
                    out_im if is_mrhs else out_im[:, 0], dtype=np.float64
                )
                if out_im is not None
                else None,
            )

        if is_mrhs:
            re_cols, im_cols = [], []
            for r in range(w_real.shape[1]):
                r_out, _ = apply_direct_list1(
                    partition,
                    np.ascontiguousarray(w_real[:, r], dtype=np.float64),
                    kernel_type=kernel_type,
                    param=param,
                    backend=backend,
                    queue=queue,
                    transform=transform,
                    precision=precision,
                    tol=tol,
                    use_cheb_poly=use_cheb_poly,
                    min_r=min_r,
                )
                if np.iscomplexobj(r_out):
                    re_cols.append(np.real(r_out))
                    im_cols.append(np.imag(r_out))
                else:
                    re_cols.append(r_out)
            return (
                np.ascontiguousarray(np.column_stack(re_cols), dtype=np.float64),
                np.ascontiguousarray(np.column_stack(im_cols), dtype=np.float64)
                if im_cols
                else None,
            )

        assert queue is not None
        _, cla = _require_pyopencl()
        cw_flat = np.zeros(cg.n_chunks * blk, dtype=dt)
        cw_flat[cg.pt_to_slot] = w_real.astype(dt, copy=False)
        p_re_dev = cla.empty(queue, (cg.n_chunks, blk), dtype=dt)
        p_im_dev = cla.empty(queue, (cg.n_chunks, blk), dtype=dt)
        cnbr_dev = Rows(
            to_cl(queue, np.asarray(cg.chunk_nbrs.values)),
            offsets=to_cl(queue, np.asarray(cg.chunk_nbrs.offsets)),
        )
        launch_opencl_2d(
            lambda tk, wg=32, owg=1: unified_direct_p2p_schedule(
                dim,
                kernel_id,
                tk,
                wg,
                owg,
                deg_p1=deg_p1,
                n_sq=yuk_n_sq,
                use_range_reduce=helm_use_rr,
                use_poly=bool(use_poly_3d),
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
                "pot_re": p_re_dev,
                "pot_im": p_im_dev,
            },
        ).wait()
        out_re = np.ascontiguousarray(
            np.asarray(to_host(queue, p_re_dev), dtype=np.float64).ravel()[
                cg.pt_to_slot
            ],
            dtype=np.float64,
        )
        out_im = (
            np.ascontiguousarray(
                np.asarray(to_host(queue, p_im_dev), dtype=np.float64).ravel()[
                    cg.pt_to_slot
                ],
                dtype=np.float64,
            )
            if has_im
            else None
        )
        return out_re, out_im

    p_re, p_im = _run_real_w(
        np.ascontiguousarray(np.real(weights_sorted), dtype=np.float64)
    )
    if is_cplx_w:
        q_re, q_im = _run_real_w(
            np.ascontiguousarray(np.imag(weights_sorted), dtype=np.float64)
        )
        out = (
            ((p_re - q_im) + 1j * (p_im + q_re))
            if (p_im is not None and q_im is not None)
            else (p_re + 1j * q_re)
        )
    else:
        out = (p_re + 1j * p_im) if p_im is not None else p_re
    if not exclude_self and dim == 1:
        k_zero_1d: float | complex = (
            (1.0 / (2.0 * param))
            if kernel_id == 1
            else ((1j / (2.0 * param)) if kernel_id == 2 else 0.0)
        )
        out = out + k_zero_1d * weights_sorted
    return out, (time.perf_counter() - t0) * 1e3
