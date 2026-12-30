# SPDX-License-Identifier: MIT
"""Direct :math:`3^d`-box List-1 P2P evaluator (zero-gather SIMD & OpenCL)."""

from __future__ import annotations

import math
import time
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
from loopty import Rows

from volumential._runtime.device import to_host
from volumential.fmm.unified_boxcode.kernels import (
    compile_direct_p2p_3d_helmholtz_poly_c,
    compile_direct_p2p_3d_helmholtz_poly_mrhs_c,
    compile_direct_p2p_3d_yukawa_poly_c,
    compile_direct_p2p_3d_yukawa_poly_mrhs_c,
    compile_direct_p2p_c,
    compile_direct_p2p_mrhs_c,
    launch_opencl_2d,
    to_cl,
    unified_direct_p2p_schedule,
)
from volumential.fmm.unified_boxcode.proxy_list1._geometry import (
    _fit_2d_bessel_poly,
    _fit_3d_helmholtz_poly,
    _fit_3d_yukawa_poly,
)
from volumential.fmm.unified_boxcode.proxy_list1._types import (
    BoxPartition,
    _require_pyopencl,
)
from volumential.fmm.unified_boxcode.windows import (
    KernelKind,
    eval_free_space_kernel,
)


if TYPE_CHECKING:
    import pyopencl as cl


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
    """Evaluate exact direct :math:`3^d`-box List-1 P2P via zero-gather SIMD.

    When *min_r* is positive, pairs with :math:`r \\le r_{\\min}` are masked out
    so local-ball singular quadrature can handle :math:`r < r_{\\mathrm{ball}}`
    exclusively.
    """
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
    cg = partition.direct_chunks
    blk = cg.blk
    is_mrhs = weights_sorted.ndim == 2
    n_pts = weights_sorted.shape[0]
    is_cplx_w = bool(np.iscomplexobj(weights_sorted))
    kernel_id = {"laplace": 0, "yukawa": 1, "helmholtz": 2}[kernel_type]

    # 2D Yukawa/Helmholtz: exact polynomial-Bessel SIMD on s = r^2 / R_max^2
    r_max_2d = 2.0 * math.sqrt(2.0) * partition.h * 1.001
    use_2d_poly = dim == 2 and kernel_id in (1, 2)
    poly_2d_log: np.ndarray | None = None
    poly_2d_reg: np.ndarray | None = None
    deg_2d = 16
    if use_2d_poly:
        z_max = abs(param) * r_max_2d
        if z_max <= 9.0:
            deg_2d = 16 if z_max <= 3.5 else 24
            poly_2d_log, poly_2d_reg = _fit_2d_bessel_poly(
                "yukawa" if kernel_id == 1 else "helmholtz",
                float(param),
                r_max_2d,
                deg_2d,
            )
        else:
            # Extreme high-frequency fallback (k*h > 3.2)
            is_cplx_out = is_cplx_w or kernel_id == 2
            out_shape = (n_pts, weights_sorted.shape[1]) if is_mrhs else (n_pts,)
            pot = np.zeros(
                out_shape, dtype=np.complex128 if is_cplx_out else np.float64
            )
            pts = partition.pts_sorted
            c_idx = cg.pt_to_slot // blk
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
                s_pts = (
                    np.concatenate(s_list)
                    if s_list
                    else np.empty(0, dtype=np.int32)
                )
                s_pts = s_pts[s_pts >= 0]
                if len(s_pts) == 0:
                    continue
                diff = pts[t_pts, None, :] - pts[None, s_pts, :]
                dist = np.linalg.norm(diff, axis=-1)
                nz = dist > r_min_eff
                safe = np.where(nz, dist, 1.0)
                k_mat = np.where(
                    nz,
                    eval_free_space_kernel(
                        safe, dim=dim, kernel_type=kernel_type, param=param
                    ),
                    0.0,
                )
                pot[t_pts] = k_mat @ weights_sorted[s_pts]
            return pot, (time.perf_counter() - t0) * 1e3

    # High-degree 2D polynomial-Bessel Horner requires FP64 to avoid FP32
    # monomial cancellation on large s = r^2 / R_max^2.
    dt_str = (
        "float32"
        if (precision == "fp32" and backend == "loopty-c" and not use_2d_poly)
        else "float64"
    )
    dt = np.dtype(dt_str)

    # 3D Yukawa / Helmholtz: zero-gather register-resident Chebyshev/Estrin P2P
    r_max_3d = 2.0 * math.sqrt(3.0) * partition.h * 1.001
    r_max2_3d = r_max_3d * r_max_3d
    u_max_3d = float(param) * r_max_3d
    poly_3d_yuk: np.ndarray | None = None
    yuk_n_sq = 0
    poly_3d_cos: np.ndarray | None = None
    poly_3d_sin: np.ndarray | None = None
    helm_use_rr = 0
    use_3d_yuk_poly = (
        dim == 3
        and kernel_id == 1
        and use_cheb_poly
        and float(param) > 0.0
        and 0.0 < u_max_3d <= 500.0
    )
    use_3d_helm_poly = (
        dim == 3
        and kernel_id == 2
        and use_cheb_poly
        and float(param) > 0.0
        and 0.0 < u_max_3d <= (200.0 if dt_str == "float32" else 1e5)
    )
    if use_3d_yuk_poly or use_3d_helm_poly:
        if dt_str == "float32":
            poly_target = max(
                min(0.05 * float(tol), 1e-4) if tol is not None else 1e-5,
                1e-5,
            )
        else:
            poly_target = max(
                min(0.05 * float(tol), 1e-4) if tol is not None else 1e-13,
                1e-13,
            )
        if use_3d_yuk_poly:
            poly_3d_yuk, yuk_n_sq, yuk_fit_err = _fit_3d_yukawa_poly(
                float(param), r_max_3d, poly_target
            )
            if yuk_fit_err > poly_target:
                use_3d_yuk_poly = False
                poly_3d_yuk = None
        else:
            poly_3d_cos, poly_3d_sin, helm_use_rr, helm_fit_err = (
                _fit_3d_helmholtz_poly(float(param), r_max_3d, poly_target)
            )
            if helm_fit_err > poly_target:
                use_3d_helm_poly = False
                poly_3d_cos = None
                poly_3d_sin = None

    if dt_str == "float32":
        cw_c1_val = math.ldexp(round(math.ldexp(2.0 * math.pi, 9)), -9)
        cw_c2_val = 2.0 * math.pi - cw_c1_val
    else:
        # Exact 77-bit Cody--Waite split of 2*pi: cw_c1_val is the exact FP32
        # rounding of 2*pi (29 trailing zero bits in FP64) and cw_c2_val holds
        # the full 53-bit residual 2*pi - cw_c1_val computed in extended precision.
        cw_c1_val = 6.2831854820251465
        cw_c2_val = -1.748455600074497e-07
    helm_scale_z = (
        (2.0 / (math.pi * math.pi)) if helm_use_rr else (2.0 / r_max2_3d)
    )

    if dt_str == "float32":
        eps_r2_base = max(1e-36, min(1e-28, (1e-6 * partition.h) ** 2))
    else:
        eps_r2_base = max(1e-300, min(1e-28, (1e-12 * partition.h) ** 2))
    eps_r2_val = (
        eps_r2_base
        if min_r is None
        else max(eps_r2_base, float(min_r) * float(min_r))
    )
    eps_r2 = dt.type(eps_r2_val)
    one = dt.type(1.0)
    zero = dt.type(0.0)
    c_axes = [
        np.ascontiguousarray(a, dtype=dt) if a.dtype != dt else a
        for a in cg.chunk_axes
    ]
    c_idx = cg.pt_to_slot // blk
    l_idx = cg.pt_to_slot % blk

    def _run_real_w(w_real: np.ndarray) -> tuple[np.ndarray, np.ndarray | None]:
        has_im = (dim in (1, 2, 3)) and (kernel_id == 2)
        if is_mrhs:
            n_rhs = w_real.shape[1]
            cw = np.zeros((cg.n_chunks, n_rhs, blk), dtype=dt)
            cw[c_idx, :, l_idx] = w_real.astype(dt, copy=False)
            pre = np.empty((cg.n_chunks, n_rhs, blk), dtype=dt)
            pim = np.empty((cg.n_chunks, n_rhs, blk), dtype=dt)

            if backend == "loopty-c" and dim == 3 and use_3d_yuk_poly:
                assert poly_3d_yuk is not None
                fn = compile_direct_p2p_3d_yukawa_poly_mrhs_c(
                    len(poly_3d_yuk), yuk_n_sq, blk, dt_str
                )
                fn(
                    c_axes[0],
                    c_axes[1],
                    c_axes[2],
                    cw,
                    cg.chunk_nbrs,
                    np.ascontiguousarray(poly_3d_yuk, dtype=dt),
                    dt.type(r_max2_3d),
                    dt.type(2.0 / r_max_3d),
                    dt.type(1.0 / (4.0 * math.pi)),
                    eps_r2,
                    one,
                    zero,
                    pre,
                )
                out_re = np.ascontiguousarray(pre[c_idx, :, l_idx], dtype=np.float64)
                return out_re, None

            if backend == "loopty-c" and dim == 3 and use_3d_helm_poly:
                assert poly_3d_cos is not None and poly_3d_sin is not None
                fn = compile_direct_p2p_3d_helmholtz_poly_mrhs_c(
                    len(poly_3d_cos), helm_use_rr, blk, dt_str
                )
                fn(
                    c_axes[0],
                    c_axes[1],
                    c_axes[2],
                    cw,
                    cg.chunk_nbrs,
                    np.ascontiguousarray(poly_3d_cos, dtype=dt),
                    np.ascontiguousarray(poly_3d_sin, dtype=dt),
                    dt.type(r_max2_3d),
                    dt.type(helm_scale_z),
                    dt.type(param),
                    dt.type(1.0 / (2.0 * math.pi)),
                    dt.type(cw_c1_val),
                    dt.type(cw_c2_val),
                    dt.type(1.0 / (4.0 * math.pi)),
                    eps_r2,
                    one,
                    zero,
                    pre,
                    pim,
                )
                out_re = np.ascontiguousarray(pre[c_idx, :, l_idx], dtype=np.float64)
                out_im = np.ascontiguousarray(pim[c_idx, :, l_idx], dtype=np.float64)
                return out_re, out_im

            if backend == "loopty-c" and dim == 3:
                fn = compile_direct_p2p_mrhs_c(3, kernel_id, blk, dt_str)
                fn(
                    c_axes[0],
                    c_axes[1],
                    c_axes[2],
                    cw,
                    cg.chunk_nbrs,
                    dt.type(param),
                    dt.type(1.0 / (4.0 * math.pi)),
                    eps_r2,
                    one,
                    zero,
                    pre,
                    pim,
                )
                out_re = np.ascontiguousarray(pre[c_idx, :, l_idx], dtype=np.float64)
                out_im = (
                    np.ascontiguousarray(pim[c_idx, :, l_idx], dtype=np.float64)
                    if has_im
                    else None
                )
                return out_re, out_im

            if backend == "loopty-c" and dim == 2 and use_2d_poly:
                assert poly_2d_log is not None and poly_2d_reg is not None
                fn = compile_direct_p2p_mrhs_c(
                    2, kernel_id, blk, dt_str, deg_p1=deg_2d + 1
                )
                fn(
                    c_axes[0],
                    c_axes[1],
                    cw,
                    cg.chunk_nbrs,
                    np.ascontiguousarray(poly_2d_log, dtype=dt),
                    np.ascontiguousarray(poly_2d_reg, dtype=dt),
                    dt.type(1.0 / (r_max_2d * r_max_2d)),
                    dt.type(-1.0 / (4.0 * math.pi)),
                    dt.type(0.25),
                    eps_r2,
                    one,
                    zero,
                    pre,
                    pim,
                )
                out_re = np.ascontiguousarray(pre[c_idx, :, l_idx], dtype=np.float64)
                out_im = (
                    np.ascontiguousarray(pim[c_idx, :, l_idx], dtype=np.float64)
                    if has_im
                    else None
                )
                return out_re, out_im

            # General fallback: loop over RHS columns
            re_cols = []
            im_cols = []
            for r in range(n_rhs):
                r_re, _ = apply_direct_list1(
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
                if np.iscomplexobj(r_re):
                    re_cols.append(np.real(r_re))
                    im_cols.append(np.imag(r_re))
                else:
                    re_cols.append(r_re)
            return (
                np.ascontiguousarray(np.column_stack(re_cols), dtype=np.float64),
                np.ascontiguousarray(np.column_stack(im_cols), dtype=np.float64)
                if im_cols
                else None,
            )

        cw_flat = np.zeros(cg.n_chunks * blk, dtype=dt)
        cw_flat[cg.pt_to_slot] = w_real.astype(dt, copy=False)
        cw_2d = cw_flat.reshape(cg.n_chunks, blk)
        pre_2d = np.empty((cg.n_chunks, blk), dtype=dt)
        pim_2d = np.empty((cg.n_chunks, blk), dtype=dt)

        if backend == "loopty-c":
            if dim == 3 and use_3d_yuk_poly:
                assert poly_3d_yuk is not None
                fn = compile_direct_p2p_3d_yukawa_poly_c(
                    len(poly_3d_yuk), yuk_n_sq, blk, dt_str
                )
                fn(
                    c_axes[0],
                    c_axes[1],
                    c_axes[2],
                    cw_2d,
                    cg.chunk_nbrs,
                    np.ascontiguousarray(poly_3d_yuk, dtype=dt),
                    dt.type(r_max2_3d),
                    dt.type(2.0 / r_max_3d),
                    dt.type(1.0 / (4.0 * math.pi)),
                    eps_r2,
                    one,
                    zero,
                    pre_2d,
                )
                out_re = np.ascontiguousarray(
                    pre_2d.ravel()[cg.pt_to_slot], dtype=np.float64
                )
                return out_re, None

            if dim == 3 and use_3d_helm_poly:
                assert poly_3d_cos is not None and poly_3d_sin is not None
                fn = compile_direct_p2p_3d_helmholtz_poly_c(
                    len(poly_3d_cos), helm_use_rr, blk, dt_str
                )
                fn(
                    c_axes[0],
                    c_axes[1],
                    c_axes[2],
                    cw_2d,
                    cg.chunk_nbrs,
                    np.ascontiguousarray(poly_3d_cos, dtype=dt),
                    np.ascontiguousarray(poly_3d_sin, dtype=dt),
                    dt.type(r_max2_3d),
                    dt.type(helm_scale_z),
                    dt.type(param),
                    dt.type(1.0 / (2.0 * math.pi)),
                    dt.type(cw_c1_val),
                    dt.type(cw_c2_val),
                    dt.type(1.0 / (4.0 * math.pi)),
                    eps_r2,
                    one,
                    zero,
                    pre_2d,
                    pim_2d,
                )
                out_re = np.ascontiguousarray(
                    pre_2d.ravel()[cg.pt_to_slot], dtype=np.float64
                )
                out_im = np.ascontiguousarray(
                    pim_2d.ravel()[cg.pt_to_slot], dtype=np.float64
                )
                return out_re, out_im

            fn = compile_direct_p2p_c(
                dim, kernel_id, blk, dt_str, deg_p1=deg_2d + 1
            )
            if dim == 1:
                inv_2p = 1.0 / (2.0 * param) if abs(param) > 1e-15 else 0.0
                fn(
                    c_axes[0],
                    cw_2d,
                    cg.chunk_nbrs,
                    dt.type(param),
                    dt.type(inv_2p),
                    dt.type(-0.5),
                    eps_r2,
                    one,
                    zero,
                    pre_2d,
                    pim_2d,
                )
            elif dim == 2 and kernel_id == 0:
                fn(
                    c_axes[0],
                    c_axes[1],
                    cw_2d,
                    cg.chunk_nbrs,
                    dt.type(-1.0 / (4.0 * math.pi)),
                    eps_r2,
                    one,
                    zero,
                    pre_2d,
                )
            elif dim == 2:
                assert poly_2d_log is not None and poly_2d_reg is not None
                fn(
                    c_axes[0],
                    c_axes[1],
                    cw_2d,
                    cg.chunk_nbrs,
                    np.ascontiguousarray(poly_2d_log, dtype=dt),
                    np.ascontiguousarray(poly_2d_reg, dtype=dt),
                    dt.type(1.0 / (r_max_2d * r_max_2d)),
                    dt.type(-1.0 / (4.0 * math.pi)),
                    dt.type(0.25),
                    eps_r2,
                    one,
                    zero,
                    pre_2d,
                    pim_2d,
                )
            else:
                fn(
                    c_axes[0],
                    c_axes[1],
                    c_axes[2],
                    cw_2d,
                    cg.chunk_nbrs,
                    dt.type(param),
                    dt.type(1.0 / (4.0 * math.pi)),
                    eps_r2,
                    one,
                    zero,
                    pre_2d,
                    pim_2d,
                )
            out_re = np.ascontiguousarray(
                pre_2d.ravel()[cg.pt_to_slot], dtype=np.float64
            )
            out_im = (
                np.ascontiguousarray(pim_2d.ravel()[cg.pt_to_slot], dtype=np.float64)
                if has_im
                else None
            )
            return out_re, out_im

        _, cla = _require_pyopencl()
        assert queue is not None
        cnbr_dev = Rows(
            to_cl(queue, np.asarray(cg.chunk_nbrs.values)),
            offsets=to_cl(queue, np.asarray(cg.chunk_nbrs.offsets)),
        )
        cx_dev = [to_cl(queue, a) for a in c_axes]
        p_re_dev = cla.empty(queue, (cg.n_chunks, blk), dtype=dt)
        p_im_dev = cla.empty(queue, (cg.n_chunks, blk), dtype=dt)
        args: dict[str, Any] = {
            "cx": cx_dev[0],
            "cw": to_cl(queue, cw_2d),
            "cnbrs": cnbr_dev,
            "eps_r2": eps_r2,
            "one": one,
            "zero": zero,
        }
        ocl_deg_p1 = deg_2d + 1
        ocl_n_sq = 0
        ocl_rr = 0
        ocl_use_poly = False
        if dim == 1:
            args["param"] = dt.type(param)
            args["pot_re"] = p_re_dev
            args["pot_im"] = p_im_dev
        elif dim == 2 and kernel_id == 0:
            args["cy"] = cx_dev[1]
            args["neg_inv_4pi"] = dt.type(-1.0 / (4.0 * math.pi))
            args["pot_out"] = p_re_dev
        elif dim == 2:
            assert poly_2d_log is not None and poly_2d_reg is not None
            args["cy"] = cx_dev[1]
            args["poly_log"] = to_cl(
                queue, np.ascontiguousarray(poly_2d_log, dtype=dt)
            )
            args["poly_reg"] = to_cl(
                queue, np.ascontiguousarray(poly_2d_reg, dtype=dt)
            )
            args["inv_rmax2"] = dt.type(1.0 / (r_max_2d * r_max_2d))
            args["neg_inv_4pi"] = dt.type(-1.0 / (4.0 * math.pi))
            args["quarter"] = dt.type(0.25)
            args["pot_re"] = p_re_dev
            args["pot_im"] = p_im_dev
        elif use_3d_yuk_poly:
            assert poly_3d_yuk is not None
            ocl_deg_p1 = len(poly_3d_yuk)
            ocl_n_sq = yuk_n_sq
            ocl_use_poly = True
            args["cy"] = cx_dev[1]
            args["cz"] = cx_dev[2]
            args["poly_c"] = to_cl(
                queue, np.ascontiguousarray(poly_3d_yuk, dtype=dt)
            )
            args["r_max2"] = dt.type(r_max2_3d)
            args["scale_r"] = dt.type(2.0 / r_max_3d)
            args["inv_4pi"] = dt.type(1.0 / (4.0 * math.pi))
            args["pot_re"] = p_re_dev
        elif use_3d_helm_poly:
            assert poly_3d_cos is not None and poly_3d_sin is not None
            ocl_deg_p1 = len(poly_3d_cos)
            ocl_rr = helm_use_rr
            ocl_use_poly = True
            args["cy"] = cx_dev[1]
            args["cz"] = cx_dev[2]
            args["poly_cos"] = to_cl(
                queue, np.ascontiguousarray(poly_3d_cos, dtype=dt)
            )
            args["poly_sin"] = to_cl(
                queue, np.ascontiguousarray(poly_3d_sin, dtype=dt)
            )
            args["r_max2"] = dt.type(r_max2_3d)
            args["scale_z"] = dt.type(helm_scale_z)
            args["param"] = dt.type(param)
            args["inv_2pi"] = dt.type(1.0 / (2.0 * math.pi))
            args["cw_c1"] = dt.type(cw_c1_val)
            args["cw_c2"] = dt.type(cw_c2_val)
            args["inv_4pi"] = dt.type(1.0 / (4.0 * math.pi))
            args["pot_re"] = p_re_dev
            args["pot_im"] = p_im_dev
        else:
            args["cy"] = cx_dev[1]
            args["cz"] = cx_dev[2]
            args["param"] = dt.type(param)
            args["inv_4pi"] = dt.type(1.0 / (4.0 * math.pi))
            args["pot_re"] = p_re_dev
            args["pot_im"] = p_im_dev
        evt = launch_opencl_2d(
            lambda tk, wg=32, owg=1: unified_direct_p2p_schedule(
                dim,
                kernel_id,
                tk,
                wg,
                owg,
                deg_p1=ocl_deg_p1,
                n_sq=ocl_n_sq,
                use_range_reduce=ocl_rr,
                use_poly=ocl_use_poly,
            ),
            queue,
            transform,
            blk,
            cg.n_chunks,
            dt,
            args,
        )
        evt.wait()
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

    w_re = np.ascontiguousarray(np.real(weights_sorted), dtype=np.float64)
    p_re, p_im = _run_real_w(w_re)
    if is_cplx_w:
        w_im = np.ascontiguousarray(np.imag(weights_sorted), dtype=np.float64)
        q_re, q_im = _run_real_w(w_im)
        if p_im is not None and q_im is not None:
            out = (p_re - q_im) + 1j * (p_im + q_re)
        else:
            out = p_re + 1j * q_re
    else:
        out = (p_re + 1j * p_im) if p_im is not None else p_re
    if not exclude_self and dim == 1:
        if kernel_id == 1:
            k_zero_1d: float | complex = 1.0 / (2.0 * param)
        elif kernel_id == 2:
            k_zero_1d = 1j / (2.0 * param)
        else:
            k_zero_1d = 0.0
        out = out + k_zero_1d * weights_sorted
    return out, (time.perf_counter() - t0) * 1e3
