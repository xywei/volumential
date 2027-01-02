# SPDX-License-Identifier: MIT
"""Quadrature, barycentric/trigonometric interpolation, and 2D/3D DLP kernels."""

from __future__ import annotations

import math
from functools import lru_cache
from itertools import pairwise
from typing import Any

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.sparse.linalg import gmres
from scipy.special import erf, erfc, erfcx, hankel1, kn

from . import _loopty_bundle as _lb


def _pde_dtype(pde: str) -> type:
    return np.complex128 if pde.lower() == "helmholtz" else np.float64

@lru_cache(maxsize=64)
def _leggauss_cached(order: int):
    t, w = leggauss(order)
    t.setflags(write=False)
    w.setflags(write=False)
    return t, w

def gl_panel(order: int, a: float, b: float) -> tuple[np.ndarray, np.ndarray]:
    """Return Gauss-Legendre nodes and weights mapped to ``[a, b]``."""
    t, w = _leggauss_cached(order)
    half, mid = 0.5 * (b - a), 0.5 * (a + b)
    return half * t + mid, half * w

def barycentric_lagrange_matrix(
    src_nodes: np.ndarray, dst_nodes: np.ndarray,
) -> np.ndarray:
    """Build the 1D barycentric Lagrange interpolation matrix."""
    return barycentric_lagrange_batch(src_nodes, np.asarray(dst_nodes)[None, :])[0]

def _bary_matrix_quiet(src, dst):
    with np.errstate(divide="ignore", invalid="ignore"):
        return barycentric_lagrange_matrix(src, dst)

def barycentric_lagrange_batch(
    src_nodes: np.ndarray, dst_nodes_2d: np.ndarray,
) -> np.ndarray:
    """Build batched 1D barycentric Lagrange interpolation matrices."""
    dst_arr = np.asarray(dst_nodes_2d)
    if (
        dst_arr.ndim == 2
        and dst_arr.size >= 256
        and not np.iscomplexobj(src_nodes)
        and not np.iscomplexobj(dst_arr)
    ):
        lp_out = _lb.barycentric_lagrange_batch_loopty(src_nodes, dst_arr)
        if lp_out is not None:
            return lp_out
    a, b = float(np.min(src_nodes)), float(np.max(src_nodes))
    scale, mid = (0.5 * (b - a) if b > a else 1.0), 0.5 * (a + b)
    src, dst = (src_nodes - mid) / scale, (dst_nodes_2d - mid) / scale
    diff = src[:, None] - src[None, :]
    np.fill_diagonal(diff, 1.0)
    bw = 1.0 / np.prod(diff, axis=1)
    delta = dst[:, :, None] - src[None, None, :]
    exact = np.isclose(delta, 0.0, atol=1e-15)
    with np.errstate(divide="ignore", invalid="ignore"):
        num = np.where(exact, 0.0, 1.0 / delta) * bw[None, None, :]
        mat = num / np.sum(num, axis=-1, keepdims=True)
    if np.any(exact):
        ii, jj, kk = np.where(exact)
        mat[ii, jj, :] = 0.0
        mat[ii, jj, kk] = 1.0
    return mat

def _bary_pw_1d(tc, wc, order: int, a: float, b: float):
    t, w = gl_panel(order, a, b)
    p = _bary_matrix_quiet(tc, t)
    return p, (p.T * w[None, :]) / wc[:, None]

def step_prolongation_1d(order: int) -> tuple[np.ndarray, np.ndarray]:
    """Return 1D two-child prolongation ``P`` and weighted adjoint ``P_W``."""
    tc, wc = gl_panel(order, 0.0, 1.0)
    p1, pw1 = _bary_pw_1d(tc, wc, order, 0.0, 0.5)
    p2, pw2 = _bary_pw_1d(tc, wc, order, 0.5, 1.0)
    return np.vstack([p1, p2]), np.hstack([pw1, pw2])

def trigonometric_interp_matrix(n_phi: int, phi_dst: np.ndarray) -> np.ndarray:
    """Build real trigonometric Lagrange interpolation matrix on ``[0, 2*pi)``."""
    diff = phi_dst[:, None] - (2.0 * np.pi * np.arange(n_phi) / n_phi)[None, :]
    half = n_phi // 2
    res = np.ones_like(diff)
    for m in range(1, half):
        res += 2.0 * np.cos(m * diff)
    res += (1.0 if n_phi % 2 == 0 else 2.0) * np.cos(half * diff)
    return res / n_phi

def _newton_closest_1d(eval_pt, s_init: float, sa: float, sb: float, target):
    s_cl, du = float(s_init), sb - sa
    eps = 1e-6 * du
    for _ in range(10):
        p0 = eval_pt(s_cl)
        sp_u, sm_u = min(sb, s_cl + eps), max(sa, s_cl - eps)
        tang = (eval_pt(sp_u) - eval_pt(sm_u)) / max(sp_u - sm_u, 1e-30)
        den = float(np.dot(tang, tang))
        if den < 1e-30:
            break
        step = float(np.dot(target - p0, tang)) / den
        s_cl = float(np.clip(s_cl + step, sa, sb))
        if abs(step) < 1e-13 * du:
            break
    return s_cl

def sinh_quad_1d(
    a: float, b: float, x0: float, delta: float, nq: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Return split 1D ``sinh``-clustered Gauss-Legendre rule on ``[a, b]``."""
    d_eff = max(float(delta), 1e-14 * (b - a))
    xi_a, xi_b = math.asinh((a - x0) / d_eff), math.asinh((b - x0) / d_eff)
    if xi_a < -1e-12 and xi_b > 1e-12:
        n1 = nq // 2
        x1, w1 = gl_panel(n1, xi_a, 0.0)
        x2, w2 = gl_panel(nq - n1, 0.0, xi_b)
        xi, w_xi = np.concatenate([x1, x2]), np.concatenate([w1, w2])
    else:
        xi, w_xi = gl_panel(nq, xi_a, xi_b)
    return x0 + d_eff * np.sinh(xi), d_eff * np.cosh(xi) * w_xi

def sinh_quad_1d_batch(
    a: float, b: float, x0_arr: np.ndarray, delta_arr: np.ndarray, nq: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized split 1D ``sinh``-clustered Gauss-Legendre rule on ``[a, b]``."""
    n1 = nq // 2
    t1, w1 = gl_panel(n1, 0.0, 1.0)
    t2, w2 = gl_panel(nq - n1, 0.0, 1.0)
    delta = np.maximum(delta_arr, 1e-14 * (b - a))
    xa, xb = np.arcsinh((a - x0_arr) / delta), np.arcsinh((b - x0_arr) / delta)
    xi = np.hstack([xa[:, None] * (1.0 - t1[None, :]), xb[:, None] * t2[None, :]])
    w_xi = np.hstack([(-xa[:, None]) * w1[None, :], xb[:, None] * w2[None, :]])
    d = delta[:, None]
    return x0_arr[:, None] + d * np.sinh(xi), d * np.cosh(xi) * w_xi

def sinh_polar_rect_quad(
    x_lo: float, x_hi: float, y_lo: float, y_hi: float,
    x0: float, y0: float, sx: float, sy: float,
    n_tau: int = 16, n_r: int = 14, tau_breaks: tuple[float, ...] = (0.0,),
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build exact ``arcsinh``-polar quadrature on a rect around ``(x0, y0)``."""
    x1, x2 = sx * (x_lo - x0), sx * (x_hi - x0)
    y1, y2 = sy * (y_lo - y0), sy * (y_hi - y0)
    tr_g, wr_g = gl_panel(n_r, 0.0, 1.0)
    multi, n1 = len(tau_breaks) > 1, n_tau // 2

    def _tau(ta, tb):
        if multi:
            cuts = [ta, *(c for c in tau_breaks if ta + 1e-12 < c < tb - 1e-12), tb]
            segs = [gl_panel(n_tau, ca, cb) for ca, cb in pairwise(cuts)]
            return np.concatenate([s[0] for s in segs]), np.concatenate(
                [s[1] for s in segs],
            )
        t1, w1 = gl_panel(n1, ta, 0.0)
        t2, w2 = gl_panel(n_tau - n1, 0.0, tb)
        return np.concatenate([t1, t2]), np.concatenate([w1, w2])

    xs, ys, ws = [], [], []
    for swap, sides, a_lo, a_hi in (
        (False, (y1, y2), x1, x2), (True, (x1, x2), y1, y2),
    ):
        for side in sides:
            h = abs(side)
            if h < 1e-15:
                continue
            tau, wtau = _tau(math.asinh(a_lo / h), math.asinh(a_hi / h))
            u_loc = (h * np.sinh(tau))[:, None] * tr_g[None, :]
            v_loc = np.broadcast_to(side * tr_g[None, :], u_loc.shape)
            xl, yl = (v_loc, u_loc) if swap else (u_loc, v_loc)
            wt = (h * h * np.cosh(tau) * wtau)[:, None] * (tr_g * wr_g)[None, :]
            xs.append((x0 + xl / sx).ravel())
            ys.append((y0 + yl / sy).ravel())
            ws.append((wt / (sx * sy)).ravel())
    return np.concatenate(xs), np.concatenate(ys), np.concatenate(ws)

def _green_2d_radial(r, pde: str, param: float):
    r_arr = np.asarray(r, dtype=float)
    if pde == "laplace":
        return -np.log(r_arr) / (2.0 * np.pi)
    if pde == "yukawa":
        return kn(0, param * r_arr) / (2.0 * np.pi)
    if pde == "helmholtz":
        return 0.25j * hankel1(0, param * r_arr)
    raise ValueError(f"Unsupported pde: {pde!r}")

def free_space_green_2d(
    xt: np.ndarray, x_src: np.ndarray, pde: str = "laplace", param: float = 0.0,
) -> np.ndarray:
    """Evaluate 2D free-space Green's function for Laplace, Yukawa, or Helmholtz."""
    return _green_2d_radial(np.linalg.norm(xt - x_src, axis=-1), pde, param)

def dlp_kernel_2d(
    xt: np.ndarray, xs: np.ndarray, ns: np.ndarray,
    pde: str = "laplace", param: float = 0.0,
    curvature_diag: np.ndarray | None = None,
) -> np.ndarray:
    """Evaluate the 2D double-layer kernel ``dG(xt, xs) / dn_y``."""
    if (
        pde == "laplace"
        and xt.ndim == 2
        and xs.ndim == 2
        and ns.ndim == 2
        and ns.shape == xs.shape
        and len(xt) * len(xs) >= 64
    ):
        val_lp = _lb.eval_dlp_2d_laplace_loopty(xt, xs, ns)
        if val_lp is not None:
            if curvature_diag is not None and val_lp.shape[0] == val_lp.shape[1]:
                idx = np.arange(val_lp.shape[0])
                val_lp[idx, idx] = -curvature_diag / (4.0 * np.pi)
            return val_lp
    dx, dy = xt[:, None, 0] - xs[None, :, 0], xt[:, None, 1] - xs[None, :, 1]
    r2 = dx * dx + dy * dy
    mask = r2 > 0.0
    r2s = np.where(mask, r2, 1.0)
    r = np.sqrt(r2s)
    dot = dx * ns[None, :, 0] + dy * ns[None, :, 1]
    with np.errstate(divide="ignore", invalid="ignore"):
        if pde == "laplace":
            val = np.where(mask, dot / (2.0 * np.pi * r2s), 0.0)
        elif pde == "yukawa":
            kr = np.where(mask, param * r, 1.0)
            val = np.where(mask, (param * kn(1, kr) / (2.0 * np.pi * r)) * dot, 0.0)
        elif pde == "helmholtz":
            kr = np.where(mask, param * r, 1.0)
            val = np.where(mask, (0.25j * param * hankel1(1, kr) / r) * dot, 0.0j)
        else:
            raise ValueError(f"Unsupported pde: {pde!r}")
    if curvature_diag is not None and val.shape[0] == val.shape[1]:
        idx = np.arange(val.shape[0])
        val[idx, idx] = -curvature_diag / (4.0 * np.pi)
    return val

def free_space_green_3d(
    xt: np.ndarray, x_src: np.ndarray, pde: str = "laplace", param: float = 0.0,
) -> np.ndarray:
    """Evaluate 3D free-space Green's function for Laplace, Yukawa, or Helmholtz."""
    r = np.linalg.norm(xt - x_src, axis=-1)
    if pde == "laplace":
        return 1.0 / (4.0 * np.pi * r)
    if pde == "yukawa":
        return np.exp(-param * r) / (4.0 * np.pi * r)
    if pde == "helmholtz":
        return np.exp(1j * param * r) / (4.0 * np.pi * r)
    raise ValueError(f"Unsupported pde: {pde!r}")

def _geom_3d(xt, xs, ns):
    diff = xt - xs
    r2 = np.sum(diff * diff, axis=-1)
    nz = r2 > 0.0
    r2s = np.where(nz, r2, 1.0)
    r = np.where(nz, np.sqrt(r2s), 0.0)
    return nz, r2s, r, np.where(nz, r, 1.0), np.sum(diff * ns, axis=-1)

def dlp_kernel_3d_split(
    xt: np.ndarray, xs: np.ndarray, ns: np.ndarray, rho: float,
    pde: str = "laplace", param: float = 0.0, part: str = "full",
) -> np.ndarray:
    """Evaluate 3D double-layer kernel or its exact windowed short/long split."""
    if (
        part == "full"
        and xt.ndim == 3
        and xs.ndim == 3
        and ns.ndim == 3
        and xt.shape[1] == 1
        and xs.shape[0] == 1
        and ns.shape == xs.shape
        and xt.shape[0] * xs.shape[1] >= 64
    ):
        ws1 = np.ones(xs.shape[1], dtype=np.float64)
        lp_blk = _lb.eval_dlp_3d_block_loopty(
            xt[:, 0, :], xs[0, :, :], ns[0, :, :], ws1, pde, param,
        )
        if lp_blk is not None:
            return lp_blk
    nz, r2s, r, rs, dot = _geom_3d(xt, xs, ns)
    inv = 1.0 / (4.0 * np.pi * r2s * rs)
    if part == "full":
        kr = param * rs
        if pde == "laplace":
            val = dot * inv
        elif pde == "yukawa":
            val = (1.0 + kr) * np.exp(-kr) * dot * inv
        elif pde == "helmholtz":
            val = (1.0 - 1j * kr) * np.exp(1j * kr) * dot * inv
        else:
            raise ValueError(f"Unsupported pde: {pde!r}")
        return np.where(nz, val, 0.0)
    if part not in {"short", "long"}:
        raise ValueError(f"Unsupported split part: {part!r}")
    t, t2, isp = r / rho, (r / rho) ** 2, 1.0 / math.sqrt(math.pi)
    s_a = (4.0 / 3.0) * isp * (
        1.0 - 0.6 * t2 + (3.0 / 14.0) * t2**2 - t2**3 / 18.0 + t2**4 / 88.0
    )
    if pde == "laplace":
        if part == "short":
            return np.where(nz, (erfc(t) + 2 * isp * t * np.exp(-t2)) * inv * dot, 0)
        with np.errstate(divide="ignore", invalid="ignore"):
            fac_bg = (erf(t) - 2.0 * isp * t * np.exp(-t2)) * inv
        return np.where(t < 2e-2, s_a / (4.0 * np.pi * rho**3), fac_bg) * dot
    if pde == "helmholtz":
        kr = param * r
        ck, sk = np.cos(kr), np.sin(kr)
        if part == "short":
            et = erfc(t)
            num = ck * (et + 2.0 * isp * t * np.exp(-t2)) + kr * sk * et
            return np.where(nz, num * dot * inv, 0.0) + 0j
        kr2 = kr * kr
        s_b = 2 * isp * (1 - t2 / 3 + t2**2 / 10 - t2**3 / 42 + t2**4 / 216)
        s_sin = 1.0 - kr2 / 6.0 + kr2**2 / 120.0 - kr2**3 / 5040.0
        re_sm = (ck * s_a / rho**3 + param**2 * s_sin * s_b / rho) / (4 * np.pi)
        im_sm = param**3 * (1 / 3 - kr2 / 30 + kr2**2 / 840 - kr2**3 / 45360) / (
            4 * np.pi
        )
        with np.errstate(divide="ignore", invalid="ignore"):
            et = erf(t)
            re_bg = (ck * (et - 2 * isp * t * np.exp(-t2)) + kr * sk * et) * inv
            im_bg = (sk - kr * ck) * inv
        cut = 2e-2 * min(rho, 1.0 / max(param, 1e-12))
        return np.where(r < cut, re_sm + 1j * im_sm, re_bg + 1j * im_bg) * dot
    if pde == "yukawa":
        a_ew, kr = 0.5 * param * rho, param * r
        ef, tm, tp = np.exp(-(t2 + a_ew * a_ew)), t - a_ew, t + a_ew
        short_num = (
            (1.0 + kr) * np.where(tm >= 0.0, ef * erfcx(tm), np.exp(-kr) * erfc(tm))
            + (1.0 - kr) * ef * erfcx(tp) + 4.0 * isp * t * ef
        )
        if part == "short":
            return np.where(nz, 0.5 * short_num * dot * inv, 0.0)
        small = r < 5e-2 * min(rho, 1.0 / max(param, 1e-12))
        with np.errstate(divide="ignore", invalid="ignore"):
            fac_bg = 0.5 * (2.0 * (1.0 + kr) * np.exp(-kr) - short_num) * inv
        if np.any(small):
            u1, w1 = gl_panel(20, 0.0, 0.5 / rho)
            u2, w2 = gl_panel(20, 0.5 / rho, 1.0 / rho)
            ug, wg = np.concatenate([u1, u2]), np.concatenate([w1, w2])
            ew = np.exp(
                -((r[small, None] * ug[None, :]) ** 2)
                - (0.25 * param**2) / (ug[None, :] ** 2),
            )
            out = fac_bg.copy()
            out[small] = (isp / np.pi) * np.sum(
                ew * (wg * ug * ug)[None, :], axis=-1,
            )
            return out * dot
        return fac_bg * dot
    raise ValueError(f"Unsupported pde: {pde!r}")

def dlp_kernel_3d_diff_from_laplace(
    xt: np.ndarray, xs: np.ndarray, ns: np.ndarray, pde: str, param: float,
) -> np.ndarray:
    """Evaluate bounded perturbation ``d(G_k - G_0)/dn_y`` cancellation-free."""
    if (
        pde in ("yukawa", "helmholtz")
        and xt.ndim == 3
        and xs.ndim == 3
        and ns.ndim == 3
        and xt.shape[1] == 1
        and xs.shape[0] == 1
        and ns.shape == xs.shape
        and xt.shape[0] * xs.shape[1] >= 64
    ):
        ws1 = np.ones(xs.shape[1], dtype=np.float64)
        lp_blk = _lb.eval_dlp_3d_block_loopty(
            xt[:, 0, :], xs[0, :, :], ns[0, :, :], ws1, pde, param, diff_only=True,
        )
        if lp_blk is not None:
            return lp_blk
    nz, r2s, r, rs, dot = _geom_3d(xt, xs, ns)
    kr, small = param * r, param * r < 1e-2
    if pde == "yukawa":
        poly = -0.5 + kr * (
            1 / 3 + kr * (-0.125 + kr * (1 / 30 + kr * (-1 / 144 + kr / 840)))
        )
        fsm = (param**2) * poly / (4.0 * np.pi * rs)
        fbg = ((1.0 + kr) * np.exp(-kr) - 1.0) / (4.0 * np.pi * r2s * rs)
        return np.where(nz, np.where(small, fsm, fbg) * dot, 0.0)
    if pde == "helmholtz":
        kr2 = kr * kr
        re_s = param**2 * (0.5 - kr2 * (0.125 - kr2 * (1 / 144 - kr2 / 5760))) / (
            4.0 * np.pi * rs
        )
        im_s = (
            param**3 * (1 / 3 - kr2 * (1 / 30 - kr2 * (1 / 840 - kr2 / 45360)))
            / (4.0 * np.pi)
        )
        fbg = ((1.0 - 1j * kr) * np.exp(1j * kr) - 1.0) / (4.0 * np.pi * r2s * rs)
        return np.where(nz, np.where(small, re_s + 1j * im_s, fbg) * dot, 0.0j)
    raise ValueError(f"Unsupported perturbation pde: {pde!r}")

def _build_2side_step_ops(order: int):
    p1, pw1 = step_prolongation_1d(order)
    p2 = np.zeros((4 * order, 2 * order), dtype=float)
    p2[:order, :order] = p2[order : 2 * order, order:] = p1[:order, :]
    p2[2 * order : 3 * order, :order] = p2[3 * order :, order:] = p1[order:, :]
    pw2 = np.zeros((2 * order, 4 * order), dtype=float)
    pw2[:order, :order] = pw2[order:, order : 2 * order] = pw1[:, :order]
    pw2[:order, 2 * order : 3 * order] = pw2[order:, 3 * order :] = pw1[:, order:]
    return p2, pw2

def _pb_corner_op(
    angle: float, order: int, band, tol: float, outer_shells: int,
    aspect_ratio: float = 1.0,
):
    from volumential.fmm.corner_power_band import (
        CornerOptions,
        build_power_band_corner_operator,
    )

    opts = CornerOptions(
        basis="power_band", band=band, power_tol=tol, kind="dirichlet",
        n_coarse=order, outer_shells=int(outer_shells),
    )
    return build_power_band_corner_operator(
        angle, opts, panel_ordering="rcip_3d", aspect_ratio=float(aspect_ratio),
    )

def _run_gmres_rhs(linop: Any, rhs, rtol: float, restart: int, label: str):
    if float(np.linalg.norm(rhs)) == 0.0:
        return np.zeros_like(rhs), 0
    iters = [0]
    sol, info = gmres(
        linop, rhs, rtol=rtol, atol=0.0, restart=min(restart, len(rhs)),
        callback=lambda _: iters.__setitem__(0, iters[0] + 1),
        callback_type="pr_norm",
    )
    if info != 0:
        raise RuntimeError(f"GMRES failed on {label} (info={info})")
    return sol, iters[0]
