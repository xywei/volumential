# SPDX-License-Identifier: MIT
"""Table-free Box-DMK volume potential and gradient evaluator."""

from __future__ import annotations

import itertools
import math
import weakref
from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.linalg import lstsq, svd
from scipy.special import erfc, exp1, gammainc, j0

from volumential._runtime.device import attach_event, resolve_transform_kind, to_host
from volumential._runtime.native_c_backend import (
    contract_axis_native_c,
    gather_leaf_particles_native_c,
    normalize_cpu_backend,
    per_box_unscale_native_c,
    scatter_add_leaf_particles_native_c,
)
from volumential._runtime.precision import (
    PrecisionPolicy,
    device_has_native_fp16,
    device_supports_fp16,
    per_box_unscale_device,
    resolve_precision,
)
from volumential._runtime.tensor_ops import (
    contract_axis,
    gather_leaf_particles,
    scatter_add_leaf_particles,
)
from volumential.dmk._native_c._ops import (
    _run_chunked_sog_sweeps_native_c,
    box_dmk_apply_laplacian_tail_native_c,
    box_dmk_csr_sog_native_c,
    box_dmk_directional_sog_native_c,
    box_dmk_sog_self_native_c,
)
from volumential.dmk.kernels import (
    DMKKernel,
    HelmholtzDMKKernel,
    LaplaceDMKKernel,
    YukawaDMKKernel,
)
from volumential.dmk.ops import (
    box_dmk_apply_laplacian_tail,
    box_dmk_apply_laplacian_tail_batch,
    box_dmk_csr_sog,
    box_dmk_csr_sog_batch,
    box_dmk_directional_sog,
    box_dmk_directional_sog_batch,
    box_dmk_sog_self,
    box_dmk_sog_self_batch,
    dmk_fill_contiguous_leaf_weights,
)
from volumential.dmk.ops.sog import _run_chunked_sog_sweeps
from volumential.dmk.solver import (
    _SMALL_TREE_LEAF_THRESHOLD,
    DMKBoxTreeSolver,
    _build_list1_leaf_pairs,
    _resolve_plan_sigma,
    _upload_split_neighbors,
)
from volumential.dmk.splitting import select_dmk_parameters
from volumential.mesh.lagrange import (
    barycentric_lagrange_weights,
    evaluate_lagrange_basis_1d_all,
)


if TYPE_CHECKING:
    import pyopencl as cl

MAX_HELMHOLTZ_KH = 8.0
_BOX_DMK_KERNELS = (LaplaceDMKKernel, YukawaDMKKernel, HelmholtzDMKKernel)
_ADAPTIVE_SHIFT_RULES = {
    0: ((-1.0, 0.0, 1.0), 1.0, 1.0, 0, "same-level"),
    -1: ((-1.5, -0.5, 0.5, 1.5), 1.0, 1.5, 3, "coarse-target"),
    1: ((-0.75, -0.25, 0.25, 0.75), 2.0, 1.5, 7, "fine-target"),
}


def _require_pyopencl() -> tuple[Any, Any]:
    try:
        import pyopencl as cl_mod
        import pyopencl.array as cla_mod
    except ImportError as exc:
        raise ImportError("Install volumential[gpu] for OpenCL support (optional dependency 'pyopencl' is not installed).") from exc
    return cl_mod, cla_mod


def _to_dev_or_host(queue: cl.CommandQueue | None, arr: np.ndarray) -> Any:
    arr_c = np.ascontiguousarray(arr)
    return arr_c if queue is None else _require_pyopencl()[1].to_device(queue, arr_c)


def _upload_3d_with_t_cache(queue: cl.CommandQueue | None, arr_3d: np.ndarray, dtype: np.dtype) -> Any:
    arr_c = np.ascontiguousarray(arr_3d, dtype=dtype)
    if queue is None:
        return arr_c
    cla = _require_pyopencl()[1]
    dev = cla.to_device(queue, arr_c)
    dev._vol_cached_t3d_dev = cla.to_device(queue, np.ascontiguousarray(arr_c.transpose(0, 2, 1)))
    return dev


@lru_cache(maxsize=32)
def _gl_diff_mats_1d(q: int) -> tuple[np.ndarray, np.ndarray]:
    if q == 1:
        z = np.zeros((1, 1), dtype=np.float64)
        return z, z
    x = 0.5 * leggauss(q)[0]
    w, diff = barycentric_lagrange_weights(x), x[:, None] - x[None, :]
    np.fill_diagonal(diff, 1.0)
    d1 = (w[None, :] / w[:, None]) / diff
    np.fill_diagonal(d1, 0.0)
    np.fill_diagonal(d1, -np.sum(d1, axis=1))
    return np.ascontiguousarray(d1), np.ascontiguousarray(d1 @ d1)


@dataclass(frozen=True)
class SOGDecomposition:
    """Dimensionless Sum-of-Gaussians and tail-cutoff specification for Box-DMK."""

    dim: int
    q_order: int
    sigma_over_b: float
    eps: float
    t_min_unit: float
    t_nodes_unit: np.ndarray
    deltas_unit: np.ndarray
    base_weights_unit: np.ndarray
    tail_order: int


def build_1d_second_derivative_matrix(q_order: int) -> np.ndarray:
    """Build exact 1D second-derivative matrix :math:`D_2` on ``[-0.5, 0.5]``."""
    if int(q_order) < 1:
        raise ValueError(f"q_order must be >= 1, got {q_order!r}")
    return _gl_diff_mats_1d(int(q_order))[1].copy()


def _compute_tail_gammas(t_min_phys: float, lam: float, tail_order: int, *, is_helmholtz: bool = False) -> np.ndarray:
    if t_min_phys <= 0.0:
        return np.zeros(tail_order + 1, dtype=np.float64)
    z = (lam * lam) * t_min_phys
    if lam == 0.0 or z < 1e-12:
        return np.array([(t_min_phys ** (n + 1)) / math.factorial(n + 1) for n in range(tail_order + 1)], dtype=np.float64)
    if not is_helmholtz and z > 1e-3:
        inv_l2 = 1.0 / (lam * lam)
        return np.array([float(gammainc(n + 1, z)) * (inv_l2 ** (n + 1)) for n in range(tail_order + 1)], dtype=np.float64)
    ux, uw = leggauss(24)
    u, w = 0.5 * (ux + 1.0), 0.5 * uw
    fac = np.exp((z * u) if is_helmholtz else (-z * u))
    return np.array([(t_min_phys ** (n + 1) / math.factorial(n)) * float(np.sum(w * (u**n) * fac)) for n in range(tail_order + 1)], dtype=np.float64)


def _select_tail_order(dim: int, q: int, t_min_u: float, eps_val: float) -> int:
    max_poly, lap_norm, tail_order = (dim * (q - 1)) // 2, dim * float(np.linalg.norm(_gl_diff_mats_1d(q)[1], ord=np.inf)), 0
    if max_poly >= 1 and lap_norm > 0.0:
        ratio = 1.0
        for n in range(1, max_poly + 1):
            ratio *= (t_min_u * lap_norm) / (n + 1)
            tail_order = n
            if ratio <= 0.05 * eps_val:
                break
        if q >= 3:
            tail_order = max(tail_order, min(2, max_poly))
    return tail_order


def _fit_log_t_sog(
    dim: int, t_min: float, t_max: float, eps: float, *,
    exp_coeffs: Sequence[float] = (0.0,), m_range: tuple[int, int, int] = (6, 97, 2), m_ref: int = 128, err_scale: float = 0.1,
) -> tuple[np.ndarray, np.ndarray]:
    if t_max <= t_min * (1.0 + 1e-12):
        e = np.empty(0, dtype=np.float64)
        return e, e
    s_min, s_max, pref = math.log(t_min), math.log(t_max), (4.0 * math.pi) ** (-0.5 * dim)
    r_test = np.concatenate([[0.0], np.geomspace(1e-4, math.sqrt(dim) * 1.5, 160)])
    r_vol_w, r2 = ((4.0 * math.pi * (r_test**2)) if dim == 3 else (2.0 * math.pi * r_test)), r_test * r_test

    def _rule(m_c: int) -> tuple[np.ndarray, np.ndarray]:
        sx, sw = leggauss(m_c)
        t = np.exp(0.5 * (s_max - s_min) * sx + 0.5 * (s_max + s_min))
        return t, pref * (0.5 * (s_max - s_min) * sw) * (t ** (1.0 - 0.5 * dim))

    t_ref, bw_ref = _rule(m_ref)
    g_ref = np.exp(-r2[None, :] / (4.0 * t_ref[:, None]))
    refs = [(bw_ref * np.exp(c * t_ref)) @ g_ref for c in exp_coeffs]
    vnorms = [max(float(np.trapezoid(vr * r_vol_w, r_test)), 1e-300) for vr in refs]
    for m_c in range(*m_range):
        t_c, bw_c = _rule(m_c)
        g_c = np.exp(-r2[None, :] / (4.0 * t_c[:, None]))
        worst = max(
            max(float(np.trapezoid(d * r_vol_w, r_test)) / vn, float(np.max(d * r_vol_w * r_test)) / vn)
            for c, vr, vn in zip(exp_coeffs, refs, vnorms, strict=True)
            for d in (np.abs(((bw_c * np.exp(c * t_c)) @ g_c) - vr),)
        )
        if worst <= err_scale * eps:
            return np.ascontiguousarray(t_c), np.ascontiguousarray(bw_c)
    t_fb, bw_fb = _rule(m_range[1] - 1)
    return np.ascontiguousarray(t_fb), np.ascontiguousarray(bw_fb)


def build_sog_decomposition(
    dim: int, q_order: int, sigma_over_b: float, eps: float, *, min_lam_b: float = 0.0, max_lam_b: float = 0.0
) -> SOGDecomposition:
    """Build minimal dimensionless Sum-of-Gaussians + tail split for Box-DMK."""
    if dim not in (2, 3):
        raise ValueError(f"Box-DMK supports dim in (2, 3), got {dim!r}")
    q, sig_u, eps_val = int(q_order), float(sigma_over_b), float(eps)
    if q < 1 or not math.isfinite(sig_u) or sig_u <= 0.0 or not math.isfinite(eps_val) or not (0.0 < eps_val < 1.0):
        raise ValueError(f"Invalid SOG parameters: q={q_order!r}, sigma_over_b={sigma_over_b!r}, eps={eps!r}")
    delta_min_u = 0.5 * (1.0 - float(np.max(np.abs(leggauss(q)[0])))) / math.sqrt(2.0 * math.log(10.0 / eps_val))
    t_max_u = min(0.5 * sig_u * sig_u, math.log(100.0 / eps_val) / (min_lam_b * min_lam_b)) if min_lam_b > 0.0 else 0.5 * sig_u * sig_u
    t_min_u = min(0.5 * delta_min_u * delta_min_u, t_max_u)
    t_nodes, base_w = _fit_log_t_sog(dim, t_min_u, t_max_u, eps_val, exp_coeffs=sorted({-(float(min_lam_b) ** 2), -(float(max_lam_b) ** 2)}))
    return SOGDecomposition(dim, q, sig_u, eps_val, t_min_u, t_nodes, np.ascontiguousarray(np.sqrt(2.0 * t_nodes)), base_w, _select_tail_order(dim, q, t_min_u, eps_val))


def _build_helmholtz_local_sog(dim: int, q: int, sigma_over_b: float, kb: float, eps: float) -> tuple[float, np.ndarray, np.ndarray]:
    d_bdy = 0.5 * (1.0 - float(leggauss(q)[0][-1]))
    t_max_inv = max(1.6 * math.sqrt(math.log(25.0 / eps)) / d_bdy, 50.0 * q)
    t_max = min(0.5 * sigma_over_b * sigma_over_b, 1.5 / max(kb * kb, 1e-300))
    t_min = min(0.25 / (t_max_inv * t_max_inv), t_max)
    t_r, bw_r = _fit_log_t_sog(dim, t_min, t_max, eps, exp_coeffs=(kb * kb,), m_range=(8, 81, 2), m_ref=112, err_scale=0.05)
    r_al, r_wt = (0.25 / t_r, bw_r * np.exp((kb * kb) * t_r)) if t_r.size else (np.zeros(0), np.zeros(0))
    u_0, u_max, n_samp = 1.0e-4, 4.0 * float(dim), max(161, math.ceil(16.0 * (1.0 + kb * kb)) | 1)
    u_grid = np.linspace(u_0, u_max, n_samp)
    r_grid, s_lo, s_hi = np.sqrt(u_grid), math.log(min(t_min, u_0 / 100.0)), math.log(t_max)
    edges, (gx, gw) = np.linspace(s_lo, s_hi, max(4, math.ceil((s_hi - s_lo) / 2.5)) + 1), leggauss(32)
    hlf, mid = 0.5 * (edges[1:, None] - edges[:-1, None]), 0.5 * (edges[1:, None] + edges[:-1, None])
    t_q, w_q = np.exp((hlf * gx[None, :] + mid).ravel()), (hlf * gw[None, :]).ravel()
    g_sing = np.exp(-np.outer(u_grid, 0.25 / t_q)) @ (((4.0 * math.pi) ** (-0.5 * dim)) * w_q * (t_q ** (1.0 - 0.5 * dim)) * np.exp((kb * kb) * t_q))
    g_loc = np.cos(kb * r_grid) * erfc(r_grid / (math.sqrt(2.0) * sigma_over_b)) / (4.0 * math.pi * r_grid) if dim == 3 else j0(kb * r_grid) * exp1(u_grid / (2.0 * sigma_over_b * sigma_over_b)) / (4.0 * math.pi)
    rem, l_rows = g_loc - g_sing, n_samp // 2
    u_mat, s_vals, _ = svd(rem[np.arange(l_rows)[:, None] + np.arange(n_samp - l_rows + 1)[None, :]], full_matrices=False)
    du, u_rel = (u_max - u_0) / float(n_samp - 1), np.linspace(0.0, u_max - u_0, n_samp)
    c_al, c_wt = np.zeros(0, dtype=np.complex128), np.zeros(0, dtype=np.complex128)
    if s_vals.size > 0 and float(s_vals[0]) > 0.0:
        r0 = max(1, min(int(np.sum(s_vals > s_vals[0] * max(eps * 1e-2, 2e-14))), l_rows - 1))
        rmax = max(1, min(int(np.sum(s_vals > s_vals[0] * 5e-15)), l_rows - 1))
        best: tuple[float, np.ndarray, np.ndarray] | None = None
        for r in sorted({max(1, min(c, rmax)) for c in (r0 - 1, r0, r0 + 1) if 1 <= c <= rmax}):
            ur = u_mat[:, :r]
            poles = np.linalg.eigvals(np.asarray(lstsq(ur[:-1, :], ur[1:, :])[0]))
            poles = poles[(np.abs(poles) > 1e-12) & (np.abs(poles) < 1.05)]
            betas = np.asarray(-np.log(poles) / du, dtype=np.complex128) if poles.size else np.zeros(1, dtype=np.complex128)
            vand = np.exp(-np.outer(u_rel, betas))
            coeffs = np.asarray(lstsq(vand, rem)[0])
            err = float(np.max(np.abs(vand @ coeffs - rem)))
            if best is None or err < best[0]:
                best = (err, coeffs, betas)
        assert best is not None
        c_wt, c_al = np.ascontiguousarray(best[1] * np.exp(best[2] * u_0), dtype=np.complex128), np.ascontiguousarray(best[2], dtype=np.complex128)
    return t_min, np.ascontiguousarray(np.concatenate([r_al, c_al]), dtype=np.complex128), np.ascontiguousarray(np.concatenate([r_wt, c_wt]), dtype=np.complex128)


def _integrate_1d_gauss_block(q: int, alphas: np.ndarray, shifts: tuple[float, ...], scale_t: float, scale_s: float, *, deriv: bool = False) -> np.ndarray:
    xi = 0.5 * leggauss(q)[0]
    bw, (gx, gw) = barycentric_lagrange_weights(xi), leggauss(max(24, 2 * q + 8))
    dt = np.complex128 if np.iscomplexobj(alphas) else np.float64
    out, y_lo, y_hi = np.zeros((len(shifts), int(alphas.size), q, q), dtype=dt), -0.5 * scale_s, 0.5 * scale_s
    for mi, a in enumerate(alphas):
        re_a = max(float(np.real(a)), 0.0)
        sig = 1.0 / math.sqrt(2.0 * re_a) if re_a > 1e-12 else 1e6
        for si, sh in enumerate(shifts):
            for i in range(q):
                xc = float(scale_t * xi[i] + sh)
                lo, hi = (max(y_lo, xc - 8.5 * sig), min(y_hi, xc + 8.5 * sig)) if re_a > 1e-12 else (y_lo, y_hi)
                if hi <= lo:
                    continue
                pts = sorted({lo, hi, *(xc + m * sig for m in (-3.0, -1.0, 0.0, 1.0, 3.0) if lo < xc + m * sig < hi)})
                acc = np.zeros(q, dtype=dt)
                for a_p, b_p in itertools.pairwise(pts):
                    ys, ws = 0.5 * (b_p - a_p) * gx + 0.5 * (b_p + a_p), 0.5 * (b_p - a_p) * gw
                    diff = xc - ys
                    kern = np.exp(-a * (diff * diff))
                    if deriv:
                        kern = (-2.0 * a * diff) * kern
                    acc += evaluate_lagrange_basis_1d_all(xi, ys / scale_s, weights=bw) @ (ws * kern)
                out[si, mi, i, :] = acc
    return out


def _build_1d_box_mats_from_alphas(q_order: int, alphas: np.ndarray, *, include_adaptive: bool = True, deriv: bool = False) -> np.ndarray:
    q, a_arr = int(q_order), np.asarray(alphas).ravel()
    dt = np.complex128 if np.iscomplexobj(a_arr) else np.float64
    if a_arr.size == 0:
        return np.empty((0, 11 if include_adaptive else 3, q, q), dtype=dt)
    specs = [((-1.0, 0.0, 1.0), 1.0, 1.0)] + ([((-1.5, -0.5, 0.5, 1.5), 2.0, 1.0), ((-1.5, -0.5, 0.5, 1.5), 1.0, 2.0)] if include_adaptive else [])
    return np.ascontiguousarray(np.concatenate([_integrate_1d_gauss_block(q, a_arr, sh, st, ss, deriv=deriv) for sh, st, ss in specs], axis=0).transpose(1, 0, 2, 3), dtype=dt)


def build_1d_gaussian_box_matrices(q_order: int, deltas_unit: np.ndarray, *, include_adaptive: bool = True, deriv: bool = False) -> np.ndarray:
    """Precompute 1D Gaussian (or ``d/dx``) box-integral matrices for Box-DMK."""
    d_arr = np.asarray(deltas_unit, dtype=np.float64).ravel()
    return _build_1d_box_mats_from_alphas(q_order, 0.5 / (d_arr * d_arr) if d_arr.size else np.empty(0), include_adaptive=include_adaptive, deriv=deriv)


def _try_build_leaf_directional_neighbors(
    leaf_boxes: np.ndarray, box_centers: np.ndarray, box_levels: np.ndarray, root_extent: float, *, periodic: bool = False
) -> tuple[list[np.ndarray], list[np.ndarray]] | None:
    n_leaves = int(leaf_boxes.size)
    if n_leaves == 0 or not np.all(box_levels[leaf_boxes] == box_levels[leaf_boxes[0]]):
        return None
    lev0 = int(box_levels[leaf_boxes[0]])
    dim, b_leaf = int(box_centers.shape[0]), float(root_extent) * (0.5**lev0)
    centers = box_centers[:, leaf_boxes].T
    rel = centers - np.min(centers, axis=0)[None, :]
    coords = np.rint(rel / b_leaf).astype(np.int64)
    if np.max(np.abs(rel - coords * b_leaf)) > 1e-4 * b_leaf:
        return None
    spans = tuple(int(s) for s in (np.max(coords, axis=0) + 1))
    if int(math.prod(spans)) != n_leaves or (periodic and spans != (1 << lev0,) * dim):
        return None
    strides = np.array([int(math.prod(spans[a + 1 :])) for a in range(dim)], dtype=np.int64)
    flat_keys = coords @ strides
    g2l = np.full(n_leaves, -1, dtype=np.int32)
    g2l[flat_keys] = np.arange(n_leaves, dtype=np.int32)
    if np.any(g2l < 0):
        return None
    nbr_m, nbr_p = [], []
    for ax in range(dim):
        c_ax, st, sp = coords[:, ax], int(strides[ax]), spans[ax]
        if periodic:
            nm, np_ = g2l[flat_keys + (((c_ax - 1) % sp) - c_ax) * st], g2l[flat_keys + (((c_ax + 1) % sp) - c_ax) * st]
        else:
            nm, np_ = np.where(c_ax > 0, g2l[np.where(c_ax > 0, flat_keys - st, 0)], -1), np.where(c_ax + 1 < sp, g2l[np.where(c_ax + 1 < sp, flat_keys + st, 0)], -1)
        nbr_m.append(np.ascontiguousarray(nm, dtype=np.int32))
        nbr_p.append(np.ascontiguousarray(np_, dtype=np.int32))
    return nbr_m, nbr_p


def _build_adaptive_list1_csr(
    leaf_boxes: np.ndarray, box_centers: np.ndarray, box_levels: np.ndarray, root_extent: float,
    list1_pairs: list[tuple[int, int]], active_levels: list[int], *, periodic: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    dim, n_leaves = int(box_centers.shape[0]), int(leaf_boxes.size)
    lev_to_slot = {lev: idx for idx, lev in enumerate(active_levels)}
    leaf_levs, leaf_centers = box_levels[leaf_boxes].astype(np.int32), box_centers[:, leaf_boxes].T
    per_shifts = list(itertools.product(*([(-1, 0, 1)] * dim if periodic else [(0,)] * dim)))
    rows: list[tuple[int, int, int, tuple[int, ...]]] = []
    for lt, ls in sorted(list1_pairs):
        lev_t, lev_s = int(leaf_levs[lt]), int(leaf_levs[ls])
        if (lev_t - lev_s) not in _ADAPTIVE_SHIFT_RULES:
            raise ValueError(f"Box-DMK requires a 2:1 graded adaptive boxtree; found level jump |{lev_t} - {lev_s}| = {abs(lev_t - lev_s)}")
        shifts, dv_scale, offset, base_id, label = _ADAPTIVE_SHIFT_RULES[lev_t - lev_s]
        b_s = float(root_extent) * (0.5**lev_s)
        for m_sh in per_shifts:
            diff = (leaf_centers[lt] - (leaf_centers[ls] + np.asarray(m_sh, dtype=np.float64) * root_extent)) / b_s
            mids: list[int] = []
            valid = True
            for ax in range(dim):
                dv = float(diff[ax])
                idx = int(round(dv_scale * dv + offset))
                if idx < 0 or idx >= len(shifts) or abs(dv - shifts[idx]) > 1e-4:
                    if periodic:
                        valid = False
                        break
                    raise ValueError(f"unexpected {label} shift {dv!r} on axis {ax}")
                mids.append(base_id + idx)
            if valid:
                rows.append((lt, ls, lev_to_slot[max(lev_t, lev_s)], tuple(mids)))
    n_pairs = len(rows)
    csr_i64 = np.zeros(n_leaves + 1, dtype=np.int64)
    p_sb, p_lv, p_mid = np.empty(n_pairs, np.int32), np.empty(n_pairs, np.int32), np.empty((dim, n_pairs), np.int32)
    for p_idx, (lt, ls, plev, mids_t) in enumerate(rows):
        csr_i64[lt + 1] += 1
        p_sb[p_idx], p_lv[p_idx], p_mid[:, p_idx] = ls, plev, mids_t
    np.cumsum(csr_i64, out=csr_i64)
    csr_s = csr_i64 if int(csr_i64[-1]) >= 2**31 else csr_i64.astype(np.int32)
    return np.ascontiguousarray(csr_s), np.ascontiguousarray(p_sb), np.ascontiguousarray(p_lv), np.ascontiguousarray(p_mid)


class BoxDMKLocalEvaluator:
    """Table-free List 1 evaluator for Box-DMK (Laplace, Yukawa, Helmholtz; OpenCL & Native-C)."""

    _accepts_bare_density = _accepts_fp16_leaves = _supports_batch = _supports_native_c = True

    def __init__(
        self, queue: cl.CommandQueue | None, tree: Any, dmk_kernel: DMKKernel, plan: Any, *,
        trav: Any | None = None, q_order: int | None = None, transform: str = "auto",
        periodic: bool = False, dtype: np.dtype | type = np.float64, backend: str | None = None,
    ) -> None:
        if not isinstance(dmk_kernel, _BOX_DMK_KERNELS):
            raise TypeError(f"BoxDMKLocalEvaluator supports Laplace/Yukawa/Helmholtz (got {type(dmk_kernel).__name__})")
        if transform not in ("auto", "cpu", "gpu"):
            raise ValueError(f"unknown transform={transform!r}; expected 'auto', 'cpu', or 'gpu'")
        real_dtype = np.dtype(dtype)
        if real_dtype not in (np.dtype(np.float32), np.dtype(np.float64)):
            raise ValueError(f"dtype must be float32 or float64, got {dtype!r}")

        host_q, exec_q = queue, None if (backend == "loopty-c") else queue
        self.queue, self.dmk_kernel, self.dim = exec_q, dmk_kernel, int(dmk_kernel.dim)
        self.is_helmholtz, self.is_complex = isinstance(dmk_kernel, HelmholtzDMKKernel), bool(dmk_kernel.is_complex)
        self.lam = (
            float(dmk_kernel.k)
            if isinstance(dmk_kernel, HelmholtzDMKKernel)
            else (float(dmk_kernel.lam) if isinstance(dmk_kernel, YukawaDMKKernel) else 0.0)
        )
        self.transform, self.periodic, self.real_dtype = transform, bool(periodic or getattr(plan, "periodic", False)), real_dtype
        self.work_dtype = np.dtype(np.complex128 if real_dtype == np.dtype(np.float64) else np.complex64) if self.is_complex else real_dtype

        root_extent = float(tree.root_extent)
        box_levels = to_host(host_q, tree.box_levels).astype(np.int32)
        n_boxes = int(box_levels.size)
        box_centers = to_host(host_q, tree.box_centers)[:, :n_boxes].astype(np.float64)
        box_child_ids = to_host(host_q, tree.box_child_ids)[:, :n_boxes].astype(np.int32)
        box_src_cnt = to_host(host_q, tree.box_source_counts_nonchild).astype(np.int32)
        leaf_boxes = np.flatnonzero(np.all(box_child_ids == 0, axis=0)).astype(np.int32)
        if leaf_boxes.size == 0:
            raise ValueError("tree has no leaf boxes")
        if q_order is None:
            n_q0 = int(box_src_cnt[leaf_boxes[0]])
            q_order = round(n_q0 ** (1.0 / self.dim))
            if q_order**self.dim != n_q0:
                raise ValueError(f"leaf point count {n_q0} is not a {self.dim}D tensor power; pass q_order explicitly")
        self.q_order, self.n_q, self.n_leaves = int(q_order), int(q_order) ** self.dim, int(leaf_boxes.size)

        leaf_levels = box_levels[leaf_boxes].astype(np.int32)
        active_levels = sorted({int(lv) for lv in leaf_levels.tolist()})
        sig_ratios = [_resolve_plan_sigma(plan, lv, root_extent * (0.5**lv)) / (root_extent * (0.5**lv)) for lv in active_levels]
        sigma_over_b = float(sig_ratios[0])
        if not all(math.isclose(r, sigma_over_b, rel_tol=1e-6, abs_tol=1e-12) for r in sig_ratios):
            raise ValueError(f"BoxDMKLocalEvaluator requires constant sigma_ell / b_ell across leaf levels; got {sig_ratios!r}")

        self.eps = float(getattr(plan, "eps", 1e-7))
        leaf_extents = root_extent * np.exp2(-leaf_levels.astype(np.float64))
        self._leaf_extents_host, self._active_levels, self._root_extent = leaf_extents, active_levels, root_extent
        if self.is_helmholtz and self.lam * float(np.max(leaf_extents)) > MAX_HELMHOLTZ_KH + 1e-12:
            raise ValueError(f"Helmholtz BoxDMKLocalEvaluator requires k * h_leaf <= {MAX_HELMHOLTZ_KH}, got {self.lam * float(np.max(leaf_extents)):.3g}")

        dir_nbrs = _try_build_leaf_directional_neighbors(leaf_boxes, box_centers, box_levels, root_extent, periodic=self.periodic)
        self.use_directional = dir_nbrs is not None
        mats_host, c_all, lev_w = self._build_sog_tables(sigma_over_b, active_levels, leaf_extents, root_extent)
        self._self_ids_host, self._nbr_ids_host = np.empty(0, dtype=np.int64), np.arange(mats_host.shape[0], dtype=np.int64)
        self._c_all_host, self._lev_weights_host, self._grad_cache = c_all, lev_w, None
        wdt = self.work_dtype

        if self.use_directional:
            assert dir_nbrs is not None
            if mats_host.shape[0] > 0:
                a0_n = np.max(np.sum(np.abs(mats_host[:, 1]), axis=2), axis=1)
                an_n = np.maximum(np.max(np.sum(np.abs(mats_host[:, 2]), axis=2), axis=1), np.max(np.sum(np.abs(mats_host[:, 0]), axis=2), axis=1))
                abs_c = np.abs(c_all)
                full_b = abs_c * ((a0_n + 2.0 * an_n) ** self.dim)
                self_mask = (full_b - abs_c * (a0_n**self.dim)) <= (1e-2 * self.eps / mats_host.shape[0]) * float(np.sum(full_b))
            else:
                self_mask = np.zeros(0, dtype=bool)
            self._self_ids_host, self._nbr_ids_host = np.flatnonzero(self_mask), np.flatnonzero(~self_mask)
            self._n_self_modes, self._n_nbr_modes = int(self._self_ids_host.size), int(self._nbr_ids_host.size)
            self._self_a0_dev = _upload_3d_with_t_cache(exec_q, mats_host[self._self_ids_host, 1], wdt) if self._n_self_modes else None
            self._self_c_weights_dev = _to_dev_or_host(exec_q, np.ascontiguousarray(c_all[self._self_ids_host], dtype=wdt)) if self._n_self_modes else None
            self._a0_dev, self._am_dev, self._ap_dev = (_upload_3d_with_t_cache(exec_q, mats_host[self._nbr_ids_host, col], wdt) for col in (1, 2, 0))
            self._c_weights_dev = _to_dev_or_host(exec_q, np.ascontiguousarray(c_all[self._nbr_ids_host], dtype=wdt))
            self._nbr_minus_dev, self._has_minus_dev = _upload_split_neighbors(exec_q, dir_nbrs[0])
            self._nbr_plus_dev, self._has_plus_dev = _upload_split_neighbors(exec_q, dir_nbrs[1])
        else:
            l1_pairs = _build_list1_leaf_pairs(leaf_boxes, box_centers, box_levels, root_extent, trav, queue=host_q, periodic=self.periodic)
            csr_s, p_sb, p_lv, p_mid = _build_adaptive_list1_csr(leaf_boxes, box_centers, box_levels, root_extent, l1_pairs, active_levels, periodic=self.periodic)
            self._mats_1d_dev, self._lev_weights_dev = _to_dev_or_host(exec_q, np.ascontiguousarray(mats_host, wdt)), _to_dev_or_host(exec_q, np.ascontiguousarray(lev_w, wdt))
            self._csr_starts_dev, self._pair_sbox_dev = _to_dev_or_host(exec_q, csr_s), _to_dev_or_host(exec_q, p_sb)
            self._pair_lev_dev, self._pair_mat_ids_dev = _to_dev_or_host(exec_q, p_lv), _to_dev_or_host(exec_q, p_mid)
            self._pair_ids_dev = _to_dev_or_host(exec_q, np.arange(p_sb.size, dtype=np.int32))

        self._d2_dev = _to_dev_or_host(exec_q, np.ascontiguousarray(_gl_diff_mats_1d(self.q_order)[1], wdt))
        self._inv_h2_dev = _to_dev_or_host(exec_q, np.ascontiguousarray((1.0 / (leaf_extents * leaf_extents)).astype(wdt)))
        n_tail = self.sog.tail_order
        tail_lut = np.zeros((n_tail + 1, max(active_levels, default=0) + 1), dtype=wdt)
        for lev in active_levels:
            tail_lut[:, lev] = _compute_tail_gammas(((root_extent * (0.5**lev)) ** 2) * self.sog.t_min_unit, self.lam, n_tail, is_helmholtz=self.is_helmholtz).astype(wdt, copy=False)
        self._tail_gammas_dev = tuple(_to_dev_or_host(exec_q, np.ascontiguousarray(tail_lut[o, leaf_levels])) for o in range(n_tail + 1))

        w_1d = leggauss(self.q_order)[1]
        w_nd = w_1d
        for _ in range(self.dim - 1):
            w_nd = np.multiply.outer(w_nd, w_1d)
        self._inv_leaf_vol_scales_host = (1.0 / ((0.5 * leaf_extents) ** self.dim)).astype(real_dtype)
        self._inv_w_nd_flat_host = (1.0 / w_nd.ravel()).astype(real_dtype)
        self._inv_gl_weights_tree_dev: Any | None = None
        self._inv_gl_weights_tree_owner_ref: weakref.ref[Any] | None = None

    def _build_sog_tables(
        self, sigma_over_b: float, active_levels: list[int], leaf_extents: np.ndarray, root_extent: float
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if self.is_helmholtz:
            built = [_build_helmholtz_local_sog(self.dim, self.q_order, sigma_over_b, self.lam * root_extent * (0.5**lv), self.eps) for lv in active_levels]
            t_min_u = min(b[0] for b in built)
            n_tail = _select_tail_order(self.dim, self.q_order, t_min_u, self.eps)
            alphas_all = built[0][1] if len(active_levels) == 1 else np.ascontiguousarray(np.concatenate([b[1] for b in built]), dtype=np.complex128)
            lev_w = np.zeros((alphas_all.size, len(active_levels)), dtype=np.complex128)
            off = 0
            for li, (lv, (_, _, wl)) in enumerate(zip(active_levels, built, strict=True)):
                lev_w[off : off + wl.size, li] = ((root_extent * (0.5**lv)) ** 2) * wl
                off += wl.size
            self._alphas_host, e0 = alphas_all, np.empty(0, dtype=np.float64)
            self.sog = SOGDecomposition(self.dim, self.q_order, sigma_over_b, self.eps, t_min_u, e0, e0, e0, n_tail)
            return _build_1d_box_mats_from_alphas(self.q_order, alphas_all, include_adaptive=not self.use_directional), np.ascontiguousarray(lev_w[:, 0]), lev_w
        self.sog = build_sog_decomposition(self.dim, self.q_order, sigma_over_b, self.eps, min_lam_b=self.lam * float(np.min(leaf_extents)), max_lam_b=self.lam * float(np.max(leaf_extents)))
        self._alphas_host = 0.5 / (self.sog.deltas_unit**2) if self.sog.deltas_unit.size else np.empty(0, dtype=np.float64)
        mats = build_1d_gaussian_box_matrices(self.q_order, self.sog.deltas_unit, include_adaptive=not self.use_directional)
        lev_w = np.stack([((root_extent * (0.5**lv)) ** 2) * self.sog.base_weights_unit * np.exp(-((self.lam * root_extent * (0.5**lv)) ** 2) * self.sog.t_nodes_unit) for lv in active_levels], axis=1)
        b_u = float(leaf_extents[0])
        c_all = (b_u * b_u) * self.sog.base_weights_unit * np.exp(-((self.lam * b_u) ** 2) * self.sog.t_nodes_unit)
        return mats, c_all, lev_w

    def _get_inv_gl_weights_tree_dev(self, solver: DMKBoxTreeSolver, queue: cl.CommandQueue | None) -> Any:
        if self._inv_gl_weights_tree_dev is not None and self._inv_gl_weights_tree_owner_ref is not None and self._inv_gl_weights_tree_owner_ref() is solver:
            return self._inv_gl_weights_tree_dev
        if (um := getattr(solver, "_uniform_leaf_meta", None)) is not None:
            _, inv_perm0, leaf_blocks, _ = um
            dfs_inv = np.empty(self.n_leaves, dtype=self.real_dtype)
            dfs_inv[leaf_blocks] = self._inv_leaf_vol_scales_host
            inv_w_raw = np.ascontiguousarray(self._inv_w_nd_flat_host[inv_perm0], dtype=self.real_dtype)
            if queue is None or self.n_leaves < _SMALL_TREE_LEAF_THRESHOLD:
                inv_w = _to_dev_or_host(queue, np.ascontiguousarray((dfs_inv[:, None] * inv_w_raw[None, :]).ravel(), dtype=self.real_dtype))
            else:
                cla = _require_pyopencl()[1]
                tf = getattr(solver, "_active_transform", solver.transform) if self.transform == "auto" else self.transform
                inv_w, _ = dmk_fill_contiguous_leaf_weights(queue, cla.to_device(queue, dfs_inv), cla.to_device(queue, inv_w_raw), transform=tf)
            self._inv_gl_weights_tree_dev = inv_w
        else:
            inv_w_tree = np.zeros(solver.n_pts, dtype=self.real_dtype)
            inv_w_tree[solver.leaf_gather_idx_host] = self._inv_leaf_vol_scales_host[:, None] * self._inv_w_nd_flat_host[None, :]
            self._inv_gl_weights_tree_dev = _to_dev_or_host(queue, np.ascontiguousarray(inv_w_tree))
        try:
            self._inv_gl_weights_tree_owner_ref = weakref.ref(solver)
        except TypeError:
            self._inv_gl_weights_tree_owner_ref = None
        return self._inv_gl_weights_tree_dev

    def _gather_leaf_density(
        self, solver: DMKBoxTreeSolver, charges: Any, queue: cl.CommandQueue | None, *,
        is_bare_density: bool, f_leaf_fp16: tuple[Any, Any] | None, weights_tree: Any | None,
        n_rhs: int, tf: str, alloc: Any, wait_for: Sequence[Any] | None,
    ) -> tuple[Any, Any]:
        out_shape = (self.n_leaves, *((self.q_order,) * self.dim)) if n_rhs == 1 else (self.n_leaves, n_rhs, *((self.q_order,) * self.dim))
        inv_w = None if is_bare_density else self._get_inv_gl_weights_tree_dev(solver, queue)
        gidx = solver.leaf_gather_idx_dev
        if queue is None:
            if f_leaf_fp16 is not None:
                f_flat = per_box_unscale_native_c(f_leaf_fp16[0].reshape(self.n_leaves * n_rhs, self.n_q), f_leaf_fp16[1].reshape(self.n_leaves * n_rhs)).reshape(self.n_leaves, n_rhs, self.n_q)
                if not is_bare_density and weights_tree is not None:
                    f_flat = f_flat * gather_leaf_particles_native_c(weights_tree.reshape(1, solver.n_pts), gidx, weights=inv_w)
            else:
                f_flat = gather_leaf_particles_native_c(np.ascontiguousarray(charges, dtype=self.work_dtype), gidx, weights=inv_w)
            return np.ascontiguousarray(f_flat, dtype=self.work_dtype).reshape(out_shape), None

        cl, cla = _require_pyopencl()
        if f_leaf_fp16 is not None:
            f_2d, evt = per_box_unscale_device(queue, f_leaf_fp16[0].reshape(self.n_leaves * n_rhs, self.n_q), f_leaf_fp16[1].reshape(self.n_leaves * n_rhs), transform=tf, wait_for=wait_for, allocator=alloc)
            f_flat = f_2d.reshape(self.n_leaves, n_rhs, self.n_q)
            if not is_bare_density and weights_tree is not None:
                w_rat, evt = gather_leaf_particles(queue, weights_tree.reshape(1, solver.n_pts), gidx, weights_dev=inv_w, transform=tf, wait_for=[evt], allocator=alloc)
                evt.wait()
                f_flat = (f_flat * w_rat) if n_rhs == 1 else cla.to_device(queue, np.ascontiguousarray(f_flat.get(queue=queue) * w_rat.get(queue=queue), dtype=self.work_dtype), allocator=alloc)
                evt = cl.enqueue_marker(queue, wait_for=[evt, *getattr(f_flat, "events", ())])
        else:
            src = charges if np.dtype(charges.dtype) == self.work_dtype else charges.with_queue(queue).astype(self.work_dtype, queue=queue)
            f_flat, evt = gather_leaf_particles(queue, src, gidx, weights_dev=inv_w, transform=tf, wait_for=wait_for, allocator=alloc)
        return f_flat.reshape(out_shape), evt

    def _run_sog(
        self, f_nd: Any, queue: cl.CommandQueue | None, *, n_rhs: int, max_b: int, tf: str, alloc: Any, evt: Any, pool: Any = None,
        a0_axes: list[Any] | None = None, am_axes: list[Any] | None = None, ap_axes: list[Any] | None = None,
        self_axes: list[Any] | None = None, csr_axes: list[Any] | None = None,
        self_cw: Any | None = None, nbr_cw: Any | None = None, lev_w: Any | None = None,
    ) -> tuple[Any, Any]:
        s_cw = getattr(self, "_self_c_weights_dev", None) if self_cw is None else self_cw
        n_cw = getattr(self, "_c_weights_dev", None) if nbr_cw is None else nbr_cw
        l_w = getattr(self, "_lev_weights_dev", None) if lev_w is None else lev_w
        if queue is None:
            if not self.use_directional:
                return box_dmk_csr_sog_native_c(f_nd, self._mats_1d_dev, l_w, self._csr_starts_dev, self._pair_sbox_dev, self._pair_lev_dev, self._pair_mat_ids_dev, mats_1d_axes=csr_axes, pair_ids=self._pair_ids_dev, max_batch_bytes=max_b, pool=pool), None
            u_leaf: Any | None = None
            if self._n_self_modes:
                assert self._self_a0_dev is not None
                if self_axes is None:
                    u_leaf = box_dmk_sog_self_native_c(f_nd, self._self_a0_dev, s_cw, max_batch_bytes=max_b, pool=pool)
                else:
                    u_leaf = _run_chunked_sog_sweeps_native_c(f_nd, self._self_a0_dev, np.ascontiguousarray(np.swapaxes(self._self_a0_dev, 1, 2)), s_cw, np.zeros_like(f_nd), accumulate=False, max_batch_bytes=max_b, a0_axes=self_axes, pool=pool)
            if self._n_nbr_modes or u_leaf is None:
                u_leaf = box_dmk_directional_sog_native_c(f_nd, self._a0_dev, self._am_dev, self._ap_dev, n_cw, self._nbr_minus_dev, self._nbr_plus_dev, has_minus=self._has_minus_dev, has_plus=self._has_plus_dev, a0_axes=a0_axes, am_axes=am_axes, ap_axes=ap_axes, out_leaf=u_leaf, accumulate=(u_leaf is not None), max_batch_bytes=max_b, pool=pool)
            return u_leaf, None

        fn_self, fn_dir, fn_csr = (box_dmk_sog_self, box_dmk_directional_sog, box_dmk_csr_sog) if n_rhs == 1 else (box_dmk_sog_self_batch, box_dmk_directional_sog_batch, box_dmk_csr_sog_batch)
        if not self.use_directional:
            return fn_csr(queue, f_nd, self._mats_1d_dev, l_w, self._csr_starts_dev, self._pair_sbox_dev, self._pair_lev_dev, self._pair_mat_ids_dev, pair_ids_dev=self._pair_ids_dev, mats_1d_axes_dev=csr_axes, max_batch_bytes=max_b, transform=tf, wait_for=[evt], allocator=alloc)
        u_dev: Any | None = None
        if self._n_self_modes:
            if self_axes is None:
                u_dev, evt = fn_self(queue, f_nd, self._self_a0_dev, s_cw, max_batch_bytes=max_b, transform=tf, wait_for=[evt], allocator=alloc)
            else:
                cla = _require_pyopencl()[1]
                tk, wg = resolve_transform_kind(queue, tf)
                u_dev, evt = _run_chunked_sog_sweeps(queue, f_nd, self._self_a0_dev, s_cw, cla.zeros(queue, f_nd.shape, dtype=f_nd.dtype, allocator=alloc), dim=self.dim, n_leaves_val=self.n_leaves, q_shape=(self.q_order,) * self.dim, q=self.q_order, n_q_val=self.n_q, n_m_val=self._n_self_modes, val_dtype=self.work_dtype, accumulate=False, max_batch_bytes=max_b, transform_kind=tk, wg_size=wg, events=[evt], allocator=alloc, a0_axes=self_axes)
        if self._n_nbr_modes or u_dev is None:
            u_dev, evt = fn_dir(queue, f_nd, self._a0_dev, self._am_dev, self._ap_dev, n_cw, self._nbr_minus_dev, self._nbr_plus_dev, has_minus_dev=self._has_minus_dev, has_plus_dev=self._has_plus_dev, a0_axes_dev=a0_axes, am_axes_dev=am_axes, ap_axes_dev=ap_axes, out_leaf_dev=u_dev, accumulate=(u_dev is not None), max_batch_bytes=max_b, transform=tf, wait_for=[evt], allocator=alloc)
        return u_dev, evt

    def _apply_tail(self, f_nd: Any, u_nd: Any, queue: cl.CommandQueue | None, *, n_rhs: int, tf: str, alloc: Any, evt: Any, pool: Any = None) -> tuple[Any, Any]:
        if queue is None:
            return box_dmk_apply_laplacian_tail_native_c(f_nd, self._d2_dev, self._inv_h2_dev, self._tail_gammas_dev, u_nd, pool=pool), None
        fn = box_dmk_apply_laplacian_tail if n_rhs == 1 else box_dmk_apply_laplacian_tail_batch
        return fn(queue, f_nd, self._d2_dev, self._inv_h2_dev, self._tail_gammas_dev, u_nd, transform=tf, wait_for=[evt], allocator=alloc)

    def _scatter_leaf(self, solver: DMKBoxTreeSolver, u_nd: Any, out_dev: Any, queue: cl.CommandQueue | None, *, n_rhs: int, tf: str, evt: Any) -> Any:
        u_flat = u_nd.reshape(self.n_leaves, n_rhs, self.n_q)
        if queue is None:
            scatter_add_leaf_particles_native_c(u_flat, solver.leaf_gather_idx_dev, out_dev, accumulate=True)
            return None
        return scatter_add_leaf_particles(queue, u_flat, solver.leaf_gather_idx_dev, out_dev, accumulate=True, transform=tf, wait_for=[evt])[1]

    def _ctx(self, solver: DMKBoxTreeSolver) -> tuple[str, Any, Any, int]:
        tf = getattr(solver, "_active_transform", solver.transform) if self.transform == "auto" else self.transform
        return tf, getattr(solver, "_mem_pool", None), getattr(solver, "_host_scratch", None), int(getattr(solver, "max_workspace_bytes", 256 << 20))

    def __call__(
        self, solver: DMKBoxTreeSolver, weighted_charges_dev: Any, out_pot_dev: Any, queue: cl.CommandQueue | None, *,
        is_bare_density: bool = False, f_leaf_fp16: tuple[Any, Any] | None = None,
        weights_tree_dev: Any | None = None, wait_for: Sequence[Any] | None = None,
    ) -> Any:
        """Evaluate the Box-DMK List 1 local residual and accumulate into *out_pot_dev*."""
        tf, alloc, pool, max_b = self._ctx(solver)
        f_nd, evt = self._gather_leaf_density(solver, weighted_charges_dev, queue, is_bare_density=is_bare_density, f_leaf_fp16=f_leaf_fp16, weights_tree=weights_tree_dev, n_rhs=1, tf=tf, alloc=alloc, wait_for=wait_for)
        u_nd, evt = self._run_sog(f_nd, queue, n_rhs=1, max_b=max_b, tf=tf, alloc=alloc, evt=evt, pool=pool)
        u_nd, evt = self._apply_tail(f_nd, u_nd, queue, n_rhs=1, tf=tf, alloc=alloc, evt=evt, pool=pool)
        evt = self._scatter_leaf(solver, u_nd, out_pot_dev, queue, n_rhs=1, tf=tf, evt=evt)
        if queue is not None:
            attach_event(out_pot_dev, evt)
            self._last_event = evt
        return out_pot_dev

    def evaluate_batch(
        self, solver: DMKBoxTreeSolver, weighted_charges_dev: Any, out_pot_dev: Any, queue: cl.CommandQueue | None, *,
        is_bare_density: bool = False, f_leaf_fp16: tuple[Any, Any] | None = None,
        weights_tree_dev: Any | None = None, wait_for: Sequence[Any] | None = None,
    ) -> Any:
        """Evaluate batched multi-RHS Box-DMK List 1 local residual into *out_pot_dev*."""
        n_rhs = int(weighted_charges_dev.shape[0])
        if n_rhs == 1 or queue is None:
            for r in range(n_rhs):
                self(solver, weighted_charges_dev[r : r + 1], out_pot_dev[r : r + 1], queue, is_bare_density=is_bare_density, f_leaf_fp16=f_leaf_fp16 if n_rhs == 1 else None, weights_tree_dev=weights_tree_dev, wait_for=wait_for if r == 0 else None)
            return out_pot_dev
        cl, _ = _require_pyopencl()
        tf, alloc, _, max_b = self._ctx(solver)
        bpr = max(1, 2 * (self.n_leaves if self.use_directional else max(1, int(self._pair_sbox_dev.size))) * self.n_q * self.work_dtype.itemsize)
        k_chk = n_rhs if f_leaf_fp16 is not None else max(1, min(n_rhs, max_b // bpr))
        f_all, evt = (self._gather_leaf_density(solver, weighted_charges_dev, queue, is_bare_density=is_bare_density, f_leaf_fp16=f_leaf_fp16, weights_tree=weights_tree_dev, n_rhs=n_rhs, tf=tf, alloc=alloc, wait_for=wait_for) if f_leaf_fp16 is not None else (None, cl.enqueue_marker(queue, wait_for=list(wait_for) if wait_for else None)))
        for k0 in range(0, n_rhs, k_chk):
            kc = min(n_rhs, k0 + k_chk) - k0
            f_nd, evt = (f_all, evt) if f_all is not None else self._gather_leaf_density(solver, weighted_charges_dev[k0 : k0 + kc], queue, is_bare_density=is_bare_density, f_leaf_fp16=None, weights_tree=weights_tree_dev, n_rhs=kc, tf=tf, alloc=alloc, wait_for=[evt])
            u_nd, evt = self._run_sog(f_nd, queue, n_rhs=kc, max_b=max_b, tf=tf, alloc=alloc, evt=evt)
            u_nd, evt = self._apply_tail(f_nd, u_nd, queue, n_rhs=kc, tf=tf, alloc=alloc, evt=evt)
            evt = self._scatter_leaf(solver, u_nd, out_pot_dev[k0 : k0 + kc], queue, n_rhs=kc, tf=tf, evt=evt)
        attach_event(out_pot_dev, evt)
        self._last_event = evt
        return out_pot_dev

    def _ensure_grad_mats(self, queue: cl.CommandQueue | None) -> dict[str, Any]:
        if self._grad_cache is not None:
            return self._grad_cache
        wdt, mats_d = self.work_dtype, _build_1d_box_mats_from_alphas(self.q_order, self._alphas_host, include_adaptive=not self.use_directional, deriv=True)
        cache: dict[str, Any] = {"d1": _to_dev_or_host(queue, np.ascontiguousarray(_gl_diff_mats_1d(self.q_order)[0], wdt)), "inv_h": _to_dev_or_host(queue, np.ascontiguousarray((1.0 / self._leaf_extents_host).astype(wdt)))}
        if self.use_directional:
            inv_b = 1.0 / float(self._leaf_extents_host[0])
            cache.update({
                "self_a0_d": _upload_3d_with_t_cache(queue, mats_d[self._self_ids_host, 1], wdt) if self._n_self_modes else None,
                "self_c_g": _to_dev_or_host(queue, np.ascontiguousarray(self._c_all_host[self._self_ids_host] * inv_b, wdt)) if self._n_self_modes else None,
                "a0_d": _upload_3d_with_t_cache(queue, mats_d[self._nbr_ids_host, 1], wdt),
                "am_d": _upload_3d_with_t_cache(queue, mats_d[self._nbr_ids_host, 2], wdt),
                "ap_d": _upload_3d_with_t_cache(queue, mats_d[self._nbr_ids_host, 0], wdt),
                "c_g": _to_dev_or_host(queue, np.ascontiguousarray(self._c_all_host[self._nbr_ids_host] * inv_b, wdt)),
            })
        else:
            b_levs = np.array([self._root_extent * (0.5**lv) for lv in self._active_levels], dtype=np.float64)
            cache.update(mats_d=_to_dev_or_host(queue, np.ascontiguousarray(mats_d, wdt)), lev_w_g=_to_dev_or_host(queue, np.ascontiguousarray(self._lev_weights_host / b_levs[None, :], wdt)))
        self._grad_cache = cache
        return cache

    def eval_local_grad(
        self, solver: DMKBoxTreeSolver, weighted_charges_dev: Any, out_grad_list: list[Any], queue: cl.CommandQueue | None, *,
        is_bare_density: bool = False, f_leaf_fp16: tuple[Any, Any] | None = None,
        weights_tree_dev: Any | None = None, wait_for: Sequence[Any] | None = None,
    ) -> Any:
        """Evaluate analytical Box-DMK List 1 gradient and accumulate into *out_grad_list*."""
        tf, alloc, pool, max_b = self._ctx(solver)
        gc = self._ensure_grad_mats(queue)
        f_nd, evt = self._gather_leaf_density(solver, weighted_charges_dev, queue, is_bare_density=is_bare_density, f_leaf_fp16=f_leaf_fp16, weights_tree=weights_tree_dev, n_rhs=1, tf=tf, alloc=alloc, wait_for=wait_for)
        u0 = np.zeros_like(f_nd) if queue is None else _require_pyopencl()[1].zeros(queue, f_nd.shape, dtype=f_nd.dtype, allocator=alloc)
        u_tail, evt = self._apply_tail(f_nd, u0, queue, n_rhs=1, tf=tf, alloc=alloc, evt=evt, pool=pool)
        for ax in range(self.dim):
            sog_kw = (
                {"a0_axes": [gc["a0_d"] if d == ax else self._a0_dev for d in range(self.dim)], "am_axes": [gc["am_d"] if d == ax else self._am_dev for d in range(self.dim)], "ap_axes": [gc["ap_d"] if d == ax else self._ap_dev for d in range(self.dim)], "self_axes": [gc["self_a0_d"] if d == ax else self._self_a0_dev for d in range(self.dim)], "self_cw": gc["self_c_g"], "nbr_cw": gc["c_g"]}
                if self.use_directional else {"csr_axes": [gc["mats_d"] if d == ax else self._mats_1d_dev for d in range(self.dim)], "lev_w": gc["lev_w_g"]}
            )
            g_leaf, evt = self._run_sog(f_nd, queue, n_rhs=1, max_b=max_b, tf=tf, alloc=alloc, evt=evt, pool=pool, **sog_kw)
            n_o, n_i = self.n_leaves * (self.q_order**ax), self.q_order ** (self.dim - 1 - ax)
            if queue is None:
                dtail = contract_axis_native_c(np.asarray(u_tail).reshape(n_o, self.q_order, n_i), gc["d1"]).reshape(u_tail.shape)
                g_leaf = g_leaf + dtail * gc["inv_h"].reshape((self.n_leaves,) + (1,) * self.dim)
            else:
                dtail, evt = contract_axis(queue, u_tail.reshape(n_o, self.q_order, n_i), gc["d1"], n_o, self.q_order, self.q_order, n_i, transform=tf, wait_for=[evt], allocator=alloc)
                evt.wait()
                g_leaf = _to_dev_or_host(queue, np.ascontiguousarray(g_leaf.get(queue=queue) + dtail.get(queue=queue).reshape(u_tail.shape) * (1.0 / self._leaf_extents_host).astype(self.work_dtype).reshape((self.n_leaves,) + (1,) * self.dim), dtype=self.work_dtype))
            evt = self._scatter_leaf(solver, g_leaf, out_grad_list[ax], queue, n_rhs=1, tf=tf, evt=evt)
        return evt


def make_box_dmk_solver(
    queue: cl.CommandQueue | None, tree: Any, dmk_kernel: DMKKernel, *,
    trav: Any | None = None, eps: float = 1e-7, plan: Any | None = None,
    q_order: int | None = None, n_proxy: int | None = None, transform: str = "auto",
    periodic: bool = False, dtype: np.dtype | type = np.float64, precision: str | None = None,
    precision_policy: PrecisionPolicy | None = None, return_work_dtype: bool = False,
    trace_precision: bool = False, max_workspace_bytes: int | None = None,
    backend: str | None = None, use_native_c: bool = False,
) -> DMKBoxTreeSolver:
    """Create a table-free Box-DMK volume solver for Laplace, Yukawa, or Helmholtz."""
    if not isinstance(dmk_kernel, _BOX_DMK_KERNELS):
        raise TypeError(f"make_box_dmk_solver supports LaplaceDMKKernel, YukawaDMKKernel, and HelmholtzDMKKernel (got {type(dmk_kernel).__name__})")
    eff_periodic = bool(periodic or getattr(plan, "periodic", False))
    if plan is None:
        box_levels = np.asarray(to_host(queue, tree.box_levels), dtype=np.int32)
        plan = select_dmk_parameters(dmk_kernel.dim, dmk_kernel, eps=eps, root_extent=float(tree.root_extent), nlevels=(int(np.max(box_levels)) + 1 if box_levels.size else 1), periodic=eff_periodic)
    eff_backend = normalize_cpu_backend(backend, use_native_c=use_native_c)
    cl_dev = getattr(queue, "device", None)
    has_fp16 = device_has_native_fp16(cl_dev, backend=eff_backend) if precision == "auto" else device_supports_fp16(cl_dev)
    prec = resolve_precision(precision, eps=float(getattr(plan, "eps", eps)), has_fp16=has_fp16, dtype=dtype if precision is None else None, is_complex=bool(dmk_kernel.is_complex), policy=precision_policy)
    local_eval = BoxDMKLocalEvaluator(queue, tree, dmk_kernel, plan, trav=trav, q_order=q_order, transform="auto", periodic=eff_periodic, backend=eff_backend, dtype=np.float64 if prec.resolved in ("fp64", "mixed") else np.float32)
    return DMKBoxTreeSolver(queue, tree, dmk_kernel, plan, trav=trav, q_order=q_order, n_proxy=n_proxy, transform=transform, local_evaluator=local_eval, volume_projection=True, periodic=eff_periodic, dtype=dtype, precision=precision, precision_policy=precision_policy, return_work_dtype=return_work_dtype, trace_precision=trace_precision, max_workspace_bytes=max_workspace_bytes, backend=backend, use_native_c=use_native_c)
