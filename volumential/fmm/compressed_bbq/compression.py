# SPDX-License-Identifier: MIT
"""Intrinsic quadrature and Active-Strip Proxy-Ring Row-ID block compression."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal, cast

import numpy as np
from scipy import linalg as sla

from volumential.fmm.compressed_bbq.geometry import (
    IntrinsicPatchSurface,
    _cached_leggauss,
    eval_intrinsic_patch_chart_batched,
    lagrange_1d_val_deriv,
)
from volumential.fmm.compressed_bbq.kernels import (
    BBQKernelSpec,
    PairKind,
    eval_windowed_kernel,
)


def build_polar_sinh_rule(
    u0: float,
    v0: float,
    delta: float,
    *,
    n_rad: int = 12,
    n_ang: int = 12,
    psi_panel_width: float = 2.6,
    tau_panel_width: float = 2.4,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build polar/sinh-angular Duffy quadrature rule on ``[-1, 1]^2``.

    Splits ``[-1, 1]^2`` into up to 4 triangles around ``(u0, v0)``.  Uses
    polar Duffy coordinates for singular self-patch targets (``delta <= 0``)
    and adaptive composite sinh-radial coordinates for near-singular targets
    (``delta > 0``).
    """
    u_list: list[np.ndarray] = []
    v_list: list[np.ndarray] = []
    w_list: list[np.ndarray] = []
    ga, gwa = _cached_leggauss(n_ang)
    gr, gwr = _cached_leggauss(n_rad)

    def _add_triangle(
        h_perp: float, sign_perp: float, par0: float, is_u_perp: bool
    ) -> None:
        p_min = math.asinh((-1.0 - par0) / h_perp)
        p_max = math.asinh((1.0 - par0) / h_perp)
        if p_min < -0.25 and p_max > 0.25:
            n_lo = max(1, math.ceil(-p_min / psi_panel_width))
            n_hi = max(1, math.ceil(p_max / psi_panel_width))
            cuts = list(np.linspace(p_min, 0.0, n_lo + 1))[:-1] + list(
                np.linspace(0.0, p_max, n_hi + 1)
            )
        else:
            n_a = max(1, math.ceil((p_max - p_min) / psi_panel_width))
            cuts = list(np.linspace(p_min, p_max, n_a + 1))
        psi = np.concatenate(
            [
                0.5 * (cuts[k] + cuts[k + 1])
                + 0.5 * (cuts[k + 1] - cuts[k]) * ga
                for k in range(len(cuts) - 1)
            ]
        )
        w_psi = np.concatenate(
            [
                0.5 * (cuts[k + 1] - cuts[k]) * gwa
                for k in range(len(cuts) - 1)
            ]
        )
        ch = np.cosh(psi)
        sh = np.sinh(psi)
        r_max = h_perp * ch

        if delta <= 0.0:
            t_rad = 0.5 * (gr + 1.0)
            wt_rad = 0.5 * gwr
            s = t_rad[:, None]
            par = par0 + s * (h_perp * sh[None, :])
            perp = np.broadcast_to(
                (u0 if is_u_perp else v0) + s * (sign_perp * h_perp),
                par.shape,
            )
            jac = (t_rad * wt_rad)[:, None] * (h_perp * h_perp * ch * w_psi)[
                None, :
            ]
        else:
            tau_max = np.arcsinh(r_max / delta)
            n_sub = max(1, math.ceil(float(np.max(tau_max)) / tau_panel_width))
            edges = np.linspace(0.0, 1.0, n_sub + 1)
            t01 = np.concatenate(
                [
                    0.5 * (edges[k] + edges[k + 1])
                    + 0.5 * (edges[k + 1] - edges[k]) * gr
                    for k in range(n_sub)
                ]
            )
            wt01 = np.concatenate(
                [
                    0.5 * (edges[k + 1] - edges[k]) * gwr
                    for k in range(n_sub)
                ]
            )
            tau = t01[:, None] * tau_max[None, :]
            rho = delta * np.sinh(tau)
            s = rho / r_max[None, :]
            drho = (wt01[:, None] * tau_max[None, :]) * delta * np.cosh(tau)
            perp = (u0 if is_u_perp else v0) + s * (sign_perp * h_perp)
            par = par0 + s * (h_perp * sh[None, :])
            jac = (rho * drho) * (w_psi / ch)[None, :]

        if is_u_perp:
            u_list.append(perp.ravel())
            v_list.append(par.ravel())
        else:
            u_list.append(par.ravel())
            v_list.append(perp.ravel())
        w_list.append(jac.ravel())

    if 1.0 - u0 > 1e-12:
        _add_triangle(1.0 - u0, 1.0, v0, True)
    if 1.0 + u0 > 1e-12:
        _add_triangle(1.0 + u0, -1.0, v0, True)
    if 1.0 - v0 > 1e-12:
        _add_triangle(1.0 - v0, 1.0, u0, False)
    if 1.0 + v0 > 1e-12:
        _add_triangle(1.0 + v0, -1.0, u0, False)

    return (
        np.concatenate(u_list),
        np.concatenate(v_list),
        np.concatenate(w_list),
    )


def _sinh_1d_rule(
    x0: float,
    delta: float,
    *,
    n_pts: int = 12,
    panel_width: float = 2.0,
    x_lo: float = -1.0,
    x_hi: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Build 1D sinh-graded composite Gauss--Legendre rule on ``[x_lo, x_hi]``."""
    t_lo = math.asinh((x_lo - x0) / delta)
    t_hi = math.asinh((x_hi - x0) / delta)
    if t_lo < -0.25 and t_hi > 0.25:
        n_lo = max(1, math.ceil(-t_lo / panel_width))
        n_hi = max(1, math.ceil(t_hi / panel_width))
        edges = np.concatenate(
            [
                np.linspace(t_lo, 0.0, n_lo + 1, dtype=np.float64)[:-1],
                np.linspace(0.0, t_hi, n_hi + 1, dtype=np.float64),
            ]
        )
    else:
        n_sub = max(
            2 if delta < 0.7 else 1, math.ceil((t_hi - t_lo) / panel_width)
        )
        edges = np.linspace(t_lo, t_hi, n_sub + 1, dtype=np.float64)
    gx, gw = _cached_leggauss(n_pts)
    n_seg = len(edges) - 1
    tau = np.concatenate(
        [
            0.5 * (edges[k] + edges[k + 1])
            + 0.5 * (edges[k + 1] - edges[k]) * gx
            for k in range(n_seg)
        ]
    )
    w_tau = np.concatenate(
        [0.5 * (edges[k + 1] - edges[k]) * gw for k in range(n_seg)]
    )
    return x0 + delta * np.sinh(tau), w_tau * delta * np.cosh(tau)


def _eval_separable_sinh_row(
    x_tgt: np.ndarray,
    y_mat: np.ndarray,
    gl_x: np.ndarray,
    u0: float,
    v0: float,
    delta: float,
    spec: BBQKernelSpec,
    *,
    part: Literal["full", "short"] = "full",
    sigma: float | None = None,
    n_pts: int = 12,
    panel_width: float = 2.0,
    u_bounds: tuple[float, float] = (-1.0, 1.0),
    v_bounds: tuple[float, float] = (-1.0, 1.0),
) -> tuple[np.ndarray, int, int]:
    """Evaluate one close near-singular patch row via separable 1D BLAS.

    Returns ``(row_val, n_quad_pts, contraction_flops)`` where
    ``contraction_flops`` is the exact separable 1D contraction FLOP count
    :math:`2 q (n_u n_v + q n_v)` per channel.
    """
    q = len(gl_x)
    u, wu = _sinh_1d_rule(
        u0,
        delta,
        n_pts=n_pts,
        panel_width=panel_width,
        x_lo=u_bounds[0],
        x_hi=u_bounds[1],
    )
    v, wv = _sinh_1d_rule(
        v0,
        delta,
        n_pts=n_pts,
        panel_width=panel_width,
        x_lo=v_bounds[0],
        x_hi=v_bounds[1],
    )
    nu, nv = len(u), len(v)
    lu, du = lagrange_1d_val_deriv(gl_x, u)
    lv, dv = lagrange_1d_val_deriv(gl_x, v)

    tl = (lu @ y_mat).reshape(nu, q, 3).transpose(0, 2, 1)
    tdu = (du @ y_mat).reshape(nu, q, 3).transpose(0, 2, 1)
    y = (tl @ lv.T).transpose(0, 2, 1)
    dy_u = (tdu @ lv.T).transpose(0, 2, 1)
    dy_v = (tl @ dv.T).transpose(0, 2, 1)
    cx = dy_u[..., 1] * dy_v[..., 2] - dy_u[..., 2] * dy_v[..., 1]
    cy = dy_u[..., 2] * dy_v[..., 0] - dy_u[..., 0] * dy_v[..., 2]
    cz = dy_u[..., 0] * dy_v[..., 1] - dy_u[..., 1] * dy_v[..., 0]
    jac = np.sqrt(cx * cx + cy * cy + cz * cz)
    inv_j = 1.0 / np.maximum(jac, 1e-30)
    nrm = (
        np.stack([cx * inv_j, cy * inv_j, cz * inv_j], axis=-1)
        if spec.is_double
        else None
    )

    k_val = eval_windowed_kernel(
        x_tgt[None, None, :] - y,
        nrm,
        spec,
        part=part,
        sigma=sigma,
    )
    w2d = (wu[:, None] * wv[None, :]) * jac
    n_quad = nu * nv
    n_ch = 6 if spec.is_stokeslet else 1
    # Exact separable contraction FLOPs: geom interp + lu.T @ (K*W) @ lv
    c_flops = 2 * n_ch * q * (n_quad + q * nv)
    if spec.is_stokeslet:
        out = np.empty((6, q * q), dtype=np.float64)
        for comp in range(6):
            out[comp] = (lu.T @ (k_val[comp] * w2d) @ lv).ravel()
        return out, n_quad, c_flops
    return (lu.T @ (k_val * w2d) @ lv).ravel(), n_quad, c_flops


@dataclass(frozen=True)
class CompressedBlock:
    """Compressed Row-ID or active-dense representation of one near-patch block."""

    target_patch: int
    source_patch: int
    row_idx: np.ndarray
    col_idx: np.ndarray
    u_factor: np.ndarray
    v_factor: np.ndarray | None
    rank: int
    is_dense_active: bool
    skel_rows: np.ndarray | None = None
    rest_rows: np.ndarray | None = None
    pair_kind: Literal["edge_sharing", "vertex_sharing", "near_non_touching"] = (
        "edge_sharing"
    )

    @property
    def storage_scalars(self) -> int:
        """Number of floating-point scalars stored for this block."""
        if self.rank == 0:
            return 0
        arr = self.v_factor if self.v_factor is not None else self.u_factor
        mult = 2 if np.iscomplexobj(arr) else 1
        n_u = int(self.u_factor.size)
        n_v = 0 if self.v_factor is None else int(self.v_factor.size)
        return mult * (n_u + n_v)

    def apply_flops_for_vector(self, vector_is_complex: bool = False) -> int:
        """Counted real FLOPs per single-RHS apply for real or complex vectors."""
        if self.rank == 0:
            return 0
        arr = self.v_factor if self.v_factor is not None else self.u_factor
        mat_cplx = bool(np.iscomplexobj(arr))
        # Complex-mat x complex-vec = 4x real MACs; real-mat x complex-vec = 2x
        mult = 4 if mat_cplx else (2 if vector_is_complex else 1)
        if self.is_dense_active or self.v_factor is None:
            if self.u_factor.ndim == 3 and self.u_factor.shape[0] == 6:
                return 3 * mult * int(self.u_factor.size)
            return 2 * mult * int(self.u_factor.size)
        return 2 * mult * (int(self.u_factor.size) + int(self.v_factor.size))

    @property
    def apply_flops(self) -> int:
        """Counted floating-point operations per single-RHS apply."""
        return self.apply_flops_for_vector(vector_is_complex=False)


def _compute_panel_corners(surface: IntrinsicPatchSurface) -> np.ndarray:
    """Evaluate the 4 physical corners of every panel in ``surface``."""
    cu = np.array([-1.0, -1.0, 1.0, 1.0], dtype=np.float64)
    cv = np.array([-1.0, 1.0, -1.0, 1.0], dtype=np.float64)
    lu, du = lagrange_1d_val_deriv(surface.gl_x, cu)
    lv, dv = lagrange_1d_val_deriv(surface.gl_x, cv)
    p_grid = surface.panel_nodes.reshape(
        surface.n_panels, surface.quad_order, surface.quad_order, 3
    )
    corners, _, _ = eval_intrinsic_patch_chart_batched(p_grid, lu, du, lv, dv)
    return np.ascontiguousarray(corners, dtype=np.float64)


def classify_panel_pair(
    surface: IntrinsicPatchSurface,
    i: int,
    j: int,
    *,
    panel_corners: np.ndarray | None = None,
) -> PairKind:
    """Classify a pair of distinct panels ``(i, j)`` geometrically.

    Returns ``"edge_sharing"`` (>= 2 shared corners), ``"vertex_sharing"``
    (exactly 1 shared corner), or ``"near_non_touching"`` (0 shared corners,
    including disjoint proximity neighbors).
    """
    if j not in surface.touching_neighbors[i]:
        return "near_non_touching"
    corners = (
        _compute_panel_corners(surface)
        if panel_corners is None
        else panel_corners
    )
    ci = corners[i]
    cj = corners[j]
    d = np.linalg.norm(ci[:, None, :] - cj[None, :, :], axis=-1)
    h_min = min(float(surface.panel_widths[i]), float(surface.panel_widths[j]))
    n_shared = int(np.sum(np.min(d, axis=1) < 0.02 * max(h_min, 1e-12)))
    if n_shared >= 2:
        return "edge_sharing"
    if n_shared == 1:
        return "vertex_sharing"
    return "near_non_touching"


def _svd_to_row_id(
    u_r: np.ndarray, sv_r: np.ndarray, vh_r: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
    """Convert rank-``r`` SVD ``u_r @ diag(sv_r) @ vh_r`` to exact Row-ID."""
    m_r, rank = u_r.shape
    qr_res = cast(
        "tuple[np.ndarray, np.ndarray, np.ndarray]",
        sla.qr(u_r.conj().T, mode="economic", pivoting=True),
    )
    _, r_qr, piv = qr_res
    sk_loc = np.ascontiguousarray(piv[:rank], dtype=np.int32)
    rest_loc = np.ascontiguousarray(piv[rank:], dtype=np.int32)
    w_skel = np.ascontiguousarray((u_r[sk_loc] * sv_r[None, :]) @ vh_r)
    if rank == m_r:
        t_interp = np.empty((0, rank), dtype=u_r.dtype)
        return sk_loc, rest_loc, t_interp, w_skel
    diag = np.abs(np.diag(r_qr[:rank, :rank]))
    if len(diag) == 0 or float(np.min(diag)) <= 1e-12 * float(np.max(diag)):
        return None
    t_trans = sla.solve_triangular(
        r_qr[:rank, :rank], r_qr[:rank, rank:], lower=False
    )
    t_interp = np.ascontiguousarray(t_trans.conj().T)
    if float(np.max(np.abs(t_interp))) > 1e3:
        return None
    return sk_loc, rest_loc, t_interp, w_skel


def _early_stop_row_id_proxy(
    mat_rows_by_proxy: np.ndarray,
    tol: float,
    ref_norm: float,
    *,
    max_rank: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Compute early-stopping Row-ID of ``M`` (shape ``m_r x n_p``) via ACA/MGS.

    Supports both real (``float64``) and complex (``complex128``) proxy
    matrices.  Uses column-pivoted modified Gram--Schmidt on ``M^H`` that
    halts as soon as the maximum residual row norm drops below
    ``tol * max(ref_norm, max_norm)``, avoiding full :math:`O(m_r^2 n_p)`
    factorization.

    Returns ``(sk_loc, rest_loc, T_interp, flops)`` where
    ``M[rest_loc] ~= T_interp @ M[sk_loc]``.
    """
    is_cplx = bool(np.iscomplexobj(mat_rows_by_proxy))
    dt = np.complex128 if is_cplx else np.float64
    c_fl = 4 if is_cplx else 1
    a_cols = np.array(mat_rows_by_proxy.conj().T, dtype=dt, copy=True)
    n_p, m_r = a_cols.shape
    if m_r == 0 or n_p == 0:
        return (
            np.empty(0, dtype=np.int32),
            np.empty(0, dtype=np.int32),
            np.empty((0, 0), dtype=dt),
            0,
        )

    col_norms2 = (
        np.sum(np.real(a_cols * np.conj(a_cols)), axis=0)
        if is_cplx
        else np.sum(a_cols * a_cols, axis=0)
    )
    max_nrm = math.sqrt(float(np.max(col_norms2))) if m_r else 0.0
    thresh = tol * max(ref_norm, max_nrm)
    thresh2 = thresh * thresh
    lim = min(m_r, n_p) if max_rank is None else min(m_r, n_p, max_rank)

    piv = np.arange(m_r, dtype=np.int32)
    q_mat = np.empty((n_p, lim), dtype=dt)
    r_mat = np.zeros((lim, m_r), dtype=dt)

    rank = 0
    flops = 2 * c_fl * n_p * m_r
    for k in range(lim):
        # Pick pivot column with largest remaining norm^2
        sub_n2 = col_norms2[k:]
        rel_p = int(np.argmax(sub_n2))
        p_idx = k + rel_p
        if float(sub_n2[rel_p]) <= thresh2:
            break
        if p_idx != k:
            a_cols[:, [k, p_idx]] = a_cols[:, [p_idx, k]]
            piv[k], piv[p_idx] = piv[p_idx], piv[k]
            col_norms2[k], col_norms2[p_idx] = col_norms2[p_idx], col_norms2[k]
            if k > 0:
                r_mat[:k, [k, p_idx]] = r_mat[:k, [p_idx, k]]

        v = a_cols[:, k].copy()
        # One re-orthogonalization pass against q_mat[:, :k] for stability
        if k > 0:
            q_prev = q_mat[:, :k]
            h_corr = q_prev.conj().T @ v
            v -= q_prev @ h_corr
            r_mat[:k, k] += h_corr
            flops += 4 * c_fl * n_p * k

        nrm = float(np.linalg.norm(v))
        if nrm <= thresh:
            break
        q_k = v / nrm
        q_mat[:, k] = q_k
        r_mat[k, k] = nrm
        rank = k + 1

        if k + 1 < m_r:
            proj = q_k.conj() @ a_cols[:, k + 1 :]
            r_mat[k, k + 1 :] = proj
            a_cols[:, k + 1 :] -= np.outer(q_k, proj)
            # Recompute remaining norm^2 safely to prevent cancellation drift
            rem = a_cols[:, k + 1 :]
            col_norms2[k + 1 :] = (
                np.sum(np.real(rem * np.conj(rem)), axis=0)
                if is_cplx
                else np.sum(rem * rem, axis=0)
            )
            flops += 4 * c_fl * n_p * (m_r - k - 1)

    if rank == 0:
        return (
            np.empty(0, dtype=np.int32),
            np.arange(m_r, dtype=np.int32),
            np.empty((m_r, 0), dtype=dt),
            flops,
        )

    sk_loc = np.ascontiguousarray(piv[:rank], dtype=np.int32)
    rest_loc = np.ascontiguousarray(piv[rank:], dtype=np.int32)
    if len(rest_loc) == 0:
        return sk_loc, rest_loc, np.empty((0, rank), dtype=dt), flops

    t_trans = sla.solve_triangular(
        r_mat[:rank, :rank], r_mat[:rank, rank:], lower=False
    )
    flops += c_fl * rank * rank * len(rest_loc)
    return sk_loc, rest_loc, np.ascontiguousarray(t_trans.conj().T), flops


def _recompress_factored_to_block(
    p_left: np.ndarray,
    w_skel: np.ndarray,
    row_idx: np.ndarray,
    col_idx: np.ndarray,
    *,
    target_patch: int,
    source_patch: int,
    tol: float,
    ref_norm: float,
    is_stokeslet: bool,
    pair_kind: Literal["edge_sharing", "vertex_sharing", "near_non_touching"] = (
        "edge_sharing"
    ),
) -> tuple[CompressedBlock, int]:
    """Recompress low-rank factored block ``P_left @ W_skel`` in ``O(r^2 m_c)``.

    Avoids ever forming or SVD-ing the full ``(m_r, m_c)`` dense matrix, and
    strictly falls back to dense storage whenever Row-ID/low-rank storage
    would meet or exceed dense break-even.
    """
    m_rows_eff, r_in = p_left.shape
    m_cols_eff = w_skel.shape[1]
    if m_rows_eff == 0 or m_cols_eff == 0 or r_in == 0:
        empty = np.empty((0, 0), dtype=w_skel.dtype)
        return (
            CompressedBlock(
                target_patch=target_patch,
                source_patch=source_patch,
                row_idx=np.empty(0, dtype=np.int32),
                col_idx=np.empty(0, dtype=np.int32),
                u_factor=empty,
                v_factor=None,
                rank=0,
                is_dense_active=True,
                pair_kind=pair_kind,
            ),
            0,
        )

    is_cplx = bool(np.iscomplexobj(p_left) or np.iscomplexobj(w_skel))
    c_fl = 4 if is_cplx else 1

    # Economic QR of P_left (m_rows_eff x r_in): Q (m_rows_eff x k_q), R (k_q x r_in)
    q_p, r_p = cast(
        "tuple[np.ndarray, np.ndarray]",
        sla.qr(p_left, mode="economic"),
    )
    k_q = int(r_p.shape[0])
    core = r_p @ w_skel  # (k_q, m_cols_eff)
    u_c, sv, vh = np.linalg.svd(core, full_matrices=False)
    flops = c_fl * (
        2 * m_rows_eff * r_in * k_q
        + 2 * k_q * r_in * m_cols_eff
        + 4 * k_q * m_cols_eff * min(k_q, m_cols_eff)
    )

    thresh = tol * max(ref_norm, float(sv[0]) if len(sv) else 0.0)
    rank = int(np.sum(sv > thresh))
    if rank == 0:
        empty = np.empty((0, 0), dtype=w_skel.dtype)
        return (
            CompressedBlock(
                target_patch=target_patch,
                source_patch=source_patch,
                row_idx=np.empty(0, dtype=np.int32),
                col_idx=np.empty(0, dtype=np.int32),
                u_factor=empty,
                v_factor=None,
                rank=0,
                is_dense_active=True,
                pair_kind=pair_kind,
            ),
            flops,
        )

    u_r = q_p @ u_c[:, :rank]
    flops += 2 * c_fl * m_rows_eff * k_q * rank
    sv_r = sv[:rank]
    vh_r = vh[:rank, :]

    m_r = len(row_idx)
    m_c = len(col_idx)
    dense_sz = (6 * m_r * m_c) if is_stokeslet else (m_r * m_c)
    id_sz = (m_rows_eff + m_cols_eff - rank) * rank

    if id_sz < dense_sz:
        rid = _svd_to_row_id(u_r, sv_r, vh_r)
        if rid is not None:
            sk_loc, rest_loc, t_interp, w_sk = rid
            if is_stokeslet:
                return (
                    CompressedBlock(
                        target_patch=target_patch,
                        source_patch=source_patch,
                        row_idx=np.ascontiguousarray(row_idx, dtype=np.int32),
                        col_idx=np.ascontiguousarray(col_idx, dtype=np.int32),
                        u_factor=t_interp,
                        v_factor=w_sk,
                        rank=rank,
                        is_dense_active=False,
                        skel_rows=sk_loc,
                        rest_rows=rest_loc,
                        pair_kind=pair_kind,
                    ),
                    flops,
                )
            return (
                CompressedBlock(
                    target_patch=target_patch,
                    source_patch=source_patch,
                    row_idx=np.ascontiguousarray(row_idx, dtype=np.int32),
                    col_idx=np.ascontiguousarray(col_idx, dtype=np.int32),
                    u_factor=t_interp,
                    v_factor=w_sk,
                    rank=rank,
                    is_dense_active=False,
                    skel_rows=np.ascontiguousarray(row_idx[sk_loc], dtype=np.int32),
                    rest_rows=np.ascontiguousarray(
                        row_idx[rest_loc], dtype=np.int32
                    ),
                    pair_kind=pair_kind,
                ),
                flops,
            )

    lr_sz = (m_rows_eff + m_cols_eff) * rank
    if lr_sz < dense_sz:
        return (
            CompressedBlock(
                target_patch=target_patch,
                source_patch=source_patch,
                row_idx=np.ascontiguousarray(row_idx, dtype=np.int32),
                col_idx=np.ascontiguousarray(col_idx, dtype=np.int32),
                u_factor=np.ascontiguousarray(u_r * sv_r[None, :]),
                v_factor=np.ascontiguousarray(vh_r),
                rank=rank,
                is_dense_active=False,
                pair_kind=pair_kind,
            ),
            flops,
        )

    # Fallback to compact active dense whenever low-rank >= dense break-even
    mat_full = (u_r * sv_r[None, :]) @ vh_r
    if is_stokeslet:
        # Pack symmetric 6-channel tensor from 3*m_r x 3*m_c
        m6 = np.empty((6, m_r, m_c), dtype=np.float64)
        m6[0] = mat_full[0:m_r, 0:m_c]
        m6[1] = mat_full[0:m_r, m_c : 2 * m_c]
        m6[2] = mat_full[0:m_r, 2 * m_c : 3 * m_c]
        m6[3] = mat_full[m_r : 2 * m_r, m_c : 2 * m_c]
        m6[4] = mat_full[m_r : 2 * m_r, 2 * m_c : 3 * m_c]
        m6[5] = mat_full[2 * m_r : 3 * m_r, 2 * m_c : 3 * m_c]
        u_dense = m6
    else:
        u_dense = np.ascontiguousarray(mat_full)
    return (
        CompressedBlock(
            target_patch=target_patch,
            source_patch=source_patch,
            row_idx=np.ascontiguousarray(row_idx, dtype=np.int32),
            col_idx=np.ascontiguousarray(col_idx, dtype=np.int32),
            u_factor=u_dense,
            v_factor=None,
            rank=rank,
            is_dense_active=True,
            pair_kind=pair_kind,
        ),
        flops,
    )


def _compress_dense_block_svd(
    mat: np.ndarray,
    row_idx: np.ndarray,
    col_idx: np.ndarray,
    *,
    target_patch: int,
    source_patch: int,
    tol: float,
    ref_norm: float,
    is_stokeslet: bool,
    pair_kind: Literal["edge_sharing", "vertex_sharing", "near_non_touching"] = (
        "edge_sharing"
    ),
) -> tuple[CompressedBlock, int]:
    """Full dense SVD + Row-ID baseline for head-to-head setup comparison."""
    m_r = len(row_idx)
    m_c = len(col_idx)
    if m_r == 0 or m_c == 0:
        empty = np.empty((0, 0), dtype=mat.dtype)
        return (
            CompressedBlock(
                target_patch=target_patch,
                source_patch=source_patch,
                row_idx=np.empty(0, dtype=np.int32),
                col_idx=np.empty(0, dtype=np.int32),
                u_factor=empty,
                v_factor=None,
                rank=0,
                is_dense_active=True,
                pair_kind=pair_kind,
            ),
            0,
        )

    c_fl = 4 if np.iscomplexobj(mat) else 1
    if is_stokeslet:
        m3 = np.empty((3 * m_r, 3 * m_c), dtype=np.float64)
        m3[0:m_r, 0:m_c] = mat[0]
        m3[0:m_r, m_c : 2 * m_c] = mat[1]
        m3[0:m_r, 2 * m_c : 3 * m_c] = mat[2]
        m3[m_r : 2 * m_r, 0:m_c] = mat[1]
        m3[m_r : 2 * m_r, m_c : 2 * m_c] = mat[3]
        m3[m_r : 2 * m_r, 2 * m_c : 3 * m_c] = mat[4]
        m3[2 * m_r : 3 * m_r, 0:m_c] = mat[2]
        m3[2 * m_r : 3 * m_r, m_c : 2 * m_c] = mat[4]
        m3[2 * m_r : 3 * m_r, 2 * m_c : 3 * m_c] = mat[5]
        u_s, sv, vh = np.linalg.svd(m3, full_matrices=False)
        svd_flops = 4 * (3 * m_r) * (3 * m_c) * min(3 * m_r, 3 * m_c)
        m_re, m_ce = 3 * m_r, 3 * m_c
    else:
        u_s, sv, vh = np.linalg.svd(mat, full_matrices=False)
        svd_flops = 4 * c_fl * m_r * m_c * min(m_r, m_c)
        m_re, m_ce = m_r, m_c

    thresh = tol * max(ref_norm, float(sv[0]) if len(sv) else 0.0)
    rank = int(np.sum(sv > thresh))
    if rank == 0:
        empty = np.empty((0, 0), dtype=mat.dtype)
        return (
            CompressedBlock(
                target_patch=target_patch,
                source_patch=source_patch,
                row_idx=np.empty(0, dtype=np.int32),
                col_idx=np.empty(0, dtype=np.int32),
                u_factor=empty,
                v_factor=None,
                rank=0,
                is_dense_active=True,
                pair_kind=pair_kind,
            ),
            svd_flops,
        )

    dense_sz = (6 * m_r * m_c) if is_stokeslet else (m_r * m_c)
    if (m_re + m_ce - rank) * rank < dense_sz:
        rid = _svd_to_row_id(u_s[:, :rank], sv[:rank], vh[:rank, :])
        if rid is not None:
            sk_loc, rest_loc, t_interp, w_sk = rid
            return (
                CompressedBlock(
                    target_patch=target_patch,
                    source_patch=source_patch,
                    row_idx=np.ascontiguousarray(row_idx, dtype=np.int32),
                    col_idx=np.ascontiguousarray(col_idx, dtype=np.int32),
                    u_factor=t_interp,
                    v_factor=w_sk,
                    rank=rank,
                    is_dense_active=False,
                    skel_rows=(
                        sk_loc
                        if is_stokeslet
                        else np.ascontiguousarray(row_idx[sk_loc], dtype=np.int32)
                    ),
                    rest_rows=(
                        rest_loc
                        if is_stokeslet
                        else np.ascontiguousarray(
                            row_idx[rest_loc], dtype=np.int32
                        )
                    ),
                    pair_kind=pair_kind,
                ),
                svd_flops,
            )

    if (m_re + m_ce) * rank < dense_sz:
        return (
            CompressedBlock(
                target_patch=target_patch,
                source_patch=source_patch,
                row_idx=np.ascontiguousarray(row_idx, dtype=np.int32),
                col_idx=np.ascontiguousarray(col_idx, dtype=np.int32),
                u_factor=np.ascontiguousarray(u_s[:, :rank] * sv[None, :rank]),
                v_factor=np.ascontiguousarray(vh[:rank, :]),
                rank=rank,
                is_dense_active=False,
                pair_kind=pair_kind,
            ),
            svd_flops,
        )

    return (
        CompressedBlock(
            target_patch=target_patch,
            source_patch=source_patch,
            row_idx=np.ascontiguousarray(row_idx, dtype=np.int32),
            col_idx=np.ascontiguousarray(col_idx, dtype=np.int32),
            u_factor=np.ascontiguousarray(mat),
            v_factor=None,
            rank=rank,
            is_dense_active=True,
            pair_kind=pair_kind,
        ),
        svd_flops,
    )


def _quadrature_orders_for_tol(tol: float) -> tuple[int, int, int, float, float]:
    """Return ``(n_rad_self, n_ang_self, n_sinh_nbr, sinh_pw, bw_mult)``."""
    if tol <= 5e-10:
        return 11, 11, 12, 2.0, 2.60
    if tol <= 5e-8:
        return 10, 10, 11, 2.2, 2.40
    return 9, 9, 9, 2.5, 2.10


def _build_self_patch_blocks(
    surface: IntrinsicPatchSurface,
    spec: BBQKernelSpec,
    *,
    part: Literal["full", "short"] = "short",
    sigma: float | None = None,
    n_rad: int = 11,
    n_ang: int = 11,
    psi_panel_width: float = 2.6,
    up_self: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None,
) -> tuple[np.ndarray, int, int]:
    """Assemble all ``n_panels`` self-patch dense blocks via semi-separable Duffy.

    On each of the 4 polar/sinh-angular Duffy triangles around ``(u_a, v_a)``,
    the perpendicular coordinate depends solely on the radial node ``s`` (not
    on the angular node ``psi``).  Factoring the 2D Lagrange contraction along
    ``(s, psi)`` reduces self-patch basis contraction FLOPs from
    :math:`O(q^2 n_{\\mathrm{rad}} n_{\\mathrm{ang}})` to
    :math:`O(q n_{\\mathrm{rad}} (n_{\\mathrm{ang}} + q))` with zero
    approximation error.

    Returns ``(self_blocks, n_quad_evals, total_self_flops)``.
    """
    n_p = surface.n_panels
    q = surface.quad_order
    n_b = surface.n_b
    gl_x = surface.gl_x
    gu, gv = np.meshgrid(gl_x, gl_x, indexing="ij")
    u_ref = gu.ravel()
    v_ref = gv.ravel()
    # Reshape panel coordinates for separable 1D geometry evaluation:
    # y_u: (q, q * n_p * 3) indexed by (u_idx, v_idx, p, 3)
    # y_v: (q, q * n_p * 3) indexed by (v_idx, u_idx, p, 3)
    p_grid = surface.panel_nodes.reshape(n_p, q, q, 3)
    y_u_mat = np.ascontiguousarray(
        p_grid.transpose(1, 2, 0, 3).reshape(q, q * n_p * 3)
    )
    y_v_mat = np.ascontiguousarray(
        p_grid.transpose(2, 1, 0, 3).reshape(q, q * n_p * 3)
    )

    use_full_minus_long = part == "short" and up_self is not None
    eval_part: Literal["full", "short"] = "full" if use_full_minus_long else part
    is_cplx_out = spec.is_complex and (part == "full")
    is_cplx_work = spec.is_complex and (eval_part == "full")
    dtype_work = np.complex128 if is_cplx_work else np.float64

    if spec.is_stokeslet:
        blocks = np.zeros((n_p, 6, n_b, n_b), dtype=np.float64)
    else:
        blocks = np.zeros((n_p, n_b, n_b), dtype=dtype_work)

    n_ch = 6 if spec.is_stokeslet else 1
    c_ker_eval = 28 if spec.is_stokeslet else (24 if is_cplx_work else 18)
    ga, gwa = _cached_leggauss(n_ang)
    gr, gwr = _cached_leggauss(n_rad)
    t_rad = 0.5 * (gr + 1.0)
    wt_rad = 0.5 * gwr

    total_quad_pts = 0
    total_flops = 0

    for a in range(n_b):
        u0 = float(u_ref[a])
        v0 = float(v_ref[a])
        x_a = surface.panel_nodes[:, a, :]  # (n_p, 3)

        tri_specs = (
            (1.0 - u0, 1.0, v0, True),
            (1.0 + u0, -1.0, v0, True),
            (1.0 - v0, 1.0, u0, False),
            (1.0 + v0, -1.0, u0, False),
        )
        for h_perp, sign_perp, par0, is_u_perp in tri_specs:
            if h_perp <= 1e-12:
                continue
            p_min = math.asinh((-1.0 - par0) / h_perp)
            p_max = math.asinh((1.0 - par0) / h_perp)
            if p_min < -0.25 and p_max > 0.25:
                n_lo = max(1, math.ceil(-p_min / psi_panel_width))
                n_hi = max(1, math.ceil(p_max / psi_panel_width))
                cuts = list(np.linspace(p_min, 0.0, n_lo + 1))[:-1] + list(
                    np.linspace(0.0, p_max, n_hi + 1)
                )
            else:
                n_a = max(1, math.ceil((p_max - p_min) / psi_panel_width))
                cuts = list(np.linspace(p_min, p_max, n_a + 1))
            psi = np.concatenate(
                [
                    0.5 * (cuts[k] + cuts[k + 1])
                    + 0.5 * (cuts[k + 1] - cuts[k]) * ga
                    for k in range(len(cuts) - 1)
                ]
            )
            w_psi = np.concatenate(
                [
                    0.5 * (cuts[k + 1] - cuts[k]) * gwa
                    for k in range(len(cuts) - 1)
                ]
            )
            n_psi = len(psi)
            ch = np.cosh(psi)
            sh = np.sinh(psi)

            # perp depends ONLY on radial index r (length n_rad)!
            perp_1d = (u0 if is_u_perp else v0) + t_rad * (sign_perp * h_perp)
            par_2d = par0 + t_rad[:, None] * (h_perp * sh[None, :])
            w_tri = (t_rad * wt_rad)[:, None] * (h_perp * h_perp * ch * w_psi)[
                None, :
            ]
            m_tri = n_rad * n_psi
            total_quad_pts += n_p * m_tri

            l_perp, d_perp = lagrange_1d_val_deriv(gl_x, perp_1d)  # (n_rad, q)
            l_par_f, d_par_f = lagrange_1d_val_deriv(
                gl_x, par_2d.ravel()
            )  # (n_rad * n_psi, q)
            l_par = l_par_f.reshape(n_rad, n_psi, q)
            d_par = d_par_f.reshape(n_rad, n_psi, q)

            # Separable geometry evaluation along perp first (n_rad << m_tri!)
            y_src_m = y_u_mat if is_u_perp else y_v_mat
            # (n_rad, q, n_p, 3)
            g_l = (l_perp @ y_src_m).reshape(n_rad, q, n_p, 3)
            g_dp = (d_perp @ y_src_m).reshape(n_rad, q, n_p, 3)
            # Contract along par axis -> (n_p, n_rad, n_psi, 3)
            yq = np.einsum("rqpd,rsq->prsd", g_l, l_par)
            d_perp_v = np.einsum("rqpd,rsq->prsd", g_dp, l_par)
            d_par_v = np.einsum("rqpd,rsq->prsd", g_l, d_par)
            if is_u_perp:
                cross = np.cross(d_perp_v, d_par_v)
            else:
                cross = np.cross(d_par_v, d_perp_v)
            jq = np.linalg.norm(cross, axis=-1)  # (n_p, n_rad, n_psi)
            nq = cross / np.maximum(jq[..., None], 1e-30)

            diff = x_a[:, None, None, :] - yq
            k_val = eval_windowed_kernel(
                diff,
                nq if spec.is_double else None,
                spec,
                part=eval_part,
                sigma=None if eval_part == "full" else sigma,
            )
            wt = w_tri[None, :, :] * jq  # (n_p, n_rad, n_psi)

            # Exact semi-separable contraction: O(q * n_rad * (n_psi + q))!
            if spec.is_stokeslet:
                # k_val: (6, n_p, n_rad, n_psi)
                kw = np.transpose(k_val, (1, 0, 2, 3)) * wt[:, None, :, :]
                # Contract angular axis s: (n_p, 6, n_rad, q_par)
                c_par = np.einsum("pcrs,rsb->pcrb", kw, l_par)
                # Contract radial axis r: (n_p, 6, q_perp, q_par)
                c_2d = np.einsum("pcrb,ra->pcab", c_par, l_perp)
                if not is_u_perp:
                    c_2d = np.transpose(c_2d, (0, 1, 3, 2))
                blocks[:, :, a, :] += c_2d.reshape(n_p, 6, n_b)
            else:
                kw = k_val * wt  # (n_p, n_rad, n_psi)
                c_par = np.einsum("prs,rsb->prb", kw, l_par)
                c_2d = np.einsum("prb,ra->pab", c_par, l_perp)
                if not is_u_perp:
                    c_2d = np.transpose(c_2d, (0, 2, 1))
                blocks[:, a, :] += c_2d.reshape(n_p, n_b)

            # Exact semi-separable FLOPs: kernel + angle + radial contractions
            # (real 1D Lagrange matrices x complex kernel = 2x real FLOPs)
            c_contr = 2 if is_cplx_work else 1
            total_flops += n_p * (
                m_tri * c_ker_eval
                + 2 * c_contr * n_ch * q * n_rad * (n_psi + q)
            )

    if use_full_minus_long and up_self is not None:
        up_pts, up_nrm, up_w, up_1d = up_self
        q = surface.quad_order
        q_up = up_1d.shape[0]
        m_up = q_up * q_up
        # Separable 1D contraction: 2 * c_contr * n_ch * q * q_up * (q_up + q)
        c_contr_l = 2 if spec.is_complex else 1
        sep_flops_per_tgt = 2 * c_contr_l * n_ch * q * q_up * (q_up + q)
        for i in range(n_p):
            diff_l = (
                surface.panel_nodes[i, :, None, :] - up_pts[i, None, :, :]
            )
            k_long = eval_windowed_kernel(
                diff_l,
                up_nrm[i, None, :, :] if spec.is_double else None,
                spec,
                part="long",
                sigma=sigma,
            )
            if spec.is_stokeslet:
                kw_4d = (k_long * up_w[i, None, None, :]).reshape(
                    6, n_b, q_up, q_up
                )
                tmp = kw_4d @ up_1d  # (6, n_b, q_up, q)
                blocks[i] -= np.einsum("caub,ui->caib", tmp, up_1d).reshape(
                    6, n_b, n_b
                )
            else:
                kw_3d = (k_long * up_w[i, None, :]).reshape(n_b, q_up, q_up)
                tmp = kw_3d @ up_1d  # (n_b, q_up, q)
                blocks[i] -= np.einsum("aub,ui->aib", tmp, up_1d).reshape(
                    n_b, n_b
                )
        total_flops += n_p * n_b * (m_up * c_ker_eval + sep_flops_per_tgt)
        if not is_cplx_out and np.iscomplexobj(blocks):
            blocks = np.real(blocks)

    return np.ascontiguousarray(blocks), total_quad_pts, int(total_flops)
