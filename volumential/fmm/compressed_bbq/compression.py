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
    eval_patch_tensor_grid,
    lagrange_1d_val_deriv,
)
from volumential.fmm.compressed_bbq.kernels import (
    BBQKernelSpec,
    PairKind,
    eval_windowed_kernel,
)


def _psi_rule(
    par0: float, h_perp: float, n_ang: int, psi_panel_width: float
) -> tuple[np.ndarray, np.ndarray]:
    """Build composite Gauss--Legendre angular ``psi`` quadrature on a triangle."""
    ga, gwa = _cached_leggauss(n_ang)
    p_min, p_max = (
        math.asinh((-1.0 - par0) / h_perp),
        math.asinh((1.0 - par0) / h_perp),
    )
    if p_min < -0.25 and p_max > 0.25:
        n_lo = max(1, math.ceil(-p_min / psi_panel_width))
        n_hi = max(1, math.ceil(p_max / psi_panel_width))
        cuts = list(np.linspace(p_min, 0.0, n_lo + 1))[:-1] + list(
            np.linspace(0.0, p_max, n_hi + 1)
        )
    else:
        cuts = list(
            np.linspace(
                p_min,
                p_max,
                max(1, math.ceil((p_max - p_min) / psi_panel_width)) + 1,
            )
        )
    psi = np.concatenate(
        [
            0.5 * (cuts[k] + cuts[k + 1]) + 0.5 * (cuts[k + 1] - cuts[k]) * ga
            for k in range(len(cuts) - 1)
        ]
    )
    w_psi = np.concatenate(
        [0.5 * (cuts[k + 1] - cuts[k]) * gwa for k in range(len(cuts) - 1)]
    )
    return psi, w_psi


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
    """Build polar/sinh-angular Duffy quadrature rule on ``[-1, 1]^2``."""
    u_list: list[np.ndarray] = []
    v_list: list[np.ndarray] = []
    w_list: list[np.ndarray] = []
    gr, gwr = _cached_leggauss(n_rad)

    for h_perp, sign_perp, par0, is_u_perp in (
        (1.0 - u0, 1.0, v0, True),
        (1.0 + u0, -1.0, v0, True),
        (1.0 - v0, 1.0, u0, False),
        (1.0 + v0, -1.0, u0, False),
    ):
        if h_perp <= 1e-12:
            continue
        psi, w_psi = _psi_rule(par0, h_perp, n_ang, psi_panel_width)
        ch, sh = np.cosh(psi), np.sinh(psi)
        r_max = h_perp * ch
        if delta <= 0.0:
            t_rad, wt_rad = 0.5 * (gr + 1.0), 0.5 * gwr
            s = t_rad[:, None]
            par = par0 + s * (h_perp * sh[None, :])
            perp = np.broadcast_to(
                (u0 if is_u_perp else v0) + s * (sign_perp * h_perp), par.shape
            )
            jac = (t_rad * wt_rad)[:, None] * (h_perp * h_perp * ch * w_psi)[None, :]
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
                [0.5 * (edges[k + 1] - edges[k]) * gwr for k in range(n_sub)]
            )
            tau = t01[:, None] * tau_max[None, :]
            rho = delta * np.sinh(tau)
            s = rho / r_max[None, :]
            drho = (wt01[:, None] * tau_max[None, :]) * delta * np.cosh(tau)
            perp = (u0 if is_u_perp else v0) + s * (sign_perp * h_perp)
            par = par0 + s * (h_perp * sh[None, :])
            jac = (rho * drho) * (w_psi / ch)[None, :]
        u_list.append((perp if is_u_perp else par).ravel())
        v_list.append((par if is_u_perp else perp).ravel())
        w_list.append(jac.ravel())

    return np.concatenate(u_list), np.concatenate(v_list), np.concatenate(w_list)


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
    t_lo, t_hi = math.asinh((x_lo - x0) / delta), math.asinh((x_hi - x0) / delta)
    if t_lo < -0.25 and t_hi > 0.25:
        edges = np.concatenate(
            [
                np.linspace(t_lo, 0.0, max(1, math.ceil(-t_lo / panel_width)) + 1)[
                    :-1
                ],
                np.linspace(0.0, t_hi, max(1, math.ceil(t_hi / panel_width)) + 1),
            ]
        )
    else:
        n_sub = max(2 if delta < 0.7 else 1, math.ceil((t_hi - t_lo) / panel_width))
        edges = np.linspace(t_lo, t_hi, n_sub + 1, dtype=np.float64)
    gx, gw = _cached_leggauss(n_pts)
    tau = np.concatenate(
        [
            0.5 * (edges[k] + edges[k + 1]) + 0.5 * (edges[k + 1] - edges[k]) * gx
            for k in range(len(edges) - 1)
        ]
    )
    w_tau = np.concatenate(
        [0.5 * (edges[k + 1] - edges[k]) * gw for k in range(len(edges) - 1)]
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
    """Evaluate one close near-singular patch row via separable 1D BLAS."""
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
    y, nrm, jac, lu, lv = eval_patch_tensor_grid(y_mat, gl_x, u, v)
    k_val = eval_windowed_kernel(
        x_tgt[None, None, :] - y,
        nrm if spec.is_double else None,
        spec,
        part=part,
        sigma=sigma,
    )
    w2d = (wu[:, None] * wv[None, :]) * jac
    n_quad = len(u) * len(v)
    n_ch = 6 if spec.is_stokeslet else 1
    c_flops = 2 * n_ch * q * (n_quad + q * len(v))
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
    pair_kind: str = "edge_sharing"

    @property
    def storage_scalars(self) -> int:
        """Number of floating-point scalars stored for this block."""
        if self.rank == 0:
            return 0
        arr = self.v_factor if self.v_factor is not None else self.u_factor
        mult = 2 if np.iscomplexobj(arr) else 1
        return mult * (
            int(self.u_factor.size)
            + (0 if self.v_factor is None else int(self.v_factor.size))
        )

    def apply_flops_for_vector(self, vector_is_complex: bool = False) -> int:
        """Counted real FLOPs per single-RHS apply for real or complex vectors."""
        if self.rank == 0:
            return 0
        arr = self.v_factor if self.v_factor is not None else self.u_factor
        mult = 4 if np.iscomplexobj(arr) else (2 if vector_is_complex else 1)
        if self.is_dense_active or self.v_factor is None:
            fac = (
                3 if (self.u_factor.ndim == 3 and self.u_factor.shape[0] == 6) else 2
            )
            return fac * mult * int(self.u_factor.size)
        return 2 * mult * (int(self.u_factor.size) + int(self.v_factor.size))

    @property
    def apply_flops(self) -> int:
        """Counted floating-point operations per single-RHS apply."""
        return self.apply_flops_for_vector(vector_is_complex=False)


def _empty_block(
    target_patch: int,
    source_patch: int,
    dtype: np.dtype[object] | type = np.float64,
    pair_kind: str = "edge_sharing",
) -> CompressedBlock:
    """Create a rank-0 sentinel :class:`CompressedBlock`."""
    return CompressedBlock(
        target_patch=target_patch,
        source_patch=source_patch,
        row_idx=np.empty(0, dtype=np.int32),
        col_idx=np.empty(0, dtype=np.int32),
        u_factor=np.empty((0, 0), dtype=dtype),
        v_factor=None,
        rank=0,
        is_dense_active=True,
        pair_kind=pair_kind,
    )


def _sym6_to_3x3(m6: np.ndarray) -> np.ndarray:
    """Expand symmetric 6-channel ``(6, m_r, m_c)`` tensor to ``(3*m_r, 3*m_c)``."""
    m_r, m_c = m6.shape[1], m6.shape[2]
    m3 = np.empty((3 * m_r, 3 * m_c), dtype=np.float64)
    idx_map = ((0, 1, 2), (1, 3, 4), (2, 4, 5))
    for r in range(3):
        for c in range(3):
            m3[r * m_r : (r + 1) * m_r, c * m_c : (c + 1) * m_c] = m6[idx_map[r][c]]
    return m3


def _3x3_to_sym6(m3: np.ndarray, m_r: int, m_c: int) -> np.ndarray:
    """Pack symmetric ``(3*m_r, 3*m_c)`` matrix into ``(6, m_r, m_c)``."""
    m6 = np.empty((6, m_r, m_c), dtype=np.float64)
    pairs = ((0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2))
    for k, (r, c) in enumerate(pairs):
        m6[k] = m3[r * m_r : (r + 1) * m_r, c * m_c : (c + 1) * m_c]
    return m6


def _compute_panel_corners(surface: IntrinsicPatchSurface) -> np.ndarray:
    """Evaluate the 4 physical corners of every panel in ``surface``."""
    lu, du = lagrange_1d_val_deriv(surface.gl_x, np.array([-1.0, -1.0, 1.0, 1.0]))
    lv, dv = lagrange_1d_val_deriv(surface.gl_x, np.array([-1.0, 1.0, -1.0, 1.0]))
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
    """Classify a pair of distinct panels ``(i, j)`` geometrically."""
    if j not in surface.touching_neighbors[i]:
        return "near_non_touching"
    corners = (
        _compute_panel_corners(surface) if panel_corners is None else panel_corners
    )
    d = np.linalg.norm(corners[i][:, None, :] - corners[j][None, :, :], axis=-1)
    h_min = min(float(surface.panel_widths[i]), float(surface.panel_widths[j]))
    n_shared = int(np.sum(np.min(d, axis=1) < 0.02 * max(h_min, 1e-12)))
    return (
        "edge_sharing"
        if n_shared >= 2
        else ("vertex_sharing" if n_shared == 1 else "near_non_touching")
    )


def _svd_to_row_id(
    u_r: np.ndarray, sv_r: np.ndarray, vh_r: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
    """Convert rank-``r`` SVD ``u_r @ diag(sv_r) @ vh_r`` to exact Row-ID."""
    m_r, rank = u_r.shape
    _, r_qr, piv = cast(
        "tuple[np.ndarray, np.ndarray, np.ndarray]",
        sla.qr(u_r.conj().T, mode="economic", pivoting=True),
    )
    sk_loc = np.ascontiguousarray(piv[:rank], dtype=np.int32)
    rest_loc = np.ascontiguousarray(piv[rank:], dtype=np.int32)
    w_skel = np.ascontiguousarray((u_r[sk_loc] * sv_r[None, :]) @ vh_r)
    if rank == m_r:
        return sk_loc, rest_loc, np.empty((0, rank), dtype=u_r.dtype), w_skel
    diag = np.abs(np.diag(r_qr[:rank, :rank]))
    if len(diag) == 0 or float(np.min(diag)) <= 1e-12 * float(np.max(diag)):
        return None
    t_interp = np.ascontiguousarray(
        sla.solve_triangular(r_qr[:rank, :rank], r_qr[:rank, rank:], lower=False)
        .conj()
        .T
    )
    return (
        None
        if float(np.max(np.abs(t_interp))) > 1e3
        else (sk_loc, rest_loc, t_interp, w_skel)
    )


def _finalize_svd_block(
    u_r: np.ndarray,
    sv_r: np.ndarray,
    vh_r: np.ndarray,
    row_idx: np.ndarray,
    col_idx: np.ndarray,
    *,
    target_patch: int,
    source_patch: int,
    is_stokeslet: bool,
    pair_kind: PairKind,
    dense_override: np.ndarray | None = None,
) -> CompressedBlock:
    """Pick optimal Row-ID, UV low-rank, or active-dense block representation."""
    rank = len(sv_r)
    m_r, m_c = len(row_idx), len(col_idx)
    m_re, m_ce = u_r.shape[0], vh_r.shape[1]
    r_arr = np.ascontiguousarray(row_idx, dtype=np.int32)
    c_arr = np.ascontiguousarray(col_idx, dtype=np.int32)
    dense_sz = (6 * m_r * m_c) if is_stokeslet else (m_r * m_c)
    if (m_re + m_ce - rank) * rank < dense_sz:
        rid = _svd_to_row_id(u_r, sv_r, vh_r)
        if rid is not None:
            sk_loc, rest_loc, t_interp, w_sk = rid
            return CompressedBlock(
                target_patch=target_patch,
                source_patch=source_patch,
                row_idx=r_arr,
                col_idx=c_arr,
                u_factor=t_interp,
                v_factor=w_sk,
                rank=rank,
                is_dense_active=False,
                skel_rows=sk_loc
                if is_stokeslet
                else np.ascontiguousarray(r_arr[sk_loc], dtype=np.int32),
                rest_rows=rest_loc
                if is_stokeslet
                else np.ascontiguousarray(r_arr[rest_loc], dtype=np.int32),
                pair_kind=pair_kind,
            )
    if (m_re + m_ce) * rank < dense_sz:
        return CompressedBlock(
            target_patch=target_patch,
            source_patch=source_patch,
            row_idx=r_arr,
            col_idx=c_arr,
            u_factor=np.ascontiguousarray(u_r * sv_r[None, :]),
            v_factor=np.ascontiguousarray(vh_r),
            rank=rank,
            is_dense_active=False,
            pair_kind=pair_kind,
        )
    if dense_override is not None:
        u_dense = np.ascontiguousarray(dense_override)
    else:
        mat_full = (u_r * sv_r[None, :]) @ vh_r
        u_dense = (
            _3x3_to_sym6(mat_full, m_r, m_c)
            if is_stokeslet
            else np.ascontiguousarray(mat_full)
        )
    return CompressedBlock(
        target_patch=target_patch,
        source_patch=source_patch,
        row_idx=r_arr,
        col_idx=c_arr,
        u_factor=u_dense,
        v_factor=None,
        rank=rank,
        is_dense_active=True,
        pair_kind=pair_kind,
    )


def _early_stop_row_id_proxy(
    mat_rows_by_proxy: np.ndarray,
    tol: float,
    ref_norm: float,
    *,
    max_rank: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Compute early-stopping Row-ID of ``M`` (shape ``m_r x n_p``) via ACA/MGS."""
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
    thresh = tol * max(
        ref_norm, math.sqrt(float(np.max(col_norms2))) if m_r else 0.0
    )
    thresh2 = thresh * thresh
    lim = min(m_r, n_p) if max_rank is None else min(m_r, n_p, max_rank)
    piv = np.arange(m_r, dtype=np.int32)
    q_mat, r_mat = np.empty((n_p, lim), dtype=dt), np.zeros((lim, m_r), dtype=dt)
    rank, flops = 0, 2 * c_fl * n_p * m_r

    for k in range(lim):
        rel_p = int(np.argmax(col_norms2[k:]))
        p_idx = k + rel_p
        if float(col_norms2[p_idx]) <= thresh2:
            break
        if p_idx != k:
            a_cols[:, [k, p_idx]] = a_cols[:, [p_idx, k]]
            piv[k], piv[p_idx] = piv[p_idx], piv[k]
            col_norms2[k], col_norms2[p_idx] = col_norms2[p_idx], col_norms2[k]
            if k > 0:
                r_mat[:k, [k, p_idx]] = r_mat[:k, [p_idx, k]]
        v = a_cols[:, k].copy()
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
        q_mat[:, k], r_mat[k, k], rank = q_k, nrm, k + 1
        if k + 1 < m_r:
            proj = q_k.conj() @ a_cols[:, k + 1 :]
            r_mat[k, k + 1 :] = proj
            a_cols[:, k + 1 :] -= np.outer(q_k, proj)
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
    sk_loc, rest_loc = (
        np.ascontiguousarray(piv[:rank], dtype=np.int32),
        np.ascontiguousarray(piv[rank:], dtype=np.int32),
    )
    if len(rest_loc) == 0:
        return sk_loc, rest_loc, np.empty((0, rank), dtype=dt), flops
    t_trans = sla.solve_triangular(
        r_mat[:rank, :rank], r_mat[:rank, rank:], lower=False
    )
    return (
        sk_loc,
        rest_loc,
        np.ascontiguousarray(t_trans.conj().T),
        flops + c_fl * rank * rank * len(rest_loc),
    )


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
    pair_kind: str = "edge_sharing",
) -> tuple[CompressedBlock, int]:
    """Recompress low-rank factored block ``P_left @ W_skel`` in ``O(r^2 m_c)``."""
    m_re, r_in = p_left.shape
    m_ce = w_skel.shape[1]
    if m_re == 0 or m_ce == 0 or r_in == 0:
        return _empty_block(target_patch, source_patch, w_skel.dtype, pair_kind), 0
    c_fl = 4 if (np.iscomplexobj(p_left) or np.iscomplexobj(w_skel)) else 1
    q_p, r_p = cast("tuple[np.ndarray, np.ndarray]", sla.qr(p_left, mode="economic"))
    k_q = int(r_p.shape[0])
    u_c, sv, vh = np.linalg.svd(r_p @ w_skel, full_matrices=False)
    flops = c_fl * (
        2 * m_re * r_in * k_q
        + 2 * k_q * r_in * m_ce
        + 4 * k_q * m_ce * min(k_q, m_ce)
    )
    rank = int(np.sum(sv > tol * max(ref_norm, float(sv[0]) if len(sv) else 0.0)))
    if rank == 0:
        return _empty_block(
            target_patch, source_patch, w_skel.dtype, pair_kind
        ), flops
    u_r = q_p @ u_c[:, :rank]
    flops += 2 * c_fl * m_re * k_q * rank
    return _finalize_svd_block(
        u_r,
        sv[:rank],
        vh[:rank, :],
        row_idx,
        col_idx,
        target_patch=target_patch,
        source_patch=source_patch,
        is_stokeslet=is_stokeslet,
        pair_kind=pair_kind,
    ), flops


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
    pair_kind: str = "edge_sharing",
) -> tuple[CompressedBlock, int]:
    """Full dense SVD + Row-ID baseline for head-to-head setup comparison."""
    m_r, m_c = len(row_idx), len(col_idx)
    if m_r == 0 or m_c == 0:
        return _empty_block(target_patch, source_patch, mat.dtype, pair_kind), 0
    c_fl = 4 if np.iscomplexobj(mat) else 1
    work = _sym6_to_3x3(mat) if is_stokeslet else mat
    u_s, sv, vh = np.linalg.svd(work, full_matrices=False)
    svd_flops = (
        4
        * (1 if is_stokeslet else c_fl)
        * work.shape[0]
        * work.shape[1]
        * min(work.shape)
    )
    rank = int(np.sum(sv > tol * max(ref_norm, float(sv[0]) if len(sv) else 0.0)))
    if rank == 0:
        return _empty_block(
            target_patch, source_patch, mat.dtype, pair_kind
        ), svd_flops
    return _finalize_svd_block(
        u_s[:, :rank],
        sv[:rank],
        vh[:rank, :],
        row_idx,
        col_idx,
        target_patch=target_patch,
        source_patch=source_patch,
        is_stokeslet=is_stokeslet,
        pair_kind=pair_kind,
        dense_override=mat,
    ), svd_flops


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
    """Assemble all ``n_panels`` self-patch dense blocks via semi-separable Duffy."""
    n_p, q, n_b, gl_x = (
        surface.n_panels,
        surface.quad_order,
        surface.n_b,
        surface.gl_x,
    )
    gu, gv = np.meshgrid(gl_x, gl_x, indexing="ij")
    u_ref, v_ref = gu.ravel(), gv.ravel()
    p_grid = surface.panel_nodes.reshape(n_p, q, q, 3)
    y_u_mat = np.ascontiguousarray(
        p_grid.transpose(1, 2, 0, 3).reshape(q, q * n_p * 3)
    )
    y_v_mat = np.ascontiguousarray(
        p_grid.transpose(2, 1, 0, 3).reshape(q, q * n_p * 3)
    )

    use_full_minus_long = part == "short" and up_self is not None
    eval_part: Literal["full", "short"] = "full" if use_full_minus_long else part
    is_cplx_work = spec.is_complex and (eval_part == "full")
    blocks = (
        np.zeros((n_p, 6, n_b, n_b), dtype=np.float64)
        if spec.is_stokeslet
        else np.zeros(
            (n_p, n_b, n_b), dtype=np.complex128 if is_cplx_work else np.float64
        )
    )
    n_ch = 6 if spec.is_stokeslet else 1
    c_ker = 28 if spec.is_stokeslet else (24 if is_cplx_work else 18)
    gr, gwr = _cached_leggauss(n_rad)
    t_rad, wt_rad = 0.5 * (gr + 1.0), 0.5 * gwr
    total_quad, total_flops = 0, 0

    for a in range(n_b):
        u0, v0, x_a = float(u_ref[a]), float(v_ref[a]), surface.panel_nodes[:, a, :]
        for h_perp, sign_perp, par0, is_u_perp in (
            (1.0 - u0, 1.0, v0, True),
            (1.0 + u0, -1.0, v0, True),
            (1.0 - v0, 1.0, u0, False),
            (1.0 + v0, -1.0, u0, False),
        ):
            if h_perp <= 1e-12:
                continue
            psi, w_psi = _psi_rule(par0, h_perp, n_ang, psi_panel_width)
            n_psi, ch, sh = len(psi), np.cosh(psi), np.sinh(psi)
            perp_1d = (u0 if is_u_perp else v0) + t_rad * (sign_perp * h_perp)
            par_2d = par0 + t_rad[:, None] * (h_perp * sh[None, :])
            w_tri = (t_rad * wt_rad)[:, None] * (h_perp * h_perp * ch * w_psi)[
                None, :
            ]
            m_tri = n_rad * n_psi
            total_quad += n_p * m_tri

            l_perp, d_perp = lagrange_1d_val_deriv(gl_x, perp_1d)
            l_par_f, d_par_f = lagrange_1d_val_deriv(gl_x, par_2d.ravel())
            l_par, d_par = (
                l_par_f.reshape(n_rad, n_psi, q),
                d_par_f.reshape(n_rad, n_psi, q),
            )

            y_src = y_u_mat if is_u_perp else y_v_mat
            g_l = (l_perp @ y_src).reshape(n_rad, q, n_p, 3)
            g_dp = (d_perp @ y_src).reshape(n_rad, q, n_p, 3)
            yq = np.einsum("rqpd,rsq->prsd", g_l, l_par)
            dp_v, da_v = (
                np.einsum("rqpd,rsq->prsd", g_dp, l_par),
                np.einsum("rqpd,rsq->prsd", g_l, d_par),
            )
            cross = np.cross(dp_v, da_v) if is_u_perp else np.cross(da_v, dp_v)
            jq = np.linalg.norm(cross, axis=-1)
            nq = cross / np.maximum(jq[..., None], 1e-30)

            k_val = eval_windowed_kernel(
                x_a[:, None, None, :] - yq,
                nq if spec.is_double else None,
                spec,
                part=eval_part,
                sigma=None if eval_part == "full" else sigma,
            )
            wt = w_tri[None, :, :] * jq
            if spec.is_stokeslet:
                c_2d = np.einsum(
                    "pcrb,ra->pcab",
                    np.einsum(
                        "pcrs,rsb->pcrb",
                        np.transpose(k_val, (1, 0, 2, 3)) * wt[:, None, :, :],
                        l_par,
                    ),
                    l_perp,
                )
                blocks[:, :, a, :] += (
                    c_2d if is_u_perp else np.transpose(c_2d, (0, 1, 3, 2))
                ).reshape(n_p, 6, n_b)
            else:
                c_2d = np.einsum(
                    "prb,ra->pab",
                    np.einsum("prs,rsb->prb", k_val * wt, l_par),
                    l_perp,
                )
                blocks[:, a, :] += (
                    c_2d if is_u_perp else np.transpose(c_2d, (0, 2, 1))
                ).reshape(n_p, n_b)
            total_flops += n_p * (
                m_tri * c_ker
                + 2 * (2 if is_cplx_work else 1) * n_ch * q * n_rad * (n_psi + q)
            )

    if use_full_minus_long and up_self is not None:
        up_pts, up_nrm, up_w, up_1d = up_self
        q_up = up_1d.shape[0]
        sep_fl = 2 * (2 if spec.is_complex else 1) * n_ch * q * q_up * (q_up + q)
        for i in range(n_p):
            k_long = eval_windowed_kernel(
                surface.panel_nodes[i, :, None, :] - up_pts[i, None, :, :],
                up_nrm[i, None, :, :] if spec.is_double else None,
                spec,
                part="long",
                sigma=sigma,
            )
            if spec.is_stokeslet:
                tmp = (k_long * up_w[i, None, None, :]).reshape(
                    6, n_b, q_up, q_up
                ) @ up_1d
                blocks[i] -= np.einsum("caub,ui->caib", tmp, up_1d).reshape(
                    6, n_b, n_b
                )
            else:
                tmp = (k_long * up_w[i, None, :]).reshape(n_b, q_up, q_up) @ up_1d
                blocks[i] -= np.einsum("aub,ui->aib", tmp, up_1d).reshape(n_b, n_b)
        total_flops += n_p * n_b * (q_up * q_up * c_ker + sep_fl)
        if not (spec.is_complex and part == "full") and np.iscomplexobj(blocks):
            blocks = np.real(blocks)

    return np.ascontiguousarray(blocks), total_quad, int(total_flops)
