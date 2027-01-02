# SPDX-License-Identifier: MIT
"""Intrinsic quadrature, Row-ID compression, and touching-block builders."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Literal, cast

import numpy as np
from scipy import linalg as sla

from volumential.fmm._bie_common.dispatch import as_i32
from volumential.fmm._bie_common.quadrature import (
    build_polar_sinh_rule,  # noqa: F401
    cached_leggauss,
    eval_intrinsic_patch_chart_batched,
    eval_patch_tensor_grid,
    lagrange_1d_val_deriv,
    psi_rule as _psi_rule,
    sinh_1d_rule as _sinh_1d_rule,
)
from volumential.fmm.compressed_bbq.geometry import (
    IntrinsicPatchSurface,
    closest_point_on_patch_batch,
)
from volumential.fmm.compressed_bbq.kernels import (
    BBQKernelSpec,
    PairKind,
    eval_windowed_kernel,
)


def _eval_separable_sinh_row(
    x_tgt: np.ndarray, y_mat: np.ndarray, gl_x: np.ndarray,
    u0: float, v0: float, delta: float, spec: BBQKernelSpec,
    *, part: Literal["full", "short"] = "full", sigma: float | None = None,
    n_pts: int = 12, panel_width: float = 2.0,
    u_bounds: tuple[float, float] = (-1.0, 1.0),
    v_bounds: tuple[float, float] = (-1.0, 1.0),
) -> tuple[np.ndarray, int, int]:
    """Evaluate one close near-singular patch row via separable 1D BLAS."""
    q = len(gl_x)
    u, wu = _sinh_1d_rule(
        u0, delta, n_pts=n_pts, panel_width=panel_width,
        x_lo=u_bounds[0], x_hi=u_bounds[1],
    )
    v, wv = _sinh_1d_rule(
        v0, delta, n_pts=n_pts, panel_width=panel_width,
        x_lo=v_bounds[0], x_hi=v_bounds[1],
    )
    y, nrm, jac, lu, lv = eval_patch_tensor_grid(y_mat, gl_x, u, v)
    kv = eval_windowed_kernel(
        x_tgt[None, None] - y, nrm if spec.is_double else None,
        spec, part=part, sigma=sigma,
    )
    w2d, n_q = (wu[:, None] * wv[None]) * jac, len(u) * len(v)
    c_fl = 2 * (6 if spec.is_stokeslet else 1) * q * (n_q + q * len(v))
    if spec.is_stokeslet:
        return (
            np.stack([(lu.T @ (kv[c] * w2d) @ lv).ravel() for c in range(6)], 0),
            n_q, c_fl,
        )
    return (lu.T @ (kv * w2d) @ lv).ravel(), n_q, c_fl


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
        vs = 0 if self.v_factor is None else int(self.v_factor.size)
        return (2 if np.iscomplexobj(arr) else 1) * (int(self.u_factor.size) + vs)

    def apply_flops_for_vector(self, vector_is_complex: bool = False) -> int:
        """Counted real FLOPs per single-RHS apply for real or complex vectors."""
        if self.rank == 0:
            return 0
        arr = self.v_factor if self.v_factor is not None else self.u_factor
        mult = 4 if np.iscomplexobj(arr) else (2 if vector_is_complex else 1)
        if self.is_dense_active or self.v_factor is None:
            is6 = self.u_factor.ndim == 3 and self.u_factor.shape[0] == 6
            return (3 if is6 else 2) * mult * int(self.u_factor.size)
        return 2 * mult * (int(self.u_factor.size) + int(self.v_factor.size))

    @property
    def apply_flops(self) -> int:
        """Counted floating-point operations per single-RHS apply."""
        return self.apply_flops_for_vector(vector_is_complex=False)


def _empty_block(
    tp: int, sp: int, dt: np.dtype[Any] | type = np.float64,
    pk: str = "edge_sharing",
) -> CompressedBlock:
    """Create a rank-0 sentinel :class:`CompressedBlock`."""
    e = np.empty(0, np.int32)
    return CompressedBlock(
        tp, sp, e, e, np.empty((0, 0), dt), None, 0, True, pair_kind=pk
    )


def _sym6_to_3x3(m6: np.ndarray) -> np.ndarray:
    """Expand symmetric 6-channel ``(6, m_r, m_c)`` tensor to ``(3*m_r, 3*m_c)``."""
    return np.block([
        [m6[0], m6[1], m6[2]], [m6[1], m6[3], m6[4]], [m6[2], m6[4], m6[5]]
    ])


def _3x3_to_sym6(m3: np.ndarray, m_r: int, m_c: int) -> np.ndarray:
    """Pack symmetric ``(3*m_r, 3*m_c)`` matrix into ``(6, m_r, m_c)``."""
    return np.stack([
        m3[r * m_r : (r + 1) * m_r, c * m_c : (c + 1) * m_c]
        for r, c in ((0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2))
    ], axis=0)


def _compute_panel_corners(surface: IntrinsicPatchSurface) -> np.ndarray:
    """Evaluate the 4 physical corners of every panel in ``surface``."""
    lu, du = lagrange_1d_val_deriv(surface.gl_x, np.array([-1.0, -1.0, 1.0, 1.0]))
    lv, dv = lagrange_1d_val_deriv(surface.gl_x, np.array([-1.0, 1.0, -1.0, 1.0]))
    pg = surface.panel_nodes.reshape(
        surface.n_panels, surface.quad_order, surface.quad_order, 3
    )
    return np.ascontiguousarray(
        eval_intrinsic_patch_chart_batched(pg, lu, du, lv, dv)[0], np.float64
    )


def classify_panel_pair(
    surface: IntrinsicPatchSurface, i: int, j: int,
    *, panel_corners: np.ndarray | None = None,
) -> PairKind:
    """Classify a pair of distinct panels ``(i, j)`` geometrically."""
    if j not in surface.touching_neighbors[i]:
        return "near_non_touching"
    cor = _compute_panel_corners(surface) if panel_corners is None else panel_corners
    d = np.linalg.norm(cor[i][:, None] - cor[j][None], axis=-1)
    hm = min(float(surface.panel_widths[i]), float(surface.panel_widths[j]))
    n_sh = int(np.sum(np.min(d, axis=1) < 0.02 * max(hm, 1e-12)))
    return (
        "edge_sharing" if n_sh >= 2
        else ("vertex_sharing" if n_sh == 1 else "near_non_touching")
    )


def _svd_to_row_id(
    u_r: np.ndarray, sv_r: np.ndarray, vh_r: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
    """Convert rank-``r`` SVD ``u_r @ diag(sv_r) @ vh_r`` to exact Row-ID."""
    mr, rk = u_r.shape
    _, rqr, piv = cast(
        "tuple[np.ndarray, np.ndarray, np.ndarray]",
        sla.qr(u_r.conj().T, mode="economic", pivoting=True),
    )
    sk, rest = as_i32(piv[:rk]), as_i32(piv[rk:])
    wsk = np.ascontiguousarray((u_r[sk] * sv_r[None]) @ vh_r)
    if rk == mr:
        return sk, rest, np.empty((0, rk), dtype=u_r.dtype), wsk
    dg = np.abs(np.diag(rqr[:rk, :rk]))
    if len(dg) == 0 or float(np.min(dg)) <= 1e-12 * float(np.max(dg)):
        return None
    ti = np.ascontiguousarray(
        sla.solve_triangular(rqr[:rk, :rk], rqr[:rk, rk:], lower=False).conj().T
    )
    return None if float(np.max(np.abs(ti))) > 1e3 else (sk, rest, ti, wsk)


def _finalize_svd_block(
    u_r: np.ndarray, sv_r: np.ndarray, vh_r: np.ndarray,
    row_idx: np.ndarray, col_idx: np.ndarray, *, target_patch: int,
    source_patch: int, is_stokeslet: bool, pair_kind: PairKind,
    dense_override: np.ndarray | None = None,
) -> CompressedBlock:
    """Pick optimal Row-ID, UV low-rank, or active-dense block representation."""
    rk, mr, mc = len(sv_r), len(row_idx), len(col_idx)
    mre, mce, ra, ca = u_r.shape[0], vh_r.shape[1], as_i32(row_idx), as_i32(col_idx)
    dsz = (6 * mr * mc) if is_stokeslet else (mr * mc)
    if (mre + mce - rk) * rk < dsz:
        rid = _svd_to_row_id(u_r, sv_r, vh_r)
        if rid is not None:
            sk, rest, ti, wsk = rid
            return CompressedBlock(
                target_patch, source_patch, ra, ca, ti, wsk, rk, False,
                skel_rows=sk if is_stokeslet else as_i32(ra[sk]),
                rest_rows=rest if is_stokeslet else as_i32(ra[rest]),
                pair_kind=pair_kind,
            )
    if (mre + mce) * rk < dsz:
        return CompressedBlock(
            target_patch, source_patch, ra, ca,
            np.ascontiguousarray(u_r * sv_r[None]), np.ascontiguousarray(vh_r),
            rk, False, pair_kind=pair_kind,
        )
    if dense_override is not None:
        ud = np.ascontiguousarray(dense_override)
    else:
        mf = (u_r * sv_r[None]) @ vh_r
        ud = _3x3_to_sym6(mf, mr, mc) if is_stokeslet else np.ascontiguousarray(mf)
    return CompressedBlock(
        target_patch, source_patch, ra, ca, ud, None, rk, True, pair_kind=pair_kind
    )


def _early_stop_row_id_proxy(
    mat_rows_by_proxy: np.ndarray, tol: float, ref_norm: float,
    *, max_rank: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Compute early-stopping Row-ID of ``M`` (shape ``m_r x n_p``) via ACA/MGS."""
    is_c = bool(np.iscomplexobj(mat_rows_by_proxy))
    dt, cfl = (np.complex128, 4) if is_c else (np.float64, 1)
    ac = np.array(mat_rows_by_proxy.conj().T, dtype=dt, copy=True)
    n_p, mr = ac.shape
    if mr == 0 or n_p == 0:
        e = np.empty(0, np.int32)
        return e, e, np.empty((0, 0), dt), 0

    def _cn2(x: np.ndarray) -> np.ndarray:
        return np.sum(np.real(x * np.conj(x)), 0) if is_c else np.sum(x * x, 0)

    cn2 = _cn2(ac)
    thr = tol * max(ref_norm, math.sqrt(float(np.max(cn2))) if mr else 0.0)
    lim = min(mr, n_p) if max_rank is None else min(mr, n_p, max_rank)
    piv = np.arange(mr, dtype=np.int32)
    qm, rm = np.empty((n_p, lim), dt), np.zeros((lim, mr), dt)
    rk, fl = 0, 2 * cfl * n_p * mr
    for k in range(lim):
        pi = k + int(np.argmax(cn2[k:]))
        if float(cn2[pi]) <= thr * thr:
            break
        if pi != k:
            ac[:, [k, pi]] = ac[:, [pi, k]]
            piv[k], piv[pi], cn2[k], cn2[pi] = piv[pi], piv[k], cn2[pi], cn2[k]
            if k > 0:
                rm[:k, [k, pi]] = rm[:k, [pi, k]]
        v = ac[:, k].copy()
        if k > 0:
            qp = qm[:, :k]
            hc = qp.conj().T @ v
            v -= qp @ hc
            rm[:k, k] += hc
            fl += 4 * cfl * n_p * k
        nrm = float(np.linalg.norm(v))
        if nrm <= thr:
            break
        qk = v / nrm
        qm[:, k], rm[k, k], rk = qk, nrm, k + 1
        if k + 1 < mr:
            pr = qk.conj() @ ac[:, k + 1 :]
            rm[k, k + 1 :] = pr
            ac[:, k + 1 :] -= np.outer(qk, pr)
            cn2[k + 1 :] = _cn2(ac[:, k + 1 :])
            fl += 4 * cfl * n_p * (mr - k - 1)
    if rk == 0:
        return (
            np.empty(0, np.int32), np.arange(mr, dtype=np.int32),
            np.empty((mr, 0), dt), fl,
        )
    sk, rest = as_i32(piv[:rk]), as_i32(piv[rk:])
    if len(rest) == 0:
        return sk, rest, np.empty((0, rk), dt), fl
    tt = sla.solve_triangular(rm[:rk, :rk], rm[:rk, rk:], lower=False)
    return (
        sk, rest, np.ascontiguousarray(tt.conj().T),
        fl + cfl * rk * rk * len(rest),
    )


def _recompress_factored_to_block(
    p_left: np.ndarray, w_skel: np.ndarray, row_idx: np.ndarray,
    col_idx: np.ndarray, *, target_patch: int, source_patch: int,
    tol: float, ref_norm: float, is_stokeslet: bool,
    pair_kind: str = "edge_sharing",
) -> tuple[CompressedBlock, int]:
    """Recompress factored block ``P @ W`` (scalar or 6-ch Stokeslet)."""
    mr, rin, mc = p_left.shape[0], p_left.shape[1], w_skel.shape[-1]
    if mr == 0 or mc == 0 or rin == 0:
        return _empty_block(target_patch, source_patch, w_skel.dtype, pair_kind), 0
    qp, rp = cast("tuple[np.ndarray, np.ndarray]", sla.qr(p_left, mode="economic"))
    kq = int(rp.shape[0])
    cfl = 1 if is_stokeslet else (
        4 if (np.iscomplexobj(p_left) or np.iscomplexobj(w_skel)) else 1
    )
    rw = (
        _sym6_to_3x3(np.stack([rp @ w_skel[c] for c in range(6)], 0))
        if is_stokeslet else (rp @ w_skel)
    )
    uc, sv, vh = np.linalg.svd(rw, full_matrices=False)
    fl = (
        2 * mr * rin * rin + 12 * kq * rin * mc
        + 4 * (3 * kq) * (3 * mc) * min(3 * kq, 3 * mc)
        if is_stokeslet else cfl * (
            2 * mr * rin * kq + 2 * kq * rin * mc + 4 * kq * mc * min(kq, mc)
        )
    )
    rk = int(np.sum(sv > tol * max(ref_norm, float(sv[0]) if len(sv) else 0.0)))
    if rk == 0:
        eb = _empty_block(target_patch, source_patch, w_skel.dtype, pair_kind)
        return eb, int(fl)
    ur = (
        np.vstack([qp @ uc[c * kq : (c + 1) * kq, :rk] for c in range(3)])
        if is_stokeslet else (qp @ uc[:, :rk])
    )
    fl += (6 if is_stokeslet else 2 * cfl) * mr * kq * rk
    return _finalize_svd_block(
        ur, sv[:rk], vh[:rk], row_idx, col_idx, target_patch=target_patch,
        source_patch=source_patch, is_stokeslet=is_stokeslet,
        pair_kind=cast("PairKind", pair_kind),
    ), int(fl)


def _compress_dense_block_svd(
    mat: np.ndarray, row_idx: np.ndarray, col_idx: np.ndarray,
    *, target_patch: int, source_patch: int, tol: float, ref_norm: float,
    is_stokeslet: bool, pair_kind: str = "edge_sharing",
) -> tuple[CompressedBlock, int]:
    """Full dense SVD + Row-ID baseline for head-to-head setup comparison."""
    if len(row_idx) == 0 or len(col_idx) == 0:
        return _empty_block(target_patch, source_patch, mat.dtype, pair_kind), 0
    cfl = 1 if is_stokeslet else (4 if np.iscomplexobj(mat) else 1)
    wk = _sym6_to_3x3(mat) if is_stokeslet else mat
    us, sv, vh = np.linalg.svd(wk, full_matrices=False)
    sfl = 4 * cfl * wk.shape[0] * wk.shape[1] * min(wk.shape)
    rk = int(np.sum(sv > tol * max(ref_norm, float(sv[0]) if len(sv) else 0.0)))
    if rk == 0:
        return _empty_block(target_patch, source_patch, mat.dtype, pair_kind), sfl
    return _finalize_svd_block(
        us[:, :rk], sv[:rk], vh[:rk], row_idx, col_idx, target_patch=target_patch,
        source_patch=source_patch, is_stokeslet=is_stokeslet,
        pair_kind=cast("PairKind", pair_kind), dense_override=mat,
    ), sfl


def _quadrature_orders_for_tol(tol: float) -> tuple[int, int, int, float, float]:
    """Return ``(n_rad_self, n_ang_self, n_sinh_nbr, sinh_pw, bw_mult)``."""
    if tol <= 5e-10:
        return 11, 11, 12, 2.0, 2.60
    return (10, 10, 11, 2.2, 2.40) if tol <= 5e-8 else (9, 9, 9, 2.5, 2.10)


def _build_self_patch_blocks(
    surface: IntrinsicPatchSurface, spec: BBQKernelSpec,
    *, part: Literal["full", "short"] = "short", sigma: float | None = None,
    n_rad: int = 11, n_ang: int = 11, psi_panel_width: float = 2.6,
    up_self: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None,
) -> tuple[np.ndarray, int, int]:
    """Assemble all ``n_panels`` self-patch dense blocks via semi-separable Duffy."""
    n_p, q, nb, glx = surface.n_panels, surface.quad_order, surface.n_b, surface.gl_x
    ur, vr = (a.ravel() for a in np.meshgrid(glx, glx, indexing="ij"))
    pg = surface.panel_nodes.reshape(n_p, q, q, 3)
    yu = np.ascontiguousarray(pg.transpose(1, 2, 0, 3).reshape(q, q * n_p * 3))
    yv = np.ascontiguousarray(pg.transpose(2, 1, 0, 3).reshape(q, q * n_p * 3))
    fml = part == "short" and up_self is not None
    ep: Literal["full", "short"] = "full" if fml else part
    cw = spec.is_complex and (ep == "full")
    sh = (n_p, 6, nb, nb) if spec.is_stokeslet else (n_p, nb, nb)
    dt = np.complex128 if (cw and not spec.is_stokeslet) else np.float64
    blks = np.zeros(sh, dt)
    nch, cker = (6, 28) if spec.is_stokeslet else (1, 24 if cw else 18)
    gr, gwr = cached_leggauss(n_rad)
    tr, wtr = 0.5 * (gr + 1.0), 0.5 * gwr
    tq = tfl = 0
    for a in range(nb):
        u0, v0, xa = float(ur[a]), float(vr[a]), surface.panel_nodes[:, a, :]
        for hp, sp, par0, is_u in (
            (1.0 - u0, 1.0, v0, True), (1.0 + u0, -1.0, v0, True),
            (1.0 - v0, 1.0, u0, False), (1.0 + v0, -1.0, u0, False),
        ):
            if hp <= 1e-12:
                continue
            psi, wpsi = _psi_rule(par0, hp, n_ang, psi_panel_width)
            npsi = len(psi)
            p1d = (u0 if is_u else v0) + tr * (sp * hp)
            p2d = par0 + tr[:, None] * (hp * np.sinh(psi)[None])
            wtri = (tr * wtr)[:, None] * (hp * hp * np.cosh(psi) * wpsi)[None]
            tq += n_p * n_rad * npsi
            lp, dp = lagrange_1d_val_deriv(glx, p1d)
            la, da = (
                x.reshape(n_rad, npsi, q)
                for x in lagrange_1d_val_deriv(glx, p2d.ravel())
            )
            ys = yu if is_u else yv
            gl, gd = (
                (lp @ ys).reshape(n_rad, q, n_p, 3),
                (dp @ ys).reshape(n_rad, q, n_p, 3),
            )
            yq, dpv, dav = (
                np.einsum("rqpd,rsq->prsd", gl, la),
                np.einsum("rqpd,rsq->prsd", gd, la),
                np.einsum("rqpd,rsq->prsd", gl, da),
            )
            cr = np.cross(dpv, dav) if is_u else np.cross(dav, dpv)
            jq = np.linalg.norm(cr, axis=-1)
            kv = eval_windowed_kernel(
                xa[:, None, None] - yq,
                cr / np.maximum(jq[..., None], 1e-30) if spec.is_double else None,
                spec, part=ep, sigma=None if ep == "full" else sigma,
            )
            wt = wtri[None] * jq
            if spec.is_stokeslet:
                kwt = np.transpose(kv, (1, 0, 2, 3)) * wt[:, None]
                c2 = np.einsum(
                    "pcrb,ra->pcab", np.einsum("pcrs,rsb->pcrb", kwt, la), lp
                )
                blks[:, :, a, :] += (
                    c2 if is_u else np.transpose(c2, (0, 1, 3, 2))
                ).reshape(n_p, 6, nb)
            else:
                c2 = np.einsum(
                    "prb,ra->pab", np.einsum("prs,rsb->prb", kv * wt, la), lp
                )
                blks[:, a, :] += (
                    c2 if is_u else np.transpose(c2, (0, 2, 1))
                ).reshape(n_p, nb)
            tfl += n_p * (
                n_rad * npsi * cker
                + 2 * (2 if cw else 1) * nch * q * n_rad * (npsi + q)
            )
    if fml and up_self is not None:
        up_p, up_n, up_w, u1 = up_self
        qu = u1.shape[0]
        sfl = 2 * (2 if spec.is_complex else 1) * nch * q * qu * (qu + q)
        for i in range(n_p):
            kl = eval_windowed_kernel(
                surface.panel_nodes[i, :, None] - up_p[i, None],
                up_n[i, None] if spec.is_double else None,
                spec, part="long", sigma=sigma,
            )
            if spec.is_stokeslet:
                t = (kl * up_w[i, None, None]).reshape(6, nb, qu, qu) @ u1
                blks[i] -= np.einsum("caub,ui->caib", t, u1).reshape(6, nb, nb)
            else:
                t = (kl * up_w[i, None]).reshape(nb, qu, qu) @ u1
                blks[i] -= np.einsum("aub,ui->aib", t, u1).reshape(nb, nb)
        tfl += n_p * nb * (qu * qu * cker + sfl)
        if not (spec.is_complex and part == "full") and np.iscomplexobj(blks):
            blks = np.real(blks)
    return np.ascontiguousarray(blks), tq, int(tfl)


def _assemble_p_node(
    mr: int, cl: np.ndarray, fa: np.ndarray, sk: np.ndarray,
    rest: np.ndarray, tf: np.ndarray, dt: np.dtype[Any] | type,
) -> np.ndarray:
    """Assemble ``(mr, len(cl) + len(sk))`` Row-ID interpolation matrix."""
    nc, rf = len(cl), len(sk)
    pn = np.zeros((mr, nc + rf), dtype=dt)
    if nc > 0:
        pn[cl, np.arange(nc)] = 1.0
    if rf > 0:
        pn[fa[sk], nc + np.arange(rf)] = 1.0
        if len(rest) > 0:
            pn[fa[rest], nc:] = tf
    return pn


def _eval_sinh_rows_batch(
    op: Any, x_pts: np.ndarray, ym: np.ndarray, urc: np.ndarray,
    vrc: np.ndarray, drc: np.ndarray, part: Literal["full", "short"],
    sigma: float | None, cker: int, cco: int, *,
    ub: tuple[float, float] = (-1.0, 1.0), vb: tuple[float, float] = (-1.0, 1.0),
    dt: np.dtype[Any] | type = np.float64, separable_flops: bool = True,
) -> tuple[np.ndarray, int]:
    """Evaluate a batch of target rows via separable 1D sinh-product BLAS."""
    nr, nb, is_st = len(x_pts), op.surface.n_b, op.spec.is_stokeslet
    nch = 6 if is_st else 1
    out = np.empty((6, nr, nb)) if is_st else np.empty((nr, nb), dt)
    fl = 0
    for k in range(nr):
        rv, nq, cfl = _eval_separable_sinh_row(
            x_pts[k], ym, op.surface.gl_x, float(urc[k]), float(vrc[k]),
            max(float(drc[k]), 1e-6), op.spec, part=part, sigma=sigma,
            n_pts=op._n_sinh_n, panel_width=op._sinh_pw, u_bounds=ub, v_bounds=vb,
        )
        fl += (
            (nq * cker + (1 if is_st else cco) * cfl)
            if separable_flops else nq * (cker + 2 * nch * nb)
        )
        out[..., k, :] = rv
    return out, fl


def _eval_proxy_row_id(
    op: Any, pt: np.ndarray, ps: np.ndarray, ns: np.ndarray, ws: np.ndarray,
    *, part: Literal["full", "short"], sigma: float | None,
    tscale: float, rnrm: float, cker: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    """Evaluate weighted kernel on proxy grid and run early-stop Row-ID."""
    kpx = eval_windowed_kernel(
        pt[:, None] - ps[None], ns[None] if op.spec.is_double else None,
        op.spec, part=part, sigma=sigma,
    )
    kw = kpx * (ws[None, None] if op.spec.is_stokeslet else ws[None])
    nr, nsrc = len(pt), len(ps)
    pm = (
        np.transpose(kw, (1, 0, 2)).reshape(nr, 6 * nsrc)
        if op.spec.is_stokeslet else kw
    )
    sk, rest, tm, qfl = _early_stop_row_id_proxy(pm, tscale * op.config.tol, rnrm)
    return kw, sk, rest, tm, nr * nsrc * cker + qfl


def _col_keep_mask(arr: np.ndarray, is_st: bool, ptol: float) -> np.ndarray:
    """Return boolean mask of columns whose Frobenius/2-norm exceeds ``ptol``."""
    return (
        np.sqrt(np.sum(arr * arr, axis=(0, 1))) > ptol
        if is_st else np.linalg.norm(arr, axis=0) > ptol
    )


def _build_touching_block_proxy_row_id_full_impl(
    op: Any, i: int, j: int, pts_i: np.ndarray, ref_nrm: float,
    *, pair_kind: PairKind = "edge_sharing",
) -> tuple[list[CompressedBlock], int, int]:
    """Build compressed full-kernel ``G_full`` near-patch block(s)."""
    s, q, nb, is_st = (
        op.surface, op.surface.quad_order, op.surface.n_b, op.spec.is_stokeslet
    )
    pj = s.panel_nodes[j]
    ym = np.ascontiguousarray(pj.reshape(q, q * 3))
    is_c = op.spec.is_complex and (not is_st)
    dt, cco = (np.complex128, 2) if is_c else (np.float64, 1)
    cker = 28 if is_st else (24 if op.spec.is_complex else 18)
    aidx, fl = np.arange(nb, dtype=np.int32), 0
    if pair_kind == "near_non_touching" and (j not in s.touching_neighbors[i]):
        qm = q + (6 if op.config.tol <= 5e-8 else 4)
        gx, gw = cached_leggauss(qm)
        p2, n2, jc, lu1, _ = eval_patch_tensor_grid(ym, s.gl_x, gx, gx)
        kw, sk, rest, ti, pfl = _eval_proxy_row_id(
            op, pts_i, p2.reshape(-1, 3), n2.reshape(-1, 3),
            (jc * (gw[:, None] * gw[None])).ravel(),
            part="full", sigma=None, tscale=0.15, rnrm=ref_nrm, cker=cker,
        )
        fl, rsk = fl + pfl, len(sk)
        if rsk == 0:
            return [], int(fl), 0
        pn = _assemble_p_node(
            nb, np.empty(0, np.int32), aidx, sk, rest, ti,
            np.float64 if is_st else dt,
        )
        if is_st:
            t = np.einsum("ai,csij->csaj", lu1.T, kw[:, sk].reshape(6, rsk, qm, qm))
            wsk = np.einsum("csaj,jb->csab", t, lu1).reshape(6, rsk, nb)
        else:
            t = np.einsum("ai,sij->saj", lu1.T, kw[sk].reshape(rsk, qm, qm))
            wsk = np.einsum("saj,jb->sab", t, lu1).reshape(rsk, nb)
        fl += (12 if is_st else 2 * cco) * rsk * q * qm * (qm + q)
        blk, rfl = _recompress_factored_to_block(
            pn, wsk, aidx, aidx, target_patch=i, source_patch=j,
            tol=0.35 * op.config.tol, ref_norm=ref_nrm,
            is_stokeslet=is_st, pair_kind=pair_kind,
        )
        return ([blk] if blk.rank > 0 else []), int(fl + rfl), rsk

    urc, vrc, _, drc = closest_point_on_patch_batch(pts_i, pj, s.gl_x)
    dspl = 0.32 if s.metric_anisotropy <= 1.5 else 0.36
    cl, fa = np.flatnonzero(drc < dspl), np.flatnonzero(drc >= dspl)
    nc, nf = len(cl), len(fa)
    skf, restf = np.empty(0, np.int32), np.empty(0, np.int32)
    tf = np.empty((0, 0), dt)
    if nf > 0:
        un, vn = (urc[cl], vrc[cl]) if nc > 0 else (urc, vrc)
        nps = 8 if op.config.tol <= 5e-8 else 7
        npg = max(q + (4 if op.config.tol <= 5e-8 else 3), 12)
        us, wus = (
            _sinh_1d_rule(float(np.median(un)), 0.22, n_pts=nps, panel_width=1.8)
            if float(np.ptp(un)) < 0.65 else cached_leggauss(npg)
        )
        vs, wvs = (
            _sinh_1d_rule(float(np.median(vn)), 0.22, n_pts=nps, panel_width=1.8)
            if float(np.ptp(vn)) < 0.65 else cached_leggauss(npg)
        )
        p2, n2, jp, _, _ = eval_patch_tensor_grid(ym, s.gl_x, us, vs)
        _, skf, restf, tf, pfl = _eval_proxy_row_id(
            op, pts_i[fa], p2.reshape(-1, 3), n2.reshape(-1, 3),
            (jp * (wus[:, None] * wvs[None])).ravel(),
            part="full", sigma=None, tscale=0.05, rnrm=ref_nrm, cker=cker,
        )
        fl += pfl
    rf = len(skf)
    evr = np.concatenate([cl, fa[skf]]) if rf > 0 else cl
    rsk = len(evr)
    if rsk == 0:
        return [], int(fl), 0
    wsk, rfl = _eval_sinh_rows_batch(
        op, pts_i[evr], ym, urc[evr], vrc[evr], drc[evr],
        "full", None, cker, cco, dt=dt,
    )
    fl += rfl
    pn = _assemble_p_node(nb, cl, fa, skf, restf, tf, np.float64 if is_st else dt)
    if is_st and rsk > int(0.65 * nb):
        m6 = np.stack([pn @ wsk[c] for c in range(6)], 0)
        blk = CompressedBlock(
            i, j, aidx, aidx, m6, None, min(3 * rsk, 3 * nb), True,
            pair_kind=pair_kind,
        )
        return [blk], int(fl + 12 * nb * rsk * nb), rsk
    blks, rec = _recompress_factored_to_block(
        pn, wsk, aidx, aidx, target_patch=i, source_patch=j,
        tol=0.35 * op.config.tol, ref_norm=ref_nrm,
        is_stokeslet=is_st, pair_kind=pair_kind,
    )
    fl += rec
    if (
        not is_st and op.config.seam_strip_split
        and pair_kind == "edge_sharing" and nc > 0 and nf > 0
    ):
        dcc = closest_point_on_patch_batch(pj, pts_i, s.gl_x)[3]
        cc = as_i32(np.flatnonzero(dcc < dspl))
        cf = as_i32(np.flatnonzero(dcc >= dspl))
        if len(cc) > 0 and len(cf) > 0:
            kwc: dict[str, Any] = {
                "target_patch": i, "source_patch": j, "tol": 0.35 * op.config.tol,
                "ref_norm": ref_nrm, "is_stokeslet": False, "pair_kind": pair_kind,
            }
            bf, f1 = (
                _recompress_factored_to_block(
                    pn[fa, nc:], wsk[nc:], as_i32(fa), aidx, **kwc
                )
                if rf > 0 else (_empty_block(i, j, dt, pair_kind), 0)
            )
            bcf, f2 = _compress_dense_block_svd(wsk[:nc, cf], as_i32(cl), cf, **kwc)
            bcc, f3 = _compress_dense_block_svd(wsk[:nc, cc], as_i32(cl), cc, **kwc)
            fl += f1 + f2 + f3
            sb = [b for b in (bf, bcf, bcc) if b.rank > 0]
            if sum(b.storage_scalars for b in sb) < blks.storage_scalars:
                return sb, int(fl), rsk
    return ([blks] if blks.rank > 0 else []), int(fl), rsk


def _build_touching_block_proxy_row_id_impl(
    op: Any, i: int, j: int, pts_i: np.ndarray, ref_nrm: float,
    u_nod: np.ndarray, v_nod: np.ndarray, *, pair_kind: PairKind = "edge_sharing",
) -> tuple[CompressedBlock, int, int]:
    """Build touching block via Active-Strip Proxy-Ring Row-ID (windowed DMK)."""
    assert op.sigma is not None
    s, q, nb, is_st = (
        op.surface, op.surface.quad_order, op.surface.n_b, op.spec.is_stokeslet
    )
    pj = s.panel_nodes[j]
    hp = max(float(s.panel_widths[i]), float(s.panel_widths[j]))
    rlim = op._r_supp + 0.08 * hp
    dij = np.linalg.norm(pts_i[:, None] - pj[None], axis=-1)
    rcand = as_i32(np.flatnonzero(np.min(dij, 1) <= rlim))
    scols = as_i32(np.flatnonzero(np.min(dij, 0) <= rlim))
    mr = len(rcand)
    if mr == 0:
        return _empty_block(i, j, np.float64, pair_kind), 0, 0
    xs = pts_i[rcand]
    urc, vrc, _, drc = closest_point_on_patch_batch(xs, pj, s.gl_x)
    dspl = 0.20 if s.metric_anisotropy <= 1.5 else 0.26
    cl, fa = np.flatnonzero(drc < dspl), np.flatnonzero(drc >= dspl)
    nc, nf = len(cl), len(fa)
    cker, fl, hj = (28 if is_st else 18), 0, float(s.panel_widths[j])
    pad = min(0.65, max(0.35, 3.0 * op.sigma / max(hj, 1e-12), 2.0 / q))
    if len(scols) > 0:
        ul, uh = (
            max(-1.0, float(np.min(u_nod[scols])) - pad),
            min(1.0, float(np.max(u_nod[scols])) + pad),
        )
        vl, vh = (
            max(-1.0, float(np.min(v_nod[scols])) - pad),
            min(1.0, float(np.max(v_nod[scols])) + pad),
        )
    else:
        ul, uh, vl, vh = -1.0, 1.0, -1.0, 1.0
    ym = np.ascontiguousarray(pj.reshape(q, q * 3))
    wcl: np.ndarray | None = None
    if nc > 0:
        wcl, cfl = _eval_sinh_rows_batch(
            op, xs[cl], ym, urc[cl], vrc[cl], drc[cl], "short",
            op.sigma, cker, 1, ub=(ul, uh), vb=(vl, vh),
        )
        fl += cfl
    skf, restf = np.empty(0, np.int32), np.empty(0, np.int32)
    tf, wskf = np.empty((0, 0)), None
    if nf > 0:
        bws = 2.65 if op.config.tol <= 5e-10 else 2.40
        sc_g = bws * 0.5 * hj * min(s.metric_anisotropy, 2.2) / op.sigma
        nus = min(max(q + 2, math.ceil((uh - ul) * sc_g)), op._q_up)
        nvs = min(max(q + 2, math.ceil((vh - vl) * sc_g)), op._q_up)
        gu_, wu_ = cached_leggauss(nus)
        gv_, wv_ = cached_leggauss(nvs)
        us, wus = 0.5 * (ul + uh) + 0.5 * (uh - ul) * gu_, 0.5 * (uh - ul) * wu_
        vs, wvs = 0.5 * (vl + vh) + 0.5 * (vh - vl) * gv_, 0.5 * (vh - vl) * wv_
        p2, n2, j2, lu1, lv1 = eval_patch_tensor_grid(ym, s.gl_x, us, vs)
        ps, ns = p2.reshape(-1, 3), n2.reshape(-1, 3)
        ws = (j2 * (wus[:, None] * wvs[None])).ravel()
        xf = xs[fa]
        ks = np.min(np.linalg.norm(xf[:, None] - ps[None], axis=-1), 0) <= (
            op._r_supp + 0.04 * hp
        )
        if np.any(ks):
            ki = np.flatnonzero(ks)
            ps, ns, ws = ps[ks], ns[ks], ws[ks]
            l2d = (lu1[ki // nvs, :, None] * lv1[ki % nvs, None, :]).reshape(
                len(ps), nb
            )
            kw, skf, restf, tf, pfl = _eval_proxy_row_id(
                op, xf, ps, ns, ws, part="short", sigma=op.sigma,
                tscale=(0.15 if is_st else 0.20), rnrm=ref_nrm, cker=cker,
            )
            fl += pfl
            if len(skf) > 0:
                wskf = (kw[:, skf, :] if is_st else kw[skf]) @ l2d
                fl += 2 * (6 if is_st else 1) * len(skf) * len(ps) * nb
    rf, rsk = len(skf), nc + len(skf)
    if rsk == 0:
        return _empty_block(i, j, np.float64, pair_kind), int(fl), 0
    pn = _assemble_p_node(mr, cl, fa, skf, restf, tf, np.float64)
    wa = np.empty((6, rsk, nb) if is_st else (rsk, nb))
    if nc > 0 and wcl is not None:
        wa[..., :nc, :] = wcl
    if rf > 0 and wskf is not None:
        wa[..., nc:, :] = wskf
    ptol = 0.1 * op.config.tol * ref_nrm
    kc = _col_keep_mask(wa, is_st, ptol)
    ac_i = as_i32(np.flatnonzero(kc))
    if len(ac_i) == 0:
        return _empty_block(i, j, np.float64, pair_kind), int(fl), rsk
    ws_ = wa[..., :, kc]
    wm = (
        np.transpose(ws_, (1, 0, 2)).reshape(ws_.shape[1], 6 * len(ac_i)).T
        if is_st else ws_.T
    )
    rw = cast("tuple[np.ndarray]", sla.qr(wm, mode="r"))[0]
    kr = np.linalg.norm(pn @ rw.T, axis=1) > ptol
    ar = rcand[kr]
    if len(ar) == 0:
        return _empty_block(i, j, np.float64, pair_kind), int(fl), rsk
    blk, rfl = _recompress_factored_to_block(
        pn[kr], ws_, ar, ac_i, target_patch=i, source_patch=j,
        tol=0.35 * op.config.tol, ref_norm=ref_nrm,
        is_stokeslet=is_st, pair_kind=pair_kind,
    )
    return blk, int(fl + rfl), rsk


def _build_touching_block_full_dense_svd_impl(
    op: Any, i: int, j: int, pts_i: np.ndarray, ref_nrm: float,
    *, pair_kind: PairKind = "edge_sharing",
) -> tuple[CompressedBlock, int, int]:
    """Baseline assembling all active rows before full dense SVD."""
    s, q, nb, is_st = (
        op.surface, op.surface.quad_order, op.surface.n_b, op.spec.is_stokeslet
    )
    pj = s.panel_nodes[j]
    hp = max(float(s.panel_widths[i]), float(s.panel_widths[j]))
    if op.config.windowed_dmk:
        dij = np.linalg.norm(pts_i[:, None] - pj[None], axis=-1)
        rcand = as_i32(np.flatnonzero(np.min(dij, 1) <= op._r_supp + 0.08 * hp))
    else:
        rcand = np.arange(nb, dtype=np.int32)
    mr = len(rcand)
    if mr == 0:
        return _empty_block(i, j, np.float64, pair_kind), 0, 0
    xs = pts_i[rcand]
    urc, vrc, _, drc = closest_point_on_patch_batch(xs, pj, s.gl_x)
    ym = np.ascontiguousarray(pj.reshape(q, q * 3))
    nch, cker = (6, 28) if is_st else (1, 24 if op.spec.is_complex else 18)
    is_cf = op.spec.is_complex and not op.config.windowed_dmk
    mat, fl = _eval_sinh_rows_batch(
        op, xs, ym, urc, vrc, drc, "full", None, cker,
        2 if op.spec.is_complex else 1,
        dt=np.complex128 if is_cf else np.float64, separable_flops=False,
    )
    if op.config.windowed_dmk:
        up, uw = op._up_nodes[j], op._up_weights[j]
        kl = eval_windowed_kernel(
            xs[:, None] - up[None],
            op._up_normals[j][None] if op.spec.is_double else None,
            op.spec, part="long", sigma=op.sigma,
        )
        fl += mr * len(up) * (cker + 2 * nch * nb)
        mat = mat - (kl * (uw[None, None] if is_st else uw[None])) @ op._up_l2d
        if (not is_st) and np.iscomplexobj(mat):
            mat = np.real(mat)
    ptol = 0.1 * op.config.tol * ref_nrm
    kc = _col_keep_mask(mat, is_st, ptol)
    kr = (
        np.sqrt(np.sum(mat * mat, axis=(0, 2))) > ptol
        if is_st else np.linalg.norm(mat, axis=1) > ptol
    )
    sub = mat[:, kr, :][:, :, kc] if is_st else mat[np.ix_(kr, kc)]
    blk, sfl = _compress_dense_block_svd(
        sub, rcand[kr], as_i32(np.flatnonzero(kc)), target_patch=i, source_patch=j,
        tol=0.35 * op.config.tol, ref_norm=ref_nrm,
        is_stokeslet=is_st, pair_kind=pair_kind,
    )
    return blk, int(fl + sfl), mr
