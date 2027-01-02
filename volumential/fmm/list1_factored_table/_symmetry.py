# SPDX-License-Identifier: MIT
"""Hyperoctahedral B3 orbit builders, PDE basis evaluation, and SVD."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from numpy.polynomial.chebyshev import chebvander
from numpy.polynomial.legendre import leggauss

from . import _types as _tp
from volumential.fmm._list1_factored_kernels import loopty_separable_3d
from volumential.fmm.pde_recurrence import recurrences as _rec
from volumential.tables import orbits as _orb, windowed_rke as _wrke
from volumential.tables.identity import identity_cardinal_rows
from volumential.tables.windowed_rke._core import (
    _build_radial_ppoly,
    _windowed_coefficients,
)


_apply_separable_3d = loopty_separable_3d


def _decode_quarter_vec_b_code(
    qtr_vec: tuple[int, int, int],
) -> tuple[tuple[int, int, int], int, tuple[int, int, int], int, int]:
    """Map non-self 3D quarter-vec to ``(canon_key, b_code, perm, pidx, refl)``."""
    q = (int(qtr_vec[0]), int(qtr_vec[1]), int(qtr_vec[2]))
    if q == (0, 0, 0):
        raise ValueError("qtr_vec must be non-zero")
    c_raw, b_u8 = _orb.offset_vec_to_canonical_orbit(q)
    ck, b_code = (int(c_raw[0]), int(c_raw[1]), int(c_raw[2])), int(b_u8)
    from volumential.fmm.pde_conforming.basis import (
        decode_bd_code,
        infer_bd_code_from_node_perm,
    )

    bd = infer_bd_code_from_node_perm(
        _orb.b_code_node_permutation(b_code, 2, 3), 2, 3
    )
    pt, refl = decode_bd_code(bd, 3)
    return ck, b_code, (int(pt[0]), int(pt[1]), int(pt[2])), int(bd >> 3), int(refl)


def _decode_orbit_b_code(
    delta: tuple[int, int, int],
) -> tuple[int, int, tuple[int, int, int], int, int]:
    """Map offset *delta* to ``(orbit_id, b_code, perm, perm_idx, refl)``."""
    d = (int(delta[0]), int(delta[1]), int(delta[2]))
    if d == (0, 0, 0) or max(abs(c) for c in d) > 1:
        raise ValueError(f"delta must be in {{-1, 0, 1}}^3 \\ {{0}}, got {delta!r}")
    ck, bc, perm, pidx, refl = _decode_quarter_vec_b_code(
        (4 * d[0], 4 * d[1], 4 * d[2])
    )
    return _tp._CANON_KEY_TO_ORBIT_ID[ck], bc, perm, pidx, refl


def _stabilizer_b_codes_3d(delta: tuple[int, int, int]) -> list[int]:
    """Return all ``b_code`` elements of :math:`B_3` fixing *delta*."""
    d_arr = np.asarray(delta, dtype=np.int64)
    return [
        int(c) for c in _orb.all_b_codes(3).tolist()
        if np.array_equal(_orb.b_code_apply_vector(c, d_arr, 3), d_arr)
    ]


def _orbit_row_representatives_3d(
    q_order: int, delta: tuple[int, int, int]
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[np.ndarray]]:
    """Compute minimal target-row representatives under :math:`B_3` stabilizer."""
    q = int(q_order)
    sperms = [
        np.ascontiguousarray(_orb.b_code_node_permutation(c, q, 3), dtype=np.int64)
        for c in _stabilizer_b_codes_3d(delta)
    ]
    mapped = np.stack(sperms, axis=0)
    best_s = np.argmin(mapped, axis=0)
    reps, r2r = np.unique(mapped[best_s, np.arange(q**3)], return_inverse=True)
    return (
        np.ascontiguousarray(reps, dtype=np.int64),
        np.ascontiguousarray(r2r, dtype=np.int32),
        np.ascontiguousarray(best_s, dtype=np.int32),
        sperms,
    )


def _unfold_stabilizer_rows(
    rep_mat: np.ndarray, row_to_rep: np.ndarray, row_to_stab: np.ndarray,
    stab_perms: Sequence[np.ndarray],
) -> np.ndarray:
    """Reconstruct ``(q^3, q^3)`` matrix from :math:`B_3`-stabilizer rows."""
    n_q = int(row_to_rep.size)
    out = np.empty((n_q, n_q), dtype=rep_mat.dtype)
    for si, perm in enumerate(stab_perms):
        rs = np.flatnonzero(row_to_stab == si)
        if rs.size:
            out[rs, :] = rep_mat[row_to_rep[rs][:, None], perm[None, :]]
    return out


def _evaluate_windowed_rke_rows(
    targets_01: np.ndarray, q_order: int, zeta_unit: complex, *,
    is_real_yukawa: bool, window_theta: float | None = None,
    p_star: int = 6, q_quad: int | None = None,
) -> np.ndarray:
    """Evaluate exact 3D Yukawa/Helmholtz cardinal rows on ``[0, 1]^3``."""
    qi, zc, ps = int(q_order), complex(zeta_unit), int(p_star)
    wt = float(
        max(4.0, math.ceil(math.sqrt(abs(zc)) + 2.0))
        if window_theta is None else window_theta
    )
    qq = int(
        max(qi + 6, math.ceil(2.0 * wt) + max(qi - 2, 4))
        if q_quad is None else q_quad
    )
    ch = _wrke.separable_windowed_channel_family_batch(
        targets_01, dim=3, q_order=qi, source_box_extent=1.0,
        window_theta=wt, p_star=ps, quadrature_order=16,
    )
    ws = 1.0 / (wt * wt)
    cf = (1.0 / (4.0 * math.pi)) * _windowed_coefficients(zc * ws, ps)
    t_s = np.tensordot(ch, cf, axes=([1], [0])).reshape(targets_01.shape[0], qi**3)
    rem = _wrke.windowed_remainder_profile(
        3, zc, _wrke.damped_kernel_radial(3, zc), ws, ps
    )
    tq, (tg, wg) = leggauss(qi)[0], leggauss(qq)
    xg = 0.5 * (tg + 1.0)
    l1 = chebvander(tg, qi - 1) @ np.linalg.inv(chebvander(tq, qi - 1))
    lw_t = np.ascontiguousarray((l1 * (0.5 * wg)[:, None]).T, dtype=np.float64)
    gx, gy, gz = np.meshgrid(xg, xg, xg, indexing="ij")
    yq = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=1)
    rmax = float(np.max(np.linalg.norm(
        np.maximum(np.abs(targets_01), np.abs(targets_01 - 1.0)), axis=1
    ))) + 1.0e-6
    pp = _build_radial_ppoly(rem, 0.0, rmax, 4.0 / wt)
    nt = int(targets_01.shape[0])
    t_r = np.empty((nt, qi**3), dtype=np.complex128)
    for st in range(0, nt, 64):
        en = min(nt, st + 64)
        rb = np.linalg.norm(targets_01[st:en, None, :] - yq[None, :, :], axis=2)
        t_r[st:en] = _apply_separable_3d(pp(rb).reshape(en - st, qq**3), lw_t)
    res = t_s + t_r
    return (
        np.ascontiguousarray(res.real, dtype=np.float64)
        if is_real_yukawa else np.ascontiguousarray(res, dtype=np.complex128)
    )


def build_canonical_dense_list1_tables(
    q_order: int, *, kernel: _tp.KernelKind = "laplace", param: float = 0.0,
    box_extent: float = 1.0,
) -> tuple[np.ndarray, dict[tuple[int, int, int], np.ndarray]]:
    """Build exact dense 3D canonical List 1 blocks ``(T_self, neighbors)``."""
    q, h = int(q_order), float(box_extent)
    if not math.isfinite(h) or h <= 0.0:
        raise ValueError(f"box_extent must be > 0, got {box_extent!r}")
    kind, _, sigma, _ = _tp._validate_kernel_and_param(kernel, param)
    pts_01 = _tp._unit_box_gl_grid_3d(q)[1]
    all_d = ((0, 0, 0), *_tp.CANONICAL_NONSELF_OFFSETS_3D)
    stab = {d: _orbit_row_representatives_3d(q, d) for d in all_d}
    chunks, slices, off = [], {}, 0
    for d in all_d:
        rep = stab[d][0]
        chunks.append(pts_01[rep] + np.asarray(d, np.float64)[None, :])
        slices[d], off = slice(off, off + rep.size), off + int(rep.size)
    tgts = np.ascontiguousarray(np.vstack(chunks), dtype=np.float64)
    raw = (
        identity_cardinal_rows(tgts, q, kernel_type="Laplace", source_box_extent=1.0)
        if kind == "laplace"
        else _evaluate_windowed_rke_rows(
            tgts, q, complex(sigma) * (h * h), is_real_yukawa=(kind == "yukawa")
        )
    )
    rows = np.ascontiguousarray((h * h) * raw)
    unf = {d: _unfold_stabilizer_rows(rows[slices[d]], *stab[d][1:]) for d in all_d}
    return unf[(0, 0, 0)], {d: unf[d] for d in _tp.CANONICAL_NONSELF_OFFSETS_3D}


def reconstruct_dense_neighbor_via_b3(
    canonical_neighbors: Mapping[tuple[int, int, int], np.ndarray],
    delta: tuple[int, int, int], q_order: int,
) -> np.ndarray:
    """Reconstruct dense ``(q^3, q^3)`` matrix for *delta* from canonical orbits."""
    oid, b_code = _decode_orbit_b_code(delta)[:2]
    perm = _orb.b_code_node_permutation(b_code, int(q_order), 3)
    can_off = _tp.CANONICAL_NONSELF_OFFSETS_3D[oid]
    return np.ascontiguousarray(canonical_neighbors[can_off][np.ix_(perm, perm)])


@dataclass(frozen=True)
class _WeylCompressedSelf:
    """Exact 48-element :math:`B_3` Weyl-chamber compression of ``T_self``."""

    rep_rows: np.ndarray
    row_to_rep: np.ndarray
    row_to_stab: np.ndarray
    stab_perms: tuple[np.ndarray, ...]
    rep_mat: np.ndarray

    @property
    def nbytes(self) -> int:
        """Exact NumPy payload size in bytes."""
        return int(self.rep_mat.nbytes)

    def reconstruct_dense(self) -> np.ndarray:
        """Reconstruct full ``(q^3, q^3)`` self matrix to machine precision."""
        return _unfold_stabilizer_rows(
            self.rep_mat, self.row_to_rep, self.row_to_stab, self.stab_perms
        )

    def apply(self, f_boxes: np.ndarray) -> np.ndarray:
        """Apply ``T_self`` to ``f_boxes`` of shape ``(n_boxes, q^3)``."""
        dt = np.result_type(f_boxes.dtype, self.rep_mat.dtype)
        out = np.empty(f_boxes.shape, dtype=dt)
        for si, perm in enumerate(self.stab_perms):
            rs = np.flatnonzero(self.row_to_stab == si)
            if rs.size:
                out[:, rs] = (
                    f_boxes[:, np.argsort(perm)]
                    @ self.rep_mat[self.row_to_rep[rs], :].T
                )
        return out


def _eval_3d_pde_conforming_basis(
    pts_centered: np.ndarray, harm_deg: int, kernel: _tp.KernelKind, param: float,
    box_extent: float,
) -> np.ndarray:
    """Evaluate 3D :math:`L^2(\\hat{B}^3)`-orthonormal PDE basis on a cube."""
    r_b, sc = 0.5 * math.sqrt(3.0), float(param) * float(box_extent)
    if kernel == "laplace":
        return np.asarray(_rec.eval_laplace_3d(pts_centered, harm_deg, radius=r_b))
    if kernel == "yukawa":
        return np.asarray(
            _rec.eval_yukawa_3d(pts_centered, harm_deg, sc, radius=r_b)
        )
    if kernel == "helmholtz":
        return np.asarray(
            _rec.eval_helmholtz_3d(pts_centered, harm_deg, sc, radius=r_b)
        )
    raise ValueError(f"unsupported kernel={kernel!r}")


def _compress_orbit_svd(
    mat: np.ndarray, *, tol: float | None, rank_ratio: float, force_svd: bool
) -> tuple[bool, int, np.ndarray | None, np.ndarray | None, np.ndarray | None]:
    """Optionally compress *mat* ``(m, n)`` into rank-``r`` SVD factors."""
    m, n = mat.shape
    if tol is None:
        return False, min(m, n), np.ascontiguousarray(mat), None, None
    u, s, vh = np.linalg.svd(mat, full_matrices=False)
    r = (
        0 if (s.size == 0 or float(s[0]) == 0.0)
        else max(1, min(int(np.sum(s > float(tol) * float(s[0]))), int(s.size)))
    )
    if force_svd or r * (m + n) < float(rank_ratio) * m * n:
        sq = np.sqrt(s[:r])
        return (
            True, r, None,
            np.ascontiguousarray(u[:, :r] * sq[None, :]),
            np.ascontiguousarray(sq[:, None] * vh[:r, :]),
        )
    return False, min(m, n), np.ascontiguousarray(mat), None, None


def _build_parity_blocked_self_core(
    t_self_rem_core: np.ndarray, src_par: np.ndarray, tgt_par: np.ndarray
) -> _tp._ParityBlockDiagSelf:
    """Pack a parity-preserving self-residual core into 8 diagonal blocks."""
    sb = tuple(np.flatnonzero(src_par == p).astype(np.int32) for p in range(8))
    tb = tuple(np.flatnonzero(tgt_par == p).astype(np.int32) for p in range(8))
    mb = tuple(
        np.ascontiguousarray(t_self_rem_core[np.ix_(t_i, s_i)])
        if (s_i.size and t_i.size)
        else np.zeros((t_i.size, s_i.size), dtype=t_self_rem_core.dtype)
        for s_i, t_i in zip(sb, tb, strict=True)
    )
    n_tgt, n_src = int(t_self_rem_core.shape[0]), int(t_self_rem_core.shape[1])
    return _tp._ParityBlockDiagSelf(n_tgt, n_src, sb, tb, mb)
