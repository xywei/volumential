# SPDX-License-Identifier: MIT
"""Hyperoctahedral B3 orbit builders, PDE basis evaluation, and SVD compression."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from numpy.polynomial.chebyshev import chebvander
from numpy.polynomial.legendre import leggauss

from volumential.fmm._list1_factored_kernels import loopty_separable_3d
from volumential.fmm.list1_factored_table._types import (
    _CANON_KEY_TO_ORBIT_ID,
    CANONICAL_NONSELF_OFFSETS_3D,
    KernelKind,
    _ParityBlockDiagSelf,
    _unit_box_gl_grid_3d,
    _validate_kernel_and_param,
)
from volumential.fmm.pde_recurrence.recurrences import (
    eval_helmholtz_3d,
    eval_laplace_3d,
    eval_yukawa_3d,
)
from volumential.tables.identity import identity_cardinal_rows
from volumential.tables.orbits import (
    all_b_codes,
    b_code_apply_vector,
    b_code_node_permutation,
    offset_vec_to_canonical_orbit,
)
from volumential.tables.windowed_rke import (
    _build_radial_ppoly,
    _windowed_coefficients,
    damped_kernel_radial,
    separable_windowed_channel_family_batch,
    windowed_remainder_profile,
)


def _decode_quarter_vec_b_code(
    qtr_vec: tuple[int, int, int],
) -> tuple[tuple[int, int, int], int, tuple[int, int, int], int, int]:
    """Map a non-self 3D quarter-vector to canonical orbit and :math:`B_3` metadata.

    Handles all 138 non-self 3D 2:1 cases (26 same-size and 112 cross-size).
    """
    q = (int(qtr_vec[0]), int(qtr_vec[1]), int(qtr_vec[2]))
    if q == (0, 0, 0):
        raise ValueError("qtr_vec must be non-zero")
    canon_key_raw, b_code_u8 = offset_vec_to_canonical_orbit(q)
    canon_key = (int(canon_key_raw[0]), int(canon_key_raw[1]), int(canon_key_raw[2]))
    b_code = int(b_code_u8)
    from volumential.fmm.pde_conforming.basis import (
        decode_bd_code,
        infer_bd_code_from_node_perm,
    )

    fwd_2 = b_code_node_permutation(b_code, 2, 3)
    bd_code = infer_bd_code_from_node_perm(fwd_2, 2, 3)
    perm_t, refl_mask = decode_bd_code(bd_code, 3)
    perm = (int(perm_t[0]), int(perm_t[1]), int(perm_t[2]))
    perm_idx = int(bd_code >> 3)
    return canon_key, b_code, perm, perm_idx, int(refl_mask)


def _decode_orbit_b_code(
    delta: tuple[int, int, int],
) -> tuple[int, int, tuple[int, int, int], int, int]:
    """Map box offset *delta* to ``(orbit_id, b_code, perm, perm_idx, refl_mask)``.

    The returned :math:`B_3` element :math:`g` satisfies
    ``g(delta) == CANONICAL_NONSELF_OFFSETS_3D[orbit_id]`` and
    ``T_delta[i, j] == T_canon[fwd[i], fwd[j]]`` where
    ``fwd == b_code_node_permutation(b_code, q, 3)``.
    """
    d = (int(delta[0]), int(delta[1]), int(delta[2]))
    if d == (0, 0, 0) or max(abs(c) for c in d) > 1:
        raise ValueError(
            "delta must be a non-self List 1 offset in {-1, 0, 1}^3 \\ {0}, "
            f"got {delta!r}"
        )
    canon_key, b_code_u8 = offset_vec_to_canonical_orbit(
        (4 * d[0], 4 * d[1], 4 * d[2])
    )
    orbit_id = _CANON_KEY_TO_ORBIT_ID[
        (int(canon_key[0]), int(canon_key[1]), int(canon_key[2]))
    ]
    b_code = int(b_code_u8)
    from volumential.fmm.pde_conforming.basis import (
        decode_bd_code,
        infer_bd_code_from_node_perm,
    )

    fwd_2 = b_code_node_permutation(b_code, 2, 3)
    bd_code = infer_bd_code_from_node_perm(fwd_2, 2, 3)
    perm_t, refl_mask = decode_bd_code(bd_code, 3)
    perm = (int(perm_t[0]), int(perm_t[1]), int(perm_t[2]))
    perm_idx = int(bd_code >> 3)
    return orbit_id, b_code, perm, perm_idx, int(refl_mask)


def _stabilizer_b_codes_3d(delta: tuple[int, int, int]) -> list[int]:
    """Return all ``b_code`` elements of :math:`B_3` fixing *delta*."""
    d_arr = np.asarray(delta, dtype=np.int64)
    out: list[int] = []
    for code in all_b_codes(3).tolist():
        if np.array_equal(b_code_apply_vector(code, d_arr, 3), d_arr):
            out.append(int(code))
    return out


def _orbit_row_representatives_3d(
    q_order: int, delta: tuple[int, int, int]
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[np.ndarray]]:
    """Compute minimal target-row representatives under the :math:`B_3` stabilizer.

    Returns ``(rep_rows, row_to_rep_idx, row_to_stab_idx, stab_perms)`` where
    for every target row ``i``:

    ``T_delta[i, :] == T_delta[rep_rows[r_i], stab_perms[s_i]]``.
    """
    q = int(q_order)
    n_q = q**3
    stab_codes = _stabilizer_b_codes_3d(delta)
    stab_perms = [
        np.ascontiguousarray(b_code_node_permutation(c, q, 3), dtype=np.int64)
        for c in stab_codes
    ]
    # Stack (n_stab, n_q): mapped[s, i] = perm_s[i]
    mapped = np.stack(stab_perms, axis=0)
    # Canonical representative of row i is min_s mapped[s, i]
    best_s = np.argmin(mapped, axis=0)
    canon_row = mapped[best_s, np.arange(n_q)]
    rep_rows, row_to_rep = np.unique(canon_row, return_inverse=True)
    return (
        np.ascontiguousarray(rep_rows, dtype=np.int64),
        np.ascontiguousarray(row_to_rep, dtype=np.int32),
        np.ascontiguousarray(best_s, dtype=np.int32),
        stab_perms,
    )


def _unfold_stabilizer_rows(
    rep_mat: np.ndarray,
    row_to_rep: np.ndarray,
    row_to_stab: np.ndarray,
    stab_perms: Sequence[np.ndarray],
) -> np.ndarray:
    """Reconstruct a full ``(q^3, q^3)`` matrix from :math:`B_3`-stabilizer rows."""
    n_q = int(row_to_rep.size)
    out = np.empty((n_q, n_q), dtype=rep_mat.dtype)
    for s_idx, perm in enumerate(stab_perms):
        rows_s = np.flatnonzero(row_to_stab == s_idx)
        if rows_s.size:
            out[rows_s, :] = rep_mat[row_to_rep[rows_s][:, None], perm[None, :]]
    return out


def _apply_separable_3d(arr: np.ndarray, mat_1d: np.ndarray) -> np.ndarray:
    """Apply identical 1D operator ``mat_1d (q_out, q_in)`` along all 3 tensor axes.

    Input *arr* has shape ``(..., q_in**3)``; output has shape ``(..., q_out**3)``.
    Uses the SIMD-across-boxes specialized kernel for small square orders
    (:func:`~volumential.fmm._list1_sep3d_fast.fast_separable_3d`) and falls
    back to :func:`~volumential.fmm._list1_factored_kernels.loopty_separable_3d`.
    """
    from volumential.fmm._list1_sep3d_fast import fast_separable_3d

    res = fast_separable_3d(arr, mat_1d)
    if res is not None:
        return res
    return loopty_separable_3d(arr, mat_1d)


def _evaluate_windowed_rke_rows(
    targets_01: np.ndarray,
    q_order: int,
    zeta_unit: complex,
    *,
    is_real_yukawa: bool,
    window_theta: float | None = None,
    p_star: int = 6,
    q_quad: int | None = None,
) -> np.ndarray:
    """Evaluate exact 3D Yukawa/Helmholtz cardinal rows on ``[0, 1]^3``."""
    q_i = int(q_order)
    theta_abs = float(math.sqrt(abs(zeta_unit)))
    if window_theta is None:
        window_theta = max(4.0, math.ceil(theta_abs + 2.0))
    if q_quad is None:
        q_quad = max(q_i + 6, math.ceil(2.0 * window_theta) + max(q_i - 2, 4))

    ch = separable_windowed_channel_family_batch(
        targets_01,
        dim=3,
        q_order=q_i,
        source_box_extent=1.0,
        window_theta=float(window_theta),
        p_star=int(p_star),
        quadrature_order=16,
    )
    w_scale = 1.0 / (float(window_theta) * float(window_theta))
    coeffs = (1.0 / (4.0 * math.pi)) * _windowed_coefficients(
        complex(zeta_unit) * w_scale, int(p_star)
    )
    t_sing = np.tensordot(ch, coeffs, axes=([1], [0])).reshape(
        targets_01.shape[0], q_i**3
    )

    kern = damped_kernel_radial(3, complex(zeta_unit))
    rem_fn = windowed_remainder_profile(
        3, complex(zeta_unit), kern, w_scale, int(p_star)
    )
    t_q, _ = leggauss(q_i)
    t_g, w_g = leggauss(int(q_quad))
    x_g = 0.5 * (t_g + 1.0)
    w_g_unit = 0.5 * w_g
    l1 = chebvander(t_g, q_i - 1) @ np.linalg.inv(chebvander(t_q, q_i - 1))
    lw1 = np.ascontiguousarray(l1 * w_g_unit[:, None], dtype=np.float64)

    gx, gy, gz = np.meshgrid(x_g, x_g, x_g, indexing="ij")
    y_quad = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=1)
    # Analytic upper bound on max |x - y| over y in [0, 1]^3
    max_axis_dist = np.maximum(np.abs(targets_01), np.abs(targets_01 - 1.0))
    r_max = float(np.max(np.linalg.norm(max_axis_dist, axis=1))) + 1.0e-6
    r_cut = 4.0 / float(window_theta)
    pp = _build_radial_ppoly(rem_fn, 0.0, r_max, r_cut)

    n_tgt = int(targets_01.shape[0])
    out_dt = np.float64 if is_real_yukawa else np.complex128
    t_rem = np.empty((n_tgt, q_i**3), dtype=np.complex128)
    chunk = 64
    lw1_t = np.ascontiguousarray(lw1.T)
    for start in range(0, n_tgt, chunk):
        end = min(n_tgt, start + chunk)
        r_blk = np.linalg.norm(
            targets_01[start:end, None, :] - y_quad[None, :, :], axis=2
        )
        r_vals = pp(r_blk).reshape(end - start, int(q_quad) ** 3)
        t_rem[start:end] = _apply_separable_3d(r_vals, lw1_t)
    res = t_sing + t_rem
    if is_real_yukawa:
        return np.ascontiguousarray(res.real, dtype=out_dt)
    return np.ascontiguousarray(res, dtype=out_dt)


def build_canonical_dense_list1_tables(
    q_order: int,
    *,
    kernel: KernelKind = "laplace",
    param: float = 0.0,
    box_extent: float = 1.0,
) -> tuple[np.ndarray, dict[tuple[int, int, int], np.ndarray]]:
    """Build exact dense 3D canonical List 1 blocks.

    Returns ``(T_self, canonical_neighbors)``.

    Exploits the exact :math:`B_3` stabilizer of each canonical offset (48x fewer
    rows for self, 8x for face, 4x for edge, 6x for vertex) and uses the
    dimension-reducing identity builder for 3D Laplace and windowed RKE for 3D
    Yukawa and Helmholtz.

    :arg q_order: 1D Gauss--Legendre polynomial order :math:`q \\ge 2`.
    :arg kernel: ``"laplace"``, ``"yukawa"``, or ``"helmholtz"``.
    :arg param: Screening :math:`\\kappa > 0` for Yukawa, wavenumber
        :math:`k > 0` for Helmholtz, or ``0.0`` for Laplace.
    :arg box_extent: Physical width :math:`b > 0` of a leaf box.
    :returns: ``(T_self, canonical_neighbors)`` where ``T_self`` has shape
        ``(q^3, q^3)`` and ``canonical_neighbors`` maps each canonical offset
        in :data:`CANONICAL_NONSELF_OFFSETS_3D` to its ``(q^3, q^3)`` matrix.
    """
    q = int(q_order)
    h = float(box_extent)
    if not math.isfinite(h) or h <= 0.0:
        raise ValueError(f"box_extent must be finite and > 0, got {box_extent!r}")
    kind, _p_val, sigma, _ = _validate_kernel_and_param(kernel, param)
    _, pts_01, _, _, _ = _unit_box_gl_grid_3d(q)

    all_deltas = ((0, 0, 0), *CANONICAL_NONSELF_OFFSETS_3D)
    stab_meta = {d: _orbit_row_representatives_3d(q, d) for d in all_deltas}

    # Gather all unique stabilizer-representative target points across all 4 orbits
    tgt_chunks: list[np.ndarray] = []
    slices: dict[tuple[int, int, int], slice] = {}
    offset_row = 0
    for d in all_deltas:
        rep_rows = stab_meta[d][0]
        pts_d = pts_01[rep_rows] + np.asarray(d, dtype=np.float64)[None, :]
        tgt_chunks.append(pts_d)
        slices[d] = slice(offset_row, offset_row + rep_rows.size)
        offset_row += int(rep_rows.size)
    all_tgts_unit = np.ascontiguousarray(np.vstack(tgt_chunks), dtype=np.float64)

    if kind == "laplace":
        all_rows = identity_cardinal_rows(
            all_tgts_unit, q, kernel_type="Laplace", source_box_extent=1.0
        )
        # Scale [0, 1]^3 to [0, h]^3: int G(h x - h y) h^3 dy = h^2 * T_unit
        all_rows = np.ascontiguousarray((h * h) * all_rows, dtype=np.float64)
    else:
        # On [0, h]^3: physical block equals h^2 * T_unit(zeta_unit = sigma * h^2)
        zeta_unit = complex(sigma) * (h * h)
        all_rows = _evaluate_windowed_rke_rows(
            all_tgts_unit,
            q,
            zeta_unit,
            is_real_yukawa=(kind == "yukawa"),
        )
        all_rows = np.ascontiguousarray((h * h) * all_rows)

    unfolded: dict[tuple[int, int, int], np.ndarray] = {}
    for d in all_deltas:
        _, row_to_rep, row_to_stab, stab_perms = stab_meta[d]
        unfolded[d] = _unfold_stabilizer_rows(
            all_rows[slices[d]], row_to_rep, row_to_stab, stab_perms
        )

    t_self = unfolded[(0, 0, 0)]
    canon_neighbors = {d: unfolded[d] for d in CANONICAL_NONSELF_OFFSETS_3D}
    return t_self, canon_neighbors


def reconstruct_dense_neighbor_via_b3(
    canonical_neighbors: Mapping[tuple[int, int, int], np.ndarray],
    delta: tuple[int, int, int],
    q_order: int,
) -> np.ndarray:
    """Reconstruct dense ``(q^3, q^3)`` matrix for *delta* from canonical orbits."""
    orbit_id, b_code, _, _, _ = _decode_orbit_b_code(delta)
    canon_delta = CANONICAL_NONSELF_OFFSETS_3D[orbit_id]
    t_canon = canonical_neighbors[canon_delta]
    perm = b_code_node_permutation(b_code, int(q_order), 3)
    return np.ascontiguousarray(t_canon[np.ix_(perm, perm)])




@dataclass(frozen=True)
class _WeylCompressedSelf:
    """Exact 48-element :math:`B_3` Weyl-chamber compression of ``T_self``."""

    rep_rows: np.ndarray
    row_to_rep: np.ndarray
    row_to_stab: np.ndarray
    stab_perms: tuple[np.ndarray, ...]
    # Stored minimal rows of shape (n_rep, q^3) — up to 48x smaller than q^6!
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
        # Compute all n_rep Weyl rows per stabilizer permutation or materialize once
        # For batched evaluation, apply each stabilizer group directly via BLAS GEMM:
        n_boxes, n_q = f_boxes.shape
        out = np.empty(
            (n_boxes, n_q), dtype=np.result_type(f_boxes.dtype, self.rep_mat.dtype)
        )
        for s_idx, perm in enumerate(self.stab_perms):
            rows_s = np.flatnonzero(self.row_to_stab == s_idx)
            if rows_s.size == 0:
                continue
            # f_perm[:, j] = f[:, perm_inv[j]]? Wait:
            # T_self[i, k] = rep_mat[rep(i), perm[k]], so
            # sum_k T_self[i, k] f[b, k] = sum_k rep_mat[rep(i), perm[k]] f[b, k]
            #                            = sum_m rep_mat[rep(i), m] f[b, inv_perm[m]]
            inv_perm = np.argsort(perm)
            reps_s = self.row_to_rep[rows_s]
            out[:, rows_s] = f_boxes[:, inv_perm] @ self.rep_mat[reps_s, :].T
        return out




def _eval_3d_pde_conforming_basis(
    pts_centered: np.ndarray,
    harm_deg: int,
    kernel: KernelKind,
    param: float,
    box_extent: float,
) -> np.ndarray:
    """Evaluate the 3D :math:`L^2(\\hat{B}^3)`-orthonormal PDE basis on a cube."""
    r_ball = 0.5 * math.sqrt(3.0)
    if kernel == "laplace":
        return np.asarray(eval_laplace_3d(pts_centered, harm_deg, radius=r_ball))
    scaled_param = float(param) * float(box_extent)
    if kernel == "yukawa":
        return np.asarray(
            eval_yukawa_3d(pts_centered, harm_deg, scaled_param, radius=r_ball)
        )
    if kernel == "helmholtz":
        return np.asarray(
            eval_helmholtz_3d(pts_centered, harm_deg, scaled_param, radius=r_ball)
        )
    raise ValueError(f"unsupported kernel={kernel!r}")


def _compress_orbit_svd(
    mat: np.ndarray,
    *,
    tol: float | None,
    rank_ratio: float,
    force_svd: bool,
) -> tuple[bool, int, np.ndarray | None, np.ndarray | None, np.ndarray | None]:
    """Optionally compress *mat* ``(m, n)`` into rank-``r`` SVD factors."""
    m, n = mat.shape
    if tol is None:
        return False, min(m, n), np.ascontiguousarray(mat), None, None
    u, s, vh = np.linalg.svd(mat, full_matrices=False)
    if s.size == 0 or float(s[0]) == 0.0:
        r = 0
    else:
        r = int(np.sum(s > float(tol) * float(s[0])))
        r = max(1, min(r, int(s.size)))
    if force_svd or (r * (m + n) < float(rank_ratio) * m * n):
        sqrt_s = np.sqrt(s[:r])
        u_left = np.ascontiguousarray(u[:, :r] * sqrt_s[None, :])
        v_right = np.ascontiguousarray(sqrt_s[:, None] * vh[:r, :])
        return True, r, None, u_left, v_right
    return False, min(m, n), np.ascontiguousarray(mat), None, None


def _build_parity_blocked_self_core(
    t_self_rem_core: np.ndarray,
    src_par: np.ndarray,
    tgt_par: np.ndarray,
) -> _ParityBlockDiagSelf:
    """Pack a parity-preserving self-residual core into 8 diagonal parity blocks."""
    n_tgt, n_src = t_self_rem_core.shape
    src_blocks: list[np.ndarray] = []
    tgt_blocks: list[np.ndarray] = []
    mat_blocks: list[np.ndarray] = []
    for p in range(8):
        s_idx = np.flatnonzero(src_par == p).astype(np.int32)
        t_idx = np.flatnonzero(tgt_par == p).astype(np.int32)
        src_blocks.append(s_idx)
        tgt_blocks.append(t_idx)
        if s_idx.size and t_idx.size:
            mat_blocks.append(
                np.ascontiguousarray(t_self_rem_core[np.ix_(t_idx, s_idx)])
            )
        else:
            mat_blocks.append(
                np.zeros((t_idx.size, s_idx.size), dtype=t_self_rem_core.dtype)
            )
    return _ParityBlockDiagSelf(
        n_tgt=n_tgt,
        n_src=n_src,
        src_blocks=tuple(src_blocks),
        tgt_blocks=tuple(tgt_blocks),
        mat_blocks=tuple(mat_blocks),
    )


