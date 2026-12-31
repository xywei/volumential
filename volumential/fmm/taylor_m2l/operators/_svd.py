# SPDX-License-Identifier: MIT
"""Universal parity-preserving SVD/ID 6-cone M2L operators and memory metrics."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import numpy as np
from numpy.polynomial.legendre import leggauss

from volumential.fmm.taylor_m2l.basis import (
    ParsedTaylorKernel,
    TaylorBasisSpec,
    build_taylor_axis_swaps,
    build_taylor_basis,
    build_taylor_m2l_matrices,
    eval_kernel_direct,
    pack_sparse_block_verified,
)
from volumential.fmm.taylor_m2l.operators._monomial import MonomialExpOperators
from volumential.fmm.taylor_m2l.operators._quadrature import (
    canonical_list2_cone_tables,
)


@dataclass(frozen=True)
class SVDConePairOps:
    """Compressed SVD operators for one axis pair (``±z``, ``±y``, or ``±x``)."""

    rank: int
    u_mat: np.ndarray
    v_mat: np.ndarray
    c_quad: np.ndarray
    u_sgn_x: np.ndarray
    u_sgn_y: np.ndarray
    u_sgn_z: np.ndarray
    v_sgn_x: np.ndarray
    v_sgn_y: np.ndarray
    v_sgn_z: np.ndarray
    max_rel_err: float


@dataclass(frozen=True)
class SVDOperators:
    """Complete :math:`2d`-cone SVD-compressed M2L operator bundle."""

    basis: TaylorBasisSpec
    parsed: ParsedTaylorKernel
    tol: float
    is_complex: bool
    cone_pair_ops: tuple[SVDConePairOps, ...]
    swap_z2y_val: np.ndarray
    swap_z2y_col: np.ndarray
    swap_z2x_val: np.ndarray
    swap_z2x_col: np.ndarray
    swap_y2z_t_val: np.ndarray
    swap_y2z_t_col: np.ndarray
    swap_x2z_t_val: np.ndarray
    swap_x2z_t_col: np.ndarray
    quad_offsets: np.ndarray
    dim: int = 3
    full_signed_cones: bool = False

    @property
    def rank(self) -> int:
        """Primary-cone compressed rank :math:`r(\\varepsilon)`."""
        return self.cone_pair_ops[0].rank

    @property
    def table_bytes_f64(self) -> int:
        """Total bytes of stored SVD tables (unique cone pairs + axis swaps)."""
        seen: set[int] = set()
        total = (
            self.swap_z2y_val.nbytes
            + self.swap_z2y_col.nbytes
            + self.swap_z2x_val.nbytes
            + self.swap_z2x_col.nbytes
            + self.swap_y2z_t_val.nbytes
            + self.swap_y2z_t_col.nbytes
            + self.swap_x2z_t_val.nbytes
            + self.swap_x2z_t_col.nbytes
        )
        for cp in self.cone_pair_ops:
            if id(cp) not in seen:
                seen.add(id(cp))
                total += cp.u_mat.nbytes + cp.v_mat.nbytes + cp.c_quad.nbytes
        return int(total)


def _canonical_quadrant_offsets(dim: int = 3) -> np.ndarray:
    """Return canonical primary-cone nonnegative-transverse offsets."""
    d = int(dim)
    if d == 1:
        return np.ascontiguousarray([[2], [3]], dtype=np.int32)
    if d == 2:
        return np.ascontiguousarray(
            [[du, dd] for dd in (2, 3) for du in range(4)], dtype=np.int32
        )
    return np.ascontiguousarray(
        [[du, dv, dd] for dd in (2, 3) for du in range(4) for dv in range(4)],
        dtype=np.int32,
    )


def _qr_svd_left(mat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(U, s)`` of wide matrix *mat* via thin QR + small SVD."""
    r_mat = np.asarray(np.linalg.qr(mat.conj().T, mode="r"))
    u_m, s_m, _ = np.linalg.svd(r_mat.conj().T, full_matrices=False)
    return u_m, s_m


def _finalize_cone_pair(
    t_arr: np.ndarray,
    u_mat: np.ndarray,
    v_mat: np.ndarray,
    signs: tuple[np.ndarray, ...],
) -> SVDConePairOps:
    """Project core tensors ``U^H T V``, compute max rel error, and freeze."""
    dt = np.complex128 if np.iscomplexobj(t_arr) else np.float64
    c_quad = np.ascontiguousarray(
        u_mat.conj().T[None, :, :] @ t_arr @ v_mat[None, :, :], dtype=dt
    )
    t_rec = u_mat[None, :, :] @ c_quad @ v_mat.conj().T[None, :, :]
    max_rel = float(
        np.max(
            np.linalg.norm(t_arr - t_rec, axis=(1, 2))
            / np.maximum(np.linalg.norm(t_arr, axis=(1, 2)), 1e-300)
        )
    )
    for arr in (u_mat, v_mat, c_quad, *signs):
        arr.setflags(write=False)
    return SVDConePairOps(
        rank=int(u_mat.shape[1]),
        u_mat=u_mat,
        v_mat=v_mat,
        c_quad=c_quad,
        u_sgn_x=signs[0],
        u_sgn_y=signs[1],
        u_sgn_z=signs[2],
        v_sgn_x=signs[3],
        v_sgn_y=signs[4],
        v_sgn_z=signs[5],
        max_rel_err=max_rel,
    )


def _compress_cone_pair_svd(
    t_quad: np.ndarray, basis: TaylorBasisSpec, tol: float
) -> SVDConePairOps:
    """Compress ``t_quad (n_quad, n_m, n_m)`` via :math:`B_d`-parity-blocked SVD."""
    _, n_modes, _ = t_quad.shape
    d, n_par = basis.dim, 1 << basis.dim
    dt = np.complex128 if np.iscomplexobj(t_quad) else np.float64
    par_groups = [np.flatnonzero(basis.parities == p) for p in range(n_par)]

    s_u_all: list[tuple[int, np.ndarray, np.ndarray]] = []
    s_v_all: list[tuple[int, np.ndarray, np.ndarray]] = []
    u_smax = v_smax = 0.0
    for p, idx_p in enumerate(par_groups):
        if idx_p.size == 0:
            continue
        m_l = t_quad[:, idx_p, :].transpose(1, 0, 2).reshape(idx_p.size, -1)
        u_p, su_p = _qr_svd_left(m_l)
        s_u_all.append((p, u_p, su_p))
        if su_p.size:
            u_smax = max(u_smax, float(su_p[0]))
        m_r = t_quad[:, :, idx_p].transpose(2, 0, 1).reshape(idx_p.size, -1).conj()
        v_p, sv_p = _qr_svd_left(m_r)
        s_v_all.append((p, v_p, sv_p))
        if sv_p.size:
            v_smax = max(v_smax, float(sv_p[0]))

    def _collect(
        blocks: list[tuple[int, np.ndarray, np.ndarray]], smax: float
    ) -> tuple[np.ndarray, list[int]]:
        thresh = 0.025 * float(tol) * max(smax, 1e-300)
        cols: list[np.ndarray] = []
        pars: list[int] = []
        for p, q_p, s_p in blocks:
            r_p = int(np.sum(s_p > thresh))
            if r_p == 0 and p == 0 and s_p.size > 0:
                r_p = 1
            if r_p > 0:
                blk = np.zeros((n_modes, r_p), dtype=dt)
                blk[par_groups[p], :] = q_p[:, :r_p]
                cols.append(blk)
                pars.extend([p] * r_p)
        return np.ascontiguousarray(np.hstack(cols), dtype=dt), pars

    u_mat, u_pars = _collect(s_u_all, u_smax)
    v_mat, v_pars = _collect(s_v_all, v_smax)
    rank = max(int(u_mat.shape[1]), int(v_mat.shape[1]))
    if u_mat.shape[1] < rank:
        pad = rank - int(u_mat.shape[1])
        u_mat = np.ascontiguousarray(
            np.hstack([u_mat, np.zeros((n_modes, pad), dtype=dt)])
        )
        u_pars.extend([0] * pad)
    if v_mat.shape[1] < rank:
        pad = rank - int(v_mat.shape[1])
        v_mat = np.ascontiguousarray(
            np.hstack([v_mat, np.zeros((n_modes, pad), dtype=dt)])
        )
        v_pars.extend([0] * pad)

    up, vp = np.asarray(u_pars, dtype=np.int32), np.asarray(v_pars, dtype=np.int32)
    ones_r = np.ones(rank, dtype=np.float64)

    def _sgn(arr: np.ndarray, bit: int) -> np.ndarray:
        return np.where((arr & bit) != 0, -1.0, 1.0).astype(np.float64)

    if d == 3:
        signs = (
            _sgn(up, 1),
            _sgn(up, 2),
            _sgn(up, 4),
            _sgn(vp, 1),
            _sgn(vp, 2),
            _sgn(vp, 4),
        )
    elif d == 2:
        signs = (
            _sgn(up, 1),
            ones_r.copy(),
            _sgn(up, 2),
            _sgn(vp, 1),
            ones_r.copy(),
            _sgn(vp, 2),
        )
    else:
        signs = (
            ones_r.copy(),
            ones_r.copy(),
            _sgn(up, 1),
            ones_r.copy(),
            ones_r.copy(),
            _sgn(vp, 1),
        )
    return _finalize_cone_pair(t_quad, u_mat, v_mat, signs)


def _compress_cone_pair_svd_unblocked(
    t_all: np.ndarray, tol: float
) -> SVDConePairOps:
    """Compress full signed cone M2L matrices via unblocked SVD."""
    _, n_modes, _ = t_all.shape
    dt = np.complex128 if np.iscomplexobj(t_all) else np.float64
    u_raw, su = _qr_svd_left(t_all.transpose(1, 0, 2).reshape(n_modes, -1))
    v_raw, sv = _qr_svd_left(t_all.transpose(2, 0, 1).reshape(n_modes, -1).conj())
    r_u = max(
        1,
        int(
            np.sum(
                su
                > 0.025 * float(tol) * max(float(su[0]) if su.size else 0.0, 1e-300)
            )
        ),
    )
    r_v = max(
        1,
        int(
            np.sum(
                sv
                > 0.025 * float(tol) * max(float(sv[0]) if sv.size else 0.0, 1e-300)
            )
        ),
    )
    rank = max(r_u, r_v)
    u_mat = np.zeros((n_modes, rank), dtype=dt)
    v_mat = np.zeros((n_modes, rank), dtype=dt)
    u_mat[:, :r_u], v_mat[:, :r_v] = u_raw[:, :r_u], v_raw[:, :r_v]
    ones_r = np.ones(rank, dtype=np.float64)
    return _finalize_cone_pair(
        t_all, u_mat, v_mat, tuple(ones_r.copy() for _ in range(6))
    )


def _two_shell_face_nodes(dim: int, m_out: int, m_in: int) -> np.ndarray:
    """Build symmetric 1- or 2-shell Gauss--Legendre cube face nodes."""
    pts_list: list[np.ndarray] = []
    for m_s, rad in ((m_out, 0.5), (m_in, 0.31)):
        if m_s <= 0:
            continue
        u_s = rad * leggauss(m_s)[0]
        if dim == 2:
            for sgn in (-rad, rad):
                pts_list.append(np.column_stack([np.full(m_s, sgn), u_s]))
                pts_list.append(np.column_stack([u_s, np.full(m_s, sgn)]))
        else:
            g1, g2 = np.meshgrid(u_s, u_s, indexing="ij")
            g1_f, g2_f = g1.ravel(), g2.ravel()
            for ax in range(3):
                for sgn in (-rad, rad):
                    arr = np.empty((g1_f.size, 3), dtype=np.float64)
                    cols = [g1_f, g2_f]
                    cols.insert(ax, np.full(g1_f.size, sgn))
                    arr[:, 0], arr[:, 1], arr[:, 2] = cols
                    pts_list.append(arr)
    return np.ascontiguousarray(np.vstack(pts_list), dtype=np.float64)


def _collocation_m2l_matrices(
    parsed: ParsedTaylorKernel,
    pts_t: np.ndarray,
    v_pinv_t: np.ndarray,
    pts_s: np.ndarray,
    v_pinv_s: np.ndarray,
    d_arr: np.ndarray,
    box_extent: float,
    *,
    is_complex: bool,
) -> np.ndarray:
    """Build collocation M2L matrices ``(M, n_tgt, n_src)`` from ``(pts, V^+)``."""
    d_f64 = np.ascontiguousarray(d_arr, dtype=np.float64)
    m_offs = int(d_f64.shape[0])
    dt = np.complex128 if is_complex else np.float64
    t_all = np.empty((m_offs, v_pinv_t.shape[0], v_pinv_s.shape[0]), dtype=dt)
    delta_pts = pts_t[:, None, :] - pts_s[None, :, :]
    v_pinv_s_t = v_pinv_s.T
    b_ext = float(box_extent)
    for m_i in range(m_offs):
        disp = b_ext * (d_f64[m_i][None, None, :] + delta_pts)
        g_mat = np.asarray(eval_kernel_direct(parsed, disp), dtype=dt)
        t_all[m_i] = (v_pinv_t @ g_mat) @ v_pinv_s_t
    return np.ascontiguousarray(t_all)


def _collocation_m2p_mat(
    parsed: ParsedTaylorKernel,
    pts: np.ndarray,
    v_pinv: np.ndarray,
    w_pts: np.ndarray,
    box_extent: float,
    *,
    is_complex: bool,
) -> np.ndarray:
    """Build collocation M2P matrix ``(N_pts, n_modes)``."""
    w_f64 = np.ascontiguousarray(w_pts, dtype=np.float64)
    disp = float(box_extent) * (w_f64[:, None, :] - pts[None, :, :])
    dt = np.complex128 if is_complex else np.float64
    return np.ascontiguousarray(
        np.asarray(eval_kernel_direct(parsed, disp), dtype=dt) @ v_pinv.T
    )


def _collocation_p2l_mat(
    parsed: ParsedTaylorKernel,
    pts: np.ndarray,
    v_pinv: np.ndarray,
    w_pts: np.ndarray,
    box_extent: float,
    *,
    is_complex: bool,
) -> np.ndarray:
    """Build collocation P2L matrix ``(n_modes, N_pts)``."""
    w_f64 = np.ascontiguousarray(w_pts, dtype=np.float64)
    disp = float(box_extent) * (pts[:, None, :] - w_f64[None, :, :])
    dt = np.complex128 if is_complex else np.float64
    return np.ascontiguousarray(
        v_pinv @ np.asarray(eval_kernel_direct(parsed, disp), dtype=dt)
    )


def _pack_svd_axis_swaps(
    dim: int,
    w_src_z2y: np.ndarray | None,
    w_src_z2x: np.ndarray | None,
    w_tgt_y2z_t: np.ndarray | None,
    w_tgt_x2z_t: np.ndarray | None,
    *,
    prefix: str,
) -> tuple[np.ndarray, ...]:
    """Pack and freeze the 4 sparse axis-swap ``(val, col)`` pairs for SVD M2L."""
    dummy_v = np.zeros((1, 1), dtype=np.float64)
    dummy_c = np.zeros((1, 1), dtype=np.int32)

    def _pack(mat: np.ndarray | None, tag: str) -> tuple[np.ndarray, np.ndarray]:
        if mat is None:
            return dummy_v.copy(), dummy_c.copy()
        return pack_sparse_block_verified(
            mat,
            tol=1e-14,
            mode="relative",
            allow_dropped_columns=False,
            name=f"{prefix}_{tag}",
        )

    if dim == 3:
        pairs = (
            _pack(w_src_z2y, "z2y"),
            _pack(w_src_z2x, "z2x"),
            _pack(w_tgt_y2z_t, "y2z_t"),
            _pack(w_tgt_x2z_t, "x2z_t"),
        )
    elif dim == 2:
        pairs = (
            _pack(w_src_z2y, "y2x"),
            (dummy_v.copy(), dummy_c.copy()),
            _pack(w_tgt_y2z_t, "x2y_t"),
            (dummy_v.copy(), dummy_c.copy()),
        )
    else:
        pairs = tuple((dummy_v.copy(), dummy_c.copy()) for _ in range(4))
    flat = tuple(arr for pair in pairs for arr in pair)
    for arr in flat:
        arr.setflags(write=False)
    return flat


def _assemble_svd_operators(
    *,
    basis: Any,
    parsed: ParsedTaylorKernel,
    tol_key: float,
    box_extent_key: float,
    m2l_builder: Callable[..., np.ndarray],
    swaps_packed: tuple[np.ndarray, ...],
    use_full_signed: bool = False,
    axis_bases_fn: Callable[[int], tuple[Any, Any]] | None = None,
    has_custom_pde: bool = False,
) -> SVDOperators:
    """Shared SVD cone-pair assembly across Taylor, Legendre, Recurrence, SO3."""
    d = parsed.dim
    q_offs = _canonical_quadrant_offsets(d)
    if use_full_signed:
        cone_offs, _, _ = canonical_list2_cone_tables(d)
        cps_f: list[SVDConePairOps] = []
        for ax in range(d):
            pk_ax = _rotate_parsed_kernel_for_axis(parsed, ax)
            bt, bs = (
                axis_bases_fn(ax) if axis_bases_fn is not None else (basis, basis)
            )
            offs_p = cone_offs[2 * ax].astype(np.float64)
            offs_n = cone_offs[2 * ax + 1].astype(np.float64).copy()
            offs_n[:, -1] *= -1.0
            all_offs = np.ascontiguousarray(np.vstack([offs_p, offs_n]))
            t_all = m2l_builder(
                pk_ax, bt, all_offs, source_basis=bs, box_extent=box_extent_key
            )
            cps_f.append(_compress_cone_pair_svd_unblocked(t_all, tol_key))
        cone_pairs: tuple[SVDConePairOps, ...] = tuple(cps_f)
    elif d == 1 and not parsed.is_isotropic:
        q_offs = np.ascontiguousarray([[2], [3], [-2], [-3]], dtype=np.int32)
        t_q = m2l_builder(
            parsed, basis, q_offs.astype(np.float64), box_extent=box_extent_key
        )
        cone_pairs = (_compress_cone_pair_svd(t_q, basis, tol_key),)
    elif parsed.is_isotropic and not has_custom_pde:
        t_q = m2l_builder(
            parsed, basis, q_offs.astype(np.float64), box_extent=box_extent_key
        )
        cp0 = _compress_cone_pair_svd(t_q, basis, tol_key)
        cone_pairs = tuple(cp0 for _ in range(d))
    else:
        if parsed.kind == "symbolic" and d in (2, 3):
            symbolic_kernel_axis_refl_signs(parsed)
        cps: list[SVDConePairOps] = []
        for ax in range(d):
            pk_ax = _rotate_parsed_kernel_for_axis(parsed, ax)
            bt = axis_bases_fn(ax)[0] if axis_bases_fn is not None else basis
            t_ax = m2l_builder(
                pk_ax, bt, q_offs.astype(np.float64), box_extent=box_extent_key
            )
            cps.append(_compress_cone_pair_svd(t_ax, bt, tol_key))
        cone_pairs = tuple(cps)

    q_offs.setflags(write=False)
    is_cplx = bool(parsed.is_complex or getattr(basis, "is_complex", False))
    return SVDOperators(
        basis=basis,
        parsed=parsed,
        tol=tol_key,
        is_complex=is_cplx,
        cone_pair_ops=cone_pairs,
        swap_z2y_val=swaps_packed[0],
        swap_z2y_col=swaps_packed[1],
        swap_z2x_val=swaps_packed[2],
        swap_z2x_col=swaps_packed[3],
        swap_y2z_t_val=swaps_packed[4],
        swap_y2z_t_col=swaps_packed[5],
        swap_x2z_t_val=swaps_packed[6],
        swap_x2z_t_col=swaps_packed[7],
        quad_offsets=q_offs,
        dim=d,
        full_signed_cones=use_full_signed,
    )


@dataclass(frozen=True)
class _PermutedSymbolicKernel:
    """Hashable wrapper permuting displacement coordinates of a symbolic kernel."""

    base: Any
    perm: tuple[int, ...]

    @property
    def dim(self) -> int:
        """Spatial dimension matching *base*."""
        return int(self.base.dim)

    @property
    def is_complex_valued(self) -> bool:
        """Whether the wrapped kernel is complex-valued."""
        return bool(getattr(self.base, "is_complex_valued", False))

    def get_expression(self, dist_vec: Any) -> Any:
        """Evaluate *base* at permuted displacement vector *dist_vec*."""
        return self.base.get_expression(
            np.asarray([dist_vec[i] for i in self.perm], dtype=object)
        )

    def get_global_scaling_const(self) -> Any:
        """Forward global scaling constant of *base*."""
        return self.base.get_global_scaling_const()

    def postprocess_at_target(self, expr: Any, dist_vec: Any) -> Any:
        """Forward target postprocessing at permuted displacement vector."""
        return self.base.postprocess_at_target(
            expr, np.asarray([dist_vec[i] for i in self.perm], dtype=object)
        )


def symbolic_kernel_axis_refl_signs(parsed: ParsedTaylorKernel) -> tuple[float, ...]:
    """Return global axis-reflection parities ``(+1.0 / -1.0)`` for 2D/3D."""
    d = parsed.dim
    pts = np.asarray(
        [[1.37, 2.51], [2.19, 1.13], [0.83, 3.07]]
        if d == 2
        else [[1.37, 2.51, 1.89], [2.19, 1.13, 2.73], [0.83, 3.07, 1.41]],
        dtype=np.float64,
    )
    v_pos = np.asarray(eval_kernel_direct(parsed, pts))
    scale = max(float(np.max(np.abs(v_pos))), 1e-300)
    signs: list[float] = []
    for axis in range(d):
        pts_flip = pts.copy()
        pts_flip[:, axis] *= -1.0
        v_neg = np.asarray(eval_kernel_direct(parsed, pts_flip))
        err_e = float(np.max(np.abs(v_neg - v_pos))) / scale
        err_o = float(np.max(np.abs(v_neg + v_pos))) / scale
        if err_e <= 1e-10:
            signs.append(1.0)
        elif err_o <= 1e-10:
            signs.append(-1.0)
        else:
            raise ValueError(
                f"Symbolic {d}D kernel lacks definite even/odd reflection "
                f"symmetry along axis {axis} (even_err={err_e:.2e}, "
                f"odd_err={err_o:.2e}); parity-blocked SVD M2L requires "
                "axis-reflection symmetry in 2D/3D."
            )
    return tuple(signs)


def _rotate_parsed_kernel_for_axis(
    parsed: ParsedTaylorKernel, axis_pair: int
) -> ParsedTaylorKernel:
    """Return the effective kernel in local cone frame of *axis_pair*."""
    if axis_pair == 0 or parsed.is_isotropic:
        return parsed
    g2l: tuple[int, ...] = (
        (1, 0) if parsed.dim == 2 else ((1, 2, 0) if axis_pair == 1 else (2, 0, 1))
    )
    if parsed.tensor_comps:
        return ParsedTaylorKernel(
            kernel=parsed.kernel,
            kind=parsed.kind,
            pde_order=parsed.pde_order,
            is_complex=parsed.is_complex,
            is_homogeneous=parsed.is_homogeneous,
            homogeneity_power=parsed.homogeneity_power,
            is_isotropic=parsed.is_isotropic,
            param=parsed.param,
            mu=parsed.mu,
            nu=parsed.nu,
            tensor_comps=tuple(g2l[c] for c in parsed.tensor_comps),
            kernel_extra_kwargs=parsed.kernel_extra_kwargs,
            dim=parsed.dim,
        )
    if parsed.kind == "symbolic" and parsed.dim in (2, 3):
        return ParsedTaylorKernel(
            kernel=_PermutedSymbolicKernel(parsed.kernel, g2l),
            kind=parsed.kind,
            pde_order=parsed.pde_order,
            is_complex=parsed.is_complex,
            is_homogeneous=parsed.is_homogeneous,
            homogeneity_power=parsed.homogeneity_power,
            is_isotropic=parsed.is_isotropic,
            param=parsed.param,
            mu=parsed.mu,
            nu=parsed.nu,
            tensor_comps=(),
            kernel_extra_kwargs=parsed.kernel_extra_kwargs,
            dim=parsed.dim,
        )
    return parsed


@lru_cache(maxsize=64)
def _build_svd_ops_cached(
    order: int, parsed: ParsedTaylorKernel, tol_key: float, box_extent_key: float
) -> SVDOperators:
    """Build and cache :class:`SVDOperators` for any symbolic 1D/2D/3D kernel."""
    d, p = parsed.dim, int(order)
    sigma_b = parsed.sigma_at_extent(box_extent_key)
    basis = build_taylor_basis(p, pde_order=parsed.pde_order, sigma_b=sigma_b, dim=d)
    if d == 3:
        w_z2y, w_z2x, _, _ = build_taylor_axis_swaps(
            p, pde_order=parsed.pde_order, sigma_b=sigma_b, dim=3
        )
        swaps = _pack_svd_axis_swaps(
            3, w_z2y, w_z2x, w_z2y.T, w_z2x.T, prefix="svd_swap"
        )
    elif d == 2:
        w_y2x, _ = build_taylor_axis_swaps(
            p, pde_order=parsed.pde_order, sigma_b=sigma_b, dim=2
        )
        swaps = _pack_svd_axis_swaps(
            2, w_y2x, None, w_y2x.T, None, prefix="svd_swap"
        )
    else:
        swaps = _pack_svd_axis_swaps(1, None, None, None, None, prefix="svd_swap")
    return _assemble_svd_operators(
        basis=basis,
        parsed=parsed,
        tol_key=tol_key,
        box_extent_key=box_extent_key,
        m2l_builder=lambda pk, bas, d_a, source_basis=None, box_extent=1.0: (
            build_taylor_m2l_matrices(pk, bas, d_a, box_extent=box_extent)
        ),
        swaps_packed=swaps,
    )


def build_svd_operators(
    order: int,
    parsed: ParsedTaylorKernel,
    *,
    tol: float = 1e-9,
    box_extent: float = 1.0,
) -> SVDOperators:
    """Return cached :class:`SVDOperators` compressing all List-2 matrices."""
    eff_ext = 1.0 if parsed.is_homogeneous else float(f"{float(box_extent):.12g}")
    return _build_svd_ops_cached(
        int(order), parsed, float(f"{float(tol):.6g}"), eff_ext
    )


def compute_m2l_memory_metrics(
    *,
    m2l_mode: str,
    order: int,
    n_modes: int,
    avg_cousins: float = 189.0,
    dtype_bytes: int = 8,
    monomial_ops: MonomialExpOperators | None = None,
    svd_ops: SVDOperators | None = None,
    is_complex: bool = False,
    lifting_extra_bytes: int = 0,
) -> dict[str, Any]:
    """Compute M2L table-bytes-per-box and FLOP-to-byte intensity metrics."""
    scale_dt = float(dtype_bytes) / 8.0
    if m2l_mode == "monomial_exp" and monomial_ops is not None:
        d_op = monomial_ops.dim
        mc_axes = monomial_ops.rule.mode_counts_by_axis
        avg_se = monomial_ops.rule.avg_mode_count
        fft_bytes = int(
            {1: 3, 2: 27, 3: 189}.get(d_op, 189)
            * ((2 * order + 1) ** d_op)
            * 2
            * dtype_bytes
        )
        sep_bytes = int(sum(mc_axes) * 18 * dtype_bytes)
        prop = monomial_ops.helmholtz_prop_rule
        prop_mc: tuple[int, ...] = (
            prop.mode_counts_by_axis if prop is not None else ()
        )
        if prop_mc:
            sep_bytes += int(sum(prop_mc) * 20 * dtype_bytes)
        cone_offs_d, _, _ = canonical_list2_cone_tables(d_op)
        dense_bytes = int(
            sum(
                int(cone_offs_d[2 * ax].shape[0])
                * (mc_axes[ax] + (prop_mc[ax] if prop_mc else 0))
                for ax in range(d_op)
            )
            * 2
            * dtype_bytes
        )
        tot_bytes = (
            round(
                (monomial_ops.table_bytes_f64 + int(lifting_extra_bytes)) * scale_dt
            )
            + sep_bytes
        )
        avg_tot = avg_se + (
            float(sum(prop_mc)) / max(len(prop_mc), 1) if prop_mc else 0.0
        )
        stream_b = float(avg_cousins * avg_tot * 2 * dtype_bytes + sep_bytes)
        flops = float(avg_cousins * avg_tot * 12.0)
        res: dict[str, Any] = {
            "m2l_mode": "monomial_exp",
            "dim": int(d_op),
            "order": int(order),
            "n_modes": int(n_modes),
            "mode_counts_by_axis": mc_axes,
            "avg_mode_count": round(avg_tot, 2),
            "table_bytes_total": tot_bytes,
            "separable_shift_table_bytes": sep_bytes,
            "dense_shift_table_bytes_baseline": dense_bytes,
            "shift_table_compression_ratio": round(
                float(dense_bytes) / max(float(sep_bytes), 1.0), 2
            ),
            "sumpy_fft_table_bytes_baseline": fft_bytes,
            "table_compression_vs_sumpy_fft": round(
                float(fft_bytes) / max(float(tot_bytes), 1.0), 2
            ),
            "exp_bytes_per_box": int(
                2 * (sum(mc_axes) + sum(prop_mc)) * 2 * dtype_bytes
            ),
            "e2e_flops_per_box": round(flops, 1),
            "e2e_stream_bytes_per_box": round(stream_b, 1),
            "e2e_flop_per_byte": round(flops / max(stream_b, 1.0), 3),
        }
        if prop_mc:
            res["prop_mode_counts_by_axis"] = prop_mc
        return res

    if m2l_mode == "svd" and svd_ops is not None:
        d_op, r, cfac = svd_ops.dim, svd_ops.rank, (2 if is_complex else 1)
        fft_bytes = int(
            {1: 3, 2: 27, 3: 189}.get(d_op, 189)
            * ((2 * order + 1) ** d_op)
            * 2
            * dtype_bytes
        )
        tot_bytes = round(svd_ops.table_bytes_f64 * scale_dt)
        flops = float(avg_cousins * 2 * r * r * (4 if is_complex else 1))
        n_q = int(svd_ops.quad_offsets.shape[0])
        stream_b = float(
            avg_cousins * r * cfac * dtype_bytes
            + n_q * r * r * cfac * dtype_bytes / 64.0
        )
        return {
            "m2l_mode": "svd",
            "dim": int(d_op),
            "order": int(order),
            "n_modes": int(n_modes),
            "svd_rank": int(r),
            "mode_compression_ratio": round(float(n_modes) / max(float(r), 1.0), 2),
            "table_bytes_total": tot_bytes,
            "sumpy_fft_table_bytes_baseline": fft_bytes,
            "table_compression_vs_sumpy_fft": round(
                float(fft_bytes) / max(float(tot_bytes), 1.0), 2
            ),
            "m2l_flops_per_box": round(flops, 1),
            "m2l_stream_bytes_per_box": round(stream_b, 1),
            "m2l_flop_per_byte": round(flops / max(stream_b, 1.0), 3),
        }
    return {"m2l_mode": m2l_mode, "order": int(order), "n_modes": int(n_modes)}
