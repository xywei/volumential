# SPDX-License-Identifier: MIT
"""Universal parity-preserving SVD/ID 6-cone M2L operators and memory metrics."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import numpy as np

from volumential.fmm.taylor_m2l.basis import (
    ParsedTaylorKernel,
    TaylorBasisSpec,
    build_taylor_axis_swaps,
    build_taylor_basis,
    build_taylor_m2l_matrices,
    pack_sparse_block_verified,
)
from volumential.fmm.taylor_m2l.operators._monomial import MonomialExpOperators
from volumential.fmm.taylor_m2l.operators._quadrature import (
    canonical_list2_cone_tables,
)


# ---------------------------------------------------------------------------
# Universal One-Time Cached +z-Cone SVD/ID Compressor (m2l_mode="svd")
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SVDConePairOps:
    """Compressed SVD operators for one axis pair (``±z``, ``±y``, or ``±x``).

    Every List-2 operator :math:`T(\\mathbf{d})` in the cone satisfies
    :math:`T(\\mathbf{d}) \\approx U\\, C_{\\mathbf{d}}\\, V^H` to relative
    error ``< tol``, with exact :math:`(x, y)`-parity-definite bases ``U``, ``V``
    so only the **32** canonical quadrant offsets (``0 <= dx, dy <= 3``,
    ``dz in {2, 3}``) are stored!
    """

    rank: int
    # Basis matrices: (n_modes, rank)
    u_mat: np.ndarray
    v_mat: np.ndarray
    # Compressed core matrices for the 32 quadrant offsets: (32, rank, rank)
    c_quad: np.ndarray
    # Exact parity sign masks for x, y, z reflections on U and V: (rank,) in {+1, -1}
    u_sgn_x: np.ndarray
    u_sgn_y: np.ndarray
    u_sgn_z: np.ndarray
    v_sgn_x: np.ndarray
    v_sgn_y: np.ndarray
    v_sgn_z: np.ndarray
    max_rel_err: float


@dataclass(frozen=True)
class SVDOperators:
    """Complete :math:`2d`-cone SVD-compressed M2L operator bundle for any
    symbolic kernel in 1D, 2D, or 3D."""

    basis: TaylorBasisSpec
    parsed: ParsedTaylorKernel
    tol: float
    is_complex: bool
    # One SVDConePairOps per axis pair (dim entries); identical object for
    # isotropic kernels.
    cone_pair_ops: tuple[SVDConePairOps, ...]
    # Packed sparse Cartesian axis swaps
    swap_z2y_val: np.ndarray
    swap_z2y_col: np.ndarray
    swap_z2x_val: np.ndarray
    swap_z2x_col: np.ndarray
    swap_y2z_t_val: np.ndarray
    swap_y2z_t_col: np.ndarray
    swap_x2z_t_val: np.ndarray
    swap_x2z_t_col: np.ndarray
    # Canonical primary-orthant offsets: (2,1) in 1D, (8,2) in 2D, (32,3) in 3D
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
    """Return canonical primary-cone nonnegative-transverse offsets.

    - ``dim=1``: 2 offsets ``[[2], [3]]``.
    - ``dim=2``: 8 offsets ``(du, dd)`` with ``0 <= du <= 3, dd in {2, 3}``.
    - ``dim=3``: 32 offsets ``(du, dv, dd)`` with ``0 <= du, dv <= 3, dd in
      {2, 3}``.
    """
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


def _compress_cone_pair_svd(
    t_quad: np.ndarray,
    basis: TaylorBasisSpec,
    tol: float,
) -> SVDConePairOps:
    """Compress ``t_quad (n_quad, n_modes, n_modes)`` via exact
    :math:`B_d`-parity-blocked SVD.

    Every singular vector belongs to a single orthant parity sector
    ``p in 0..(2^dim - 1)``, so axis reflections act as exact diagonal ``±1``
    sign flips.
    """
    _, n_modes, _ = t_quad.shape
    d = basis.dim
    n_par = 1 << d
    is_cplx = np.iscomplexobj(t_quad)
    dt = np.complex128 if is_cplx else np.float64

    pars = basis.parities
    par_groups = [np.flatnonzero(pars == p) for p in range(n_par)]

    s_global = float(np.sqrt(np.sum(np.abs(t_quad) ** 2)))
    if s_global < 1e-300:
        s_global = 1.0

    u_cols: list[np.ndarray] = []
    u_pars: list[int] = []
    v_cols: list[np.ndarray] = []
    v_pars: list[int] = []

    s_u_all: list[tuple[int, np.ndarray, np.ndarray]] = []
    s_v_all: list[tuple[int, np.ndarray, np.ndarray]] = []
    u_smax = 0.0
    v_smax = 0.0

    for p in range(n_par):
        idx_p = par_groups[p]
        if idx_p.size == 0:
            continue
        m_left = t_quad[:, idx_p, :].transpose(1, 0, 2).reshape(idx_p.size, -1)
        r_left = np.asarray(np.linalg.qr(m_left.conj().T, mode="r"))
        u_p, su_p, _ = np.linalg.svd(r_left.conj().T, full_matrices=False)
        s_u_all.append((p, u_p, su_p))
        if su_p.size:
            u_smax = max(u_smax, float(su_p[0]))
        m_right = (
            t_quad[:, :, idx_p].transpose(2, 0, 1).reshape(idx_p.size, -1).conj()
        )
        r_right = np.asarray(np.linalg.qr(m_right.conj().T, mode="r"))
        v_p, sv_p, _ = np.linalg.svd(r_right.conj().T, full_matrices=False)
        s_v_all.append((p, v_p, sv_p))
        if sv_p.size:
            v_smax = max(v_smax, float(sv_p[0]))

    thresh_u = 0.025 * float(tol) * max(u_smax, 1e-300)
    thresh_v = 0.025 * float(tol) * max(v_smax, 1e-300)

    for p, u_p, su_p in s_u_all:
        r_p = int(np.sum(su_p > thresh_u))
        if r_p == 0 and p == 0 and su_p.size > 0:
            r_p = 1
        if r_p > 0:
            blk = np.zeros((n_modes, r_p), dtype=dt)
            blk[par_groups[p], :] = u_p[:, :r_p]
            u_cols.append(blk)
            u_pars.extend([p] * r_p)

    for p, v_p, sv_p in s_v_all:
        r_p = int(np.sum(sv_p > thresh_v))
        if r_p == 0 and p == 0 and sv_p.size > 0:
            r_p = 1
        if r_p > 0:
            blk = np.zeros((n_modes, r_p), dtype=dt)
            blk[par_groups[p], :] = v_p[:, :r_p]
            v_cols.append(blk)
            v_pars.extend([p] * r_p)

    u_mat = np.ascontiguousarray(np.hstack(u_cols), dtype=dt)
    v_mat = np.ascontiguousarray(np.hstack(v_cols), dtype=dt)
    r_u, r_v = int(u_mat.shape[1]), int(v_mat.shape[1])
    rank = max(r_u, r_v)
    if r_u < rank:
        u_mat = np.ascontiguousarray(
            np.hstack([u_mat, np.zeros((n_modes, rank - r_u), dtype=dt)])
        )
        u_pars.extend([0] * (rank - r_u))
    if r_v < rank:
        v_mat = np.ascontiguousarray(
            np.hstack([v_mat, np.zeros((n_modes, rank - r_v), dtype=dt)])
        )
        v_pars.extend([0] * (rank - r_v))

    u_h = u_mat.conj().T
    c_quad = np.ascontiguousarray(
        u_h[None, :, :] @ t_quad @ v_mat[None, :, :], dtype=dt
    )

    t_rec = u_mat[None, :, :] @ c_quad @ v_mat.conj().T[None, :, :]
    max_rel_err = float(
        np.max(
            np.linalg.norm(t_quad - t_rec, axis=(1, 2))
            / np.maximum(np.linalg.norm(t_quad, axis=(1, 2)), 1e-300)
        )
    )

    up = np.asarray(u_pars, dtype=np.int32)
    vp = np.asarray(v_pars, dtype=np.int32)
    ones_r = np.ones(rank, dtype=np.float64)
    if d == 3:
        u_sx = np.where((up & 1) != 0, -1.0, 1.0).astype(np.float64)
        u_sy = np.where((up & 2) != 0, -1.0, 1.0).astype(np.float64)
        u_sz = np.where((up & 4) != 0, -1.0, 1.0).astype(np.float64)
        v_sx = np.where((vp & 1) != 0, -1.0, 1.0).astype(np.float64)
        v_sy = np.where((vp & 2) != 0, -1.0, 1.0).astype(np.float64)
        v_sz = np.where((vp & 4) != 0, -1.0, 1.0).astype(np.float64)
    elif d == 2:
        u_sx = np.where((up & 1) != 0, -1.0, 1.0).astype(np.float64)
        u_sy = ones_r.copy()
        u_sz = np.where((up & 2) != 0, -1.0, 1.0).astype(np.float64)
        v_sx = np.where((vp & 1) != 0, -1.0, 1.0).astype(np.float64)
        v_sy = ones_r.copy()
        v_sz = np.where((vp & 2) != 0, -1.0, 1.0).astype(np.float64)
    else:
        u_sx = ones_r.copy()
        u_sy = ones_r.copy()
        u_sz = np.where((up & 1) != 0, -1.0, 1.0).astype(np.float64)
        v_sx = ones_r.copy()
        v_sy = ones_r.copy()
        v_sz = np.where((vp & 1) != 0, -1.0, 1.0).astype(np.float64)

    for arr in (u_mat, v_mat, c_quad, u_sx, u_sy, u_sz, v_sx, v_sy, v_sz):
        arr.setflags(write=False)

    return SVDConePairOps(
        rank=rank,
        u_mat=u_mat,
        v_mat=v_mat,
        c_quad=c_quad,
        u_sgn_x=u_sx,
        u_sgn_y=u_sy,
        u_sgn_z=u_sz,
        v_sgn_x=v_sx,
        v_sgn_y=v_sy,
        v_sgn_z=v_sz,
        max_rel_err=max_rel_err,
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
        p_vec = np.asarray([dist_vec[i] for i in self.perm], dtype=object)
        return self.base.get_expression(p_vec)

    def get_global_scaling_const(self) -> Any:
        """Forward global scaling constant of *base*."""
        return self.base.get_global_scaling_const()

    def postprocess_at_target(self, expr: Any, dist_vec: Any) -> Any:
        """Forward target postprocessing at permuted displacement vector."""
        p_vec = np.asarray([dist_vec[i] for i in self.perm], dtype=object)
        return self.base.postprocess_at_target(expr, p_vec)


def symbolic_kernel_axis_refl_signs(
    parsed: ParsedTaylorKernel,
) -> tuple[float, ...]:
    """Return global axis-reflection parities ``(+1.0 / -1.0)`` for a 2D/3D
    symbolic kernel, raising :class:`ValueError` if any axis lacks definite
    even or odd reflection symmetry.
    """
    from volumential.fmm.taylor_m2l.basis import eval_kernel_direct

    d = parsed.dim
    if d == 2:
        pts = np.asarray(
            [[1.37, 2.51], [2.19, 1.13], [0.83, 3.07]], dtype=np.float64
        )
    else:
        pts = np.asarray(
            [[1.37, 2.51, 1.89], [2.19, 1.13, 2.73], [0.83, 3.07, 1.41]],
            dtype=np.float64,
        )
    v_pos = np.asarray(eval_kernel_direct(parsed, pts))
    scale = max(float(np.max(np.abs(v_pos))), 1e-300)
    signs: list[float] = []
    for axis in range(d):
        pts_flip = pts.copy()
        pts_flip[:, axis] *= -1.0
        v_neg = np.asarray(eval_kernel_direct(parsed, pts_flip))
        err_even = float(np.max(np.abs(v_neg - v_pos))) / scale
        err_odd = float(np.max(np.abs(v_neg + v_pos))) / scale
        if err_even <= 1e-10:
            signs.append(1.0)
        elif err_odd <= 1e-10:
            signs.append(-1.0)
        else:
            raise ValueError(
                f"Symbolic {d}D kernel lacks definite even/odd reflection "
                f"symmetry along axis {axis} (even_err={err_even:.2e}, "
                f"odd_err={err_odd:.2e}); parity-blocked SVD M2L requires "
                "axis-reflection symmetry in 2D/3D."
            )
    return tuple(signs)


def _rotate_parsed_kernel_for_axis(
    parsed: ParsedTaylorKernel, axis_pair: int
) -> ParsedTaylorKernel:
    """Return the effective kernel in local cone frame of *axis_pair*."""
    if axis_pair == 0 or parsed.is_isotropic:
        return parsed
    if parsed.dim == 2:
        g2l: tuple[int, ...] = (1, 0)
    else:
        # 3D Axis 1 (±y): (u,v,d)=(z,x,y); Axis 2 (±x): (u,v,d)=(y,z,x)
        g2l = (1, 2, 0) if axis_pair == 1 else (2, 0, 1)
    if parsed.tensor_comps:
        new_comps = tuple(g2l[c] for c in parsed.tensor_comps)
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
            tensor_comps=new_comps,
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
    order: int,
    parsed: ParsedTaylorKernel,
    tol_key: float,
    box_extent_key: float,
) -> SVDOperators:
    """Build and cache :class:`SVDOperators` for any symbolic 1D/2D/3D kernel."""
    d = parsed.dim
    p = int(order)
    sigma_b = parsed.sigma_at_extent(box_extent_key)
    basis = build_taylor_basis(p, pde_order=parsed.pde_order, sigma_b=sigma_b, dim=d)
    q_offs = _canonical_quadrant_offsets(d)

    if d == 1 and not parsed.is_isotropic:
        q_offs = np.ascontiguousarray([[2], [3], [-2], [-3]], dtype=np.int32)
        t_quad = build_taylor_m2l_matrices(
            parsed, basis, q_offs.astype(np.float64), box_extent=box_extent_key
        )
        cp0 = _compress_cone_pair_svd(t_quad, basis, tol_key)
        cone_pairs: tuple[SVDConePairOps, ...] = (cp0,)
    elif parsed.is_isotropic:
        t_quad = build_taylor_m2l_matrices(
            parsed, basis, q_offs.astype(np.float64), box_extent=box_extent_key
        )
        cp0 = _compress_cone_pair_svd(t_quad, basis, tol_key)
        cone_pairs = tuple(cp0 for _ in range(d))
    else:
        if parsed.kind == "symbolic" and d in (2, 3):
            symbolic_kernel_axis_refl_signs(parsed)
        cps: list[SVDConePairOps] = []
        for ax in range(d):
            pk_ax = _rotate_parsed_kernel_for_axis(parsed, ax)
            t_quad_ax = build_taylor_m2l_matrices(
                pk_ax, basis, q_offs.astype(np.float64), box_extent=box_extent_key
            )
            cps.append(_compress_cone_pair_svd(t_quad_ax, basis, tol_key))
        cone_pairs = tuple(cps)

    dummy_v = np.zeros((1, 1), dtype=np.float64)
    dummy_c = np.zeros((1, 1), dtype=np.int32)
    if d == 3:
        w_z2y, w_z2x, _, _ = build_taylor_axis_swaps(
            p, pde_order=parsed.pde_order, sigma_b=sigma_b, dim=3
        )
        sw_z2y_v, sw_z2y_c = pack_sparse_block_verified(
            w_z2y,
            tol=1e-14,
            mode="relative",
            allow_dropped_columns=False,
            name="svd_swap_z2y",
        )
        sw_z2x_v, sw_z2x_c = pack_sparse_block_verified(
            w_z2x,
            tol=1e-14,
            mode="relative",
            allow_dropped_columns=False,
            name="svd_swap_z2x",
        )
        sw_y2z_tv, sw_y2z_tc = pack_sparse_block_verified(
            w_z2y.T,
            tol=1e-14,
            mode="relative",
            allow_dropped_columns=False,
            name="svd_swap_y2z_t",
        )
        sw_x2z_tv, sw_x2z_tc = pack_sparse_block_verified(
            w_z2x.T,
            tol=1e-14,
            mode="relative",
            allow_dropped_columns=False,
            name="svd_swap_x2z_t",
        )
    elif d == 2:
        w_y2x, _ = build_taylor_axis_swaps(
            p, pde_order=parsed.pde_order, sigma_b=sigma_b, dim=2
        )
        sw_z2y_v, sw_z2y_c = pack_sparse_block_verified(
            w_y2x,
            tol=1e-14,
            mode="relative",
            allow_dropped_columns=False,
            name="svd_swap_y2x",
        )
        sw_y2z_tv, sw_y2z_tc = pack_sparse_block_verified(
            w_y2x.T,
            tol=1e-14,
            mode="relative",
            allow_dropped_columns=False,
            name="svd_swap_x2y_t",
        )
        sw_z2x_v, sw_z2x_c = dummy_v.copy(), dummy_c.copy()
        sw_x2z_tv, sw_x2z_tc = dummy_v.copy(), dummy_c.copy()
    else:
        sw_z2y_v, sw_z2y_c = dummy_v.copy(), dummy_c.copy()
        sw_z2x_v, sw_z2x_c = dummy_v.copy(), dummy_c.copy()
        sw_y2z_tv, sw_y2z_tc = dummy_v.copy(), dummy_c.copy()
        sw_x2z_tv, sw_x2z_tc = dummy_v.copy(), dummy_c.copy()

    for arr in (
        q_offs,
        sw_z2y_v,
        sw_z2y_c,
        sw_z2x_v,
        sw_z2x_c,
        sw_y2z_tv,
        sw_y2z_tc,
        sw_x2z_tv,
        sw_x2z_tc,
    ):
        arr.setflags(write=False)

    return SVDOperators(
        basis=basis,
        parsed=parsed,
        tol=tol_key,
        is_complex=parsed.is_complex,
        cone_pair_ops=cone_pairs,
        swap_z2y_val=sw_z2y_v,
        swap_z2y_col=sw_z2y_c,
        swap_z2x_val=sw_z2x_v,
        swap_z2x_col=sw_z2x_c,
        swap_y2z_t_val=sw_y2z_tv,
        swap_y2z_t_col=sw_y2z_tc,
        swap_x2z_t_val=sw_x2z_tv,
        swap_x2z_t_col=sw_x2z_tc,
        quad_offsets=q_offs,
        dim=d,
    )


def build_svd_operators(
    order: int,
    parsed: ParsedTaylorKernel,
    *,
    tol: float = 1e-9,
    box_extent: float = 1.0,
) -> SVDOperators:
    """Return cached :class:`SVDOperators` compressing all 316 List-2 matrices to ``<
    tol``.
    """
    # Homogeneous kernels scale exactly as b^homogeneity_power, so cache at unit
    # extent!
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
    """Compute exact M2L table-bytes-per-box and FLOP-to-byte arithmetic intensity
    metrics.
    """
    # Reference sumpy FFT grid (2p+1)^3 complex modes
    fft_modes = (2 * order + 1) ** 3
    sumpy_fft_table_bytes = int(189 * fft_modes * 2 * dtype_bytes)
    scale_dt = float(dtype_bytes) / 8.0

    if m2l_mode == "monomial_exp" and monomial_ops is not None:
        d_op = monomial_ops.dim
        mc_axes = monomial_ops.rule.mode_counts_by_axis
        avg_se = monomial_ops.rule.avg_mode_count
        fft_modes_d = (2 * order + 1) ** d_op
        n_cousins_d = {1: 3, 2: 27, 3: 189}.get(d_op, 189)
        sumpy_fft_table_bytes = int(n_cousins_d * fft_modes_d * 2 * dtype_bytes)
        # Separable 1D factor shift tables (evanescent + optional Helmholtz prop)
        sep_shift_bytes = int(sum(mc_axes) * 18 * dtype_bytes)
        prop_rule = monomial_ops.helmholtz_prop_rule
        prop_mc_axes: tuple[int, ...] = ()
        if prop_rule is not None:
            prop_mc_axes = prop_rule.mode_counts_by_axis
            sep_shift_bytes += int(sum(prop_mc_axes) * 20 * dtype_bytes)
        cone_offs_d, _, _ = canonical_list2_cone_tables(d_op)
        dense_shift_bytes = int(
            sum(
                int(cone_offs_d[2 * ax].shape[0])
                * (mc_axes[ax] + (prop_mc_axes[ax] if prop_mc_axes else 0))
                for ax in range(d_op)
            )
            * 2
            * dtype_bytes
        )
        total_table_bytes = (
            round(
                (monomial_ops.table_bytes_f64 + int(lifting_extra_bytes))
                * scale_dt
            )
            + sep_shift_bytes
        )
        total_modes_sum = sum(mc_axes) + sum(prop_mc_axes)
        exp_bytes_per_box = int(2 * total_modes_sum * 2 * dtype_bytes)
        avg_se_total = avg_se + (
            float(sum(prop_mc_axes)) / float(max(len(prop_mc_axes), 1))
            if prop_mc_axes
            else 0.0
        )
        e2e_stream_bytes_per_box = float(
            avg_cousins * avg_se_total * 2 * dtype_bytes + sep_shift_bytes
        )
        e2e_flops_per_box = float(avg_cousins * avg_se_total * 12.0)
        res_dict: dict[str, Any] = {
            "m2l_mode": "monomial_exp",
            "dim": int(d_op),
            "order": int(order),
            "n_modes": int(n_modes),
            "mode_counts_by_axis": mc_axes,
            "avg_mode_count": round(avg_se_total, 2),
            "table_bytes_total": total_table_bytes,
            "separable_shift_table_bytes": sep_shift_bytes,
            "dense_shift_table_bytes_baseline": dense_shift_bytes,
            "shift_table_compression_ratio": round(
                float(dense_shift_bytes) / max(float(sep_shift_bytes), 1.0), 2
            ),
            "sumpy_fft_table_bytes_baseline": sumpy_fft_table_bytes,
            "table_compression_vs_sumpy_fft": round(
                float(sumpy_fft_table_bytes) / max(float(total_table_bytes), 1.0), 2
            ),
            "exp_bytes_per_box": exp_bytes_per_box,
            "e2e_flops_per_box": round(e2e_flops_per_box, 1),
            "e2e_stream_bytes_per_box": round(e2e_stream_bytes_per_box, 1),
            "e2e_flop_per_byte": round(
                e2e_flops_per_box / max(e2e_stream_bytes_per_box, 1.0), 3
            ),
        }
        if prop_mc_axes:
            res_dict["prop_mode_counts_by_axis"] = prop_mc_axes
        return res_dict

    if m2l_mode == "svd" and svd_ops is not None:
        d_op = svd_ops.dim
        r = svd_ops.rank
        cplx_fac = 2 if is_complex else 1
        fft_modes_d = (2 * order + 1) ** d_op
        n_cousins_d = {1: 3, 2: 27, 3: 189}.get(d_op, 189)
        sumpy_fft_table_bytes = int(n_cousins_d * fft_modes_d * 2 * dtype_bytes)
        total_table_bytes = round(svd_ops.table_bytes_f64 * scale_dt)
        m2l_flops = float(avg_cousins * 2 * r * r * (4 if is_complex else 1))
        n_quad_d = int(svd_ops.quad_offsets.shape[0])
        stream_bytes = float(
            avg_cousins * r * cplx_fac * dtype_bytes
            + n_quad_d * r * r * cplx_fac * dtype_bytes / 64.0
        )
        return {
            "m2l_mode": "svd",
            "dim": int(d_op),
            "order": int(order),
            "n_modes": int(n_modes),
            "svd_rank": int(r),
            "mode_compression_ratio": round(float(n_modes) / max(float(r), 1.0), 2),
            "table_bytes_total": total_table_bytes,
            "sumpy_fft_table_bytes_baseline": sumpy_fft_table_bytes,
            "table_compression_vs_sumpy_fft": round(
                float(sumpy_fft_table_bytes) / max(float(total_table_bytes), 1.0), 2
            ),
            "m2l_flops_per_box": round(m2l_flops, 1),
            "m2l_stream_bytes_per_box": round(stream_bytes, 1),
            "m2l_flop_per_byte": round(m2l_flops / max(stream_bytes, 1.0), 3),
        }

    return {"m2l_mode": m2l_mode, "order": int(order), "n_modes": int(n_modes)}
