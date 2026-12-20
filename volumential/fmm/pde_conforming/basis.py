# SPDX-License-Identifier: MIT
"""Modal bases, particular-solution operators, muted bubbles, and octant folding.

Provides the pure-NumPy/OpenCL mathematical building blocks shared by the Sumpy
and FMMLib PDE-conforming leaf engines:

- Chebyshev modal truncation (:func:`select_chebyshev_mode_indices`),
- exact :math:`O_h`-symmetric particular solvers and derivative projections for
  2D/3D Laplace, Helmholtz, Yukawa, Biharmonic, Stokeslet, Stresslet,
  Elasticity (Navier--Cauchy), and Brinkmanlet PDEs,
- parity-preserving oblique muted-bubble stripping,
- :math:`2^d`-way positive-octant butterfly metadata and modal/Walsh--Hadamard
  folding,
- column-equilibrated weighted least-squares projectors and CSR parity packing.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import numpy as np
from numpy.polynomial.chebyshev import chebvander
from numpy.polynomial.legendre import leggauss
import pyopencl as cl
import pyopencl.array as cla


def select_chebyshev_mode_indices(
    dim: int, q_order: int, truncation: str = "max"
) -> list[tuple[int, ...]]:
    """Return sorted 2D/3D Chebyshev multi-indices for *truncation*.

    :arg dim: Spatial dimension (``2`` or ``3``).
    :arg q_order: Number of Gauss--Legendre nodes per axis.
    :arg truncation: One of ``"max"``, ``"euclidean"``, or ``"total"``.
    """
    r2 = (q_order - 1) ** 2
    modes: list[tuple[int, ...]] = []
    if dim == 2:
        for i in range(q_order):
            for j in range(q_order):
                if truncation == "max":
                    keep = True
                elif truncation == "euclidean":
                    keep = (i * i + j * j) <= r2
                elif truncation == "total":
                    keep = (i + j) <= (q_order - 1)
                else:
                    raise ValueError(f"unknown truncation={truncation!r}")
                if keep:
                    modes.append((i, j))
    elif dim == 3:
        for i in range(q_order):
            for j in range(q_order):
                for k in range(q_order):
                    if truncation == "max":
                        keep = True
                    elif truncation == "euclidean":
                        keep = (i * i + j * j + k * k) <= r2
                    elif truncation == "total":
                        keep = (i + j + k) <= (q_order - 1)
                    else:
                        raise ValueError(f"unknown truncation={truncation!r}")
                    if keep:
                        modes.append((i, j, k))
    else:
        raise NotImplementedError(f"dim={dim} not supported")
    return modes


def _mode_parity(mi: tuple[int, ...]) -> int:
    """Return the axis-parity bitmask of multi-index *mi*."""
    p = 0
    for ax, v in enumerate(mi):
        if int(v) & 1:
            p |= 1 << ax
    return p


def _build_1d_gl_to_cheb(
    q: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(xi_unit, w_unit_1d, V_cheb_at_gl, C_gl_to_cheb)`` on ``[-1/2, 1/2]``."""
    t_gl, w_std = leggauss(q)
    xi = 0.5 * t_gl
    w1 = 0.5 * w_std
    v_cheb = chebvander(t_gl, q - 1)
    c_mat = np.linalg.inv(v_cheb)
    return xi, w1, np.ascontiguousarray(v_cheb), np.ascontiguousarray(c_mat)


def _homogeneous_monomial_layer(dim: int, deg: int) -> list[tuple[int, ...]]:
    """Return all *dim*-dimensional monomial multi-indices of total degree *deg*."""
    if dim == 2:
        return [(a, deg - a) for a in range(deg + 1)]
    return [
        (a, b, deg - a - b)
        for a in range(deg + 1)
        for b in range(deg - a + 1)
    ]


def _add_deriv_axes(alpha: tuple[int, ...], *axes: int) -> tuple[int, ...]:
    """Return *alpha* incremented by one along each axis in *axes*."""
    out = list(alpha)
    for ax in axes:
        out[ax] += 1
    return tuple(out)


_MAX_3D_SECOND_ORDER_HARM_DEG = 28


def _required_harm_deg(dim: int, q: int, pde_order: int) -> int | None:
    """Return the 3D target-degree rule, or ``None`` where none is established.

    Only 3D second-order PDEs have a rule: :math:`p = \\min(3q - 5, 28)` for
    ``q >= 3``. On the self box, any polynomial particular solution :math:`u_p`
    of the full tensor Chebyshev interpolant has total degree up to
    :math:`3(q - 1) + 2`, so the assembled List 1 remainder :math:`u - u_p`
    carries smooth homogeneous-solution content up to about that degree,
    which :math:`\\mathcal{H}_p` has to resolve at the nodes (see
    ``doc/source/design-notes/pde-conforming-fmm.md``). From ``q = 4`` to 10
    ``3q - 5`` stays well conditioned and matches the plain tables' accuracy;
    above degree 28, 3D harmonic Taylor monomials lose binary64 conditioning
    (e.g. ``p = 31`` at ``q = 12`` exceeds the ``1e-8`` projector residual
    tolerance), so capping at ``p = 28`` keeps ``q = 12, 14, 16`` full-rank
    with equilibrated residual ``< 3e-10`` and fast basis setup. At ``q = 3``
    it gives ``p = 4``, the largest degree the 27 nodes accept, whose node
    error was measured at 1.0 to 1.9 times the plain tables'; for that reason
    ``pde_conforming="auto"`` runs the plain tables at ``q = 3`` in 3D, and
    this degree applies only to an explicit request.
    """
    if dim == 3 and pde_order == 2 and q >= 3:
        return min(3 * q - 5, _MAX_3D_SECOND_ORDER_HARM_DEG)
    return None


def _default_harm_deg(dim: int, q: int, pde_order: int) -> int:
    """Return default conforming target degree :math:`p` for (*dim*, *q*, *pde_order*)."""
    required = _required_harm_deg(dim, q, pde_order)
    if required is not None:
        return required
    if pde_order == 2:
        if q >= 4:
            return (2 * q - 1) if q >= 6 else (2 * q - 3)
        if q == 3:
            return 3
        return 1
    # 4th-order PDEs: unaliased full-rank degree bound on q^d GL grids.
    if q >= 5:
        return (2 * q - 5) if dim == 2 else min(2 * q - 5, q + 2)
    return max(q - 1, 1)


_PROJECTOR_RANK_RTOL = 1e-12

#: Largest max-row-sum norm of the active-mode projector ``P_act`` that muted
#: stripping accepts; degree-priority pivots give at most about 10 up to q = 14.
_MAX_P_ACT_NORM = 1e3


def _grid_reflection_perms(q: int, dim: int) -> list[np.ndarray]:
    """Return the node permutations of the *dim* axis reflections of the
    lexicographically ordered :math:`q^d` tensor grid (axis 0 slowest)."""
    idx = np.arange(q**dim).reshape((q,) * dim)
    return [np.ascontiguousarray(np.flip(idx, axis=a).ravel()) for a in range(dim)]


def _restrict_rows_to_parity(
    rows: np.ndarray, parity: int, perms: list[np.ndarray]
) -> np.ndarray:
    """Return ``rows @ Pi_parity``: each row made exactly even or odd under every
    grid reflection, one axis at a time (signs and sums are exact, so the
    result's symmetry is exact, not merely to rounding)."""
    out = rows
    for ax, perm in enumerate(perms):
        if (parity >> ax) & 1:
            out = 0.5 * (out - out[:, perm])
        else:
            out = 0.5 * (out + out[:, perm])
    return out


def _build_equilibrated_projector(
    V_H: np.ndarray,
    w_c_unit: np.ndarray,
    deg_H: int,
    q: int,
    dim: int,
    *,
    col_parities: list[int] | None = None,
) -> np.ndarray:
    """Compute the column-equilibrated weighted least-squares left inverse ``P_H`` of ``V_H``.

    ``V_H P_H`` is the :math:`W`-orthogonal projection of nodal values onto the
    range of ``V_H`` (:math:`W` the Gauss--Legendre weights). The construction
    is rank-revealing: from degree :math:`2q - 2` on (``q <= 6``; later for
    larger ``q``) some homogeneous solutions vanish at every node of the
    :math:`q^d` grid, so ``V_H`` loses rank there. Columns that are exactly zero
    at the nodes, and singular directions of the column-equilibrated matrix
    below ``_PROJECTOR_RANK_RTOL`` times the largest, are dropped; the nodal
    projection is then unique and exact on everything the nodes can resolve.
    Columns are not cut by norm otherwise: Sumpy's Taylor basis scales like
    :math:`\\hat{x}^\\alpha / \\alpha!`, so genuine high-degree columns
    are many orders of magnitude smaller than low-degree ones.
    When ``V_H`` has full rank this is the plain left inverse,
    ``P_H V_H = I``.

    With *col_parities* (the axis-parity bitmask of every column, as from
    :func:`_mode_parity`), the projector is built separately in each of the
    :math:`2^d` parity sectors, with one rank cut relative to the largest
    singular value overall, and every row is restricted exactly to its
    column's parity. ``P_H`` is then block-diagonal by parity and
    ``V_H P_H`` commutes with the grid reflections to rounding. Without it, a
    single truncated SVD mixes the sectors through near-null directions and
    breaks that symmetry at about machine epsilon over the smallest kept
    relative singular value (about ``1e-9`` at ``q = 8``, ``p = 19``).
    """
    n_q, n_tgt_H = V_H.shape
    sw = np.sqrt(w_c_unit)
    V_H_w = V_H * sw[:, None]
    col_norms = np.linalg.norm(V_H_w, axis=0)
    live = col_norms > 1e-300
    if not np.any(live):
        raise ValueError(f"Basis H_{deg_H} vanishes on the {q}^{dim} GL grid")
    col_sc = np.where(live, col_norms, 1.0)
    V_eq = np.where(live[None, :], V_H_w / col_sc[None, :], 0.0)

    perms: list[np.ndarray] | None = None
    if col_parities is None:
        sectors: list[tuple[int, np.ndarray]] = [(-1, np.arange(n_tgt_H))]
    else:
        if len(col_parities) != n_tgt_H or n_q != q**dim:
            raise ValueError("col_parities does not match V_H or the q^d grid")
        perms = _grid_reflection_perms(q, dim)
        par_arr = np.asarray(col_parities, dtype=np.int64)
        sectors = [
            (int(p), np.flatnonzero(par_arr == p)) for p in np.unique(par_arr)
        ]
        # The sector construction is only valid for columns of pure parity.
        sign = np.ones((len(perms), n_tgt_H))
        for ax in range(len(perms)):
            sign[ax] = np.where((par_arr >> ax) & 1, -1.0, 1.0)
        for ax, perm in enumerate(perms):
            mism = np.max(np.abs(V_eq[perm, :] - sign[ax][None, :] * V_eq))
            if mism > 1e-12:
                raise ValueError(
                    f"Basis H_{deg_H} columns do not have the stated parities "
                    f"on the {q}^{dim} grid (mismatch {mism:.2e})"
                )

    svds = [(p, cols, *np.linalg.svd(V_eq[:, cols], full_matrices=False))
            for p, cols in sectors if cols.size]
    s_max = max(float(s_h[0]) for _, _, _, s_h, _ in svds)
    P_H = np.zeros((n_tgt_H, n_q), dtype=np.result_type(V_eq.dtype, np.float64))
    rank = 0
    for p, cols, U_h, s_h, Vh_h in svds:
        r_s = int(np.sum(s_h > _PROJECTOR_RANK_RTOL * s_max))
        rank += r_s
        rows = ((Vh_h[:r_s].conj().T / s_h[None, :r_s]) / col_sc[cols][:, None]) @ (
            U_h[:, :r_s].conj().T * sw[None, :]
        )
        if perms is not None:
            rows = _restrict_rows_to_parity(rows, p, perms)
        P_H[cols] = rows

    err_eq = np.inf
    if rank == n_tgt_H:
        err_eq = np.max(
            np.abs((col_sc[:, None] * (P_H @ V_H - np.eye(n_tgt_H))) / col_sc[None, :])
        )
    if not err_eq < 1e-11:
        # Rank-deficient or ill-conditioned: only V_H P_H is ever used, so check
        # that the nodal projection reproduces the range, column by column
        # relative to each column's size; directions near the rank tolerance
        # leave residuals of about that relative size.
        err_eq = np.max(
            np.abs((V_H @ (P_H @ V_H) - V_H) * sw[:, None]) / col_sc[None, :]
        )
        if not err_eq < 1e-8:
            raise RuntimeError(f"P_H equilibrated residual too large: {err_eq:.2e}")
    return np.ascontiguousarray(P_H)


def _mask_cross_parity(
    mat: np.ndarray, row_parities: list[int], col_parities: list[int]
) -> np.ndarray:
    """Zero the entries of *mat* whose row and column parities differ.

    For a parity block-diagonal ``P_H`` these entries are exactly zero in exact
    arithmetic; in floating point a product ``P_H @ M`` leaves rounding of
    the size of ``P_H``'s entries there, which would break the exact parity of
    ``V_H (P_H @ M)``.
    """
    rp = np.asarray(row_parities, dtype=np.int64)
    cp = np.asarray(col_parities, dtype=np.int64)
    return np.where(rp[:, None] == cp[None, :], mat, 0)


def _eval_conforming_taylor_basis_numpy(
    loc_exp: Any,
    out_knl: Any,
    pts_scaled: np.ndarray,
    rscale: float,
    *,
    kernel_extra_kwargs: dict[str, Any] | None = None,
    col_indices: list[int] | None = None,
    out_dtype: np.dtype[Any] | None = None,
) -> np.ndarray | None:
    """Evaluate a Sumpy ``LinearPDEConformingVolumeTaylorLocalExpansion`` directly in NumPy.

    Avoids multi-minute SymPy/Loopy codegen of ``E2PFromSingleBox`` at high 3D
    harmonic degrees (``deg_H >= 20``) while matching it to machine precision
    (``< 1e-15``) for undifferentiated scalar base kernels. Returns ``None``
    when the expansion or target kernel requires the general ``E2P`` fallback.
    """
    import sumpy.expansion.local as sel
    import sumpy.symbolic as sym

    if not isinstance(loc_exp, sel.LinearPDEConformingVolumeTaylorLocalExpansion):
        return None
    if out_knl != out_knl.get_base_kernel():
        return None

    dim = int(out_knl.dim)
    if pts_scaled.shape[0] != dim:
        return None

    kkw = kernel_extra_kwargs or {}
    bvec = sym.make_sym_vector("b", dim)
    post = out_knl.postprocess_at_target(sym.Integer(1), bvec)
    bvec_syms = set(bvec)
    if getattr(post, "free_symbols", set()) & bvec_syms:
        return None

    is_cplx = bool(out_knl.is_complex_valued) or any(
        isinstance(v, complex) for v in kkw.values()
    )
    if out_dtype is not None and np.dtype(out_dtype).kind == "c":
        is_cplx = True
    work_dt = np.complex128 if is_cplx else np.float64
    subs: dict[Any, Any] = {}
    for k, v in kkw.items():
        k_str = str(k)
        subs[sym.Symbol(k_str)] = v
        subs[sym.Symbol(f"_spatial_constant_{k_str}")] = v

    def _eval_scalar(expr: Any) -> float | complex:
        if subs and hasattr(expr, "subs"):
            expr = expr.subs(subs)
        if hasattr(expr, "evalf"):
            expr = expr.evalf()
        return complex(expr) if is_cplx else float(expr)

    try:
        scale_val = _eval_scalar(post * out_knl.get_global_scaling_const())
    except (TypeError, ValueError, RuntimeError):
        return None

    rs = float(rscale) if getattr(loc_exp, "use_rscale", True) else 1.0
    wr = loc_exp.expansion_terms_wrangler
    proj = wr.get_projection_matrix(sym.sympify(rs))
    full_ids = list(wr.get_full_coefficient_identifiers())
    n_full, n_stored = proj.shape

    proj_mat = np.zeros((n_full, n_stored), dtype=work_dt)
    try:
        for row_idx in range(n_full):
            for col_idx, coeff in proj.from_input_coeffs_by_row[row_idx]:
                proj_mat[row_idx, col_idx] += _eval_scalar(coeff)
            for prev_row, coeff in proj.from_output_coeffs_by_row[row_idx]:
                proj_mat[row_idx, :] += _eval_scalar(coeff) * proj_mat[prev_row, :]
    except (TypeError, ValueError, RuntimeError):
        return None

    if col_indices is not None:
        proj_mat = np.ascontiguousarray(proj_mat[:, col_indices])

    pts_rs = pts_scaled / rs
    max_d = int(loc_exp.order)
    pows = [
        [pts_rs[ax] ** k / math.factorial(k) for k in range(max_d + 1)]
        for ax in range(dim)
    ]
    n_q = int(pts_scaled.shape[1])
    monomials = np.empty((n_q, n_full), dtype=np.float64)
    for j, mi in enumerate(full_ids):
        col = pows[0][mi[0]]
        for ax in range(1, dim):
            col = col * pows[ax][mi[ax]]
        monomials[:, j] = col

    res = scale_val * (monomials @ proj_mat)
    return np.ascontiguousarray(res, dtype=work_dt)


def _node_projection_lebesgue(V_H: np.ndarray, P_H: np.ndarray) -> float:
    """Return the max-norm Lebesgue constant of the nodal projection ``V_H P_H``.

    For any nodal field :math:`r`,
    :math:`\\|(I - V_H P_H) r\\|_\\infty \\le (1 + \\Lambda)
    \\min_{h \\in \\mathcal{H}_p} \\|r - h\\|_\\infty` at the nodes, so
    :math:`\\Lambda` bounds how much the compression can amplify the part of
    the assembled remainder that :math:`\\mathcal{H}_p` cannot represent.
    """
    return float(np.max(np.sum(np.abs(V_H @ P_H), axis=1)))


def _build_particular_solver_derivatives(
    dim: int,
    modes_src: list[tuple[int, ...]],
    pts_unit: np.ndarray,
    *,
    sigma_hat: float | complex = 0.0,
    deriv_alphas: list[tuple[int, ...]] | None = None,
    max_neumann_terms: int = 24,
    pde_kind: str = "laplace",
    tensor_comps: tuple[int, ...] = (),
    mu: float | complex | None = None,
    nu: float | complex | None = None,
) -> dict[tuple[int, ...], np.ndarray]:
    """Build exact :math:`O_h`-symmetric particular-solution matrices
    ``S_up[alpha] (n_q, n_src)`` evaluating :math:`\\partial_{\\hat{x}}^{\\alpha} \\hat{u}_p`
    at *pts_unit* in :math:`[-1/2, 1/2]^d` for every Chebyshev source mode
    :math:`T_m(2\\hat{x})` in *modes_src*.

    Supports:
    - Second-order scalar PDEs (``laplace``, ``helmholtz``, ``yukawa``):
      :math:`\\hat{u}_p = S_{\\text{neu}}(\\hat{\\sigma}) f` solving
      :math:`(-\\Delta_{\\text{unit}} + \\hat{\\sigma}) \\hat{u}_p = f`.
    - ``biharmonic``: :math:`\\hat{u}_p = S_{\\text{lap}}^2 f` solving
      :math:`\\Delta^2 \\hat{u}_p = f`.
    - ``stokeslet`` ``(i, j)``:
      :math:`\\hat{u}_{p,ij} = -\\mu^{-1}(\\delta_{ij} S_{\\text{lap}} + \\partial_i\\partial_j S_{\\text{lap}}^2) f`.
    - ``elasticity`` ``(i, j)``:
      :math:`\\hat{u}_{p,ij} = -\\mu^{-1}\\delta_{ij} S_{\\text{lap}} f - [2\\mu(1-\\nu)]^{-1}\\partial_i\\partial_j S_{\\text{lap}}^2 f`.
    - ``stresslet`` ``(i, j, k)``:
      :math:`\\hat{u}_{p,ijk} = -(\\delta_{ij}\\partial_k + \\delta_{ik}\\partial_j + \\delta_{jk}\\partial_i) S_{\\text{lap}} f - 2\\partial_i\\partial_j\\partial_k S_{\\text{lap}}^2 f`.
    - ``brinkmanlet`` ``(i, j)``:
      :math:`\\hat{u}_{p,ij} = -\\mu^{-1}(\\delta_{ij} S_{\\text{neu}}(\\hat{\\sigma}) + \\partial_i\\partial_j S_{\\text{lap}} S_{\\text{neu}}(\\hat{\\sigma})) f`.
    """
    if deriv_alphas is None:
        deriv_alphas = [(0,) * dim]
    unique_alphas = list(dict.fromkeys(deriv_alphas))
    n_src = len(modes_src)
    n_q = pts_unit.shape[1]
    is_complex = any(
        isinstance(v, complex) and v.imag != 0.0 for v in (sigma_hat, mu, nu)
    )
    work_dtype = np.complex128 if is_complex else np.float64

    max_1d = max(max(m) for m in modes_src)
    cheb_to_mon_1d = np.zeros((max_1d + 1, max_1d + 1), dtype=np.float64)
    for k in range(max_1d + 1):
        c_k = np.zeros(k + 1)
        c_k[k] = 1.0
        poly = np.polynomial.chebyshev.cheb2poly(c_k)
        cheb_to_mon_1d[: len(poly), k] = poly

    layer_cache: dict[int, list[tuple[int, ...]]] = {}
    layer_idx_cache: dict[int, dict[tuple[int, ...], int]] = {}

    def get_layer(deg: int) -> list[tuple[int, ...]]:
        lay = layer_cache.get(deg)
        if lay is None:
            lay = _homogeneous_monomial_layer(dim, deg)
            layer_cache[deg] = lay
            layer_idx_cache[deg] = {e: i for i, e in enumerate(lay)}
        return lay

    f_by_deg: dict[int, np.ndarray] = {}
    for col, m in enumerate(modes_src):
        if dim == 2:
            p0, p1 = cheb_to_mon_1d[:, m[0]], cheb_to_mon_1d[:, m[1]]
            for a0 in np.flatnonzero(p0):
                for a1 in np.flatnonzero(p1):
                    d = int(a0 + a1)
                    lay = get_layer(d)
                    blk = f_by_deg.get(d)
                    if blk is None:
                        blk = np.zeros((len(lay), n_src), dtype=work_dtype)
                        f_by_deg[d] = blk
                    blk[layer_idx_cache[d][(int(a0), int(a1))], col] += p0[a0] * p1[a1]
        else:
            p0 = cheb_to_mon_1d[:, m[0]]
            p1 = cheb_to_mon_1d[:, m[1]]
            p2 = cheb_to_mon_1d[:, m[2]]
            for a0 in np.flatnonzero(p0):
                for a1 in np.flatnonzero(p1):
                    for a2 in np.flatnonzero(p2):
                        d = int(a0 + a1 + a2)
                        lay = get_layer(d)
                        blk = f_by_deg.get(d)
                        if blk is None:
                            blk = np.zeros((len(lay), n_src), dtype=work_dtype)
                            f_by_deg[d] = blk
                        blk[layer_idx_cache[d][(int(a0), int(a1), int(a2))], col] += (
                            p0[a0] * p1[a1] * p2[a2]
                        )

    n_par = 1 << dim
    s_block_cache: dict[int, list[tuple[np.ndarray, np.ndarray, np.ndarray]]] = {}

    def apply_s_lap(deg: int, C: np.ndarray) -> np.ndarray:
        lay_u = get_layer(deg + 2)
        sectors = s_block_cache.get(deg)
        if sectors is None:
            lay_f = get_layer(deg)
            idx_f = layer_idx_cache[deg]
            f_par = np.array([_mode_parity(e) for e in lay_f], dtype=np.int32)
            u_par = np.array([_mode_parity(e) for e in lay_u], dtype=np.int32)
            sectors = []
            for p in range(n_par):
                r_idx = np.flatnonzero(f_par == p)
                c_idx = np.flatnonzero(u_par == p)
                if r_idx.size == 0:
                    continue
                r_map = {int(r): i for i, r in enumerate(r_idx)}
                L_p = np.zeros((r_idx.size, c_idx.size), dtype=np.float64)
                for j_loc, j_glob in enumerate(c_idx.tolist()):
                    alpha = lay_u[j_glob]
                    for ax in range(dim):
                        a = alpha[ax]
                        if a >= 2:
                            beta = list(alpha)
                            beta[ax] = a - 2
                            i_glob = idx_f[tuple(beta)]
                            L_p[r_map[i_glob], j_loc] += -4.0 * a * (a - 1)
                S_p = np.linalg.pinv(L_p, rcond=1e-14)
                sectors.append((r_idx, c_idx, S_p))
            s_block_cache[deg] = sectors

        out = np.zeros((len(lay_u), C.shape[1]), dtype=C.dtype)
        for r_idx, c_idx, S_p in sectors:
            out[c_idx, :] = S_p @ C[r_idx, :]
        return out

    u1_by_deg: dict[int, np.ndarray] = {}
    use_neumann = sigma_hat != 0.0 and pde_kind in (
        "laplace",
        "helmholtz",
        "yukawa",
        "brinkmanlet",
    )
    n_terms = max_neumann_terms if use_neumann else 1
    cur = f_by_deg
    last_max = 0.0
    for j in range(n_terms):
        nxt: dict[int, np.ndarray] = {}
        max_nrm = 0.0
        for d, C in cur.items():
            U = apply_s_lap(d, C)
            if j > 0:
                U = (-sigma_hat) * U
            nrm = float(np.max(np.abs(U))) if U.size else 0.0
            if nrm > max_nrm:
                max_nrm = nrm
            d_u = d + 2
            nxt[d_u] = U if d_u not in nxt else (nxt[d_u] + U)
            u1_by_deg[d_u] = U.copy() if d_u not in u1_by_deg else (u1_by_deg[d_u] + U)
        cur = nxt
        last_max = max_nrm
        if use_neumann and max_nrm < 1e-16:
            break

    if use_neumann and last_max > 1e-10:
        raise RuntimeError(
            f"Neumann particular solver did not converge for sigma_hat={sigma_hat!r} "
            f"(tail={last_max:.2e}); box size exceeds supported wave-resolution limit."
        )

    needs_u2 = pde_kind in (
        "biharmonic",
        "stokeslet",
        "elasticity",
        "stresslet",
        "brinkmanlet",
    )
    u2_by_deg: dict[int, np.ndarray] = {}
    if needs_u2:
        for d, C in u1_by_deg.items():
            U2 = apply_s_lap(d, C)
            d_u2 = d + 2
            u2_by_deg[d_u2] = U2 if d_u2 not in u2_by_deg else (u2_by_deg[d_u2] + U2)

    t = 2.0 * pts_unit
    max_u_deg = max(
        max(u1_by_deg.keys(), default=0),
        max(u2_by_deg.keys(), default=0),
    )
    pows = [np.vstack([t[ax] ** k for k in range(max_u_deg + 1)]) for ax in range(dim)]

    def _eval_monomial_deriv(
        u_dict: dict[int, np.ndarray], d_alpha: tuple[int, ...]
    ) -> np.ndarray:
        d_ord = sum(d_alpha)
        mat = np.zeros((n_q, n_src), dtype=work_dtype)
        for d, C in u_dict.items():
            if d < d_ord:
                continue
            lay = get_layer(d)
            keep_rows: list[int] = []
            vals_list: list[np.ndarray] = []
            for r, e in enumerate(lay):
                if any(e[ax] < d_alpha[ax] for ax in range(dim)):
                    continue
                fac = 1.0
                for ax in range(dim):
                    for m_idx in range(d_alpha[ax]):
                        fac *= 2.0 * (e[ax] - m_idx)
                v = np.full(n_q, fac, dtype=np.float64)
                for ax in range(dim):
                    rem = e[ax] - d_alpha[ax]
                    if rem > 0:
                        v *= pows[ax][rem]
                keep_rows.append(r)
                vals_list.append(v)
            if keep_rows:
                V_d = np.column_stack(vals_list)
                mat += V_d @ C[keep_rows, :]
        return mat

    results: dict[tuple[int, ...], np.ndarray] = {}
    for d_alpha in unique_alphas:
        if pde_kind in ("laplace", "helmholtz", "yukawa"):
            mat = _eval_monomial_deriv(u1_by_deg, d_alpha)
        elif pde_kind == "biharmonic":
            mat = _eval_monomial_deriv(u2_by_deg, d_alpha)
        elif pde_kind in ("stokeslet", "brinkmanlet"):
            assert mu is not None and len(tensor_comps) == 2
            ic, jc = tensor_comps
            mat = _eval_monomial_deriv(u2_by_deg, _add_deriv_axes(d_alpha, ic, jc))
            if ic == jc:
                mat = mat + _eval_monomial_deriv(u1_by_deg, d_alpha)
            mat = (-1.0 / mu) * mat
        elif pde_kind == "elasticity":
            assert mu is not None and nu is not None and len(tensor_comps) == 2
            ic, jc = tensor_comps
            mat = (-1.0 / (2.0 * mu * (1.0 - nu))) * _eval_monomial_deriv(
                u2_by_deg, _add_deriv_axes(d_alpha, ic, jc)
            )
            if ic == jc:
                mat = mat + (-1.0 / mu) * _eval_monomial_deriv(u1_by_deg, d_alpha)
        elif pde_kind == "stresslet":
            assert len(tensor_comps) == 3
            ic, jc, kc = tensor_comps
            mat = (-2.0) * _eval_monomial_deriv(
                u2_by_deg, _add_deriv_axes(d_alpha, ic, jc, kc)
            )
            if ic == jc:
                mat = mat - _eval_monomial_deriv(u1_by_deg, _add_deriv_axes(d_alpha, kc))
            if ic == kc:
                mat = mat - _eval_monomial_deriv(u1_by_deg, _add_deriv_axes(d_alpha, jc))
            if jc == kc:
                mat = mat - _eval_monomial_deriv(u1_by_deg, _add_deriv_axes(d_alpha, ic))
        else:
            raise ValueError(f"unsupported pde_kind={pde_kind!r}")
        results[d_alpha] = np.ascontiguousarray(mat)
    return results


def _build_exact_oh_symmetric_particular_solver_cheb(
    dim: int,
    modes_src: list[tuple[int, ...]],
    pts_unit: np.ndarray,
) -> np.ndarray:
    """Laplace wrapper returning ``S_up (n_q, n_src)`` for :math:`(-\\Delta_{\\text{unit}}) u_p = f_m`."""
    return _build_particular_solver_derivatives(
        dim, modes_src, pts_unit, sigma_hat=0.0, deriv_alphas=[(0,) * dim]
    )[(0,) * dim]


def _degree_priority_pivots(
    M_norm: np.ndarray, order: list[int], k: int, tau: float = 0.5
) -> list[int]:
    """Choose *k* pivot rows of *M_norm* by pivoted Gram--Schmidt with degree priority.

    At each step every candidate row in *order* is deflated against the pivots
    chosen so far; among the rows whose residual norm is at least *tau* times
    the largest, the first one in *order* (highest Chebyshev degree first) is
    taken. ``tau = 1`` is column-pivoted QR on ``M_norm.T``; ``tau -> 0`` is the
    greedy highest-degree choice, whose pivot blocks become ill-conditioned
    (``||P_act||`` of order ``1e8`` at ``q = 10`` and ``1e16`` at ``q = 14``).
    With ``tau = 1/2`` each pivot keeps at least half of the largest available
    residual, so the pivot block stays well conditioned (``||P_act||`` of 4
    at ``q = 10`` and 10 at ``q = 14``) while the muted set stays among the
    high modes.
    """
    if not order:
        return []
    cand = np.asarray(order, dtype=np.int64)
    R = np.array(M_norm[cand], dtype=np.result_type(M_norm.dtype, np.float64))
    taken = np.zeros(len(cand), dtype=bool)
    piv: list[int] = []
    for _ in range(k):
        nr = np.linalg.norm(R, axis=1)
        nr[taken] = -1.0
        mx = float(np.max(nr))
        if mx <= 1e-10:
            break
        j = int(np.flatnonzero(nr >= tau * mx)[0])
        taken[j] = True
        piv.append(int(cand[j]))
        v = R[j] / nr[j]
        for _rep in range(2):
            R -= np.outer(R @ v.conj(), v)
    return piv


def _strip_muted_bubbles_basis(
    dim: int,
    modes_src: list[tuple[int, ...]],
    pts_unit: np.ndarray,
    *,
    sigma_hat: float | complex = 0.0,
    deriv_alphas: list[tuple[int, ...]] | None = None,
    pde_kind: str = "laplace",
    tensor_comps: tuple[int, ...] = (),
    mu: float | complex | None = None,
    nu: float | complex | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[tuple[int, ...], np.ndarray]]:
    """Build exact parity-preserving oblique active/muted decomposition stripping
    interior vanishing bubbles that lie inside *modes_src*.

    - Second-order PDEs (``laplace``, ``helmholtz``, ``yukawa``):
      :math:`(-\\Delta + \\hat{\\sigma})(\\Phi^2 w)` (active for ``max_d >= 4``).
    - Fourth-order PDEs (``biharmonic``, ``stokeslet``, ``elasticity``,
      ``stresslet``, ``brinkmanlet``):
      :math:`(-\\Delta)(-\\Delta + \\hat{\\sigma})(\\Phi^4 w)` (active for
      ``max_d >= 8``).

    Returns ``(P_act, R_act, P_mut, U_mut_by_alpha)`` satisfying
    ``R_act @ P_act + M_mut @ P_mut == I``, where ``U_mut_by_alpha[alpha]``
    evaluates :math:`\\partial_{\\hat{x}}^{\\alpha} u_{\\text{mut}}` at *pts_unit*.
    """
    if deriv_alphas is None:
        deriv_alphas = [(0,) * dim]
    unique_alphas = list(dict.fromkeys(deriv_alphas))
    n_src = len(modes_src)
    n_q = pts_unit.shape[1]
    is_complex = any(
        isinstance(v, complex) and v.imag != 0.0 for v in (sigma_hat, mu, nu)
    )
    work_dtype = np.complex128 if is_complex else np.float64
    is_fourth_order = pde_kind in (
        "biharmonic",
        "stokeslet",
        "elasticity",
        "stresslet",
        "brinkmanlet",
    )
    min_deg = 8 if is_fourth_order else 4
    mode_to_col = {m: i for i, m in enumerate(modes_src)}
    max_d = max(max(m) for m in modes_src)
    if max_d < min_deg:
        eye = np.eye(n_src, dtype=work_dtype)
        return (
            eye,
            eye,
            np.zeros((0, n_src), dtype=work_dtype),
            {a: np.zeros((n_q, 0), dtype=work_dtype) for a in unique_alphas},
        )

    d1 = np.zeros((max_d + 1, max_d + 1), dtype=np.float64)
    for n in range(1, max_d + 1):
        for k in range(n - 1, -1, -2):
            d1[k, n] = 2.0 * n * (0.5 if k == 0 else 1.0)
    d2 = 4.0 * (d1 @ d1)
    d4 = d2 @ d2 if is_fourth_order else None

    phi_pow_poly = (
        np.array([1.0, 0.0, -4.0, 0.0, 6.0, 0.0, -4.0, 0.0, 1.0])
        if is_fourth_order
        else np.array([1.0, 0.0, -2.0, 0.0, 1.0])
    )
    max_w = max_d - min_deg
    bubble_poly_1d: list[np.ndarray] = []
    bubble_cheb_1d: list[np.ndarray] = []
    for k_w in range(max_w + 1):
        poly_w = np.zeros(k_w + 1)
        poly_w[k_w] = 1.0
        pw = np.polynomial.chebyshev.cheb2poly(poly_w)
        pb = np.polynomial.polynomial.polymul(pw, phi_pow_poly)
        bubble_poly_1d.append(pb)
        c = np.polynomial.chebyshev.poly2cheb(pb)
        out = np.zeros(max_d + 1)
        out[: len(c)] = c
        bubble_cheb_1d.append(out)

    extra_deriv_pad = (
        3
        if pde_kind == "stresslet"
        else (2 if pde_kind in ("stokeslet", "elasticity", "brinkmanlet") else 0)
    )
    max_da_1d = max((max(a) for a in unique_alphas), default=0) + extra_deriv_pad
    t = 2.0 * pts_unit
    bub_eval_1d: dict[tuple[int, int, int], np.ndarray] = {}
    for ax in range(dim):
        for k_w in range(max_w + 1):
            p_cur = bubble_poly_1d[k_w]
            for d_ord in range(max_da_1d + 1):
                bub_eval_1d[(ax, k_w, d_ord)] = (
                    2.0**d_ord
                ) * np.polynomial.polynomial.polyval(t[ax], p_cur)
                p_cur = np.polynomial.polynomial.polyder(p_cur)

    def _eval_bub_deriv(w_deg: tuple[int, ...], alpha: tuple[int, ...]) -> np.ndarray:
        u_val = np.ones(n_q, dtype=np.float64)
        for a in range(dim):
            u_val *= bub_eval_1d[(a, w_deg[a], alpha[a])]
        return u_val

    def _eval_bub_lap(w_deg: tuple[int, ...], alpha: tuple[int, ...]) -> np.ndarray:
        out_val = np.zeros(n_q, dtype=np.float64)
        for ax in range(dim):
            out_val += _eval_bub_deriv(w_deg, _add_deriv_axes(alpha, ax, ax))
        return out_val

    w_candidates: list[tuple[int, ...]] = []
    if dim == 2:
        for a0 in range(max_w + 1):
            for a1 in range(max_w + 1):
                w_candidates.append((a0, a1))
    else:
        for a0 in range(max_w + 1):
            for a1 in range(max_w + 1):
                for a2 in range(max_w + 1):
                    w_candidates.append((a0, a1, a2))

    n_par = 1 << dim
    mut_by_par: list[list[tuple[np.ndarray, dict[tuple[int, ...], np.ndarray]]]] = [
        [] for _ in range(n_par)
    ]

    def _add_tensor_term(
        vec: np.ndarray, vecs_ax: list[np.ndarray], scale: float | complex
    ) -> bool:
        nz = [np.flatnonzero(np.abs(v) > 1e-14) for v in vecs_ax]
        if dim == 2:
            for i0 in nz[0]:
                for i1 in nz[1]:
                    c_id = mode_to_col.get((int(i0), int(i1)))
                    if c_id is None:
                        return False
                    vec[c_id] += scale * vecs_ax[0][i0] * vecs_ax[1][i1]
        else:
            for i0 in nz[0]:
                for i1 in nz[1]:
                    for i2 in nz[2]:
                        c_id = mode_to_col.get((int(i0), int(i1), int(i2)))
                        if c_id is None:
                            return False
                        vec[c_id] += (
                            scale * vecs_ax[0][i0] * vecs_ax[1][i1] * vecs_ax[2][i2]
                        )
        return True

    for w_deg in w_candidates:
        b1 = [bubble_cheb_1d[k] for k in w_deg]
        db1 = [d2 @ v for v in b1]
        vec = np.zeros(n_src, dtype=work_dtype)
        valid = True
        if not is_fourth_order:
            for diff_ax in range(dim):
                vecs_ax = [db1[a] if a == diff_ax else b1[a] for a in range(dim)]
                if not _add_tensor_term(vec, vecs_ax, -1.0):
                    valid = False
                    break
            if valid and sigma_hat != 0.0:
                if not _add_tensor_term(vec, b1, sigma_hat):
                    valid = False
        else:
            assert d4 is not None
            d4b1 = [d4 @ v for v in b1]
            for ax in range(dim):
                vecs_ax = [d4b1[a] if a == ax else b1[a] for a in range(dim)]
                if not _add_tensor_term(vec, vecs_ax, 1.0):
                    valid = False
                    break
            if valid:
                for ax1 in range(dim):
                    for ax2 in range(ax1 + 1, dim):
                        vecs_ax = [
                            db1[a] if a in (ax1, ax2) else b1[a] for a in range(dim)
                        ]
                        if not _add_tensor_term(vec, vecs_ax, 2.0):
                            valid = False
                            break
                    if not valid:
                        break
            if valid and sigma_hat != 0.0:
                for diff_ax in range(dim):
                    vecs_ax = [db1[a] if a == diff_ax else b1[a] for a in range(dim)]
                    if not _add_tensor_term(vec, vecs_ax, -sigma_hat):
                        valid = False
                        break

        if valid and np.linalg.norm(vec) > 1e-12:
            u_map: dict[tuple[int, ...], np.ndarray] = {}
            for d_alpha in unique_alphas:
                if not is_fourth_order or pde_kind == "biharmonic":
                    u_val = _eval_bub_deriv(w_deg, d_alpha).astype(
                        work_dtype, copy=False
                    )
                elif pde_kind in ("stokeslet", "brinkmanlet"):
                    assert mu is not None and len(tensor_comps) == 2
                    ic, jc = tensor_comps
                    u_val = -_eval_bub_deriv(w_deg, _add_deriv_axes(d_alpha, ic, jc))
                    if ic == jc:
                        u_val = u_val + _eval_bub_lap(w_deg, d_alpha)
                    u_val = ((1.0 / mu) * u_val).astype(work_dtype, copy=False)
                elif pde_kind == "elasticity":
                    assert mu is not None and nu is not None and len(tensor_comps) == 2
                    ic, jc = tensor_comps
                    u_val = (-1.0 / (2.0 * mu * (1.0 - nu))) * _eval_bub_deriv(
                        w_deg, _add_deriv_axes(d_alpha, ic, jc)
                    )
                    if ic == jc:
                        u_val = u_val + (1.0 / mu) * _eval_bub_lap(w_deg, d_alpha)
                    u_val = u_val.astype(work_dtype, copy=False)
                elif pde_kind == "stresslet":
                    assert len(tensor_comps) == 3
                    ic, jc, kc = tensor_comps
                    u_val = (-2.0) * _eval_bub_deriv(
                        w_deg, _add_deriv_axes(d_alpha, ic, jc, kc)
                    )
                    if ic == jc:
                        u_val = u_val + _eval_bub_lap(
                            w_deg, _add_deriv_axes(d_alpha, kc)
                        )
                    if ic == kc:
                        u_val = u_val + _eval_bub_lap(
                            w_deg, _add_deriv_axes(d_alpha, jc)
                        )
                    if jc == kc:
                        u_val = u_val + _eval_bub_lap(
                            w_deg, _add_deriv_axes(d_alpha, ic)
                        )
                    u_val = u_val.astype(work_dtype, copy=False)
                else:
                    raise ValueError(f"unsupported pde_kind={pde_kind!r}")
                u_map[d_alpha] = u_val
            mut_by_par[_mode_parity(w_deg)].append((vec, u_map))

    if not any(mut_by_par):
        eye = np.eye(n_src, dtype=work_dtype)
        return (
            eye,
            eye,
            np.zeros((0, n_src), dtype=work_dtype),
            {a: np.zeros((n_q, 0), dtype=work_dtype) for a in unique_alphas},
        )

    mode_par = [_mode_parity(m) for m in modes_src]
    piv_global: list[int] = []
    act_global: list[int] = []
    M_mut_all: list[np.ndarray] = []
    U_mut_all: dict[tuple[int, ...], list[np.ndarray]] = {a: [] for a in unique_alphas}

    for p in range(n_par):
        p_idx = [i for i, mp in enumerate(mode_par) if mp == p]
        p_mut = mut_by_par[p]
        if not p_mut:
            act_global.extend(p_idx)
            continue
        M_sub = np.column_stack([v[p_idx] for v, _ in p_mut])
        k_p = M_sub.shape[1]
        sec_order = sorted(
            range(len(p_idx)),
            key=lambda r: (
                -sum(c * c for c in modes_src[p_idx[r]]),
                -sum(modes_src[p_idx[r]]),
                -max(modes_src[p_idx[r]]),
            ),
        )
        col_sc = np.maximum(np.linalg.norm(M_sub, axis=0), 1e-30)
        M_norm = M_sub / col_sc[None, :]
        piv_local = _degree_priority_pivots(
            M_norm,
            [r for r in sec_order if sum(modes_src[p_idx[r]]) >= min_deg],
            k_p,
        )
        if len(piv_local) != k_p:
            raise RuntimeError(
                f"Failed to locate {k_p} linearly independent muted-bubble pivots"
            )
        piv_set = set(piv_local)
        for r in piv_local:
            piv_global.append(p_idx[r])
        for r in range(len(p_idx)):
            if r not in piv_set:
                act_global.append(p_idx[r])
        for v, u_map in p_mut:
            M_mut_all.append(v)
            for a in unique_alphas:
                U_mut_all[a].append(u_map[a])

    act_global.sort()
    n_act = len(act_global)
    n_mut = len(piv_global)
    M_mut = np.column_stack(M_mut_all)
    U_mut_by_alpha = {
        a: np.ascontiguousarray(np.column_stack(U_mut_all[a]), dtype=work_dtype)
        for a in unique_alphas
    }

    B = np.linalg.inv(M_mut[piv_global, :])
    P_mut = np.zeros((n_mut, n_src), dtype=work_dtype)
    P_mut[:, piv_global] = B

    R_act = np.zeros((n_src, n_act), dtype=work_dtype)
    R_act[act_global, np.arange(n_act)] = 1.0

    P_act = np.zeros((n_act, n_src), dtype=work_dtype)
    P_act[np.arange(n_act), act_global] = 1.0
    P_act[:, piv_global] = -(M_mut[act_global, :] @ B)

    # Absolute checks on purpose: a well-conditioned split meets them by orders
    # of magnitude (identity residual below 1e-12 up to q = 14), while badly
    # conditioned pivots (||P_act|| of 1e8 and more) are what they must catch.
    resid = float(np.max(np.abs(R_act @ P_act + M_mut @ P_mut - np.eye(n_src))))
    if resid >= 1e-10:
        raise RuntimeError(
            f"Oblique muted-bubble projector identity check failed (residual {resid:.2e})"
        )
    p_act_norm = float(np.max(np.sum(np.abs(P_act), axis=1)))
    if p_act_norm > _MAX_P_ACT_NORM:
        raise RuntimeError(
            "Oblique muted-bubble projector is ill-conditioned "
            f"(||P_act||_inf = {p_act_norm:.2e} > {_MAX_P_ACT_NORM:g})"
        )
    return (
        np.ascontiguousarray(P_act),
        np.ascontiguousarray(R_act),
        np.ascontiguousarray(P_mut),
        U_mut_by_alpha,
    )


@dataclass(frozen=True)
class _OctantButterflyMeta:
    """Lookup tables mapping positive-octant parity values to all ``q^d`` GL nodes."""

    n_par: int
    n_oct: int
    n_q: int
    oct_flat_idx: np.ndarray
    node_oct_idx_host: np.ndarray
    node_par_signs_host: np.ndarray
    node_oct_idx_dev: cla.Array
    node_par_signs_dev: cla.Array


def _build_octant_butterfly_meta(
    queue: cl.CommandQueue, dim: int, q: int, dtype: np.dtype
) -> _OctantButterflyMeta:
    """Build exact even/odd octant folding metadata for both even and odd *q*."""
    q_h = (q + 1) // 2
    offset = q - q_h
    n_par = 1 << dim
    n_oct = q_h**dim
    n_q = q**dim

    oct_ranges = [np.arange(offset, q, dtype=np.int64)] * dim
    oct_grids = np.meshgrid(*oct_ranges, indexing="ij")
    strides = [q ** (dim - 1 - a) for a in range(dim)]
    oct_flat = np.zeros(n_oct, dtype=np.int64)
    for a in range(dim):
        oct_flat += oct_grids[a].ravel() * strides[a]

    oct_strides = [q_h ** (dim - 1 - a) for a in range(dim)]
    full_grids = np.meshgrid(*([np.arange(q, dtype=np.int64)] * dim), indexing="ij")
    node_oct = np.zeros(n_q, dtype=np.int32)
    node_smask = np.zeros(n_q, dtype=np.int32)
    for a in range(dim):
        ia = full_grids[a].ravel()
        mirrored = np.maximum(ia, q - 1 - ia) - offset
        node_oct += (mirrored * oct_strides[a]).astype(np.int32)
        node_smask |= np.where(ia < offset, 1 << a, 0).astype(np.int32)

    par_signs_f64 = np.empty((n_q, n_par), dtype=np.float64)
    for p in range(n_par):
        bits = node_smask & p
        pop = (bits & 1) + ((bits >> 1) & 1) + ((bits >> 2) & 1)
        par_signs_f64[:, p] = np.where((pop & 1) == 0, 1.0, -1.0)

    node_oct_c = np.ascontiguousarray(node_oct, dtype=np.int32)
    par_signs_dev = cla.to_device(
        queue, np.ascontiguousarray(par_signs_f64, dtype=dtype)
    )
    return _OctantButterflyMeta(
        n_par=n_par,
        n_oct=n_oct,
        n_q=n_q,
        oct_flat_idx=oct_flat,
        node_oct_idx_host=node_oct_c,
        node_par_signs_host=par_signs_f64,
        node_oct_idx_dev=cla.to_device(queue, node_oct_c),
        node_par_signs_dev=par_signs_dev,
    )


def _fold_modal_to_octant_matrix(
    mat_full: np.ndarray,
    col_parities: list[int],
    oct_meta: _OctantButterflyMeta,
    *,
    verify_tol: float = 1e-11,
) -> np.ndarray:
    """Pack a real or complex modal-to-nodal matrix ``(n_q, n_in)`` with column
    parities into a ``2^d``-way parity-separated positive-octant matrix
    ``(n_par * n_oct, n_in)``.
    """
    n_q, n_in = mat_full.shape
    n_par, n_oct = oct_meta.n_par, oct_meta.n_oct
    if n_q != oct_meta.n_q or len(col_parities) != n_in:
        raise ValueError(
            "Matrix shape does not match octant metadata or column parities"
        )

    work_dtype = np.complex128 if np.iscomplexobj(mat_full) else np.float64
    M_oct = np.zeros((n_par * n_oct, n_in), dtype=work_dtype)
    oct_rows = mat_full[oct_meta.oct_flat_idx, :]
    for p in range(n_par):
        cols_p = [j for j, cp in enumerate(col_parities) if cp == p]
        if cols_p:
            M_oct[p * n_oct : (p + 1) * n_oct, cols_p] = oct_rows[:, cols_p]

    node_oct = oct_meta.node_oct_idx_host
    par_signs = oct_meta.node_par_signs_host
    recon = np.zeros_like(mat_full, dtype=work_dtype)
    for p in range(n_par):
        recon += par_signs[:, p : p + 1] * M_oct[p * n_oct + node_oct, :]
    scale = max(float(np.max(np.abs(mat_full))) if mat_full.size else 1.0, 1.0)
    err = float(np.max(np.abs(recon - mat_full))) / scale if mat_full.size else 0.0
    if err > verify_tol:
        raise RuntimeError(
            f"Modal-to-nodal matrix violated expected 2^d parity symmetry (rel err={err:.2e})"
        )
    return M_oct


def _fold_general_to_octant_matrix(
    mat_full: np.ndarray,
    oct_meta: _OctantButterflyMeta,
    *,
    verify_tol: float = 1e-11,
) -> np.ndarray:
    """Fold an arbitrary ``(n_q, n_in)`` nodal matrix into positive-octant
    parity sectors ``(n_par * n_oct, n_in)`` via the exact :math:`2^d`
    Walsh--Hadamard reflection transform.

    Unlike :func:`_fold_modal_to_octant_matrix`, this helper makes no
    assumption that each input column belongs to a single Cartesian parity
    sector, so it handles complex spherical/cylindrical FMMLib expansions
    (such as :math:`(x + iy)^n` or :math:`r^n Y_n^m`) identically.
    """
    n_q, n_in = mat_full.shape
    n_par, n_oct = oct_meta.n_par, oct_meta.n_oct
    if n_q != oct_meta.n_q:
        raise ValueError("Matrix row count does not match octant metadata")

    work_dtype = np.complex128 if np.iscomplexobj(mat_full) else np.float64
    m_oct = np.zeros((n_par * n_oct, n_in), dtype=work_dtype)
    node_oct = oct_meta.node_oct_idx_host
    par_signs = oct_meta.node_par_signs_host
    dim = int(round(math.log2(n_par)))

    for oi in range(n_oct):
        orbit_nodes = np.flatnonzero(node_oct == oi)
        orbit_size = int(orbit_nodes.size)
        if orbit_size == 0:
            continue
        active_mask = 0
        for ax in range(dim):
            if np.any(par_signs[orbit_nodes, 1 << ax] < 0):
                active_mask |= 1 << ax
        inv_size = 1.0 / float(orbit_size)
        for p in range(n_par):
            if (p & ~active_mask) != 0:
                continue
            m_oct[p * n_oct + oi, :] = inv_size * (
                par_signs[orbit_nodes, p] @ mat_full[orbit_nodes, :]
            )

    recon = np.zeros_like(mat_full, dtype=work_dtype)
    for p in range(n_par):
        recon += par_signs[:, p : p + 1] * m_oct[p * n_oct + node_oct, :]
    scale = max(float(np.max(np.abs(mat_full))) if mat_full.size else 1.0, 1.0)
    err = float(np.max(np.abs(recon - mat_full))) / scale if mat_full.size else 0.0
    if err > verify_tol:
        raise RuntimeError(
            f"General octant parity decomposition failed verification (rel err={err:.2e})"
        )
    return m_oct


def _fmmlib_expansion_degrees(dim: int, eqn_letter: str, nterms: int) -> np.ndarray:
    """Return per-flattened-coefficient harmonic degree array for Laplace FMMLib."""
    if dim == 2 and eqn_letter == "l":
        return np.arange(nterms + 1, dtype=np.int32)
    if dim == 3 and eqn_letter == "l":
        # Boxtree stores 3D expansions transposed as (2*nterms+1, nterms+1)
        # where axis 1 is harmonic degree n in [0, nterms].
        return np.broadcast_to(
            np.arange(nterms + 1, dtype=np.int32)[None, :],
            (2 * nterms + 1, nterms + 1),
        ).ravel()
    raise ValueError(
        f"Degree scaling only defined for Laplace, got ({dim}, {eqn_letter!r})"
    )


@dataclass(frozen=True)
class _ParitySparseMatrixDev:
    """Compact CSR representation of a structurally sparse parity-blocked matrix.

    When *n_par_blocks* is known (e.g. octant-folded ``V_H_oct``, ``S_up_oct``,
    and ``tail_oct`` matrices whose rows partition into ``n_par_blocks``
    contiguous sectors of ``n_block_rows`` rows each), optional transposed
    block-dense arrays ``block_mat_t_dev (n_par_blocks, k_max, n_block_rows)``
    and ``block_col_idx_dev (n_par_blocks, k_max)`` are also populated for
    coalesced register-tiled GPU block-GEMM execution.
    """

    n_out: int
    n_in: int
    n_nnz: int
    mat_vals_dev: cla.Array
    row_starts_dev: cla.Array
    col_idx_dev: cla.Array
    n_par_blocks: int = 0
    n_block_rows: int = 0
    block_mat_t_dev: cla.Array | None = None
    block_col_idx_dev: cla.Array | None = None


def _sparsify_projected_matrix(
    d_mat: np.ndarray,
    v_basis: np.ndarray,
    w_quad: np.ndarray,
    *,
    tol: float = 1e-13,
) -> np.ndarray:
    """Zero entries of *d_mat* whose equilibrated nodal contribution is below *tol*.

    For a modal projection :math:`D = P_H V_{\\text{loc}}` onto a Taylor basis
    :math:`V_H` whose column norms span many orders of magnitude (e.g.
    :math:`1/k!`), raw column-max thresholding of :math:`D` can drop genuine
    low-degree entries due to amplified roundoff noise in high-degree rows.
    Weighting row :math:`r` by :math:`\\|\\sqrt{w}\\,V_H[:, r]\\|_2` measures
    the actual nodal :math:`L^2_w` contribution of each entry before pruning.
    """
    if d_mat.size == 0 or tol <= 0.0:
        return np.ascontiguousarray(d_mat)
    row_scales = np.linalg.norm(v_basis * np.sqrt(w_quad)[:, None], axis=0)
    d_eq = row_scales[:, None] * np.abs(d_mat)
    col_thresh = tol * np.max(d_eq, axis=0, keepdims=True)
    return np.ascontiguousarray(np.where(d_eq > col_thresh, d_mat, 0))


def _pack_parity_matrix(
    queue: cl.CommandQueue,
    mat: np.ndarray,
    *,
    tol: float = 1e-13,
    n_par_blocks: int | None = None,
) -> _ParitySparseMatrixDev:
    """Pack a real or complex parity-blocked matrix into device CSR.

    Uses per-column relative thresholding so high-degree Taylor columns whose
    entries scale as :math:`1/k!` are never erroneously dropped. Empty matrices
    produce exact zero-length value/column buffers with ``row_starts[-1] == 0``
    for count-free ragged CSR execution. When *n_par_blocks* divides ``n_out``
    with at least 4 rows per block, also packs transposed parity-sector dense
    blocks for coalesced GPU block-GEMM execution.
    """
    n_out, n_in = mat.shape
    if mat.size:
        col_thresh = tol * np.max(np.abs(mat), axis=0)
        nz_mask = (mat != 0) if tol == 0.0 else (np.abs(mat) > col_thresh[None, :])
    else:
        nz_mask = np.zeros((n_out, n_in), dtype=bool)
    vals: list[Any] = []
    cols: list[int] = []
    starts = np.empty(n_out + 1, dtype=np.int32)
    starts[0] = 0
    for r in range(n_out):
        nz = np.flatnonzero(nz_mask[r])
        for c in nz.tolist():
            vals.append(mat[r, c])
            cols.append(int(c))
        starts[r + 1] = len(vals)

    blk_par = 0
    blk_rows = 0
    block_mat_t_dev: cla.Array | None = None
    block_col_idx_dev: cla.Array | None = None
    if (
        n_par_blocks is not None
        and n_par_blocks > 0
        and n_out > 0
        and n_in > 0
        and n_out % n_par_blocks == 0
    ):
        r_per = n_out // n_par_blocks
        if r_per >= 4:
            sector_cols = [
                np.flatnonzero(
                    np.any(nz_mask[s * r_per : (s + 1) * r_per, :], axis=0)
                ).astype(np.int32)
                for s in range(n_par_blocks)
            ]
            k_max = max((int(c.size) for c in sector_cols), default=0)
            if k_max > 0:
                mat_t = np.zeros((n_par_blocks, k_max, r_per), dtype=mat.dtype)
                cidx = np.zeros((n_par_blocks, k_max), dtype=np.int32)
                for s, cols_s in enumerate(sector_cols):
                    n_c = int(cols_s.size)
                    if n_c > 0:
                        cidx[s, :n_c] = cols_s
                        blk_slice = mat[s * r_per : (s + 1) * r_per, cols_s]
                        mask_slice = nz_mask[s * r_per : (s + 1) * r_per, cols_s]
                        mat_t[s, :n_c, :] = np.where(mask_slice, blk_slice, 0).T
                blk_par = int(n_par_blocks)
                blk_rows = int(r_per)
                block_mat_t_dev = cla.to_device(queue, np.ascontiguousarray(mat_t))
                block_col_idx_dev = cla.to_device(queue, np.ascontiguousarray(cidx))

    return _ParitySparseMatrixDev(
        n_out=n_out,
        n_in=n_in,
        n_nnz=len(vals),
        mat_vals_dev=cla.to_device(queue, np.asarray(vals, dtype=mat.dtype)),
        row_starts_dev=cla.to_device(queue, starts),
        col_idx_dev=cla.to_device(queue, np.asarray(cols, dtype=np.int32)),
        n_par_blocks=blk_par,
        n_block_rows=blk_rows,
        block_mat_t_dev=block_mat_t_dev,
        block_col_idx_dev=block_col_idx_dev,
    )


__all__ = [
    "select_chebyshev_mode_indices",
]
