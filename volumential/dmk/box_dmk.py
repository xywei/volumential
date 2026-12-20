# SPDX-License-Identifier: MIT
"""Table-free Box-DMK volume potential evaluator for Laplace and Yukawa kernels.

Implements table-free Box-DMK (Dual-Space Multilevel Kernel-Splitting on
polynomial box representations) directly on Volumential's
:class:`boxtree.Tree` in 2D and 3D:

1. **Exact 1D polynomial-to-proxy smooth projection**:
   :class:`~volumential.dmk.solver.DMKBoxTreeSolver` with
   ``volume_projection=True`` projects each leaf box's degree-``(q - 1)``
   tensor-product Gauss-Legendre Lagrange interpolant analytically onto the
   Chebyshev proxy basis, so Stages 1--6 evaluate the smooth volume integral
   :math:`\\int_\\Omega W_{\\sigma}(\\mathbf{x} - \\mathbf{y}) f(\\mathbf{y})\\,d\\mathbf{y}`
   across both far-field and List 1 pairs with no smooth subtraction required.
2. **Separable Sum-of-Gaussians (SOG) List 1 evaluation**:
   Decomposes the local heat-kernel residual

   .. math::

       G_{\\mathrm{local}}(\\mathbf{r}; \\sigma)
       = \\frac{1}{(4\\pi)^{d/2}}
         \\int_0^{\\sigma^2/2} t^{-d/2} e^{-\\lambda^2 t}
         e^{-\\|\\mathbf{r}\\|^2 / (4t)}\\,dt

   at :math:`t_{\\min} = \\frac{1}{2} \\delta_{\\min}^2` into a compact sum of
   :math:`M` separable Gaussians on :math:`[t_{\\min}, \\sigma^2 / 2]` whose 1D
   :math:`q \\times q` box-integral matrices are precomputed in milliseconds
   (zero :math:`q^d \\times q^d` Duffy table construction) and applied via
   portable ``loopty 0.8`` sweeps
   (:func:`~volumential.dmk.ops.box_dmk_directional_sog` on uniform
   leaf grids, :func:`~volumential.dmk.ops.box_dmk_csr_sog` on 2:1
   graded adaptive trees).
3. **Precomputed heat-semigroup asymptotic tail correction**:
   Because :math:`\\delta_{\\min}` is strictly smaller than the distance from
   the outermost Gauss-Legendre node to the box boundary, the short-time tail
   :math:`t \\in (0, t_{\\min}]` is supported strictly inside the self-box and
   evaluates analytically via

   .. math::

       \\int_{B_s} G_{\\mathrm{tail}}(\\mathbf{x}_i - \\mathbf{y})
       \\tilde{f}_{B_s}(\\mathbf{y})\\,d\\mathbf{y}
       = \\sum_{n=0}^{N} \\gamma_n(t_{\\min}, \\lambda)
         (\\Delta^n \\tilde{f}_{B_s})(\\mathbf{x}_i),

   applied on device via
   :func:`~volumential.dmk.ops.box_dmk_apply_laplacian_tail`.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.special import gammainc

import pyopencl as cl
import pyopencl.array as cla

from volumential._runtime.device import attach_event, to_host
from volumential._runtime.precision import (
    PrecisionMode,
    device_supports_fp16,
    per_box_unscale_device,
    resolve_precision,
)
from volumential._runtime.tensor_ops import (
    gather_leaf_particles,
    scatter_add_leaf_particles,
)
from volumential.dmk.kernels import (
    DMKKernel,
    LaplaceDMKKernel,
    YukawaDMKKernel,
)
from volumential.dmk.ops import (
    box_dmk_apply_laplacian_tail,
    box_dmk_csr_sog,
    box_dmk_directional_sog,
    box_dmk_sog_self,
    dmk_fill_contiguous_leaf_weights,
    split_neighbor_sentinels,
)
from volumential.dmk.solver import (
    DMKBoxTreeSolver,
    _build_list1_leaf_pairs,
    _resolve_plan_sigma,
)
from volumential.dmk.splitting import select_dmk_parameters
from volumential.mesh.lagrange import evaluate_lagrange_basis_1d_all


# Canonical 1D shift definitions:
#   0, 1, 2: same-level (b_t = b_s), center_diff / b_s in {-1, 0, +1}
#   3..6:    coarse target / fine source (b_t = 2*b_s), center_diff / b_s in {-1.5, -0.5, +0.5, +1.5}
#   7..10:   fine target / coarse source (b_t = 0.5*b_s), center_diff / b_s in {-0.75, -0.25, +0.25, +0.75}
_SAME_SHIFTS = (-1.0, 0.0, 1.0)
_COARSE_TGT_SHIFTS = (-1.5, -0.5, 0.5, 1.5)
_FINE_TGT_SHIFTS = (-0.75, -0.25, 0.25, 0.75)


@dataclass(frozen=True)
class SOGDecomposition:
    """Dimensionless Sum-of-Gaussians and tail-cutoff specification for Box-DMK.

    All length scales are normalized to the fine source/target box extent
    :math:`b = 1` (so physical times scale as :math:`t = b^2 \\hat{t}` and
    widths as :math:`\\delta = b \\hat{\\delta}`).
    """

    dim: int
    q_order: int
    sigma_over_b: float
    eps: float
    t_min_unit: float
    t_nodes_unit: np.ndarray  # (M,)
    deltas_unit: np.ndarray  # (M,)
    base_weights_unit: np.ndarray  # (M,) = (4*pi)^(-d/2) * ws * t_u^(1 - d/2)
    tail_order: int


def build_1d_second_derivative_matrix(q_order: int) -> np.ndarray:
    """Build exact 1D second-derivative matrix :math:`D_2` on ``[-0.5, 0.5]``.

    Acts on nodal values at the ``q_order`` Gauss-Legendre points on
    ``[-0.5, 0.5]`` and differentiates every polynomial of degree
    :math:`\\le q_{\\mathrm{order}} - 1` exactly.

    Parameters
    ----------
    q_order:
        Number of 1D Gauss-Legendre nodes per axis (``>= 1``).

    Returns
    -------
    np.ndarray
        Contiguous ``float64`` matrix of shape ``(q_order, q_order)``.
    """
    q = int(q_order)
    if q < 1:
        raise ValueError(f"q_order must be >= 1, got {q_order!r}")
    if q == 1:
        return np.zeros((1, 1), dtype=np.float64)

    xi_gl, _ = leggauss(q)
    nodes = 0.5 * xi_gl  # [-0.5, 0.5]
    diff = nodes[:, None] - nodes[None, :]
    np.fill_diagonal(diff, 1.0)
    bary_w = 1.0 / np.prod(diff, axis=1)
    d1 = (bary_w[None, :] / bary_w[:, None]) / diff
    np.fill_diagonal(d1, 0.0)
    np.fill_diagonal(d1, -np.sum(d1, axis=1))
    return np.ascontiguousarray(d1 @ d1, dtype=np.float64)


def _compute_tail_gammas(
    t_min_phys: float, lam: float, tail_order: int
) -> np.ndarray:
    """Compute heat-semigroup tail coefficients :math:`\\gamma_n(t_{\\min}, \\lambda)`."""
    out = np.empty(tail_order + 1, dtype=np.float64)
    if lam == 0.0:
        for n in range(tail_order + 1):
            out[n] = (t_min_phys ** (n + 1)) / math.factorial(n + 1)
        return out

    lam2 = lam * lam
    z = lam2 * t_min_phys
    if z >= 1e-3:
        # Exact regularized lower incomplete gamma identity:
        # (1 / n!) int_0^{t_min} t^n exp(-lam^2 t) dt = gammainc(n + 1, z) / lam^{2(n+1)}
        # resolves arbitrarily strongly screened Yukawa tails (large z) to full fp64.
        inv_lam2 = 1.0 / lam2
        scale = inv_lam2
        for n in range(tail_order + 1):
            out[n] = float(gammainc(n + 1, z)) * scale
            scale *= inv_lam2
        return out

    ux, uw = leggauss(24)
    u = 0.5 * (ux + 1.0)
    w = 0.5 * uw
    decay = np.exp(-z * u)
    for n in range(tail_order + 1):
        out[n] = (t_min_phys ** (n + 1) / math.factorial(n)) * float(
            np.sum(w * (u**n) * decay)
        )
    return out


def build_sog_decomposition(
    dim: int,
    q_order: int,
    sigma_over_b: float,
    eps: float,
    *,
    min_lam_b: float = 0.0,
    max_lam_b: float = 0.0,
) -> SOGDecomposition:
    """Build minimal dimensionless Sum-of-Gaussians + tail split for Box-DMK.

    Splits :math:`G_{\\mathrm{local}}(r; \\sigma)` at :math:`t_{\\min}` chosen
    so the Gaussian leakage across the leaf-box boundary from the outermost
    ``q_order``-point Gauss-Legendre node is below *eps*, then finds the
    smallest Gauss-Legendre quadrature order :math:`M` in :math:`s = \\ln t`
    achieving volume-weighted relative accuracy :math:`\\le 0.1 \\varepsilon`.

    Parameters
    ----------
    dim:
        Spatial dimension (2 or 3).
    q_order:
        1D Gauss-Legendre order per leaf box axis.
    sigma_over_b:
        Dimensionless DMK splitting width :math:`\\sigma_\\ell / b_\\ell`.
    eps:
        Target accuracy tolerance.
    min_lam_b:
        Minimum dimensionless Yukawa parameter :math:`\\lambda b_\\ell` across
        active leaf levels (``0.0`` for Laplace).
    max_lam_b:
        Maximum dimensionless Yukawa parameter :math:`\\lambda b_\\ell` across
        active leaf levels (``0.0`` for Laplace).

    Returns
    -------
    SOGDecomposition
        Precomputed dimensionless SOG quadrature and asymptotic tail order.
    """
    if dim not in (2, 3):
        raise ValueError(f"Box-DMK supports dim in (2, 3), got {dim!r}")
    q = int(q_order)
    if q < 1:
        raise ValueError(f"q_order must be >= 1, got {q_order!r}")
    sig_u = float(sigma_over_b)
    if not math.isfinite(sig_u) or sig_u <= 0.0:
        raise ValueError(f"sigma_over_b must be positive, got {sigma_over_b!r}")
    eps_val = float(eps)
    if not math.isfinite(eps_val) or eps_val <= 0.0 or eps_val >= 1.0:
        raise ValueError(f"eps must lie in (0, 1), got {eps!r}")

    xi_gl, _ = leggauss(q)
    d_bdy = 0.5 * (1.0 - float(np.max(np.abs(xi_gl))))
    beta_tail = math.sqrt(2.0 * math.log(10.0 / eps_val))
    delta_min_u = d_bdy / beta_tail
    t_max_u = 0.5 * sig_u * sig_u
    if min_lam_b > 0.0:
        t_cut_lam = math.log(100.0 / eps_val) / (min_lam_b * min_lam_b)
        t_max_u = min(t_max_u, t_cut_lam)
    t_min_u = min(0.5 * delta_min_u * delta_min_u, t_max_u)

    # Estimate tail_order needed on degree-(q - 1) polynomials using the exact
    # operator norm of D2 on [-0.5, 0.5].
    max_poly_tail = (dim * (q - 1)) // 2
    d2_norm = float(np.linalg.norm(build_1d_second_derivative_matrix(q), ord=np.inf))
    lap_norm = dim * d2_norm
    tail_order = 0
    if max_poly_tail >= 1 and lap_norm > 0.0:
        # Check relative size of (t_min^n / (n+1)!) * ||Delta||^n against eps
        term_ratio = 1.0
        for n in range(1, max_poly_tail + 1):
            term_ratio *= (t_min_u * lap_norm) / (n + 1)
            tail_order = n
            if term_ratio <= 0.05 * eps_val:
                break
        # Always include at least the leading O(t_min^2) Laplacian term when q >= 3
        if q >= 3:
            tail_order = max(tail_order, min(2, max_poly_tail))

    if t_max_u <= t_min_u * (1.0 + 1e-12):
        return SOGDecomposition(
            dim=dim,
            q_order=q,
            sigma_over_b=sig_u,
            eps=eps_val,
            t_min_unit=t_min_u,
            t_nodes_unit=np.empty(0, dtype=np.float64),
            deltas_unit=np.empty(0, dtype=np.float64),
            base_weights_unit=np.empty(0, dtype=np.float64),
            tail_order=tail_order,
        )

    s_min = math.log(t_min_u)
    s_max = math.log(t_max_u)
    pref = (4.0 * math.pi) ** (-0.5 * dim)

    # Probe radial error in volume-weighted L1 and pointwise r^dim norms across
    # both min_lam_b and max_lam_b to choose minimal M cleanly.
    r_test = np.concatenate([[0.0], np.geomspace(1e-4, math.sqrt(dim) * 1.5, 160)])
    r_vol_w = (
        (4.0 * math.pi * (r_test**2))
        if dim == 3
        else (2.0 * math.pi * r_test)
    )
    lam_probes = sorted({float(min_lam_b), float(max_lam_b)})

    def _eval_rule(m_cand: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        sx, sw = leggauss(m_cand)
        s = 0.5 * (s_max - s_min) * sx + 0.5 * (s_max + s_min)
        ws = 0.5 * (s_max - s_min) * sw
        t = np.exp(s)
        base_w = pref * ws * (t ** (1.0 - 0.5 * dim))
        return t, np.sqrt(2.0 * t), base_w

    t_ref, _, bw_ref = _eval_rule(128)
    gauss_ref = np.exp(-(r_test[None, :] ** 2) / (4.0 * t_ref[:, None]))
    refs = []
    vol_norms = []
    for lb in lam_probes:
        c_ref = bw_ref * np.exp(-(lb * lb) * t_ref)
        val_ref = c_ref @ gauss_ref
        refs.append(val_ref)
        vn = float(np.trapezoid(val_ref * r_vol_w, r_test))
        vol_norms.append(max(vn, 1e-300))

    chosen: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
    for m_cand in range(6, 97, 2):
        t_c, d_c, bw_c = _eval_rule(m_cand)
        gauss_c = np.exp(-(r_test[None, :] ** 2) / (4.0 * t_c[:, None]))
        worst_err = 0.0
        for lb, val_ref, vn in zip(lam_probes, refs, vol_norms, strict=True):
            c_c = bw_c * np.exp(-(lb * lb) * t_c)
            diff = np.abs((c_c @ gauss_c) - val_ref)
            err_l1 = float(np.trapezoid(diff * r_vol_w, r_test)) / vn
            err_r = float(np.max(diff * r_vol_w * r_test)) / vn
            worst_err = max(worst_err, err_l1, err_r)
        if worst_err <= 0.1 * eps_val:
            chosen = (t_c, d_c, bw_c)
            break
    if chosen is None:
        chosen = _eval_rule(96)

    t_nodes, deltas, base_w = chosen
    return SOGDecomposition(
        dim=dim,
        q_order=q,
        sigma_over_b=sig_u,
        eps=eps_val,
        t_min_unit=t_min_u,
        t_nodes_unit=np.ascontiguousarray(t_nodes, dtype=np.float64),
        deltas_unit=np.ascontiguousarray(deltas, dtype=np.float64),
        base_weights_unit=np.ascontiguousarray(base_w, dtype=np.float64),
        tail_order=tail_order,
    )


def _integrate_1d_gaussian_matrix(
    q_nodes_ref: np.ndarray,
    delta_over_bs: float,
    center_diff_over_bs: float,
    bt_over_bs: float,
    scale: float,
    gl_x: np.ndarray,
    gl_w: np.ndarray,
) -> np.ndarray:
    """Compute 1D Gaussian box-integral matrix in source-box coordinates ``[-1, 1]``."""
    q = int(q_nodes_ref.size)
    # Transform [-0.5, 0.5] coordinates to [-1, 1] so evaluate_lagrange_basis_1d_all
    # operates directly on the standard Gauss-Legendre nodes q_nodes_ref.
    # In [-1, 1] units: y_u = 0.5 * s, dy_u = 0.5 * ds,
    # x_i = center_diff_over_bs + 0.5 * bt_over_bs * q_nodes_ref[i],
    # so (x_i - y_u) = 0.5 * (2*center_diff_over_bs + bt_over_bs * q_nodes_ref[i] - s).
    x_s = 2.0 * center_diff_over_bs + bt_over_bs * q_nodes_ref  # in [-1, 1] source units
    delta_s = 2.0 * delta_over_bs
    inv_2d2 = 1.0 / (2.0 * delta_s * delta_s)
    r_supp = 8.5 * delta_s  # exp(-8.5^2 / 2) ~ 2e-16

    mat = np.zeros((q, q), dtype=np.float64)
    for i in range(q):
        xi = float(x_s[i])
        lo = max(-1.0, xi - r_supp)
        hi = min(1.0, xi + r_supp)
        if hi <= lo:
            continue
        pts = [lo, hi]
        for mult in (-3.0, -1.0, 0.0, 1.0, 3.0):
            cand = xi + mult * delta_s
            if lo < cand < hi:
                pts.append(cand)
        pts = sorted(set(pts))
        acc = np.zeros(q, dtype=np.float64)
        for a, b in zip(pts[:-1], pts[1:], strict=True):
            s_pts = 0.5 * (b - a) * gl_x + 0.5 * (b + a)
            w_pts = 0.5 * (b - a) * gl_w
            g_vals = np.exp(-((xi - s_pts) ** 2) * inv_2d2)
            phi_vals = evaluate_lagrange_basis_1d_all(q_nodes_ref, s_pts)  # (q, n_gl)
            acc += phi_vals @ (w_pts * g_vals)
        # Convert ds -> dy_u = 0.5 * ds, and include Jacobian ratio b_s / b_fine
        mat[i] = (0.5 * scale) * acc
    return mat


def build_1d_gaussian_box_matrices(
    q_order: int,
    deltas_unit: np.ndarray,
    *,
    include_adaptive: bool = True,
) -> np.ndarray:
    """Precompute 1D Gaussian box-integral matrices for Box-DMK.

    Computes for every dimensionless Gaussian width :math:`\\hat{\\delta}_m`:

    * Cases ``0, 1, 2``: same-level shifts ``-1, 0, +1`` (``b_t = b_s = b_fine``).
    * Cases ``3, 4, 5, 6`` (when *include_adaptive* is True): coarse target /
      fine source shifts ``-1.5, -0.5, +0.5, +1.5`` (``b_t = 2 b_s``).
    * Cases ``7, 8, 9, 10`` (when *include_adaptive* is True): fine target /
      coarse source shifts ``-0.75, -0.25, +0.25, +0.75`` (``b_t = 0.5 b_s``,
      scaled by ``b_s / b_fine = 2.0`` per axis).

    Parameters
    ----------
    q_order:
        1D Gauss-Legendre order per leaf box axis.
    deltas_unit:
        1D array of ``M`` dimensionless Gaussian widths :math:`\\hat{\\delta}_m`.
    include_adaptive:
        If True (default), build all 11 1D cases (uniform + 2:1 adaptive);
        otherwise build only the 3 same-level cases.

    Returns
    -------
    np.ndarray
        Contiguous ``float64`` array of shape ``(M, n_cases, q_order, q_order)``.
    """
    q = int(q_order)
    deltas = np.asarray(deltas_unit, dtype=np.float64).ravel()
    n_m = int(deltas.size)
    n_cases = 11 if include_adaptive else 3
    if n_m == 0:
        return np.empty((0, n_cases, q, q), dtype=np.float64)

    q_nodes_ref, _ = leggauss(q)
    gl_order = max(24, 2 * q + 8)
    gl_x, gl_w = leggauss(gl_order)

    out = np.zeros((n_m, n_cases, q, q), dtype=np.float64)
    for m in range(n_m):
        d_u = float(deltas[m])
        # Same-level shifts: -1, 0, +1
        for k, sh in enumerate(_SAME_SHIFTS):
            out[m, k] = _integrate_1d_gaussian_matrix(
                q_nodes_ref, d_u, sh, 1.0, 1.0, gl_x, gl_w
            )
        if include_adaptive:
            # Coarse target, fine source: b_s = b_fine, b_t = 2*b_fine
            for k, sh in enumerate(_COARSE_TGT_SHIFTS):
                out[m, 3 + k] = _integrate_1d_gaussian_matrix(
                    q_nodes_ref, d_u, sh, 2.0, 1.0, gl_x, gl_w
                )
            # Fine target, coarse source: b_s = 2*b_fine, b_t = b_fine,
            # delta / b_s = 0.5 * delta_u, Jacobian per axis b_s / b_fine = 2.0.
            for k, sh in enumerate(_FINE_TGT_SHIFTS):
                out[m, 7 + k] = _integrate_1d_gaussian_matrix(
                    q_nodes_ref, 0.5 * d_u, sh, 0.5, 2.0, gl_x, gl_w
                )
    return np.ascontiguousarray(out, dtype=np.float64)


def _try_build_leaf_directional_neighbors(
    leaf_boxes: np.ndarray,
    box_centers: np.ndarray,
    box_levels: np.ndarray,
    root_extent: float,
) -> tuple[list[np.ndarray], list[np.ndarray]] | None:
    """Return per-axis ``(nbr_minus, nbr_plus)`` if leaves form a uniform grid."""
    n_leaves = int(leaf_boxes.size)
    if n_leaves == 0:
        return None
    leaf_levs = box_levels[leaf_boxes]
    lev0 = int(leaf_levs[0])
    if not np.all(leaf_levs == lev0):
        return None

    dim = int(box_centers.shape[0])
    b_leaf = float(root_extent) * (0.5**lev0)
    centers = box_centers[:, leaf_boxes].T  # (n_leaves, dim)
    origin = np.min(centers, axis=0)
    coords = np.rint((centers - origin[None, :]) / b_leaf).astype(np.int64)
    if np.max(np.abs((centers - origin[None, :]) - coords * b_leaf)) > 1e-4 * b_leaf:
        return None
    spans = np.max(coords, axis=0) + 1
    spans_tuple = tuple(int(s) for s in spans)
    if int(math.prod(spans_tuple)) != n_leaves:
        return None

    strides = np.array(
        [int(math.prod(spans_tuple[a + 1 :])) for a in range(dim)], dtype=np.int64
    )
    flat_keys = coords @ strides
    grid_to_leaf = np.full(n_leaves, -1, dtype=np.int32)
    grid_to_leaf[flat_keys] = np.arange(n_leaves, dtype=np.int32)
    if np.any(grid_to_leaf < 0):
        return None

    nbr_minus: list[np.ndarray] = []
    nbr_plus: list[np.ndarray] = []
    for ax in range(dim):
        c_ax = coords[:, ax]
        st = int(strides[ax])
        sp = spans_tuple[ax]
        has_m = c_ax > 0
        has_p = c_ax + 1 < sp
        nm = np.full(n_leaves, -1, dtype=np.int32)
        np_ = np.full(n_leaves, -1, dtype=np.int32)
        nm[has_m] = grid_to_leaf[flat_keys[has_m] - st]
        np_[has_p] = grid_to_leaf[flat_keys[has_p] + st]
        nbr_minus.append(nm)
        nbr_plus.append(np_)
    return nbr_minus, nbr_plus


def _build_adaptive_list1_csr(
    leaf_boxes: np.ndarray,
    box_centers: np.ndarray,
    box_levels: np.ndarray,
    root_extent: float,
    list1_pairs: list[tuple[int, int]],
    active_levels: list[int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Encode 2:1 graded adaptive List 1 leaf pairs into CSR + 1D case IDs."""
    dim = int(box_centers.shape[0])
    n_leaves = int(leaf_boxes.size)
    lev_to_slot = {lev: idx for idx, lev in enumerate(active_levels)}

    leaf_levs = box_levels[leaf_boxes].astype(np.int32)
    leaf_centers = box_centers[:, leaf_boxes].T  # (n_leaves, dim)

    # Sort pairs stably by target leaf index to form CSR
    pairs_sorted = sorted(list1_pairs, key=lambda pair: (pair[0], pair[1]))
    n_pairs = len(pairs_sorted)

    csr_starts = np.zeros(n_leaves + 1, dtype=np.int32)
    pair_sbox = np.empty(n_pairs, dtype=np.int32)
    pair_lev = np.empty(n_pairs, dtype=np.int32)
    pair_mat_ids = np.empty((dim, n_pairs), dtype=np.int32)

    for p_idx, (lt, ls) in enumerate(pairs_sorted):
        csr_starts[lt + 1] += 1
        pair_sbox[p_idx] = ls
        lev_t = int(leaf_levs[lt])
        lev_s = int(leaf_levs[ls])
        dlev = lev_t - lev_s
        if abs(dlev) > 1:
            raise ValueError(
                f"Box-DMK requires a 2:1 graded adaptive boxtree; found List 1 "
                f"leaf pair with level jump |{lev_t} - {lev_s}| = {abs(dlev)}"
            )
        pair_lev[p_idx] = lev_to_slot[max(lev_t, lev_s)]

        b_s = float(root_extent) * (0.5**lev_s)
        diff = (leaf_centers[lt] - leaf_centers[ls]) / b_s
        for ax in range(dim):
            dv = float(diff[ax])
            if dlev == 0:
                idx = int(round(dv)) + 1
                if idx < 0 or idx > 2 or abs(dv - _SAME_SHIFTS[idx]) > 1e-4:
                    raise ValueError(
                        f"unexpected same-level shift {dv!r} on axis {ax}"
                    )
                pair_mat_ids[ax, p_idx] = idx
            elif dlev == -1:
                # Coarse target (b_t = 2*b_s), fine source
                idx = int(round(dv + 1.5))
                if idx < 0 or idx > 3 or abs(dv - _COARSE_TGT_SHIFTS[idx]) > 1e-4:
                    raise ValueError(
                        f"unexpected coarse-target shift {dv!r} on axis {ax}"
                    )
                pair_mat_ids[ax, p_idx] = 3 + idx
            else:
                # Fine target (b_t = 0.5*b_s), coarse source
                idx = int(round(2.0 * dv + 1.5))
                if idx < 0 or idx > 3 or abs(dv - _FINE_TGT_SHIFTS[idx]) > 1e-4:
                    raise ValueError(
                        f"unexpected fine-target shift {dv!r} on axis {ax}"
                    )
                pair_mat_ids[ax, p_idx] = 7 + idx

    np.cumsum(csr_starts, out=csr_starts)
    return (
        np.ascontiguousarray(csr_starts, dtype=np.int32),
        np.ascontiguousarray(pair_sbox, dtype=np.int32),
        np.ascontiguousarray(pair_lev, dtype=np.int32),
        np.ascontiguousarray(pair_mat_ids, dtype=np.int32),
    )


class BoxDMKLocalEvaluator:
    """Table-free device-resident List 1 evaluator for Box-DMK.

    Replaces Volumential's precomputed :math:`q^d \\times q^d`
    :class:`~volumential.tables.table.NearFieldInteractionTable`
    on Laplace and Yukawa kernels with:

    1. 1D precomputed Sum-of-Gaussians (SOG) box-integral matrices applied via
       portable transformed Loopy sweeps (directional 3-neighbor sweeps on
       uniform grids, CSR separable sweeps on 2:1 graded adaptive trees), and
    2. A precomputed heat-semigroup asymptotic tail correction
       :math:`\\sum_{n=0}^{N} \\gamma_n(t_{\\min}, \\lambda) \\Delta^n f`
       applied on device.

    Intended to pair with :class:`~volumential.dmk.solver.DMKBoxTreeSolver`
    configured with ``volume_projection=True`` (see :func:`make_box_dmk_solver`).

    Parameters
    ----------
    queue:
        OpenCL command queue.
    tree:
        :class:`boxtree.Tree` carrying tensor-product Gauss-Legendre leaf nodes.
    dmk_kernel:
        :class:`~volumential.dmk.kernels.LaplaceDMKKernel` or
        :class:`~volumential.dmk.kernels.YukawaDMKKernel` in 2D or 3D.
    plan:
        DMK parameter plan matching the parent
        :class:`~volumential.dmk.solver.DMKBoxTreeSolver`.
    trav:
        Optional :class:`boxtree.traversal.FMMTraversalInfo` supplying List 1
        neighbor lists on adaptive trees (computed geometrically when omitted).
    q_order:
        Optional 1D Gauss-Legendre order per leaf axis (inferred from *tree*
        when omitted).
    transform:
        Loopy transform choice (``'auto'``, ``'cpu'``, or ``'gpu'``).
    dtype:
        Floating-point precision (``np.float64`` or ``np.float32``).

    Notes
    -----
    During ``__call__``, Gaussian batch workspace respects
    ``solver.max_workspace_bytes`` (the same portable device-scaled cap used
    for leaf-streaming and plane-wave slab chunks).
    """

    _accepts_bare_density: bool = True
    _accepts_fp16_leaves: bool = True

    def __init__(
        self,
        queue: cl.CommandQueue,
        tree: Any,
        dmk_kernel: DMKKernel,
        plan: Any,
        *,
        trav: Any | None = None,
        q_order: int | None = None,
        transform: str = "auto",
        dtype: np.dtype | type = np.float64,
    ) -> None:
        if not isinstance(dmk_kernel, (LaplaceDMKKernel, YukawaDMKKernel)):
            raise TypeError(
                "BoxDMKLocalEvaluator supports LaplaceDMKKernel and YukawaDMKKernel "
                f"(got {type(dmk_kernel).__name__}); use VolumeDMKList1Evaluator or "
                "DMKBoxTreeSolver for other kernel families"
            )
        if transform not in ("auto", "cpu", "gpu"):
            raise ValueError(
                f"unknown transform={transform!r}; expected 'auto', 'cpu', or 'gpu'"
            )
        real_dtype = np.dtype(dtype)
        if real_dtype not in (np.dtype(np.float32), np.dtype(np.float64)):
            raise ValueError(f"dtype must be float32 or float64, got {dtype!r}")

        self.queue = queue
        self.dmk_kernel = dmk_kernel
        self.dim = int(dmk_kernel.dim)
        self.lam = float(dmk_kernel.lam) if isinstance(dmk_kernel, YukawaDMKKernel) else 0.0
        self.transform = transform
        self.real_dtype = real_dtype

        # Extract minimal tree metadata once on host
        root_extent = float(tree.root_extent)
        box_levels = to_host(queue, tree.box_levels).astype(np.int32)
        n_boxes = int(box_levels.size)
        box_centers = to_host(queue, tree.box_centers)[:, :n_boxes].astype(np.float64)
        box_child_ids = to_host(queue, tree.box_child_ids)[:, :n_boxes].astype(np.int32)
        box_source_counts = to_host(queue, tree.box_source_counts_nonchild).astype(
            np.int32
        )

        is_leaf = np.all(box_child_ids == 0, axis=0)
        leaf_boxes = np.flatnonzero(is_leaf).astype(np.int32)
        n_leaves = int(leaf_boxes.size)
        if n_leaves == 0:
            raise ValueError("tree has no leaf boxes")

        if q_order is None:
            n_q0 = int(box_source_counts[leaf_boxes[0]])
            q_guess = round(n_q0 ** (1.0 / self.dim))
            if q_guess**self.dim != n_q0:
                raise ValueError(
                    f"leaf point count {n_q0} is not a {self.dim}D tensor power; "
                    "pass q_order explicitly"
                )
            q_order = q_guess
        self.q_order = int(q_order)
        self.n_q = self.q_order**self.dim
        self.n_leaves = n_leaves

        leaf_levels = box_levels[leaf_boxes].astype(np.int32)
        active_levels = sorted({int(lv) for lv in leaf_levels.tolist()})

        # Verify constant dimensionless sigma / b across active leaf levels
        sig_ratios = []
        for lev in active_levels:
            b_lev = root_extent * (0.5**lev)
            sig_lev = _resolve_plan_sigma(plan, lev, b_lev)
            sig_ratios.append(sig_lev / b_lev)
        sigma_over_b = float(sig_ratios[0])
        if not all(
            math.isclose(r, sigma_over_b, rel_tol=1e-6, abs_tol=1e-12)
            for r in sig_ratios
        ):
            raise ValueError(
                "BoxDMKLocalEvaluator requires a constant sigma_ell / b_ell ratio "
                f"across active leaf levels; got {sig_ratios!r}"
            )

        eps = float(getattr(plan, "eps", 1e-7))
        self.eps = eps
        leaf_extents = root_extent * np.exp2(-leaf_levels.astype(np.float64))
        min_b = float(np.min(leaf_extents))
        max_b = float(np.max(leaf_extents))

        self.sog = build_sog_decomposition(
            self.dim,
            self.q_order,
            sigma_over_b,
            eps,
            min_lam_b=self.lam * min_b,
            max_lam_b=self.lam * max_b,
        )

        # Detect whether leaf boxes form a complete uniform Cartesian grid
        dir_nbrs = _try_build_leaf_directional_neighbors(
            leaf_boxes, box_centers, box_levels, root_extent
        )
        self.use_directional = dir_nbrs is not None

        mats_host = build_1d_gaussian_box_matrices(
            self.q_order,
            self.sog.deltas_unit,
            include_adaptive=not self.use_directional,
        )

        if self.use_directional:
            assert dir_nbrs is not None
            nm_list, np_list = dir_nbrs
            b_uni = float(leaf_extents[0])
            c_uni = (
                (b_uni * b_uni)
                * self.sog.base_weights_unit
                * np.exp(-((self.lam * b_uni) ** 2) * self.sog.t_nodes_unit)
            )
            # Directional convention:
            #   nbr_minus (c_s = c_t - b) => c_t - c_s = +b => shift index 2 (+1.0)
            #   self      (c_s = c_t)     => c_t - c_s =  0 => shift index 1 ( 0.0)
            #   nbr_plus  (c_s = c_t + b) => c_t - c_s = -b => shift index 0 (-1.0)
            n_m_total = int(mats_host.shape[0])
            if n_m_total > 0:
                # Route modes whose neighbor-box contribution is provably
                # negligible relative to self.eps into the zero-halo
                # box_dmk_sog_self fast path.  Using operator l_inf norms,
                # mode m's total neighbor contribution is bounded by
                #   |c_m| * ((||A0|| + 2*||Anbr||)^d - ||A0||^d),
                # so thresholding each mode at
                #   (1e-2 * eps / n_m_total) * total_scale
                # guarantees the sum of all omitted neighbor contributions is
                # <= 1e-2 * eps * total_scale (100x below target eps).
                a0_norm = np.max(np.sum(np.abs(mats_host[:, 1]), axis=2), axis=1)
                am_norm = np.max(np.sum(np.abs(mats_host[:, 2]), axis=2), axis=1)
                ap_norm = np.max(np.sum(np.abs(mats_host[:, 0]), axis=2), axis=1)
                anbr_norm = np.maximum(am_norm, ap_norm)
                abs_c = np.abs(c_uni)
                full_mode_bound = abs_c * ((a0_norm + 2.0 * anbr_norm) ** self.dim)
                mode_nbr_bound = abs_c * (
                    (a0_norm + 2.0 * anbr_norm) ** self.dim - (a0_norm**self.dim)
                )
                total_scale = float(np.sum(full_mode_bound))
                nbr_thresh = (1e-2 * self.eps / max(1, n_m_total)) * total_scale
                self_mask = mode_nbr_bound <= nbr_thresh
            else:
                self_mask = np.zeros(0, dtype=bool)
            self_ids = np.flatnonzero(self_mask)
            nbr_ids = np.flatnonzero(~self_mask)
            self._n_self_modes = int(self_ids.size)
            self._n_nbr_modes = int(nbr_ids.size)
            self._self_a0_dev = (
                cla.to_device(
                    queue, np.ascontiguousarray(mats_host[self_ids, 1], dtype=real_dtype)
                )
                if self._n_self_modes > 0
                else None
            )
            self._self_c_weights_dev = (
                cla.to_device(
                    queue, np.ascontiguousarray(c_uni[self_ids], dtype=real_dtype)
                )
                if self._n_self_modes > 0
                else None
            )
            self._a0_dev = cla.to_device(
                queue, np.ascontiguousarray(mats_host[nbr_ids, 1], dtype=real_dtype)
            )
            self._am_dev = cla.to_device(
                queue, np.ascontiguousarray(mats_host[nbr_ids, 2], dtype=real_dtype)
            )
            self._ap_dev = cla.to_device(
                queue, np.ascontiguousarray(mats_host[nbr_ids, 0], dtype=real_dtype)
            )
            self._c_weights_dev = cla.to_device(
                queue, np.ascontiguousarray(c_uni[nbr_ids], dtype=real_dtype)
            )
            nm_safe, nm_has = [], []
            for arr in nm_list:
                s_h, h_h = split_neighbor_sentinels(arr)
                nm_safe.append(cla.to_device(queue, s_h))
                nm_has.append(cla.to_device(queue, h_h))
            np_safe, np_has = [], []
            for arr in np_list:
                s_h, h_h = split_neighbor_sentinels(arr)
                np_safe.append(cla.to_device(queue, s_h))
                np_has.append(cla.to_device(queue, h_h))
            self._nbr_minus_dev = tuple(nm_safe)
            self._has_minus_dev = tuple(nm_has)
            self._nbr_plus_dev = tuple(np_safe)
            self._has_plus_dev = tuple(np_has)
        else:
            list1_pairs = _build_list1_leaf_pairs(
                leaf_boxes, box_centers, box_levels, root_extent, trav, queue=queue
            )
            csr_starts, pair_sbox, pair_lev, pair_mat_ids = _build_adaptive_list1_csr(
                leaf_boxes,
                box_centers,
                box_levels,
                root_extent,
                list1_pairs,
                active_levels,
            )
            n_m = int(self.sog.t_nodes_unit.size)
            n_levs = len(active_levels)
            lev_weights = np.empty((n_m, n_levs), dtype=np.float64)
            for l_idx, lev in enumerate(active_levels):
                b_l = root_extent * (0.5**lev)
                lev_weights[:, l_idx] = (
                    (b_l * b_l)
                    * self.sog.base_weights_unit
                    * np.exp(-((self.lam * b_l) ** 2) * self.sog.t_nodes_unit)
                )
            self._mats_1d_dev = cla.to_device(
                queue, np.ascontiguousarray(mats_host, dtype=real_dtype)
            )
            self._lev_weights_dev = cla.to_device(
                queue, np.ascontiguousarray(lev_weights, dtype=real_dtype)
            )
            self._csr_starts_dev = cla.to_device(queue, csr_starts)
            self._pair_sbox_dev = cla.to_device(queue, pair_sbox)
            self._pair_lev_dev = cla.to_device(queue, pair_lev)
            self._pair_mat_ids_dev = cla.to_device(queue, pair_mat_ids)
            self._pair_ids_dev = cla.to_device(
                queue, np.arange(pair_sbox.size, dtype=np.int32)
            )

        # Precompute 1D second-derivative matrix D2 and per-leaf tail coefficients
        d2_host = build_1d_second_derivative_matrix(self.q_order)
        self._d2_dev = cla.to_device(
            queue, np.ascontiguousarray(d2_host, dtype=real_dtype)
        )
        inv_h2_host = (1.0 / (leaf_extents * leaf_extents)).astype(real_dtype)
        self._inv_h2_dev = cla.to_device(queue, np.ascontiguousarray(inv_h2_host))

        n_tail = self.sog.tail_order
        tail_by_lev = {
            lev: _compute_tail_gammas(
                ((root_extent * (0.5**lev)) ** 2) * self.sog.t_min_unit,
                self.lam,
                n_tail,
            )
            for lev in active_levels
        }
        max_lev_val = max(active_levels) if active_levels else 0
        tail_lut = np.zeros((n_tail + 1, max_lev_val + 1), dtype=real_dtype)
        for lev, vals in tail_by_lev.items():
            tail_lut[:, lev] = vals.astype(real_dtype, copy=False)
        tail_gammas_dev = [
            cla.to_device(queue, np.ascontiguousarray(tail_lut[order, leaf_levels]))
            for order in range(n_tail + 1)
        ]
        self._tail_gammas_dev = tuple(tail_gammas_dev)

        # Store compact 1D/per-leaf factors so inverse tree-order canonical GL
        # weights are built lazily on device only if a caller supplies custom
        # q_weights (avoids an 8.6 GiB host allocation at 1B DOFs).
        _, w_1d = leggauss(self.q_order)
        w_nd = w_1d
        for _ in range(self.dim - 1):
            w_nd = np.multiply.outer(w_nd, w_1d)
        self._inv_leaf_vol_scales_host = (
            1.0 / ((0.5 * leaf_extents) ** self.dim)
        ).astype(real_dtype)
        self._inv_w_nd_flat_host = (1.0 / w_nd.ravel()).astype(real_dtype)
        self._inv_gl_weights_tree_dev: cla.Array | None = None
        self._inv_gl_weights_tree_owner_id: int | None = None

    def _get_inv_gl_weights_tree_dev(
        self, solver: DMKBoxTreeSolver, queue: cl.CommandQueue
    ) -> cla.Array:
        """Build and cache tree-order inverse canonical GL weights for *solver*."""
        owner_id = id(solver)
        if (
            self._inv_gl_weights_tree_dev is not None
            and self._inv_gl_weights_tree_owner_id == owner_id
        ):
            return self._inv_gl_weights_tree_dev
        uniform_meta = getattr(solver, "_uniform_leaf_meta", None)
        if uniform_meta is not None:
            _, inv_perm0, leaf_blocks, _ = uniform_meta
            dfs_inv_scales = np.empty(self.n_leaves, dtype=self.real_dtype)
            dfs_inv_scales[leaf_blocks] = self._inv_leaf_vol_scales_host
            inv_w_raw = np.ascontiguousarray(
                self._inv_w_nd_flat_host[inv_perm0], dtype=self.real_dtype
            )
            tf = (
                getattr(solver, "_active_transform", solver.transform)
                if self.transform == "auto"
                else self.transform
            )
            inv_w_dev, _ = dmk_fill_contiguous_leaf_weights(
                queue,
                cla.to_device(queue, dfs_inv_scales),
                cla.to_device(queue, inv_w_raw),
                transform=tf,
            )
            self._inv_gl_weights_tree_dev = inv_w_dev
        else:
            inv_w_tree = np.zeros(solver.n_pts, dtype=self.real_dtype)
            inv_w_tree[solver.leaf_gather_idx_host] = (
                self._inv_leaf_vol_scales_host[:, None]
                * self._inv_w_nd_flat_host[None, :]
            )
            self._inv_gl_weights_tree_dev = cla.to_device(
                queue, np.ascontiguousarray(inv_w_tree)
            )
        self._inv_gl_weights_tree_owner_id = owner_id
        return self._inv_gl_weights_tree_dev

    def __call__(
        self,
        solver: DMKBoxTreeSolver,
        weighted_charges_dev: cla.Array,
        out_pot_dev: cla.Array,
        queue: cl.CommandQueue,
        *,
        is_bare_density: bool = False,
        f_leaf_fp16: tuple[cla.Array, cla.Array] | None = None,
        weights_tree_dev: cla.Array | None = None,
        wait_for: Sequence[cl.Event] | None = None,
    ) -> cla.Array:
        """Evaluate the Box-DMK List 1 local residual and accumulate into *out_pot_dev*."""
        tf = (
            getattr(solver, "_active_transform", solver.transform)
            if self.transform == "auto"
            else self.transform
        )
        alloc = getattr(solver, "_mem_pool", None)
        max_batch = int(getattr(solver, "max_workspace_bytes", 256 << 20))
        q_shape = (self.q_order,) * self.dim
        if f_leaf_fp16 is not None:
            bits_dev, scales_dev = f_leaf_fp16
            f_leaf_2d, evt = per_box_unscale_device(
                queue,
                bits_dev.reshape(self.n_leaves, self.n_q),
                scales_dev.reshape(self.n_leaves),
                transform=tf,
                wait_for=wait_for,
                allocator=alloc,
            )
            f_leaf_flat = f_leaf_2d.reshape(self.n_leaves, 1, self.n_q)
            if not is_bare_density and weights_tree_dev is not None:
                inv_w_tree_dev = self._get_inv_gl_weights_tree_dev(solver, queue)
                w_ratio_leaf, evt = gather_leaf_particles(
                    queue,
                    weights_tree_dev.reshape(1, solver.n_pts),
                    solver.leaf_gather_idx_dev,
                    weights_dev=inv_w_tree_dev,
                    transform=tf,
                    wait_for=[evt],
                    allocator=alloc,
                )
                evt.wait()
                f_leaf_flat *= w_ratio_leaf
                evt = cl.enqueue_marker(
                    queue, wait_for=[evt, *getattr(f_leaf_flat, "events", ())]
                )
                del w_ratio_leaf
        else:
            inv_w_tree_dev = (
                None
                if is_bare_density
                else self._get_inv_gl_weights_tree_dev(solver, queue)
            )
            src_charges_dev = (
                weighted_charges_dev
                if np.dtype(weighted_charges_dev.dtype) == self.real_dtype
                else weighted_charges_dev.with_queue(queue).astype(
                    self.real_dtype, queue=queue
                )
            )
            f_leaf_flat, evt = gather_leaf_particles(
                queue,
                src_charges_dev,
                solver.leaf_gather_idx_dev,
                weights_dev=inv_w_tree_dev,
                transform=tf,
                wait_for=wait_for,
                allocator=alloc,
            )
        f_leaf_nd = f_leaf_flat.reshape(self.n_leaves, *q_shape)

        if self.use_directional:
            u_leaf_nd: cla.Array | None = None
            if self._n_self_modes > 0:
                assert self._self_a0_dev is not None
                assert self._self_c_weights_dev is not None
                u_leaf_nd, evt = box_dmk_sog_self(
                    queue,
                    f_leaf_nd,
                    self._self_a0_dev,
                    self._self_c_weights_dev,
                    max_batch_bytes=max_batch,
                    transform=tf,
                    wait_for=[evt],
                    allocator=alloc,
                )
            if self._n_nbr_modes > 0 or u_leaf_nd is None:
                u_leaf_nd, evt = box_dmk_directional_sog(
                    queue,
                    f_leaf_nd,
                    self._a0_dev,
                    self._am_dev,
                    self._ap_dev,
                    self._c_weights_dev,
                    self._nbr_minus_dev,
                    self._nbr_plus_dev,
                    has_minus_dev=self._has_minus_dev,
                    has_plus_dev=self._has_plus_dev,
                    out_leaf_dev=u_leaf_nd,
                    accumulate=(u_leaf_nd is not None),
                    max_batch_bytes=max_batch,
                    transform=tf,
                    wait_for=[evt],
                    allocator=alloc,
                )
        else:
            u_leaf_nd, evt = box_dmk_csr_sog(
                queue,
                f_leaf_nd,
                self._mats_1d_dev,
                self._lev_weights_dev,
                self._csr_starts_dev,
                self._pair_sbox_dev,
                self._pair_lev_dev,
                self._pair_mat_ids_dev,
                pair_ids_dev=self._pair_ids_dev,
                max_batch_bytes=max_batch,
                transform=tf,
                wait_for=[evt],
                allocator=alloc,
            )

        u_leaf_nd, evt = box_dmk_apply_laplacian_tail(
            queue,
            f_leaf_nd,
            self._d2_dev,
            self._inv_h2_dev,
            self._tail_gammas_dev,
            u_leaf_nd,
            transform=tf,
            wait_for=[evt],
            allocator=alloc,
        )
        del f_leaf_flat, f_leaf_nd

        _, evt = scatter_add_leaf_particles(
            queue,
            u_leaf_nd.reshape(self.n_leaves, 1, self.n_q),
            solver.leaf_gather_idx_dev,
            out_pot_dev,
            accumulate=True,
            transform=tf,
            wait_for=[evt],
        )
        del u_leaf_nd
        attach_event(out_pot_dev, evt)
        self._last_event = evt
        return out_pot_dev


def make_box_dmk_solver(
    queue: cl.CommandQueue,
    tree: Any,
    dmk_kernel: DMKKernel,
    *,
    trav: Any | None = None,
    eps: float = 1e-7,
    plan: Any | None = None,
    q_order: int | None = None,
    n_proxy: int | None = None,
    transform: str = "auto",
    dtype: np.dtype | type = np.float64,
    precision: PrecisionMode | None = None,
    return_work_dtype: bool = False,
    trace_precision: bool = False,
    max_workspace_bytes: int | None = None,
) -> DMKBoxTreeSolver:
    """Create a table-free Box-DMK volume potential solver for Laplace or Yukawa.

    Requires no :class:`~volumential.tables.table.NearFieldInteractionTable`:
    precomputes 1D polynomial-to-proxy mass matrices, 1D Sum-of-Gaussians
    box-integral matrices, and heat-semigroup asymptotic tail coefficients in
    milliseconds even at high polynomial orders (e.g., ``q = 6, 8`` in 3D).

    Parameters
    ----------
    queue:
        OpenCL command queue.
    tree:
        Device :class:`boxtree.Tree` carrying tensor-product Gauss-Legendre
        leaf quadrature nodes.
    dmk_kernel:
        :class:`~volumential.dmk.kernels.LaplaceDMKKernel` or
        :class:`~volumential.dmk.kernels.YukawaDMKKernel` in 2D or 3D.
    trav:
        Optional :class:`boxtree.traversal.FMMTraversalInfo` (used for List 1
        neighbor lookup on adaptive trees; computed geometrically when omitted).
    eps:
        Target accuracy tolerance when *plan* is not supplied (default ``1e-7``).
    plan:
        Optional pre-built DMK plan from
        :func:`~volumential.dmk.splitting.select_dmk_parameters`.
    q_order:
        Optional 1D Gauss-Legendre order per leaf axis (inferred from *tree*
        when omitted).
    n_proxy:
        Optional Chebyshev proxy order override.
    transform:
        Loopy transform choice (``'auto'``, ``'cpu'``, or ``'gpu'``).
    dtype:
        Legacy floating-point precision (``np.float64`` or ``np.float32``),
        honored when *precision* is ``None``.
    precision:
        Precision-adaptive mode: ``'fp64'`` (default), ``'fp32'``, ``'fp16'``
        (per-box rescaled IEEE-754 binary16 storage + FP32 compute),
        ``'mixed'`` (FP32/Complex64 far-field sweeps + FP64 local residual),
        or ``'auto'`` (selects minimal precision from *eps*).
    return_work_dtype:
        If ``True``, ``solver.evaluate()`` returns arrays in the solver's
        working dtype; otherwise matches the caller's input floating precision.
    trace_precision:
        If ``True``, records stage-by-stage error telemetry against an FP64
        reference pass in ``solver.last_precision_trace``.
    max_workspace_bytes:
        Soft cap (bytes, default 256 MiB) for temporary leaf-streaming chunks
        and plane-wave slab/chunk buffers on device.

    Returns
    -------
    DMKBoxTreeSolver
        Configured Box-DMK solver ready to evaluate volume potentials via
        ``solver.evaluate(f_src)`` or ``solver.evaluate(f_src, q_weights=w_np)``.
        When *q_weights* is supplied, it should match the canonical leaf
        Gauss-Legendre quadrature weights (or omit *q_weights* to use the
        canonical weights automatically); both smooth and local stages apply
        the same effective nodal density ``(q_weights * f_src) / w_canonical``.
    """
    if not isinstance(dmk_kernel, (LaplaceDMKKernel, YukawaDMKKernel)):
        raise TypeError(
            "make_box_dmk_solver supports LaplaceDMKKernel and YukawaDMKKernel "
            f"(got {type(dmk_kernel).__name__}); use make_volume_dmk_solver or "
            "DMKBoxTreeSolver for other kernel families"
        )
    if plan is None:
        box_levels = np.asarray(tree.box_levels.get(queue), dtype=np.int32)
        n_levels = int(np.max(box_levels)) + 1 if box_levels.size else 1
        plan = select_dmk_parameters(
            dmk_kernel.dim,
            dmk_kernel,
            eps=eps,
            root_extent=float(tree.root_extent),
            nlevels=n_levels,
        )

    plan_eps = float(getattr(plan, "eps", eps))
    prec_report = resolve_precision(
        precision,
        eps=plan_eps,
        has_fp16=device_supports_fp16(getattr(queue, "device", None)),
        dtype=dtype if precision is None else None,
        is_complex=bool(dmk_kernel.is_complex),
    )
    local_dtype = (
        np.float64 if prec_report.resolved in ("fp64", "mixed") else np.float32
    )
    local_eval = BoxDMKLocalEvaluator(
        queue,
        tree,
        dmk_kernel,
        plan,
        trav=trav,
        q_order=q_order,
        transform="auto",
        dtype=local_dtype,
    )
    return DMKBoxTreeSolver(
        queue,
        tree,
        dmk_kernel,
        plan,
        trav=trav,
        q_order=q_order,
        n_proxy=n_proxy,
        transform=transform,
        local_evaluator=local_eval,
        volume_projection=True,
        dtype=dtype,
        precision=precision,
        return_work_dtype=return_work_dtype,
        trace_precision=trace_precision,
        max_workspace_bytes=max_workspace_bytes,
    )
