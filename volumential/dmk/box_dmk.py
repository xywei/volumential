# SPDX-License-Identifier: MIT
"""Table-free Box-DMK volume potential evaluator for Laplace and Yukawa kernels.

Implements table-free Box-DMK (Dual-Space Multilevel Kernel-Splitting on
polynomial box representations) directly on Volumential's
:class:`boxtree.Tree` in 2D and 3D using exact 1D polynomial-to-proxy smooth
projection, separable Sum-of-Gaussians (SOG) List 1 evaluation, and a
precomputed heat-semigroup asymptotic tail correction.
"""

from __future__ import annotations

import math
import weakref
from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.special import gammainc

from volumential._runtime.device import attach_event, to_host
from volumential._runtime.native_c_backend import normalize_cpu_backend
from volumential._runtime.precision import (
    PrecisionPolicy,
    device_has_native_fp16,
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
    box_dmk_apply_laplacian_tail_batch,
    box_dmk_csr_sog,
    box_dmk_csr_sog_batch,
    box_dmk_directional_sog,
    box_dmk_directional_sog_batch,
    box_dmk_sog_self,
    box_dmk_sog_self_batch,
    dmk_fill_contiguous_leaf_weights,
)
from volumential.dmk.solver import (
    _SMALL_TREE_LEAF_THRESHOLD,
    DMKBoxTreeSolver,
    _build_list1_leaf_pairs,
    _resolve_plan_sigma,
    _upload_split_neighbors,
)
from volumential.dmk.splitting import select_dmk_parameters
from volumential.mesh.lagrange import evaluate_lagrange_basis_1d_all


if TYPE_CHECKING:
    import pyopencl as cl
    import pyopencl.array


def _require_pyopencl() -> tuple[Any, Any]:
    """Lazily import ``pyopencl`` and ``pyopencl.array`` for OpenCL Box-DMK ops."""
    try:
        import pyopencl as cl_mod
        import pyopencl.array as cla_mod
    except ImportError as exc:
        raise ImportError(
            "Install volumential[gpu] for OpenCL support "
            "(optional dependency 'pyopencl' is not installed)."
        ) from exc
    return cl_mod, cla_mod


def _to_dev_or_host(queue: cl.CommandQueue | None, arr: np.ndarray) -> Any:
    """Upload *arr* to *queue* when given, or return a contiguous host ndarray."""
    arr_c = np.ascontiguousarray(arr)
    if queue is None:
        return arr_c
    _, cla_mod = _require_pyopencl()
    return cla_mod.to_device(queue, arr_c)


_SAME_SHIFTS = (-1.0, 0.0, 1.0)
_COARSE_TGT_SHIFTS = (-1.5, -0.5, 0.5, 1.5)
_FINE_TGT_SHIFTS = (-0.75, -0.25, 0.25, 0.75)

# Mapping dlev -> (shifts, dv_scale, offset, base_case_id, label)
_ADAPTIVE_SHIFT_RULES = {
    0: (_SAME_SHIFTS, 1.0, 1.0, 0, "same-level"),
    -1: (_COARSE_TGT_SHIFTS, 1.0, 1.5, 3, "coarse-target"),
    1: (_FINE_TGT_SHIFTS, 2.0, 1.5, 7, "fine-target"),
}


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
    t_nodes_unit: np.ndarray
    deltas_unit: np.ndarray
    base_weights_unit: np.ndarray
    tail_order: int


@lru_cache(maxsize=64)
def _build_1d_d2_cached(q: int) -> np.ndarray:
    """Cached exact 1D second-derivative matrix on ``[-0.5, 0.5]``."""
    if q == 1:
        return np.zeros((1, 1), dtype=np.float64)
    xi_gl, _ = leggauss(q)
    nodes = 0.5 * xi_gl
    diff = nodes[:, None] - nodes[None, :]
    np.fill_diagonal(diff, 1.0)
    bary_w = 1.0 / np.prod(diff, axis=1)
    d1 = (bary_w[None, :] / bary_w[:, None]) / diff
    np.fill_diagonal(d1, 0.0)
    np.fill_diagonal(d1, -np.sum(d1, axis=1))
    return np.ascontiguousarray(d1 @ d1, dtype=np.float64)


def build_1d_second_derivative_matrix(q_order: int) -> np.ndarray:
    """Build exact 1D second-derivative matrix :math:`D_2` on ``[-0.5, 0.5]``."""
    q = int(q_order)
    if q < 1:
        raise ValueError(f"q_order must be >= 1, got {q_order!r}")
    return _build_1d_d2_cached(q).copy()


def _compute_tail_gammas(t_min_phys: float, lam: float, tail_order: int) -> np.ndarray:
    """Compute heat-semigroup tail coefficients :math:`\\gamma_n(t_{\\min}, \\lambda)`."""
    out = np.empty(tail_order + 1, dtype=np.float64)
    if lam == 0.0:
        for n in range(tail_order + 1):
            out[n] = (t_min_phys ** (n + 1)) / math.factorial(n + 1)
        return out

    lam2 = lam * lam
    z = lam2 * t_min_phys
    if z >= 1e-3:
        inv_lam2 = 1.0 / lam2
        scale = inv_lam2
        for n in range(tail_order + 1):
            out[n] = float(gammainc(n + 1, z)) * scale
            scale *= inv_lam2
        return out

    ux, uw = leggauss(24)
    u, w = 0.5 * (ux + 1.0), 0.5 * uw
    decay = np.exp(-z * u)
    for n in range(tail_order + 1):
        out[n] = (t_min_phys ** (n + 1) / math.factorial(n)) * float(np.sum(w * (u**n) * decay))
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
    """Build minimal dimensionless Sum-of-Gaussians + tail split for Box-DMK."""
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
    delta_min_u = d_bdy / math.sqrt(2.0 * math.log(10.0 / eps_val))
    t_max_u = 0.5 * sig_u * sig_u
    if min_lam_b > 0.0:
        t_max_u = min(t_max_u, math.log(100.0 / eps_val) / (min_lam_b * min_lam_b))
    t_min_u = min(0.5 * delta_min_u * delta_min_u, t_max_u)

    max_poly_tail = (dim * (q - 1)) // 2
    lap_norm = dim * float(np.linalg.norm(_build_1d_d2_cached(q), ord=np.inf))
    tail_order = 0
    if max_poly_tail >= 1 and lap_norm > 0.0:
        term_ratio = 1.0
        for n in range(1, max_poly_tail + 1):
            term_ratio *= (t_min_u * lap_norm) / (n + 1)
            tail_order = n
            if term_ratio <= 0.05 * eps_val:
                break
        if q >= 3:
            tail_order = max(tail_order, min(2, max_poly_tail))

    if t_max_u <= t_min_u * (1.0 + 1e-12):
        empty = np.empty(0, dtype=np.float64)
        return SOGDecomposition(dim, q, sig_u, eps_val, t_min_u, empty, empty, empty, tail_order)

    s_min, s_max = math.log(t_min_u), math.log(t_max_u)
    pref = (4.0 * math.pi) ** (-0.5 * dim)
    r_test = np.concatenate([[0.0], np.geomspace(1e-4, math.sqrt(dim) * 1.5, 160)])
    r_vol_w = (4.0 * math.pi * (r_test**2)) if dim == 3 else (2.0 * math.pi * r_test)
    lam_probes = sorted({float(min_lam_b), float(max_lam_b)})

    def _eval_rule(m_cand: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        sx, sw = leggauss(m_cand)
        s = 0.5 * (s_max - s_min) * sx + 0.5 * (s_max + s_min)
        t = np.exp(s)
        return t, np.sqrt(2.0 * t), pref * (0.5 * (s_max - s_min) * sw) * (t ** (1.0 - 0.5 * dim))

    t_ref, _, bw_ref = _eval_rule(128)
    gauss_ref = np.exp(-(r_test[None, :] ** 2) / (4.0 * t_ref[:, None]))
    refs, vol_norms = [], []
    for lb in lam_probes:
        val_ref = (bw_ref * np.exp(-(lb * lb) * t_ref)) @ gauss_ref
        refs.append(val_ref)
        vol_norms.append(max(float(np.trapezoid(val_ref * r_vol_w, r_test)), 1e-300))

    chosen: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
    for m_cand in range(6, 97, 2):
        t_c, d_c, bw_c = _eval_rule(m_cand)
        gauss_c = np.exp(-(r_test[None, :] ** 2) / (4.0 * t_c[:, None]))
        worst_err = 0.0
        for lb, val_ref, vn in zip(lam_probes, refs, vol_norms, strict=True):
            diff = np.abs(((bw_c * np.exp(-(lb * lb) * t_c)) @ gauss_c) - val_ref)
            worst_err = max(
                worst_err,
                float(np.trapezoid(diff * r_vol_w, r_test)) / vn,
                float(np.max(diff * r_vol_w * r_test)) / vn,
            )
        if worst_err <= 0.1 * eps_val:
            chosen = (t_c, d_c, bw_c)
            break
    t_nodes, deltas, base_w = _eval_rule(96) if chosen is None else chosen
    return SOGDecomposition(
        dim=dim, q_order=q, sigma_over_b=sig_u, eps=eps_val, t_min_unit=t_min_u,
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
    x_s = 2.0 * center_diff_over_bs + bt_over_bs * q_nodes_ref
    delta_s = 2.0 * delta_over_bs
    inv_2d2 = 1.0 / (2.0 * delta_s * delta_s)
    r_supp = 8.5 * delta_s

    mat = np.zeros((q, q), dtype=np.float64)
    for i in range(q):
        xi = float(x_s[i])
        lo, hi = max(-1.0, xi - r_supp), min(1.0, xi + r_supp)
        if hi <= lo:
            continue
        pts = sorted(
            {lo, hi, *(xi + m * delta_s for m in (-3.0, -1.0, 0.0, 1.0, 3.0) if lo < xi + m * delta_s < hi)}
        )
        acc = np.zeros(q, dtype=np.float64)
        for a, b in zip(pts[:-1], pts[1:], strict=True):
            s_pts = 0.5 * (b - a) * gl_x + 0.5 * (b + a)
            w_pts = 0.5 * (b - a) * gl_w
            g_vals = np.exp(-((xi - s_pts) ** 2) * inv_2d2)
            acc += evaluate_lagrange_basis_1d_all(q_nodes_ref, s_pts) @ (w_pts * g_vals)
        mat[i] = (0.5 * scale) * acc
    return mat


def build_1d_gaussian_box_matrices(
    q_order: int,
    deltas_unit: np.ndarray,
    *,
    include_adaptive: bool = True,
) -> np.ndarray:
    """Precompute 1D Gaussian box-integral matrices for Box-DMK."""
    q = int(q_order)
    deltas = np.asarray(deltas_unit, dtype=np.float64).ravel()
    n_m = int(deltas.size)
    n_cases = 11 if include_adaptive else 3
    if n_m == 0:
        return np.empty((0, n_cases, q, q), dtype=np.float64)

    q_nodes_ref, _ = leggauss(q)
    gl_x, gl_w = leggauss(max(24, 2 * q + 8))
    groups = [(_SAME_SHIFTS, 1.0, 1.0, 1.0, 0)]
    if include_adaptive:
        groups.extend(
            [(_COARSE_TGT_SHIFTS, 1.0, 2.0, 1.0, 3), (_FINE_TGT_SHIFTS, 0.5, 0.5, 2.0, 7)]
        )

    out = np.zeros((n_m, n_cases, q, q), dtype=np.float64)
    for m in range(n_m):
        d_u = float(deltas[m])
        for shifts, d_fac, bt_over_bs, sc, base in groups:
            for k, sh in enumerate(shifts):
                out[m, base + k] = _integrate_1d_gaussian_matrix(
                    q_nodes_ref, d_fac * d_u, sh, bt_over_bs, sc, gl_x, gl_w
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
    centers = box_centers[:, leaf_boxes].T
    origin = np.min(centers, axis=0)
    coords = np.rint((centers - origin[None, :]) / b_leaf).astype(np.int64)
    if np.max(np.abs((centers - origin[None, :]) - coords * b_leaf)) > 1e-4 * b_leaf:
        return None
    spans = tuple(int(s) for s in (np.max(coords, axis=0) + 1))
    if int(math.prod(spans)) != n_leaves:
        return None

    strides = np.array([int(math.prod(spans[a + 1 :])) for a in range(dim)], dtype=np.int64)
    flat_keys = coords @ strides
    grid_to_leaf = np.full(n_leaves, -1, dtype=np.int32)
    grid_to_leaf[flat_keys] = np.arange(n_leaves, dtype=np.int32)
    if np.any(grid_to_leaf < 0):
        return None

    nbr_minus, nbr_plus = [], []
    for ax in range(dim):
        c_ax, st, sp = coords[:, ax], int(strides[ax]), spans[ax]
        nm = np.full(n_leaves, -1, dtype=np.int32)
        np_ = np.full(n_leaves, -1, dtype=np.int32)
        has_m, has_p = c_ax > 0, c_ax + 1 < sp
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
    leaf_centers = box_centers[:, leaf_boxes].T

    pairs_sorted = sorted(list1_pairs, key=lambda pair: (pair[0], pair[1]))
    n_pairs = len(pairs_sorted)
    csr_starts_i64 = np.zeros(n_leaves + 1, dtype=np.int64)
    pair_sbox = np.empty(n_pairs, dtype=np.int32)
    pair_lev = np.empty(n_pairs, dtype=np.int32)
    pair_mat_ids = np.empty((dim, n_pairs), dtype=np.int32)

    for p_idx, (lt, ls) in enumerate(pairs_sorted):
        csr_starts_i64[lt + 1] += 1
        pair_sbox[p_idx] = ls
        lev_t, lev_s = int(leaf_levs[lt]), int(leaf_levs[ls])
        dlev = lev_t - lev_s
        if dlev not in _ADAPTIVE_SHIFT_RULES:
            raise ValueError(
                f"Box-DMK requires a 2:1 graded adaptive boxtree; found List 1 "
                f"leaf pair with level jump |{lev_t} - {lev_s}| = {abs(dlev)}"
            )
        pair_lev[p_idx] = lev_to_slot[max(lev_t, lev_s)]
        shifts, dv_scale, offset, base_id, label = _ADAPTIVE_SHIFT_RULES[dlev]
        b_s = float(root_extent) * (0.5**lev_s)
        diff = (leaf_centers[lt] - leaf_centers[ls]) / b_s
        for ax in range(dim):
            dv = float(diff[ax])
            idx = int(round(dv_scale * dv + offset))
            if idx < 0 or idx >= len(shifts) or abs(dv - shifts[idx]) > 1e-4:
                raise ValueError(f"unexpected {label} shift {dv!r} on axis {ax}")
            pair_mat_ids[ax, p_idx] = base_id + idx

    np.cumsum(csr_starts_i64, out=csr_starts_i64)
    csr_starts = (
        csr_starts_i64
        if int(csr_starts_i64[-1]) >= 2**31
        else csr_starts_i64.astype(np.int32)
    )
    return (
        np.ascontiguousarray(csr_starts),
        np.ascontiguousarray(pair_sbox, dtype=np.int32),
        np.ascontiguousarray(pair_lev, dtype=np.int32),
        np.ascontiguousarray(pair_mat_ids, dtype=np.int32),
    )


class BoxDMKLocalEvaluator:
    """Table-free device-resident List 1 evaluator for Box-DMK.

    Applies precomputed 1D Sum-of-Gaussians (SOG) box-integral matrices via
    portable Loopty sweeps plus a heat-semigroup asymptotic Laplacian tail
    correction. Intended to pair with :class:`~volumential.dmk.solver.DMKBoxTreeSolver`
    configured with ``volume_projection=True`` (see :func:`make_box_dmk_solver`).
    """

    _accepts_bare_density: bool = True
    _accepts_fp16_leaves: bool = True
    _supports_batch: bool = True
    _supports_native_c: bool = True

    def __init__(
        self,
        queue: cl.CommandQueue | None,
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
            raise ValueError(f"unknown transform={transform!r}; expected 'auto', 'cpu', or 'gpu'")
        real_dtype = np.dtype(dtype)
        if real_dtype not in (np.dtype(np.float32), np.dtype(np.float64)):
            raise ValueError(f"dtype must be float32 or float64, got {dtype!r}")

        self.queue = queue
        self.dmk_kernel = dmk_kernel
        self.dim = int(dmk_kernel.dim)
        self.lam = float(dmk_kernel.lam) if isinstance(dmk_kernel, YukawaDMKKernel) else 0.0
        self.transform = transform
        self.real_dtype = real_dtype

        root_extent = float(tree.root_extent)
        box_levels = to_host(queue, tree.box_levels).astype(np.int32)
        n_boxes = int(box_levels.size)
        box_centers = to_host(queue, tree.box_centers)[:, :n_boxes].astype(np.float64)
        box_child_ids = to_host(queue, tree.box_child_ids)[:, :n_boxes].astype(np.int32)
        box_source_counts = to_host(queue, tree.box_source_counts_nonchild).astype(np.int32)

        leaf_boxes = np.flatnonzero(np.all(box_child_ids == 0, axis=0)).astype(np.int32)
        n_leaves = int(leaf_boxes.size)
        if n_leaves == 0:
            raise ValueError("tree has no leaf boxes")

        if q_order is None:
            n_q0 = int(box_source_counts[leaf_boxes[0]])
            q_guess = round(n_q0 ** (1.0 / self.dim))
            if q_guess**self.dim != n_q0:
                raise ValueError(
                    f"leaf point count {n_q0} is not a {self.dim}D tensor power; pass q_order explicitly"
                )
            q_order = q_guess
        self.q_order = int(q_order)
        self.n_q = self.q_order**self.dim
        self.n_leaves = n_leaves

        leaf_levels = box_levels[leaf_boxes].astype(np.int32)
        active_levels = sorted({int(lv) for lv in leaf_levels.tolist()})
        sig_ratios = [
            _resolve_plan_sigma(plan, lev, root_extent * (0.5**lev)) / (root_extent * (0.5**lev))
            for lev in active_levels
        ]
        sigma_over_b = float(sig_ratios[0])
        if not all(math.isclose(r, sigma_over_b, rel_tol=1e-6, abs_tol=1e-12) for r in sig_ratios):
            raise ValueError(
                "BoxDMKLocalEvaluator requires a constant sigma_ell / b_ell ratio "
                f"across active leaf levels; got {sig_ratios!r}"
            )

        self.eps = float(getattr(plan, "eps", 1e-7))
        leaf_extents = root_extent * np.exp2(-leaf_levels.astype(np.float64))
        self.sog = build_sog_decomposition(
            self.dim, self.q_order, sigma_over_b, self.eps,
            min_lam_b=self.lam * float(np.min(leaf_extents)),
            max_lam_b=self.lam * float(np.max(leaf_extents)),
        )

        dir_nbrs = _try_build_leaf_directional_neighbors(
            leaf_boxes, box_centers, box_levels, root_extent
        )
        self.use_directional = dir_nbrs is not None
        mats_host = build_1d_gaussian_box_matrices(
            self.q_order, self.sog.deltas_unit, include_adaptive=not self.use_directional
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
            n_m_total = int(mats_host.shape[0])
            if n_m_total > 0:
                a0_norm = np.max(np.sum(np.abs(mats_host[:, 1]), axis=2), axis=1)
                anbr_norm = np.maximum(
                    np.max(np.sum(np.abs(mats_host[:, 2]), axis=2), axis=1),
                    np.max(np.sum(np.abs(mats_host[:, 0]), axis=2), axis=1),
                )
                abs_c = np.abs(c_uni)
                full_bound = abs_c * ((a0_norm + 2.0 * anbr_norm) ** self.dim)
                nbr_bound = abs_c * ((a0_norm + 2.0 * anbr_norm) ** self.dim - (a0_norm**self.dim))
                self_mask = nbr_bound <= (1e-2 * self.eps / max(1, n_m_total)) * float(np.sum(full_bound))
            else:
                self_mask = np.zeros(0, dtype=bool)
            self_ids, nbr_ids = np.flatnonzero(self_mask), np.flatnonzero(~self_mask)
            self._n_self_modes, self._n_nbr_modes = int(self_ids.size), int(nbr_ids.size)
            def _upload_3d_with_t_cache(arr_3d: np.ndarray) -> Any:
                arr_c = np.ascontiguousarray(arr_3d, dtype=real_dtype)
                if queue is None:
                    return arr_c
                _, cla_mod = _require_pyopencl()
                dev = cla_mod.to_device(queue, arr_c)
                dev._vol_cached_t3d_dev = cla_mod.to_device(
                    queue, np.ascontiguousarray(arr_c.transpose(0, 2, 1))
                )
                return dev

            self._self_a0_dev = (
                _upload_3d_with_t_cache(mats_host[self_ids, 1])
                if self._n_self_modes > 0
                else None
            )
            self._self_c_weights_dev = (
                _to_dev_or_host(queue, np.ascontiguousarray(c_uni[self_ids], dtype=real_dtype))
                if self._n_self_modes > 0
                else None
            )
            self._a0_dev = _upload_3d_with_t_cache(mats_host[nbr_ids, 1])
            self._am_dev = _upload_3d_with_t_cache(mats_host[nbr_ids, 2])
            self._ap_dev = _upload_3d_with_t_cache(mats_host[nbr_ids, 0])
            self._c_weights_dev = _to_dev_or_host(queue, np.ascontiguousarray(c_uni[nbr_ids], dtype=real_dtype))
            self._nbr_minus_dev, self._has_minus_dev = _upload_split_neighbors(queue, nm_list)
            self._nbr_plus_dev, self._has_plus_dev = _upload_split_neighbors(queue, np_list)
        else:
            list1_pairs = _build_list1_leaf_pairs(
                leaf_boxes, box_centers, box_levels, root_extent, trav, queue=queue
            )
            csr_starts, pair_sbox, pair_lev, pair_mat_ids = _build_adaptive_list1_csr(
                leaf_boxes, box_centers, box_levels, root_extent, list1_pairs, active_levels
            )
            lev_weights = np.stack(
                [
                    ((root_extent * (0.5**lev)) ** 2)
                    * self.sog.base_weights_unit
                    * np.exp(-((self.lam * root_extent * (0.5**lev)) ** 2) * self.sog.t_nodes_unit)
                    for lev in active_levels
                ],
                axis=1,
            )
            self._mats_1d_dev = _to_dev_or_host(queue, np.ascontiguousarray(mats_host, dtype=real_dtype))
            self._lev_weights_dev = _to_dev_or_host(queue, np.ascontiguousarray(lev_weights, dtype=real_dtype))
            self._csr_starts_dev = _to_dev_or_host(queue, csr_starts)
            self._pair_sbox_dev = _to_dev_or_host(queue, pair_sbox)
            self._pair_lev_dev = _to_dev_or_host(queue, pair_lev)
            self._pair_mat_ids_dev = _to_dev_or_host(queue, pair_mat_ids)
            self._pair_ids_dev = _to_dev_or_host(queue, np.arange(pair_sbox.size, dtype=np.int32))

        self._d2_dev = _to_dev_or_host(
            queue, np.ascontiguousarray(_build_1d_d2_cached(self.q_order), dtype=real_dtype)
        )
        self._inv_h2_dev = _to_dev_or_host(
            queue, np.ascontiguousarray((1.0 / (leaf_extents * leaf_extents)).astype(real_dtype))
        )

        n_tail = self.sog.tail_order
        tail_lut = np.zeros((n_tail + 1, max(active_levels, default=0) + 1), dtype=real_dtype)
        for lev in active_levels:
            tail_lut[:, lev] = _compute_tail_gammas(
                ((root_extent * (0.5**lev)) ** 2) * self.sog.t_min_unit, self.lam, n_tail
            ).astype(real_dtype, copy=False)
        self._tail_gammas_dev = tuple(
            _to_dev_or_host(queue, np.ascontiguousarray(tail_lut[order, leaf_levels]))
            for order in range(n_tail + 1)
        )

        _, w_1d = leggauss(self.q_order)
        w_nd = w_1d
        for _ in range(self.dim - 1):
            w_nd = np.multiply.outer(w_nd, w_1d)
        self._inv_leaf_vol_scales_host = (1.0 / ((0.5 * leaf_extents) ** self.dim)).astype(real_dtype)
        self._inv_w_nd_flat_host = (1.0 / w_nd.ravel()).astype(real_dtype)
        self._inv_gl_weights_tree_dev: Any | None = None
        self._inv_gl_weights_tree_owner_ref: weakref.ref[Any] | None = None

    def _get_inv_gl_weights_tree_dev(
        self, solver: DMKBoxTreeSolver, queue: cl.CommandQueue | None
    ) -> Any:
        """Build and cache tree-order inverse canonical GL weights for *solver*."""
        if (
            self._inv_gl_weights_tree_dev is not None
            and self._inv_gl_weights_tree_owner_ref is not None
            and self._inv_gl_weights_tree_owner_ref() is solver
        ):
            return self._inv_gl_weights_tree_dev
        uniform_meta = getattr(solver, "_uniform_leaf_meta", None)
        if uniform_meta is not None:
            _, inv_perm0, leaf_blocks, _ = uniform_meta
            dfs_inv_scales = np.empty(self.n_leaves, dtype=self.real_dtype)
            dfs_inv_scales[leaf_blocks] = self._inv_leaf_vol_scales_host
            inv_w_raw = np.ascontiguousarray(self._inv_w_nd_flat_host[inv_perm0], dtype=self.real_dtype)
            if queue is None or self.n_leaves < _SMALL_TREE_LEAF_THRESHOLD:
                inv_w_dev = _to_dev_or_host(
                    queue,
                    np.ascontiguousarray((dfs_inv_scales[:, None] * inv_w_raw[None, :]).ravel(), dtype=self.real_dtype),
                )
            else:
                _, cla_mod = _require_pyopencl()
                tf = getattr(solver, "_active_transform", solver.transform) if self.transform == "auto" else self.transform
                inv_w_dev, _ = dmk_fill_contiguous_leaf_weights(
                    queue, cla_mod.to_device(queue, dfs_inv_scales), cla_mod.to_device(queue, inv_w_raw), transform=tf
                )
            self._inv_gl_weights_tree_dev = inv_w_dev
        else:
            inv_w_tree = np.zeros(solver.n_pts, dtype=self.real_dtype)
            inv_w_tree[solver.leaf_gather_idx_host] = (
                self._inv_leaf_vol_scales_host[:, None] * self._inv_w_nd_flat_host[None, :]
            )
            self._inv_gl_weights_tree_dev = _to_dev_or_host(queue, np.ascontiguousarray(inv_w_tree))
        try:
            self._inv_gl_weights_tree_owner_ref = weakref.ref(solver)
        except TypeError:
            self._inv_gl_weights_tree_owner_ref = None
        return self._inv_gl_weights_tree_dev

    def __call__(
        self,
        solver: DMKBoxTreeSolver,
        weighted_charges_dev: pyopencl.array.Array,
        out_pot_dev: pyopencl.array.Array,
        queue: cl.CommandQueue,
        *,
        is_bare_density: bool = False,
        f_leaf_fp16: tuple[pyopencl.array.Array, pyopencl.array.Array] | None = None,
        weights_tree_dev: pyopencl.array.Array | None = None,
        wait_for: Sequence[cl.Event] | None = None,
    ) -> pyopencl.array.Array:
        """Evaluate the Box-DMK List 1 local residual and accumulate into *out_pot_dev*."""
        cl, _ = _require_pyopencl()
        tf = getattr(solver, "_active_transform", solver.transform) if self.transform == "auto" else self.transform
        alloc = getattr(solver, "_mem_pool", None)
        max_batch = int(getattr(solver, "max_workspace_bytes", 256 << 20))
        q_shape = (self.q_order,) * self.dim

        if f_leaf_fp16 is not None:
            bits_dev, scales_dev = f_leaf_fp16
            f_leaf_2d, evt = per_box_unscale_device(
                queue, bits_dev.reshape(self.n_leaves, self.n_q), scales_dev.reshape(self.n_leaves),
                transform=tf, wait_for=wait_for, allocator=alloc,
            )
            f_leaf_flat = f_leaf_2d.reshape(self.n_leaves, 1, self.n_q)
            if not is_bare_density and weights_tree_dev is not None:
                w_ratio_leaf, evt = gather_leaf_particles(
                    queue, weights_tree_dev.reshape(1, solver.n_pts), solver.leaf_gather_idx_dev,
                    weights_dev=self._get_inv_gl_weights_tree_dev(solver, queue),
                    transform=tf, wait_for=[evt], allocator=alloc,
                )
                evt.wait()
                f_leaf_flat *= w_ratio_leaf
                evt = cl.enqueue_marker(queue, wait_for=[evt, *getattr(f_leaf_flat, "events", ())])
                del w_ratio_leaf
        else:
            inv_w_tree_dev = None if is_bare_density else self._get_inv_gl_weights_tree_dev(solver, queue)
            src_charges_dev = (
                weighted_charges_dev
                if np.dtype(weighted_charges_dev.dtype) == self.real_dtype
                else weighted_charges_dev.with_queue(queue).astype(self.real_dtype, queue=queue)
            )
            f_leaf_flat, evt = gather_leaf_particles(
                queue, src_charges_dev, solver.leaf_gather_idx_dev,
                weights_dev=inv_w_tree_dev, transform=tf, wait_for=wait_for, allocator=alloc,
            )
        f_leaf_nd = f_leaf_flat.reshape(self.n_leaves, *q_shape)

        if self.use_directional:
            u_leaf_nd: pyopencl.array.Array | None = None
            if self._n_self_modes > 0:
                assert self._self_a0_dev is not None and self._self_c_weights_dev is not None
                u_leaf_nd, evt = box_dmk_sog_self(
                    queue, f_leaf_nd, self._self_a0_dev, self._self_c_weights_dev,
                    max_batch_bytes=max_batch, transform=tf, wait_for=[evt], allocator=alloc,
                )
            if self._n_nbr_modes > 0 or u_leaf_nd is None:
                u_leaf_nd, evt = box_dmk_directional_sog(
                    queue, f_leaf_nd, self._a0_dev, self._am_dev, self._ap_dev, self._c_weights_dev,
                    self._nbr_minus_dev, self._nbr_plus_dev,
                    has_minus_dev=self._has_minus_dev, has_plus_dev=self._has_plus_dev,
                    out_leaf_dev=u_leaf_nd, accumulate=(u_leaf_nd is not None),
                    max_batch_bytes=max_batch, transform=tf, wait_for=[evt], allocator=alloc,
                )
        else:
            u_leaf_nd, evt = box_dmk_csr_sog(
                queue, f_leaf_nd, self._mats_1d_dev, self._lev_weights_dev,
                self._csr_starts_dev, self._pair_sbox_dev, self._pair_lev_dev,
                self._pair_mat_ids_dev, pair_ids_dev=self._pair_ids_dev,
                max_batch_bytes=max_batch, transform=tf, wait_for=[evt], allocator=alloc,
            )

        u_leaf_nd, evt = box_dmk_apply_laplacian_tail(
            queue, f_leaf_nd, self._d2_dev, self._inv_h2_dev, self._tail_gammas_dev, u_leaf_nd,
            transform=tf, wait_for=[evt], allocator=alloc,
        )
        del f_leaf_flat, f_leaf_nd

        _, evt = scatter_add_leaf_particles(
            queue, u_leaf_nd.reshape(self.n_leaves, 1, self.n_q),
            solver.leaf_gather_idx_dev, out_pot_dev, accumulate=True, transform=tf, wait_for=[evt],
        )
        del u_leaf_nd
        attach_event(out_pot_dev, evt)
        self._last_event = evt
        return out_pot_dev

    def evaluate_batch(
        self,
        solver: DMKBoxTreeSolver,
        weighted_charges_dev: pyopencl.array.Array,
        out_pot_dev: pyopencl.array.Array,
        queue: cl.CommandQueue,
        *,
        is_bare_density: bool = False,
        f_leaf_fp16: tuple[pyopencl.array.Array, pyopencl.array.Array] | None = None,
        weights_tree_dev: pyopencl.array.Array | None = None,
        wait_for: Sequence[cl.Event] | None = None,
    ) -> pyopencl.array.Array:
        """Evaluate batched multi-RHS Box-DMK List 1 local residual into *out_pot_dev*."""
        cl, cla = _require_pyopencl()
        n_rhs = int(weighted_charges_dev.shape[0])
        if n_rhs == 1:
            return self(
                solver,
                weighted_charges_dev,
                out_pot_dev,
                queue,
                is_bare_density=is_bare_density,
                f_leaf_fp16=f_leaf_fp16,
                weights_tree_dev=weights_tree_dev,
                wait_for=wait_for,
            )

        tf = getattr(solver, "_active_transform", solver.transform) if self.transform == "auto" else self.transform
        alloc = getattr(solver, "_mem_pool", None)
        max_batch = int(getattr(solver, "max_workspace_bytes", 256 << 20))
        q_shape = (self.q_order,) * self.dim
        item_b = self.real_dtype.itemsize

        if self.use_directional:
            bytes_per_rhs_mode = max(1, 2 * self.n_leaves * self.n_q * item_b)
        else:
            n_pairs = max(1, int(self._pair_sbox_dev.size))
            bytes_per_rhs_mode = max(1, 2 * n_pairs * self.n_q * item_b)
        k_chunk = max(1, min(n_rhs, max_batch // bytes_per_rhs_mode))

        if f_leaf_fp16 is not None:
            bits_dev, scales_dev = f_leaf_fp16
            f_all_2d, evt = per_box_unscale_device(
                queue,
                bits_dev.reshape(self.n_leaves * n_rhs, self.n_q),
                scales_dev.reshape(self.n_leaves * n_rhs),
                transform=tf,
                wait_for=wait_for,
                allocator=alloc,
            )
            f_all_nd: pyopencl.array.Array | None = f_all_2d.reshape(self.n_leaves, n_rhs, *q_shape)
            if not is_bare_density and weights_tree_dev is not None:
                w_ratio_leaf, evt = gather_leaf_particles(
                    queue,
                    weights_tree_dev.reshape(1, solver.n_pts),
                    solver.leaf_gather_idx_dev,
                    weights_dev=self._get_inv_gl_weights_tree_dev(solver, queue),
                    transform=tf,
                    wait_for=[evt],
                    allocator=alloc,
                )
                evt.wait()
                w_np = w_ratio_leaf.get(queue=queue).reshape(self.n_leaves, 1, *q_shape)
                f_np = f_all_nd.get(queue=queue) * w_np
                f_all_nd = cla.to_device(queue, np.ascontiguousarray(f_np, dtype=self.real_dtype), allocator=alloc)
                evt = cl.enqueue_marker(queue, wait_for=getattr(f_all_nd, "events", None) or None)
                del w_ratio_leaf
            # Run full batch when FP16 leaves are already unpacked in (n_leaves, n_rhs, *q_shape)
            k_chunk = n_rhs
            src_charges_dev: pyopencl.array.Array | None = None
            inv_w_tree_dev: pyopencl.array.Array | None = None
        else:
            f_all_nd = None
            inv_w_tree_dev = None if is_bare_density else self._get_inv_gl_weights_tree_dev(solver, queue)
            src_charges_dev = (
                weighted_charges_dev
                if np.dtype(weighted_charges_dev.dtype) == self.real_dtype
                else weighted_charges_dev.with_queue(queue).astype(self.real_dtype, queue=queue)
            )
            evt = cl.enqueue_marker(queue, wait_for=list(wait_for) if wait_for else None)

        for k0 in range(0, n_rhs, k_chunk):
            k1 = min(n_rhs, k0 + k_chunk)
            kc = k1 - k0
            if f_all_nd is not None:
                f_leaf_nd = f_all_nd
            else:
                assert src_charges_dev is not None
                f_leaf_flat, evt = gather_leaf_particles(
                    queue,
                    src_charges_dev[k0:k1],
                    solver.leaf_gather_idx_dev,
                    weights_dev=inv_w_tree_dev,
                    transform=tf,
                    wait_for=[evt],
                    allocator=alloc,
                )
                f_leaf_nd = f_leaf_flat.reshape(self.n_leaves, kc, *q_shape)
                del f_leaf_flat

            if self.use_directional:
                u_leaf_nd: pyopencl.array.Array | None = None
                if self._n_self_modes > 0:
                    assert self._self_a0_dev is not None and self._self_c_weights_dev is not None
                    u_leaf_nd, evt = box_dmk_sog_self_batch(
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
                    u_leaf_nd, evt = box_dmk_directional_sog_batch(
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
                u_leaf_nd, evt = box_dmk_csr_sog_batch(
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

            u_leaf_nd, evt = box_dmk_apply_laplacian_tail_batch(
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
            del f_leaf_nd

            _, evt = scatter_add_leaf_particles(
                queue,
                u_leaf_nd.reshape(self.n_leaves, kc, self.n_q),
                solver.leaf_gather_idx_dev,
                out_pot_dev[k0:k1],
                accumulate=True,
                transform=tf,
                wait_for=[evt],
            )
            del u_leaf_nd

        del f_all_nd
        attach_event(out_pot_dev, evt)
        self._last_event = evt
        return out_pot_dev


def make_box_dmk_solver(
    queue: cl.CommandQueue | None,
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
    precision: str | None = None,
    precision_policy: PrecisionPolicy | None = None,
    return_work_dtype: bool = False,
    trace_precision: bool = False,
    max_workspace_bytes: int | None = None,
    backend: str | None = None,
    use_native_c: bool = False,
) -> DMKBoxTreeSolver:
    """Create a table-free Box-DMK volume potential solver for Laplace or Yukawa."""
    if not isinstance(dmk_kernel, (LaplaceDMKKernel, YukawaDMKKernel)):
        raise TypeError(
            "make_box_dmk_solver supports LaplaceDMKKernel and YukawaDMKKernel "
            f"(got {type(dmk_kernel).__name__}); use make_volume_dmk_solver or "
            "DMKBoxTreeSolver for other kernel families"
        )
    if plan is None:
        box_levels = np.asarray(to_host(queue, tree.box_levels), dtype=np.int32)
        n_levels = int(np.max(box_levels)) + 1 if box_levels.size else 1
        plan = select_dmk_parameters(
            dmk_kernel.dim, dmk_kernel, eps=eps, root_extent=float(tree.root_extent), nlevels=n_levels
        )

    eff_backend = normalize_cpu_backend(backend, use_native_c=use_native_c)
    cl_dev = getattr(queue, "device", None)
    has_fp16 = (
        device_has_native_fp16(cl_dev, backend=eff_backend)
        if precision == "auto"
        else device_supports_fp16(cl_dev)
    )
    prec_report = resolve_precision(
        precision,
        eps=float(getattr(plan, "eps", eps)),
        has_fp16=has_fp16,
        dtype=dtype if precision is None else None,
        is_complex=bool(dmk_kernel.is_complex),
        policy=precision_policy,
    )
    local_eval = BoxDMKLocalEvaluator(
        queue, tree, dmk_kernel, plan, trav=trav, q_order=q_order, transform="auto",
        dtype=np.float64 if prec_report.resolved in ("fp64", "mixed") else np.float32,
    )
    return DMKBoxTreeSolver(
        queue, tree, dmk_kernel, plan, trav=trav, q_order=q_order, n_proxy=n_proxy,
        transform=transform, local_evaluator=local_eval, volume_projection=True,
        dtype=dtype, precision=precision, precision_policy=precision_policy,
        return_work_dtype=return_work_dtype,
        trace_precision=trace_precision, max_workspace_bytes=max_workspace_bytes,
        backend=backend, use_native_c=use_native_c,
    )
