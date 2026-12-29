# SPDX-License-Identifier: MIT
"""Dimension-independent :math:`B_d` proxy-volume and direct List-1 evaluators.

Implements both List-1 strategies of the Wave-13 unified box-code engine for
:math:`d \\in \\{1, 2, 3\\}` on both ``backend="loopty-c"`` (zero-copy Native-C
AVX-512 OpenMP) and ``backend="opencl"`` (portable PyOpenCL):

1. **Windowed Proxy-Volume List 1** (``list1_mode="proxy_windowed"``):

   - Anterpolates arbitrary unstructured point or layer-potential charges onto
     each leaf's :math:`B_d`-invariant Euclidean-ball Chebyshev modal basis
     (:math:`\\|\\boldsymbol{\\alpha}\\|_2 \\le q - 1`, sorted by :math:`d`-bit
     parity).
   - Evaluates the globally smooth List-1 kernel :math:`K_{\\mathrm{smooth}}`
     using only the :math:`d + 1` canonical :math:`B_d` orbits (exact
     :math:`2^d`-block parity diagonal for the self box, and batched Orbit-SVD
     GEMMs for face/edge/corner orbits).
   - Interpolates smooth potentials back to target points with analytic
     :math:`K_{\\mathrm{smooth}}(0) w_i` diagonal self-subtraction.
   - Adds the localized short-range correction :math:`K_{\\mathrm{short}}(r)`
     strictly inside :math:`r < r_{\\mathrm{cut}}` via a sub-bucketed cell grid
     with exact cell-bbox-to-point distance pruning and branchless Horner P2P
     (purely real even for complex Helmholtz!).

2. **Direct :math:`3^d`-Box P2P List 1** (``list1_mode="direct_p2p"``):

   - Evaluates exact pairwise :math:`K_\\zeta(r)` across all :math:`3^d` List-1
     neighbor boxes via verified :mod:`loopty` ``Ragged`` kernels (with exact
     SciPy Bessel evaluation for 2D Yukawa/Helmholtz direct P2P).
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from functools import lru_cache
from itertools import product
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
from loopty import Rows
from numpy.polynomial.chebyshev import cheb2poly, chebfit, chebpts1
from scipy import special
from scipy.spatial.distance import cdist

from volumential._runtime.device import to_host
from volumential.fmm.unified_boxcode.kernels import (
    compile_anterpolate_tab_c,
    compile_cheb_table_c,
    compile_dense_gemm_c,
    compile_direct_p2p_3d_helmholtz_poly_c,
    compile_direct_p2p_3d_helmholtz_poly_mrhs_c,
    compile_direct_p2p_3d_yukawa_poly_c,
    compile_direct_p2p_3d_yukawa_poly_mrhs_c,
    compile_direct_p2p_c,
    compile_direct_p2p_mrhs_c,
    compile_interpolate_tab_c,
    compile_microcore_short_c,
    compile_microcore_short_mrhs_c,
    compile_orbit_gather_c,
    compile_orbit_scatter_c,
    compile_tiled_gemm_c,
    launch_opencl_1d,
    launch_opencl_2d,
    to_cl,
    unified_anterpolate_schedule,
    unified_dense_gemm_schedule,
    unified_direct_p2p_schedule,
    unified_interpolate_schedule,
    unified_microcore_short_schedule,
    unified_orbit_gather_schedule,
    unified_orbit_scatter_schedule,
)
from volumential.fmm.unified_boxcode.windows import (
    KernelKind,
    WindowKind,
    WindowSplitSpec,
    build_window_split,
    eval_free_space_kernel,
    select_window_parameters,
)


if TYPE_CHECKING:
    import pyopencl as cl


def _require_pyopencl() -> tuple[Any, Any]:
    """Lazily import ``pyopencl`` and ``pyopencl.array`` for OpenCL List-1 ops."""
    try:
        import pyopencl as cl_mod
        import pyopencl.array as cla_mod
    except ImportError as exc:
        raise ImportError(
            "Install volumential[gpu] for OpenCL support "
            "(optional dependency 'pyopencl' is not installed)."
        ) from exc
    return cl_mod, cla_mod


List1Mode = Literal["auto", "proxy_windowed", "direct_p2p"]

#: Valid List-1 execution strategies.
VALID_LIST1_MODES: frozenset[str] = frozenset(
    {"auto", "proxy_windowed", "direct_p2p"}
)

#: Maximum dense proxy nodal grid size ``q_ord ** dim`` permitted during plan build.
MAX_PROXY_NODAL_POINTS: int = 4096


@dataclass(frozen=True)
class ChunkedPointGrid:
    """Zero-gather contiguous ``(n_chunks, blk)`` SoA layout for SIMD P2P.

    Parameters
    ----------
    dim:
        Spatial dimension (``1``, ``2``, or ``3``).
    blk:
        Static chunk lane width (multiple of 16 for AVX-512 FP64/FP32).
    n_chunks:
        Number of padded contiguous chunks.
    chunk_axes:
        Tuple of contiguous 2D arrays ``(cx, ...)`` each of shape
        ``(n_chunks, blk)``.
    chunk_nbrs:
        1-level :class:`loopty.Rows` mapping each target chunk to its
        neighbor source chunk indices (``Fin[n_chunks]``).
    pt_to_slot:
        Flat slot indices of length ``n_pts`` mapping sorted points into
        ``(n_chunks * blk,)`` for fast scatter/gather of weights and potentials.
    n_pairs_padded:
        Total number of evaluated ``(target, source)`` chunk-slot pairs
        (``sum_tc len(cnbrs[tc]) * blk * blk``).
    """

    dim: int
    blk: int
    n_chunks: int
    chunk_axes: tuple[np.ndarray, ...]
    chunk_nbrs: Rows
    pt_to_slot: np.ndarray
    n_pairs_padded: int


@dataclass(frozen=True)
class BoxPartition:
    """Unstructured point cloud sorted into uniform :math:`d`-dimensional leaf boxes.

    Parameters
    ----------
    dim:
        Spatial dimension (``1``, ``2``, or ``3``).
    level:
        Uniform refinement level (:math:`2^{\\mathrm{level}}` boxes per axis).
    n_side:
        Number of boxes along each axis (:math:`2^{\\mathrm{level}}`).
    h:
        Leaf box width.
    domain_lo:
        Lower corner of the bounding cube of shape ``(dim,)``.
    domain_width:
        Side length of the bounding cube.
    order:
        Permutation sorting original points into box-contiguous order.
    inv_order:
        Inverse permutation restoring original point order.
    pts_sorted:
        Sorted point coordinates of shape ``(n_pts, dim)``.
    pts_axes:
        Tuple of contiguous 1D coordinate arrays ``(x, ...)`` in sorted order.
    box_offsets:
        CSR offsets of length ``n_boxes + 1`` indexing ``pts_sorted``.
    pt_box:
        Box index of each sorted point, shape ``(n_pts,)`` (``int32``).
    box_pids:
        :class:`loopty.Rows` mapping ``(box, local_pt) -> sorted_pt_index``.
    box_centers:
        Non-empty leaf box centers of shape ``(n_boxes, dim)``.
    box_ijk:
        Integer grid coordinates of non-empty leaf boxes, shape ``(n_boxes, dim)``.
    direct_chunks:
        Contiguous :class:`ChunkedPointGrid` for zero-gather AVX-512 SIMD
        direct :math:`3^d`-box List-1 P2P.
    offset_pairs:
        Mapping from List-1 offset tuple in ``{-1, 0, 1}^dim`` to
        ``(source_box_indices, target_box_indices)``.
    n_boxes:
        Number of non-empty leaf boxes.
    avg_leaf_density:
        Mean number of points per non-empty leaf box.
    """

    dim: int
    level: int
    n_side: int
    h: float
    domain_lo: np.ndarray
    domain_width: float
    order: np.ndarray
    inv_order: np.ndarray
    pts_sorted: np.ndarray
    pts_axes: tuple[np.ndarray, ...]
    box_offsets: np.ndarray
    pt_box: np.ndarray
    box_pids: Rows
    box_centers: np.ndarray
    box_ijk: np.ndarray
    direct_chunks: ChunkedPointGrid
    offset_pairs: dict[tuple[int, ...], tuple[np.ndarray, np.ndarray]]
    n_boxes: int
    avg_leaf_density: float


@dataclass(frozen=True)
class SubCellGrid:
    """Sub-bucketed spatial cell grid for localized short-range P2P.

    Parameters
    ----------
    dim:
        Spatial dimension.
    n_cells:
        Number of non-empty sub-cells.
    stencil_len:
        Number of sphere-pruned neighbor sub-cell offsets.
    order_c:
        Permutation from box-sorted points to sub-cell-sorted points.
    inv_order_c:
        Inverse permutation back to box-sorted point order.
    cell_offsets:
        CSR offsets of length ``n_cells + 1``.
    pts_axes:
        Tuple of contiguous 1D coordinate arrays in sub-cell order.
    micro_chunks:
        Contiguous :class:`ChunkedPointGrid` with exact chunk-bbox
        :math:`r < r_{\\mathrm{cut}}` pruning for zero-gather AVX-512 SIMD
        micro-core P2P.
    """

    dim: int
    n_cells: int
    stencil_len: int
    order_c: np.ndarray
    inv_order_c: np.ndarray
    cell_offsets: np.ndarray
    pts_axes: tuple[np.ndarray, ...]
    micro_chunks: ChunkedPointGrid


@dataclass(frozen=True)
class ProxyWindowedList1Plan:
    """Precomputed :math:`B_d` orbit-SVD smooth tables and micro-core sub-cell grid.

    Parameters
    ----------
    dim:
        Spatial dimension.
    tol:
        Target relative accuracy tolerance.
    r_cut:
        Physical short-range cutoff radius :math:`r_{\\mathrm{cut}}`.
    q_ord:
        Per-axis Chebyshev order.
    window:
        Evaluatable leaf-scale
        :class:`~volumential.fmm.unified_boxcode.windows.WindowSplitSpec`.
    modes:
        Euclidean-ball Chebyshev mode multi-indices of shape ``(n_modes, dim)``,
        sorted by :math:`d`-bit parity.
    mode_axes:
        Tuple of contiguous ``int32`` index arrays along each axis.
    canon_ops:
        Per-canonical-orbit operator dictionary (exact :math:`2^d`-block parity
        self operator + Orbit-SVD factors for non-self orbits).
    canon_groups:
        Per-canonical-orbit list of orientation records (source/target box
        indices and :math:`B_d` mode permutations/signs).
    subcell:
        Localized :class:`SubCellGrid` for :math:`r < r_{\\mathrm{cut}}` P2P.
    setup_ms:
        Plan construction time in milliseconds.
    """

    dim: int
    tol: float
    r_cut: float
    q_ord: int
    window: WindowSplitSpec
    modes: np.ndarray
    mode_axes: tuple[np.ndarray, ...]
    canon_ops: dict[tuple[int, ...], dict[str, Any]]
    canon_groups: dict[tuple[int, ...], list[dict[str, Any]]]
    subcell: SubCellGrid
    setup_ms: float


# ---------------------------------------------------------------------------
# 1. Chebyshev Modal Basis & B_d Canonical Orbit Algebra (1D / 2D / 3D)
# ---------------------------------------------------------------------------


def _cheb_nodal_to_modal_1d(q_ord: int) -> np.ndarray:
    """Return 1D Chebyshev-1 nodal-to-modal transform matrix of shape ``(q, q)``."""
    nodes = np.asarray(chebpts1(q_ord), dtype=np.float64)
    v_mat = np.empty((q_ord, q_ord), dtype=np.float64)
    v_mat[:, 0] = 1.0
    if q_ord > 1:
        v_mat[:, 1] = nodes
    for k in range(2, q_ord):
        v_mat[:, k] = 2.0 * nodes * v_mat[:, k - 1] - v_mat[:, k - 2]
    m_mat = (2.0 / q_ord) * v_mat.T
    m_mat[0, :] *= 0.5
    return m_mat


def build_ball_modes(dim: int, q_ord: int) -> np.ndarray:
    """Build :math:`B_d`-invariant Euclidean-ball Chebyshev mode indices.

    Keeps all multi-indices :math:`\\boldsymbol{\\alpha} \\in \\{0, \\dots, q-1\\}^d`
    with :math:`\\|\\boldsymbol{\\alpha}\\|_2 \\le q - 1`, sorted by :math:`d`-bit
    axis parity so self-orbit parity blocks are contiguous.
    """
    if dim not in (1, 2, 3):
        raise ValueError(f"dim must be in (1, 2, 3), got {dim!r}")
    if q_ord < 1:
        raise ValueError(f"q_ord must be >= 1, got {q_ord!r}")
    grids = np.meshgrid(*([np.arange(q_ord)] * dim), indexing="ij")
    idx = np.stack([g.ravel() for g in grids], axis=-1)
    keep = np.sum(idx * idx, axis=-1) <= (q_ord - 1) ** 2 + 1e-12
    modes = idx[keep]
    par = np.zeros(len(modes), dtype=np.int64)
    for a in range(dim):
        par = (par << 1) | (modes[:, a] & 1)
    order = np.argsort(par, kind="stable")
    return np.ascontiguousarray(modes[order], dtype=np.int32)


def _project_nodal_to_modes(
    t_nodal: np.ndarray, dim: int, q_ord: int, modes: np.ndarray
) -> np.ndarray:
    """Separably project a ``(q^d, q^d)`` nodal matrix onto *modes*."""
    m1 = _cheb_nodal_to_modal_1d(q_ord)
    arr = t_nodal.reshape((q_ord,) * (2 * dim))
    for a in range(dim):
        arr = np.moveaxis(np.tensordot(m1, arr, axes=([1], [a])), 0, a)
    for a in range(dim):
        arr = np.moveaxis(np.tensordot(m1, arr, axes=([1], [dim + a])), 0, dim + a)
    flat = arr.reshape(q_ord**dim, q_ord**dim)
    strides = np.array([q_ord ** (dim - 1 - a) for a in range(dim)], dtype=np.int64)
    flat_idx = modes.astype(np.int64) @ strides
    return np.ascontiguousarray(flat[np.ix_(flat_idx, flat_idx)])


def canonical_bd_offset(
    off: tuple[int, ...],
) -> tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]:
    """Canonicalize a List-1 offset in ``{-1, 0, 1}^d`` under :math:`B_d`.

    Returns ``(canon, perm, signs)`` such that
    ``off[perm[a]] * signs[a] == canon[a]`` with ``canon`` sorted descending
    (e.g. ``(0,0,0)``, ``(1,0,0)``, ``(1,1,0)``, ``(1,1,1)`` in 3D).
    """
    dim = len(off)
    abs_vals = [abs(o) for o in off]
    perm = tuple(int(i) for i in sorted(range(dim), key=lambda a: -abs_vals[a]))
    signs = tuple(1 if off[perm[a]] >= 0 else -1 for a in range(dim))
    canon = tuple(abs(off[perm[a]]) for a in range(dim))
    return canon, perm, signs


def _mode_perm_and_signs(
    modes: np.ndarray, perm: tuple[int, ...], signs: tuple[int, ...]
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build forward and inverse Chebyshev mode permutation and sign arrays."""
    dim = modes.shape[1]
    lookup = {tuple(int(v) for v in m): i for i, m in enumerate(modes)}
    n_m = len(modes)
    fwd_perm = np.empty(n_m, dtype=np.int32)
    fwd_sgn = np.empty(n_m, dtype=np.float64)
    for mc in range(n_m):
        k = modes[mc]
        orig_deg = [0] * dim
        s = 1.0
        for a in range(dim):
            orig_deg[perm[a]] = int(k[a])
            if signs[a] < 0 and (int(k[a]) & 1):
                s = -s
        fwd_perm[mc] = lookup[tuple(orig_deg)]
        fwd_sgn[mc] = s
    inv_perm = np.empty(n_m, dtype=np.int32)
    inv_sgn = np.empty(n_m, dtype=np.float64)
    for mc in range(n_m):
        mo = int(fwd_perm[mc])
        inv_perm[mo] = mc
        inv_sgn[mo] = fwd_sgn[mc]
    return fwd_perm, fwd_sgn, inv_perm, inv_sgn


# ---------------------------------------------------------------------------
# 2. Spatial Box Partition & Sub-Cell Micro-Core Grid
# ---------------------------------------------------------------------------


def _build_chunked_point_grid(
    pts_sorted: np.ndarray,
    bucket_offsets: np.ndarray,
    nbr_lists: list[list[int]],
    domain_lo: np.ndarray,
    domain_width: float,
    *,
    r_cut: float | None = None,
    blk: int | None = None,
) -> ChunkedPointGrid:
    """Pack bucket-sorted points into zero-gather ``(n_chunks, blk)`` chunks."""
    n_pts, dim = pts_sorted.shape
    n_buckets = len(bucket_offsets) - 1
    avg_pts = float(n_pts) / max(1, n_buckets)
    if blk is None:
        blk = 32 if avg_pts >= 16.0 else 16

    counts = np.diff(bucket_offsets)
    n_cb = np.maximum(1, (counts + blk - 1) // blk).astype(np.int32)
    n_cb = np.where(counts > 0, n_cb, 0)
    b_cstart = np.zeros(n_buckets + 1, dtype=np.int32)
    b_cstart[1:] = np.cumsum(n_cb)
    n_chunks = int(b_cstart[-1])

    pad_coord = domain_lo - 100.0 * max(domain_width, 1.0)
    chunk_axes = tuple(
        np.full((n_chunks, blk), float(pad_coord[a]), dtype=np.float64)
        for a in range(dim)
    )
    pt_to_slot = np.empty(n_pts, dtype=np.int32)
    c_lo = np.empty((n_chunks, dim), dtype=np.float64)
    c_hi = np.empty((n_chunks, dim), dtype=np.float64)

    for b in range(n_buckets):
        p0 = int(bucket_offsets[b])
        p1 = int(bucket_offsets[b + 1])
        m = p1 - p0
        if m == 0:
            continue
        c0 = int(b_cstart[b])
        nc = int(n_cb[b])
        for ci in range(nc):
            cid = c0 + ci
            s0 = p0 + ci * blk
            s1 = min(p1, s0 + blk)
            ln = s1 - s0
            sub = pts_sorted[s0:s1]
            for a in range(dim):
                chunk_axes[a][cid, :ln] = sub[:, a]
            pt_to_slot[s0:s1] = cid * blk + np.arange(ln, dtype=np.int32)
            c_lo[cid] = sub.min(axis=0)
            c_hi[cid] = sub.max(axis=0)

    # Build neighbor chunk CSR with optional exact chunk-bbox r_cut pruning
    cnbr_chunks: list[np.ndarray] = []
    cnbr_counts = np.empty(n_chunks, dtype=np.int32)
    r_cut2 = (r_cut * r_cut) if r_cut is not None else None

    for b in range(n_buckets):
        c0 = int(b_cstart[b])
        c1 = int(b_cstart[b + 1])
        if c0 == c1:
            continue
        cand_list = [
            np.arange(int(b_cstart[nb]), int(b_cstart[nb + 1]), dtype=np.int32)
            for nb in nbr_lists[b]
            if b_cstart[nb + 1] > b_cstart[nb]
        ]
        cand = (
            np.concatenate(cand_list) if cand_list else np.empty(0, dtype=np.int32)
        )
        for tc in range(c0, c1):
            if r_cut2 is not None and len(cand) > 0:
                d_box = np.maximum(
                    0.0,
                    np.maximum(
                        c_lo[tc][None, :] - c_hi[cand],
                        c_lo[cand] - c_hi[tc][None, :],
                    ),
                )
                keep = cand[np.sum(d_box * d_box, axis=1) < r_cut2]
            else:
                keep = cand
            cnbr_chunks.append(keep)
            cnbr_counts[tc] = len(keep)

    cnbr_offsets = np.zeros(n_chunks + 1, dtype=np.int32)
    cnbr_offsets[1:] = np.cumsum(cnbr_counts)
    cnbr_flat = (
        np.ascontiguousarray(np.concatenate(cnbr_chunks), dtype=np.int32)
        if cnbr_chunks
        else np.empty(0, dtype=np.int32)
    )
    n_pairs_padded = int(cnbr_offsets[-1]) * blk * blk
    return ChunkedPointGrid(
        dim=dim,
        blk=blk,
        n_chunks=n_chunks,
        chunk_axes=chunk_axes,
        chunk_nbrs=Rows(cnbr_flat, offsets=cnbr_offsets),
        pt_to_slot=pt_to_slot,
        n_pairs_padded=n_pairs_padded,
    )


@lru_cache(maxsize=64)
def _fit_2d_bessel_poly(
    kernel_type: Literal["yukawa", "helmholtz"],
    param: float,
    r_max: float,
    deg: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit exact Chebyshev polynomials for 2D Bessel kernels on ``r^2/r_max^2``."""
    n_samp = max(48, 3 * deg + 8)
    z_nodes = np.asarray(chebpts1(n_samp), dtype=np.float64)
    s = 0.5 * (z_nodes + 1.0)
    r = r_max * np.sqrt(s)
    pr = param * r

    if kernel_type == "yukawa":
        f_log = special.i0(pr)
        f_reg = (1.0 / (2.0 * math.pi)) * special.k0(pr) + (
            1.0 / (4.0 * math.pi)
        ) * np.log(s) * f_log
    else:
        f_log = special.j0(pr)
        f_reg = (-0.25) * special.y0(pr) + (
            1.0 / (4.0 * math.pi)
        ) * np.log(s) * f_log

    def _to_mono(vals: np.ndarray) -> np.ndarray:
        c_cheb = chebfit(z_nodes, vals, deg)
        p_z = cheb2poly(c_cheb)
        p_s = np.polynomial.Polynomial(p_z)(np.polynomial.Polynomial([-1.0, 2.0]))
        out = np.zeros(deg + 1, dtype=np.float64)
        cf = p_s.coef
        out[: min(len(cf), deg + 1)] = cf[: min(len(cf), deg + 1)]
        return np.ascontiguousarray(out, dtype=np.float64)

    return _to_mono(f_log), _to_mono(f_reg)


_POLY3D_DEGS: tuple[int, ...] = (2, 4, 6, 8, 10, 12, 14, 16, 18)


def _eval_estrin_np(z: np.ndarray, coef: np.ndarray) -> np.ndarray:
    """Evaluate centered polynomial ``P_even(z^2) + z * P_odd(z^2)`` in NumPy."""
    n_c = len(coef)
    if n_c <= 1:
        return np.full_like(z, coef[0])
    if n_c == 2:
        return coef[0] + z * coef[1]
    z2 = z * z
    last_e = n_c - 1 if (n_c - 1) % 2 == 0 else n_c - 2
    ve = np.full_like(z, coef[last_e])
    for d in range(last_e - 2, -1, -2):
        ve = ve * z2 + coef[d]
    last_o = n_c - 1 if (n_c - 1) % 2 == 1 else n_c - 2
    vo = np.full_like(z, coef[last_o])
    for d in range(last_o - 2, 0, -2):
        vo = vo * z2 + coef[d]
    return ve + z * vo


def _fit_centered_mono(
    z_samp: np.ndarray, vals: np.ndarray, deg: int
) -> np.ndarray:
    """Fit Chebyshev polynomial on ``z in [-1, 1]`` and return monomials in ``z``."""
    c_cheb = chebfit(z_samp, vals, deg)
    c_mono = cheb2poly(c_cheb)
    out = np.zeros(deg + 1, dtype=np.float64)
    n_copy = min(len(c_mono), deg + 1)
    out[:n_copy] = c_mono[:n_copy]
    return np.ascontiguousarray(out, dtype=np.float64)


@lru_cache(maxsize=128)
def _fit_3d_yukawa_poly(
    param: float,
    r_max: float,
    target_err: float,
) -> tuple[np.ndarray, int, float]:
    """Fit centered Chebyshev/Estrin polynomial for ``exp(-param * r)``.

    Uses exact squaring reduction ``exp(-u) = (exp(-u / 2^n_sq))^(2^n_sq)`` when
    ``u_max = param * r_max > 4.0`` so a single register-resident polynomial
    achieves ``< target_err`` relative error with zero ``exp@PLT`` calls.
    """
    u_max = abs(float(param)) * float(r_max)
    n_sq = 0 if u_max <= 4.0 else max(1, math.ceil(math.log2(u_max / 4.0)))
    z_test = np.linspace(-1.0, 1.0, 129, dtype=np.float64)
    u_test = 0.5 * u_max * (z_test + 1.0)
    ref = np.exp(-u_test)

    best_poly: np.ndarray | None = None
    best_sq = n_sq
    best_err = float("inf")

    for sq in (n_sq, n_sq + 1):
        scale_sq = float(1 << sq)
        v_max = u_max / scale_sq
        for deg in _POLY3D_DEGS:
            n_samp = max(64, 4 * deg + 8)
            z_samp = np.asarray(chebpts1(n_samp), dtype=np.float64)
            v_samp = 0.5 * v_max * (z_samp + 1.0)
            poly = _fit_centered_mono(z_samp, np.exp(-v_samp), deg)
            y = _eval_estrin_np(z_test, poly)
            for _ in range(sq):
                y = y * y
            rel_err = float(
                np.max(np.abs(y - ref) / np.maximum(ref, 1e-300))
            )
            if rel_err < best_err:
                best_poly = poly
                best_sq = sq
                best_err = rel_err
            if rel_err <= target_err:
                return poly, sq, rel_err

    assert best_poly is not None
    return best_poly, best_sq, best_err


@lru_cache(maxsize=128)
def _fit_3d_helmholtz_poly(
    param: float,
    r_max: float,
    target_err: float,
) -> tuple[np.ndarray, np.ndarray, int, float]:
    """Fit centered even Chebyshev/Estrin polynomials for 3D Helmholtz.

    - For ``u_max = param * r_max <= 9.0`` (``use_range_reduce = 0``), fits
      ``cos(k r)`` and ``sin(k r) / r = k * sinc(k r)`` directly in
      ``z = 2 (r^2 / r_max^2) - 1`` (even symmetry -> half the degree, zero
      dependence on ``sqrt(r^2)``, and zero division by ``r`` for ``sin``!).
    - For ``u_max > 9.0`` (``use_range_reduce = 1``), fits ``cos(t)`` and
      ``sin(t) / t`` on the Cody--Waite reduced interval ``t in [-pi, pi]``
      in ``z = 2 (t^2 / pi^2) - 1`` so arbitrary high wavenumbers stay
      register-resident with zero ``cos@PLT``/``sin@PLT`` calls.
    """
    k_val = abs(float(param))
    u_max = k_val * float(r_max)
    use_rr = 1 if u_max > 9.0 else 0
    z_test = np.linspace(-1.0, 1.0, 129, dtype=np.float64)
    s_test = np.maximum(0.5 * (z_test + 1.0), 0.0)

    if use_rr == 0:
        u_test = u_max * np.sqrt(s_test)
        ref_c = np.cos(u_test)
        ref_s = np.sin(u_test)
        degs = _POLY3D_DEGS
    else:
        u_test = math.pi * np.sqrt(s_test)
        ref_c = np.cos(u_test)
        ref_s = np.sin(u_test)
        degs = (4, 6, 8, 10, 12)

    best_pc: np.ndarray | None = None
    best_ps: np.ndarray | None = None
    best_err = float("inf")

    for deg in degs:
        n_samp = max(64, 4 * deg + 8)
        z_samp = np.asarray(chebpts1(n_samp), dtype=np.float64)
        s_samp = np.maximum(0.5 * (z_samp + 1.0), 0.0)
        if use_rr == 0:
            u_samp = u_max * np.sqrt(s_samp)
            pc = _fit_centered_mono(z_samp, np.cos(u_samp), deg)
            ps = _fit_centered_mono(
                z_samp, k_val * np.sinc(u_samp / math.pi), deg
            )
            ec = float(np.max(np.abs(_eval_estrin_np(z_test, pc) - ref_c)))
            es = float(
                np.max(
                    np.abs(
                        (u_test / max(k_val, 1e-300))
                        * _eval_estrin_np(z_test, ps)
                        - ref_s
                    )
                )
            )
        else:
            t_samp = math.pi * np.sqrt(s_samp)
            pc = _fit_centered_mono(z_samp, np.cos(t_samp), deg)
            ps = _fit_centered_mono(z_samp, np.sinc(t_samp / math.pi), deg)
            ec = float(np.max(np.abs(_eval_estrin_np(z_test, pc) - ref_c)))
            es = float(
                np.max(np.abs(u_test * _eval_estrin_np(z_test, ps) - ref_s))
            )
        err = max(ec, es)
        if err < best_err:
            best_pc = pc
            best_ps = ps
            best_err = err
        if err <= target_err:
            return pc, ps, use_rr, err

    assert best_pc is not None and best_ps is not None
    return best_pc, best_ps, use_rr, best_err


def build_box_partition(
    points: np.ndarray,
    *,
    level: int,
    domain_lo: np.ndarray | None = None,
    domain_width: float | None = None,
) -> BoxPartition:
    """Partition an unstructured ``(n_pts, dim)`` cloud into uniform leaf boxes."""
    pts = np.asarray(points, dtype=np.float64)
    if pts.ndim == 1:
        pts = pts[:, None]
    if pts.ndim != 2 or pts.shape[1] not in (1, 2, 3):
        raise ValueError(
            f"points must have shape (n_pts, dim) with dim in 1..3, got {pts.shape}"
        )
    if level < 0:
        raise ValueError(f"level must be >= 0, got {level!r}")

    n_pts, dim = pts.shape
    if domain_lo is None or domain_width is None:
        lo_raw = pts.min(axis=0)
        hi_raw = pts.max(axis=0)
        span = float(np.max(hi_raw - lo_raw))
        width = max(span * 1.02, 1e-6)
        center = 0.5 * (lo_raw + hi_raw)
        lo = center - 0.5 * width
    else:
        lo = np.asarray(domain_lo, dtype=np.float64).reshape(dim)
        width = float(domain_width)

    n_side = 1 << int(level)
    h = width / n_side
    ijk = np.clip(np.floor((pts - lo[None, :]) / h).astype(np.int64), 0, n_side - 1)
    strides = np.array([n_side ** (dim - 1 - a) for a in range(dim)], dtype=np.int64)
    flat_box = ijk @ strides

    order = np.argsort(flat_box, kind="stable")
    inv_order = np.empty_like(order)
    inv_order[order] = np.arange(n_pts)
    pts_sorted = np.ascontiguousarray(pts[order], dtype=np.float64)
    flat_sorted = flat_box[order]

    uniq_flat, first_idx, _ = np.unique(
        flat_sorted, return_index=True, return_counts=True
    )
    n_boxes = len(uniq_flat)
    box_offsets = np.zeros(n_boxes + 1, dtype=np.int32)
    box_offsets[:-1] = first_idx
    box_offsets[-1] = n_pts

    # Recover integer grid coordinates of each non-empty leaf
    box_ijk = np.empty((n_boxes, dim), dtype=np.int32)
    rem = uniq_flat.copy()
    for a in range(dim):
        box_ijk[:, a] = (rem // strides[a]).astype(np.int32)
        rem = rem % strides[a]
    box_centers = np.ascontiguousarray(
        lo[None, :] + (box_ijk + 0.5) * h, dtype=np.float64
    )

    # Map flat grid id -> non-empty box id
    grid_lookup = {int(f): i for i, f in enumerate(uniq_flat)}
    nbr_lists: list[list[int]] = [[] for _ in range(n_boxes)]
    offset_pairs: dict[tuple[int, ...], tuple[np.ndarray, np.ndarray]] = {}

    for off in product((-1, 0, 1), repeat=dim):
        s_coords = box_ijk.astype(np.int64) + np.array(off, dtype=np.int64)[None, :]
        valid = np.all((s_coords >= 0) & (s_coords < n_side), axis=1)
        t_cand = np.where(valid)[0]
        if len(t_cand) == 0:
            offset_pairs[off] = (
                np.empty(0, dtype=np.int32),
                np.empty(0, dtype=np.int32),
            )
            continue
        s_flat = s_coords[t_cand] @ strides
        s_matched = []
        t_matched = []
        for tb, sf in zip(t_cand, s_flat, strict=False):
            sb = grid_lookup.get(int(sf), -1)
            if sb >= 0:
                s_matched.append(sb)
                t_matched.append(int(tb))
                nbr_lists[int(tb)].append(sb)
        offset_pairs[off] = (
            np.asarray(s_matched, dtype=np.int32),
            np.asarray(t_matched, dtype=np.int32),
        )

    direct_chunks = _build_chunked_point_grid(
        pts_sorted,
        box_offsets,
        nbr_lists,
        lo,
        float(width),
        r_cut=None,
    )
    pts_axes = tuple(np.ascontiguousarray(pts_sorted[:, a]) for a in range(dim))
    pt_box = np.ascontiguousarray(
        np.repeat(np.arange(n_boxes, dtype=np.int32), np.diff(box_offsets)),
        dtype=np.int32,
    )
    box_pids = Rows(np.arange(n_pts, dtype=np.int32), offsets=box_offsets)
    return BoxPartition(
        dim=dim,
        level=int(level),
        n_side=n_side,
        h=float(h),
        domain_lo=lo,
        domain_width=float(width),
        order=order,
        inv_order=inv_order,
        pts_sorted=pts_sorted,
        pts_axes=pts_axes,
        box_offsets=box_offsets,
        pt_box=pt_box,
        box_pids=box_pids,
        box_centers=box_centers,
        box_ijk=box_ijk,
        direct_chunks=direct_chunks,
        offset_pairs=offset_pairs,
        n_boxes=n_boxes,
        avg_leaf_density=float(n_pts / max(1, n_boxes)),
    )


def _build_subcell_grid(
    partition: BoxPartition, r_cut: float, sub_div: int = 2
) -> SubCellGrid:
    """Build sub-bucketed spatial cell grid with exact cell-bbox distance pruning."""
    dim = partition.dim
    pts = partition.pts_sorted
    n_pts = len(pts)
    c_width = r_cut / sub_div
    n_c = max(1, math.ceil(partition.domain_width / c_width))
    ijk = np.clip(
        np.floor((pts - partition.domain_lo[None, :]) / c_width).astype(np.int64),
        0,
        n_c - 1,
    )
    strides = np.array([n_c ** (dim - 1 - a) for a in range(dim)], dtype=np.int64)
    flat_c = ijk @ strides

    order_c = np.argsort(flat_c, kind="stable")
    inv_order_c = np.empty_like(order_c)
    inv_order_c[order_c] = np.arange(n_pts)
    pts_c = np.ascontiguousarray(pts[order_c], dtype=np.float64)
    flat_sorted = flat_c[order_c]

    uniq_c, first_c, _ = np.unique(
        flat_sorted, return_index=True, return_counts=True
    )
    n_cells = len(uniq_c)
    cell_offsets = np.zeros(n_cells + 1, dtype=np.int32)
    cell_offsets[:-1] = first_c
    cell_offsets[-1] = n_pts

    cell_ijk = np.empty((n_cells, dim), dtype=np.int64)
    rem = uniq_c.copy()
    for a in range(dim):
        cell_ijk[:, a] = rem // strides[a]
        rem = rem % strides[a]

    # Sphere-pruned sub-cell neighbor stencil (scale-relative tolerance)
    stencil = []
    r_cut2_lim = r_cut * r_cut * (1.0 + 1e-12)
    for off in product(range(-sub_div, sub_div + 1), repeat=dim):
        g2 = sum((max(0, abs(o) - 1) * c_width) ** 2 for o in off)
        if g2 < r_cut2_lim:
            stencil.append(off)

    cell_lookup = {int(f): i for i, f in enumerate(uniq_c)}
    nbr_lists: list[list[int]] = [[] for _ in range(n_cells)]
    for off in stencil:
        s_coords = cell_ijk + np.array(off, dtype=np.int64)[None, :]
        valid = np.all((s_coords >= 0) & (s_coords < n_c), axis=1)
        t_cand = np.where(valid)[0]
        if len(t_cand) == 0:
            continue
        s_flat = s_coords[t_cand] @ strides
        for tc, sf in zip(t_cand, s_flat, strict=False):
            sc = cell_lookup.get(int(sf), -1)
            if sc >= 0:
                nbr_lists[int(tc)].append(sc)

    micro_chunks = _build_chunked_point_grid(
        pts_c,
        cell_offsets,
        nbr_lists,
        partition.domain_lo,
        partition.domain_width,
        r_cut=r_cut,
    )
    pts_axes = tuple(np.ascontiguousarray(pts_c[:, a]) for a in range(dim))
    return SubCellGrid(
        dim=dim,
        n_cells=n_cells,
        stencil_len=len(stencil),
        order_c=order_c,
        inv_order_c=inv_order_c,
        cell_offsets=cell_offsets,
        pts_axes=pts_axes,
        micro_chunks=micro_chunks,
    )


# ---------------------------------------------------------------------------
# 3. Calibrated Auto Crossover Selection
# ---------------------------------------------------------------------------


def select_list1_mode(
    dim: int,
    avg_leaf_density: float,
    tol: float,
    *,
    kernel_type: KernelKind = "laplace",
    n_rhs: int = 1,
) -> Literal["proxy_windowed", "direct_p2p"]:
    """Select ``"proxy_windowed"`` vs ``"direct_p2p"`` from SOTA-SIMD crossovers.

    Calibrated from 32-thread AVX-512 zero-gather chunked SIMD ablations
    (comparing against zero-gather contiguous SIMD direct P2P achieving
    53--71 Gpairs/s in FP64 / ~160 Gpairs/s in FP32 on 3D Laplace, and
    30--67 Gpairs/s in FP64 / 58--142 Gpairs/s in FP32 on 3D Yukawa and
    3D Helmholtz via register-resident Chebyshev/Estrin direct P2P):

    - **3D Laplace**: zero-gather SIMD direct P2P wins across all normal leaf
      densities (:math:`s \\le 256`); ``"auto"`` honestly routes to
      ``"direct_p2p"`` unless leaves are extremely dense (:math:`s \\ge 512` at
      ``tol=1e-3``, :math:`s \\ge 1024` at ``tol=1e-6``, :math:`s \\ge 2048` at
      ``tol=1e-9``).
    - **3D Yukawa / Helmholtz**: zero-gather Chebyshev/Estrin direct P2P
      eliminates scalar ``exp``/``cos``/``sin`` calls and shifts the crossover
      to dense leaves: ``s* = 384 / 1024 / 1792`` for 3D Yukawa and
      ``s* = 512 / 1024 / 1792`` for 3D Helmholtz at
      ``tol = 1e-3 / 1e-6 / 1e-9`` (raised by ``2.5x`` for multi-RHS where
      direct P2P amortizes kernel evaluations across RHS).
    - **2D Yukawa / Helmholtz**: ``"proxy_windowed"`` beats SIMD
      polynomial-Bessel direct P2P above ``s* = 48 / 96 / 112`` (and beats
      scalar ``libm j0/y0`` at all densities).
    - **2D Laplace**: ``"direct_p2p"`` wins for single-RHS below
      ``s* = 320..512``; multi-RHS dense curves favor ``"proxy_windowed"``
      above ``s* = 128``.
    """
    digits = max(2.0, -math.log10(max(tol, 1e-14)))
    is_transcendental = kernel_type in ("yukawa", "helmholtz")
    if dim == 3:
        if is_transcendental:
            if digits <= 3.5:
                s_star = 384.0 if kernel_type == "yukawa" else 512.0
            elif digits <= 6.5:
                s_star = 1024.0
            else:
                s_star = 1792.0
            if n_rhs > 1:
                s_star *= 2.5
        elif digits <= 3.5:
            s_star = 512.0
        elif digits <= 6.5:
            s_star = 1024.0
        else:
            s_star = 2048.0
    elif dim == 2:
        if is_transcendental:
            if digits <= 3.5:
                s_star = 48.0
            elif digits <= 6.5:
                s_star = 96.0
            else:
                s_star = 112.0
            if n_rhs > 1:
                s_star *= 2.0
        elif n_rhs >= 4:
            s_star = 128.0
        elif digits <= 3.5:
            s_star = 320.0
        elif digits <= 6.5:
            s_star = 400.0
        else:
            s_star = 512.0
    else:
        s_star = 32.0 if is_transcendental else 64.0

    return "proxy_windowed" if avg_leaf_density >= s_star else "direct_p2p"


# ---------------------------------------------------------------------------
# 4. Proxy-Volume List-1 Plan Builder & Execution (loopty-c & opencl)
# ---------------------------------------------------------------------------


def _pack_orbit_real_block(
    t_mat: np.ndarray,
    par_slices: list[tuple[int, int]],
    *,
    is_self: bool,
    svd_tol: float,
) -> dict[str, Any]:
    """Pack a single canonical orbit matrix (self parity blocks or Orbit-SVD)."""
    n_m = t_mat.shape[0]
    if is_self:
        blocks = []
        for s0, s1 in par_slices:
            bsz = s1 - s0
            n_pad = ((bsz + 15) // 16) * 16
            b_pad = np.zeros((bsz, n_pad), dtype=np.float64)
            b_pad[:, :bsz] = t_mat[s0:s1, s0:s1].T
            blocks.append((bsz, n_pad, np.ascontiguousarray(b_pad)))
        return {"kind": "parity_self", "slices": par_slices, "blocks_t": blocks}

    u_mat, s_vals, vt_mat = np.linalg.svd(t_mat, full_matrices=False)
    s0_val = float(s_vals[0]) if len(s_vals) > 0 and s_vals[0] > 0.0 else 1.0
    rank = max(1, int(np.sum(s_vals > svd_tol * s0_val)))
    r_pad = ((rank + 15) // 16) * 16
    m_pad = ((n_m + 15) // 16) * 16
    v_pad = np.zeros((n_m, r_pad), dtype=np.float64)
    v_pad[:, :rank] = vt_mat[:rank, :].T
    us_pad = np.zeros((r_pad, m_pad), dtype=np.float64)
    us_pad[:rank, :n_m] = (u_mat[:, :rank] * s_vals[None, :rank]).T
    return {
        "kind": "svd",
        "rank": rank,
        "r_pad": r_pad,
        "m_pad": m_pad,
        "V_pad": np.ascontiguousarray(v_pad),
        "US_pad": np.ascontiguousarray(us_pad),
    }


def build_proxy_list1_plan(
    partition: BoxPartition,
    *,
    tol: float = 1e-6,
    kernel_type: KernelKind = "laplace",
    param: float = 0.0,
    window_kind: WindowKind = "pswf0",
    r_cut_ratio: float | None = None,
    q_ord: int | None = None,
    beta: float | None = None,
    poly_deg: int | None = None,
    sub_div: int = 2,
) -> ProxyWindowedList1Plan:
    """Build :math:`B_d` Orbit-SVD smooth tables and micro-core sub-cells."""
    t0 = time.perf_counter()
    dim = partition.dim
    h = partition.h
    sel = select_window_parameters(
        dim,
        tol,
        kernel_type=kernel_type,
        param_h=abs(param) * h,
        window_kind=window_kind,
    )
    eff_rcut_ratio = sel.r_cut_ratio if r_cut_ratio is None else float(r_cut_ratio)
    if not (0.0 < eff_rcut_ratio <= 1.0):
        raise ValueError(
            f"r_cut_ratio must lie in (0, 1] to fit inside List 1, "
            f"got {eff_rcut_ratio!r}"
        )
    eff_q = sel.q_ord if q_ord is None else int(q_ord)
    if eff_q < 1:
        raise ValueError(f"q_ord must be >= 1, got {eff_q!r}")
    if eff_q**dim > MAX_PROXY_NODAL_POINTS:
        raise ValueError(
            f"Proxy nodal grid q_ord**dim={eff_q**dim} exceeds "
            f"MAX_PROXY_NODAL_POINTS={MAX_PROXY_NODAL_POINTS}; "
            f"use list1_mode='direct_p2p' or refine the tree level"
        )
    eff_beta = sel.beta if beta is None else float(beta)
    eff_deg = sel.poly_deg if poly_deg is None else int(poly_deg)
    r_cut = eff_rcut_ratio * h

    win = build_window_split(
        dim=dim,
        kernel_type=kernel_type,
        r_cut=r_cut,
        window_kind=window_kind,
        beta=eff_beta,
        param=param,
        poly_deg=eff_deg,
    )

    modes = build_ball_modes(dim, eff_q)
    mode_axes = tuple(
        np.ascontiguousarray(modes[:, a], dtype=np.int32) for a in range(dim)
    )

    par = np.zeros(len(modes), dtype=np.int64)
    for a in range(dim):
        par = (par << 1) | (modes[:, a] & 1)
    par_slices: list[tuple[int, int]] = []
    for p in range(1 << dim):
        idx = np.where(par == p)[0]
        if len(idx) > 0:
            par_slices.append((int(idx[0]), int(idx[-1]) + 1))

    # Canonical B_d orbits: (0,..0), (1,0,..), ..., (1,..1) -> only d + 1 orbits!
    canon_reps = [tuple([1] * k + [0] * (dim - k)) for k in range(dim + 1)]
    zero_off = (0,) * dim
    canon_groups: dict[tuple[int, ...], list[dict[str, Any]]] = {
        c: [] for c in canon_reps if c != zero_off
    }
    for off, (s_idx, t_idx) in partition.offset_pairs.items():
        if off == zero_off or len(s_idx) == 0:
            continue
        canon, perm, signs = canonical_bd_offset(off)
        fp, fs, ip, isg = _mode_perm_and_signs(modes, perm, signs)
        canon_groups[canon].append(
            {
                "off": off,
                "s_idx": s_idx,
                "t_idx": t_idx,
                "fwd_perm": fp,
                "fwd_sgn": fs,
                "inv_perm": ip,
                "inv_sgn": isg,
            }
        )

    nodes_1d = np.asarray(chebpts1(eff_q), dtype=np.float64)
    meshes = np.meshgrid(*([nodes_1d] * dim), indexing="ij")
    grid0 = 0.5 * h * np.stack([m.ravel() for m in meshes], axis=-1)

    svd_tol = 0.25 * tol
    canon_ops: dict[tuple[int, ...], dict[str, Any]] = {}
    for canon in canon_reps:
        is_self = canon == zero_off
        if not is_self and not canon_groups[canon]:
            continue
        grid1 = grid0 + h * np.array(canon, dtype=np.float64)[None, :]
        dist = cdist(grid0, grid1)
        t_nodal = win.eval_smooth(dist)
        if win.is_complex:
            t_re = _project_nodal_to_modes(np.real(t_nodal), dim, eff_q, modes)
            t_im = _project_nodal_to_modes(np.imag(t_nodal), dim, eff_q, modes)
            canon_ops[canon] = {
                "is_complex": True,
                "re": _pack_orbit_real_block(
                    t_re, par_slices, is_self=is_self, svd_tol=svd_tol
                ),
                "im": _pack_orbit_real_block(
                    t_im, par_slices, is_self=is_self, svd_tol=svd_tol
                ),
            }
        else:
            t_re = _project_nodal_to_modes(
                np.asarray(t_nodal, dtype=np.float64), dim, eff_q, modes
            )
            canon_ops[canon] = {
                "is_complex": False,
                "re": _pack_orbit_real_block(
                    t_re, par_slices, is_self=is_self, svd_tol=svd_tol
                ),
            }

    subcell = _build_subcell_grid(partition, r_cut=r_cut, sub_div=sub_div)
    setup_ms = (time.perf_counter() - t0) * 1e3

    return ProxyWindowedList1Plan(
        dim=dim,
        tol=float(tol),
        r_cut=float(r_cut),
        q_ord=int(eff_q),
        window=win,
        modes=modes,
        mode_axes=mode_axes,
        canon_ops=canon_ops,
        canon_groups=canon_groups,
        subcell=subcell,
        setup_ms=setup_ms,
    )


def _run_gemm_c(mat_a: np.ndarray, mat_b: np.ndarray, mat_c: np.ndarray) -> None:
    """Execute register-tiled AVX-512 Loopty GEMM with clean tail fallback."""
    m_rows, k_cols = mat_a.shape
    _, n_cols = mat_b.shape
    tm, tn = 6, 16
    if m_rows >= tm and n_cols >= tn and (n_cols % tn == 0):
        n_g = m_rows // tm
        m_main = n_g * tm
        n_gn = n_cols // tn
        compile_tiled_gemm_c("float64", tm, tn)(
            n_gn,
            mat_a[:m_main].reshape(n_g, tm, k_cols),
            mat_b,
            mat_c[:m_main].reshape(n_g, tm, n_cols),
        )
        if m_main < m_rows:
            compile_dense_gemm_c("float64")(mat_a[m_main:], mat_b, mat_c[m_main:])
    else:
        compile_dense_gemm_c("float64")(mat_a, mat_b, mat_c)


def _run_gemm_opencl(
    queue: cl.CommandQueue, transform: str, mat_a: np.ndarray, mat_b: np.ndarray
) -> np.ndarray:
    """Execute Loopty OpenCL dense GEMM on *queue*."""
    _, cla = _require_pyopencl()
    m_rows, _ = mat_a.shape
    _, n_cols = mat_b.shape
    a_dev = to_cl(queue, mat_a)
    b_dev = to_cl(queue, mat_b)
    c_dev = cla.empty(queue, (m_rows, n_cols), dtype=np.float64)
    evt = launch_opencl_2d(
        unified_dense_gemm_schedule,
        queue,
        transform,
        n_cols,
        m_rows,
        np.dtype(np.float64),
        {"mat_a": a_dev, "mat_b": b_dev, "mat_c": c_dev},
    )
    evt.wait()
    return np.asarray(to_host(queue, c_dev), dtype=np.float64)


def _apply_real_smooth_orbits(
    q_modes: np.ndarray,
    plan: ProxyWindowedList1Plan,
    op_key: Literal["re", "im"],
    *,
    backend: Literal["loopty-c", "opencl"],
    queue: cl.CommandQueue | None,
    transform: str,
) -> np.ndarray:
    """Apply all canonical :math:`B_d` smooth List-1 orbits to a real modal array."""
    n_boxes, n_m = q_modes.shape
    u_modes = np.zeros((n_boxes, n_m), dtype=np.float64)
    zero_off = (0,) * plan.dim
    self_op = plan.canon_ops[zero_off][op_key]

    if backend == "loopty-c":
        for (s0, s1), (bsz, n_pad, blk_pad) in zip(
            self_op["slices"], self_op["blocks_t"], strict=False
        ):
            q_sub = np.ascontiguousarray(q_modes[:, s0:s1])
            u_pad = np.empty((n_boxes, n_pad), dtype=np.float64)
            _run_gemm_c(q_sub, blk_pad, u_pad)
            u_modes[:, s0:s1] += u_pad[:, :bsz]

        gather_c = compile_orbit_gather_c("float64")
        scatter_c = compile_orbit_scatter_c("float64")
        for canon, ops in plan.canon_groups.items():
            if not ops:
                continue
            cop = plan.canon_ops[canon][op_key]
            tot_pairs = sum(len(op["s_idx"]) for op in ops)
            x_panel = np.empty((tot_pairs, n_m), dtype=np.float64)
            off_p = 0
            slices_p = []
            for op in ops:
                np_i = len(op["s_idx"])
                gather_c(
                    q_modes,
                    op["s_idx"],
                    op["fwd_perm"],
                    op["fwd_sgn"],
                    x_panel[off_p : off_p + np_i],
                )
                slices_p.append((off_p, off_p + np_i, op))
                off_p += np_i
            z_panel = np.empty((tot_pairs, cop["r_pad"]), dtype=np.float64)
            y_panel = np.empty((tot_pairs, cop["m_pad"]), dtype=np.float64)
            _run_gemm_c(x_panel, cop["V_pad"], z_panel)
            _run_gemm_c(z_panel, cop["US_pad"], y_panel)
            y_unpad = np.ascontiguousarray(y_panel[:, :n_m])
            for p0, p1, op in slices_p:
                scatter_c(
                    y_unpad[p0:p1],
                    op["t_idx"],
                    op["inv_perm"],
                    op["inv_sgn"],
                    u_modes,
                )
        return u_modes

    # backend == "opencl"
    assert queue is not None
    dt = np.dtype(np.float64)
    for (s0, s1), (bsz, _, blk_pad) in zip(
        self_op["slices"], self_op["blocks_t"], strict=False
    ):
        q_sub = np.ascontiguousarray(q_modes[:, s0:s1])
        u_pad = _run_gemm_opencl(queue, transform, q_sub, blk_pad)
        u_modes[:, s0:s1] += u_pad[:, :bsz]

    _, cla = _require_pyopencl()
    q_dev = to_cl(queue, q_modes)
    u_dev = to_cl(queue, u_modes)
    for canon, ops in plan.canon_groups.items():
        if not ops:
            continue
        cop = plan.canon_ops[canon][op_key]
        v_dev = to_cl(queue, cop["V_pad"])
        us_dev = to_cl(queue, cop["US_pad"])
        for op in ops:
            np_i = len(op["s_idx"])
            x_dev = cla.empty(queue, (np_i, n_m), dtype=dt)
            e1 = launch_opencl_2d(
                unified_orbit_gather_schedule,
                queue,
                transform,
                n_m,
                np_i,
                dt,
                {
                    "q_in": q_dev,
                    "sbox_idx": to_cl(queue, op["s_idx"]),
                    "perm": to_cl(queue, op["fwd_perm"]),
                    "sgn": to_cl(queue, op["fwd_sgn"]),
                    "x_pack": x_dev,
                },
            )
            e1.wait()
            z_dev = cla.empty(queue, (np_i, cop["r_pad"]), dtype=dt)
            e2 = launch_opencl_2d(
                unified_dense_gemm_schedule,
                queue,
                transform,
                cop["r_pad"],
                np_i,
                dt,
                {"mat_a": x_dev, "mat_b": v_dev, "mat_c": z_dev},
            )
            e2.wait()
            y_dev = cla.empty(queue, (np_i, cop["m_pad"]), dtype=dt)
            e3 = launch_opencl_2d(
                unified_dense_gemm_schedule,
                queue,
                transform,
                cop["m_pad"],
                np_i,
                dt,
                {"mat_a": z_dev, "mat_b": us_dev, "mat_c": y_dev},
            )
            e3.wait()
            y_unpad = to_cl(queue, np.asarray(to_host(queue, y_dev))[:, :n_m])
            e4 = launch_opencl_2d(
                unified_orbit_scatter_schedule,
                queue,
                transform,
                n_m,
                np_i,
                dt,
                {
                    "y_pack": y_unpad,
                    "tbox_idx": to_cl(queue, op["t_idx"]),
                    "inv_perm": to_cl(queue, op["inv_perm"]),
                    "inv_sgn": to_cl(queue, op["inv_sgn"]),
                    "u_out": u_dev,
                },
            )
            e4.wait()
    return np.asarray(to_host(queue, u_dev), dtype=np.float64)


def build_cheb_tables_c(
    partition: BoxPartition, q_ord: int
) -> tuple[np.ndarray, ...]:
    """Evaluate per-axis 1D Chebyshev tables ``T_0..T_{q-1}`` once per point."""
    n_pts = len(partition.pts_sorted)
    inv_hh = np.float64(2.0 / partition.h)
    one = np.float64(1.0)
    two = np.float64(2.0)
    fn_tab = compile_cheb_table_c(q_ord, "float64")
    tables: list[np.ndarray] = []
    for a in range(partition.dim):
        t_ax = np.empty((n_pts, q_ord), dtype=np.float64)
        c_ax = np.ascontiguousarray(partition.box_centers[:, a], dtype=np.float64)
        fn_tab(partition.pts_axes[a], c_ax, partition.pt_box, inv_hh, one, two, t_ax)
        tables.append(t_ax)
    return tuple(tables)


def _run_anterp_real(
    partition: BoxPartition,
    plan: ProxyWindowedList1Plan,
    w_real: np.ndarray,
    *,
    backend: Literal["loopty-c", "opencl"],
    queue: cl.CommandQueue | None,
    transform: str,
    cheb_tables: tuple[np.ndarray, ...] | None = None,
) -> np.ndarray:
    """Anterpolate a real point-weight array onto leaf Chebyshev modes."""
    dim = partition.dim
    n_boxes = partition.n_boxes
    n_m = len(plan.modes)
    inv_hh = 2.0 / partition.h
    q_out = np.empty((n_boxes, n_m), dtype=np.float64)

    if backend == "loopty-c":
        tabs = (
            build_cheb_tables_c(partition, plan.q_ord)
            if cheb_tables is None
            else cheb_tables
        )
        fn = compile_anterpolate_tab_c(dim, "float64")
        w_rows = Rows(w_real, offsets=partition.box_offsets)
        zero = np.float64(0.0)
        if dim == 1:
            fn(tabs[0], w_rows, partition.box_pids, plan.mode_axes[0], zero, q_out)
        elif dim == 2:
            fn(
                tabs[0],
                tabs[1],
                w_rows,
                partition.box_pids,
                plan.mode_axes[0],
                plan.mode_axes[1],
                zero,
                q_out,
            )
        else:
            fn(
                tabs[0],
                tabs[1],
                tabs[2],
                w_rows,
                partition.box_pids,
                plan.mode_axes[0],
                plan.mode_axes[1],
                plan.mode_axes[2],
                zero,
                q_out,
            )
        return q_out

    _, cla = _require_pyopencl()
    assert queue is not None
    dt = np.dtype(np.float64)
    offs_dev = to_cl(queue, partition.box_offsets)
    q_dev = cla.empty(queue, (n_boxes, n_m), dtype=dt)
    args: dict[str, Any] = {
        "pts_x": Rows(to_cl(queue, partition.pts_axes[0]), offsets=offs_dev),
        "weights": Rows(to_cl(queue, w_real), offsets=offs_dev),
        "box_centers": to_cl(queue, partition.box_centers),
        "mode_ix": to_cl(queue, plan.mode_axes[0]),
        "inv_half_h": np.float64(inv_hh),
        "q_out": q_dev,
    }
    if dim >= 2:
        args["pts_y"] = Rows(to_cl(queue, partition.pts_axes[1]), offsets=offs_dev)
        args["mode_iy"] = to_cl(queue, plan.mode_axes[1])
    if dim == 3:
        args["pts_z"] = Rows(to_cl(queue, partition.pts_axes[2]), offsets=offs_dev)
        args["mode_iz"] = to_cl(queue, plan.mode_axes[2])
    evt = launch_opencl_2d(
        lambda tk, wg=32, owg=1: unified_anterpolate_schedule(
            dim, plan.q_ord, tk, wg, owg
        ),
        queue,
        transform,
        n_m,
        n_boxes,
        dt,
        args,
    )
    evt.wait()
    return np.asarray(to_host(queue, q_dev), dtype=np.float64)


def _run_interp_real(
    partition: BoxPartition,
    plan: ProxyWindowedList1Plan,
    w_real: np.ndarray,
    u_modes: np.ndarray,
    k_zero: float,
    *,
    backend: Literal["loopty-c", "opencl"],
    queue: cl.CommandQueue | None,
    transform: str,
    cheb_tables: tuple[np.ndarray, ...] | None = None,
) -> np.ndarray:
    """Interpolate real leaf Chebyshev modal potentials back to points."""
    dim = partition.dim
    n_pts = len(w_real)
    inv_hh = 2.0 / partition.h
    pot_out = np.empty(n_pts, dtype=np.float64)

    if backend == "loopty-c":
        tabs = (
            build_cheb_tables_c(partition, plan.q_ord)
            if cheb_tables is None
            else cheb_tables
        )
        fn = compile_interpolate_tab_c(dim, "float64")
        w_rows = Rows(w_real, offsets=partition.box_offsets)
        p_rows = Rows(pot_out, offsets=partition.box_offsets)
        u_contig = np.ascontiguousarray(u_modes, dtype=np.float64)
        kz = np.float64(k_zero)
        if dim == 1:
            fn(
                tabs[0],
                w_rows,
                partition.box_pids,
                plan.mode_axes[0],
                kz,
                u_contig,
                p_rows,
            )
        elif dim == 2:
            fn(
                tabs[0],
                tabs[1],
                w_rows,
                partition.box_pids,
                plan.mode_axes[0],
                plan.mode_axes[1],
                kz,
                u_contig,
                p_rows,
            )
        else:
            fn(
                tabs[0],
                tabs[1],
                tabs[2],
                w_rows,
                partition.box_pids,
                plan.mode_axes[0],
                plan.mode_axes[1],
                plan.mode_axes[2],
                kz,
                u_contig,
                p_rows,
            )
        return pot_out

    u_modes_t = np.ascontiguousarray(u_modes.T, dtype=np.float64)
    c_axes = [
        np.ascontiguousarray(partition.box_centers[:, a], dtype=np.float64)
        for a in range(dim)
    ]

    _, cla = _require_pyopencl()
    assert queue is not None
    dt = np.dtype(np.float64)
    offs_dev = to_cl(queue, partition.box_offsets)
    pot_dev = cla.empty(queue, (n_pts,), dtype=dt)
    args: dict[str, Any] = {
        "pts_x": Rows(to_cl(queue, partition.pts_axes[0]), offsets=offs_dev),
        "weights": Rows(to_cl(queue, w_real), offsets=offs_dev),
        "box_cx": to_cl(queue, c_axes[0]),
        "mode_ix": to_cl(queue, plan.mode_axes[0]),
        "inv_half_h": np.float64(inv_hh),
        "k_smooth_zero": np.float64(k_zero),
        "u_modes_t": to_cl(queue, u_modes_t),
        "pot_out": Rows(pot_dev, offsets=offs_dev),
    }
    if dim >= 2:
        args["pts_y"] = Rows(to_cl(queue, partition.pts_axes[1]), offsets=offs_dev)
        args["box_cy"] = to_cl(queue, c_axes[1])
        args["mode_iy"] = to_cl(queue, plan.mode_axes[1])
    if dim == 3:
        args["pts_z"] = Rows(to_cl(queue, partition.pts_axes[2]), offsets=offs_dev)
        args["box_cz"] = to_cl(queue, c_axes[2])
        args["mode_iz"] = to_cl(queue, plan.mode_axes[2])
    tk = "cpu" if transform == "auto" else transform
    sched = unified_interpolate_schedule(dim, plan.q_ord, transform=tk)
    evt = launch_opencl_1d(sched, queue, dt, args)
    evt.wait()
    return np.asarray(to_host(queue, pot_dev), dtype=np.float64)


def _run_microcore_real(
    plan: ProxyWindowedList1Plan,
    w_real: np.ndarray,
    pot_in: np.ndarray,
    *,
    backend: Literal["loopty-c", "opencl"],
    queue: cl.CommandQueue | None,
    transform: str,
    precision: Literal["fp64", "fp32"] = "fp64",
) -> np.ndarray:
    """Add purely real short-range :math:`r < r_{\\mathrm{cut}}` Horner P2P."""
    sc = plan.subcell
    cg = sc.micro_chunks
    dim = plan.dim
    blk = cg.blk
    r_cut = plan.r_cut
    deg_p1 = len(plan.window.poly_coeffs)
    is_mrhs = w_real.ndim == 2
    dt_str = (
        "float32" if (precision == "fp32" and backend == "loopty-c") else "float64"
    )
    dt = np.dtype(dt_str)
    eps_r2 = dt.type(1e-28)
    one = dt.type(1.0)
    zero = dt.type(0.0)
    c_axes = [
        np.ascontiguousarray(a, dtype=dt) if a.dtype != dt else a
        for a in cg.chunk_axes
    ]

    if is_mrhs:
        n_rhs = w_real.shape[1]
        w_c = np.ascontiguousarray(w_real[sc.order_c], dtype=dt)
        pot_c = np.ascontiguousarray(pot_in[sc.order_c], dtype=dt)
        cw = np.zeros((cg.n_chunks, n_rhs, blk), dtype=dt)
        cpot = np.zeros((cg.n_chunks, n_rhs, blk), dtype=dt)
        c_idx = cg.pt_to_slot // blk
        l_idx = cg.pt_to_slot % blk
        cw[c_idx, :, l_idx] = w_c
        cpot[c_idx, :, l_idx] = pot_c

        if backend == "loopty-c" and dim in (2, 3):
            fn = compile_microcore_short_mrhs_c(dim, deg_p1, blk, dt_str)
            if dim == 2:
                assert plan.window.poly_coeffs_aux is not None
                fn(
                    c_axes[0],
                    c_axes[1],
                    cw,
                    cg.chunk_nbrs,
                    np.ascontiguousarray(plan.window.poly_coeffs, dtype=dt),
                    np.ascontiguousarray(plan.window.poly_coeffs_aux, dtype=dt),
                    dt.type(r_cut * r_cut),
                    dt.type(1.0 / (r_cut * r_cut)),
                    dt.type(-1.0 / (4.0 * math.pi)),
                    eps_r2,
                    one,
                    zero,
                    cpot,
                )
            else:
                fn(
                    c_axes[0],
                    c_axes[1],
                    c_axes[2],
                    cw,
                    cg.chunk_nbrs,
                    np.ascontiguousarray(plan.window.poly_coeffs, dtype=dt),
                    dt.type(r_cut * r_cut),
                    dt.type(1.0 / r_cut),
                    dt.type(1.0 / (4.0 * math.pi)),
                    eps_r2,
                    one,
                    zero,
                    cpot,
                )
            out_c = cpot[c_idx, :, l_idx].astype(np.float64, copy=False)
            return np.ascontiguousarray(out_c[sc.inv_order_c], dtype=np.float64)

        out_cols = [
            _run_microcore_real(
                plan,
                np.ascontiguousarray(w_real[:, r], dtype=np.float64),
                np.ascontiguousarray(pot_in[:, r], dtype=np.float64),
                backend=backend,
                queue=queue,
                transform=transform,
                precision=precision,
            )
            for r in range(n_rhs)
        ]
        return np.ascontiguousarray(np.column_stack(out_cols), dtype=np.float64)

    w_c = np.ascontiguousarray(w_real[sc.order_c], dtype=dt)
    pot_c = np.ascontiguousarray(pot_in[sc.order_c], dtype=dt)
    cw_flat = np.zeros(cg.n_chunks * blk, dtype=dt)
    cpot_flat = np.zeros(cg.n_chunks * blk, dtype=dt)
    cw_flat[cg.pt_to_slot] = w_c
    cpot_flat[cg.pt_to_slot] = pot_c
    cw_2d = cw_flat.reshape(cg.n_chunks, blk)
    cpot_2d = cpot_flat.reshape(cg.n_chunks, blk)

    if backend == "loopty-c":
        fn = compile_microcore_short_c(dim, deg_p1, blk, dt_str)
        if dim == 1:
            fn(
                c_axes[0],
                cw_2d,
                cg.chunk_nbrs,
                np.ascontiguousarray(plan.window.poly_coeffs, dtype=dt),
                dt.type(r_cut * r_cut),
                dt.type(1.0 / r_cut),
                eps_r2,
                one,
                zero,
                cpot_2d,
            )
        elif dim == 2:
            assert plan.window.poly_coeffs_aux is not None
            fn(
                c_axes[0],
                c_axes[1],
                cw_2d,
                cg.chunk_nbrs,
                np.ascontiguousarray(plan.window.poly_coeffs, dtype=dt),
                np.ascontiguousarray(plan.window.poly_coeffs_aux, dtype=dt),
                dt.type(r_cut * r_cut),
                dt.type(1.0 / (r_cut * r_cut)),
                dt.type(-1.0 / (4.0 * math.pi)),
                eps_r2,
                one,
                zero,
                cpot_2d,
            )
        else:
            fn(
                c_axes[0],
                c_axes[1],
                c_axes[2],
                cw_2d,
                cg.chunk_nbrs,
                np.ascontiguousarray(plan.window.poly_coeffs, dtype=dt),
                dt.type(r_cut * r_cut),
                dt.type(1.0 / r_cut),
                dt.type(1.0 / (4.0 * math.pi)),
                eps_r2,
                one,
                zero,
                cpot_2d,
            )
        out_c = cpot_flat[cg.pt_to_slot].astype(np.float64, copy=False)
        return np.ascontiguousarray(out_c[sc.inv_order_c], dtype=np.float64)

    assert queue is not None
    cnbr_dev = Rows(
        to_cl(queue, np.asarray(cg.chunk_nbrs.values)),
        offsets=to_cl(queue, np.asarray(cg.chunk_nbrs.offsets)),
    )
    pot_dev = to_cl(queue, cpot_2d)
    cx_dev = [to_cl(queue, a) for a in c_axes]
    args: dict[str, Any] = {
        "cx": cx_dev[0],
        "cw": to_cl(queue, cw_2d),
        "cnbrs": cnbr_dev,
        "r_cut2": dt.type(r_cut * r_cut),
        "eps_r2": eps_r2,
        "one": one,
        "zero": zero,
        "pot_io": pot_dev,
    }
    if dim == 1:
        args["poly_c"] = to_cl(
            queue, np.ascontiguousarray(plan.window.poly_coeffs, dtype=dt)
        )
        args["inv_rcut"] = dt.type(1.0 / r_cut)
    elif dim == 2:
        assert plan.window.poly_coeffs_aux is not None
        args["cy"] = cx_dev[1]
        args["poly_log"] = to_cl(
            queue, np.ascontiguousarray(plan.window.poly_coeffs, dtype=dt)
        )
        args["poly_reg"] = to_cl(
            queue, np.ascontiguousarray(plan.window.poly_coeffs_aux, dtype=dt)
        )
        args["inv_rcut2"] = dt.type(1.0 / (r_cut * r_cut))
        args["neg_inv_4pi"] = dt.type(-1.0 / (4.0 * math.pi))
    else:
        args["cy"] = cx_dev[1]
        args["cz"] = cx_dev[2]
        args["poly_c"] = to_cl(
            queue, np.ascontiguousarray(plan.window.poly_coeffs, dtype=dt)
        )
        args["inv_rcut"] = dt.type(1.0 / r_cut)
        args["inv_4pi"] = dt.type(1.0 / (4.0 * math.pi))
    evt = launch_opencl_2d(
        lambda tk, wg=32, owg=1: unified_microcore_short_schedule(
            dim, deg_p1, tk, wg, owg
        ),
        queue,
        transform,
        blk,
        cg.n_chunks,
        dt,
        args,
    )
    evt.wait()
    pot_host = np.asarray(to_host(queue, pot_dev), dtype=np.float64).ravel()
    return np.ascontiguousarray(
        pot_host[cg.pt_to_slot][sc.inv_order_c], dtype=np.float64
    )


def _apply_real_smooth_orbits_mrhs(
    q_all: np.ndarray,
    plan: ProxyWindowedList1Plan,
    op_key: Literal["re", "im"],
    *,
    backend: Literal["loopty-c", "opencl"],
    queue: cl.CommandQueue | None,
    transform: str,
) -> np.ndarray:
    """Apply canonical :math:`B_d` smooth orbits to ``(n_rhs, n_boxes, n_m)``."""
    n_rhs, n_boxes, n_m = q_all.shape
    if backend != "loopty-c":
        return np.stack(
            [
                _apply_real_smooth_orbits(
                    q_all[r],
                    plan,
                    op_key,
                    backend=backend,
                    queue=queue,
                    transform=transform,
                )
                for r in range(n_rhs)
            ],
            axis=0,
        )

    u_all = np.zeros((n_rhs, n_boxes, n_m), dtype=np.float64)
    zero_off = (0,) * plan.dim
    self_op = plan.canon_ops[zero_off][op_key]
    q_flat = q_all.reshape(n_rhs * n_boxes, n_m)
    u_flat = u_all.reshape(n_rhs * n_boxes, n_m)
    for (s0, s1), (bsz, n_pad, blk_pad) in zip(
        self_op["slices"], self_op["blocks_t"], strict=True
    ):
        q_sub = np.ascontiguousarray(q_flat[:, s0:s1])
        u_pad = np.empty((n_rhs * n_boxes, n_pad), dtype=np.float64)
        _run_gemm_c(q_sub, blk_pad, u_pad)
        u_flat[:, s0:s1] += u_pad[:, :bsz]

    gather_c = compile_orbit_gather_c("float64")
    scatter_c = compile_orbit_scatter_c("float64")
    for canon, ops in plan.canon_groups.items():
        if not ops:
            continue
        cop = plan.canon_ops[canon][op_key]
        tot_pairs_1 = sum(len(op["s_idx"]) for op in ops)
        x_panel = np.empty((n_rhs * tot_pairs_1, n_m), dtype=np.float64)
        off_p = 0
        slices_p = []
        for r in range(n_rhs):
            q_r = q_all[r]
            for op in ops:
                np_i = len(op["s_idx"])
                gather_c(
                    q_r,
                    op["s_idx"],
                    op["fwd_perm"],
                    op["fwd_sgn"],
                    x_panel[off_p : off_p + np_i],
                )
                slices_p.append((r, off_p, off_p + np_i, op))
                off_p += np_i
        z_panel = np.empty((n_rhs * tot_pairs_1, cop["r_pad"]), dtype=np.float64)
        y_panel = np.empty((n_rhs * tot_pairs_1, cop["m_pad"]), dtype=np.float64)
        _run_gemm_c(x_panel, cop["V_pad"], z_panel)
        _run_gemm_c(z_panel, cop["US_pad"], y_panel)
        y_unpad = np.ascontiguousarray(y_panel[:, :n_m])
        for r, p0, p1, op in slices_p:
            scatter_c(
                y_unpad[p0:p1],
                op["t_idx"],
                op["inv_perm"],
                op["inv_sgn"],
                u_all[r],
            )
    return u_all


def apply_proxy_list1(
    partition: BoxPartition,
    plan: ProxyWindowedList1Plan,
    weights_sorted: np.ndarray,
    *,
    backend: Literal["loopty-c", "opencl"] = "loopty-c",
    queue: cl.CommandQueue | None = None,
    transform: str = "auto",
    exclude_self: bool = True,
    precision: Literal["fp64", "fp32"] = "fp64",
) -> tuple[np.ndarray, dict[str, float]]:
    """Evaluate List-1 potentials via Windowed Proxy-Volume + Micro-Core Short P2P.

    Handles both real (Laplace/Yukawa) and complex (Helmholtz or complex
    weights) problems, and both single-RHS ``(n_pts,)`` and multi-RHS
    ``(n_pts, n_rhs)`` weight arrays.  Even for complex Helmholtz, the
    short-range micro-core kernel is purely real.
    """
    if backend == "opencl":
        _require_pyopencl()
        if queue is None:
            raise ValueError(
                "apply_proxy_list1(backend='opencl') requires an OpenCL queue."
            )
    is_mrhs = weights_sorted.ndim == 2
    is_cplx_w = bool(np.iscomplexobj(weights_sorted))
    is_cplx_k = plan.window.is_complex
    k_zero_val = plan.window.k_smooth_zero if exclude_self else 0.0

    t0 = time.perf_counter()
    w_re = np.ascontiguousarray(np.real(weights_sorted), dtype=np.float64)
    w_im = (
        np.ascontiguousarray(np.imag(weights_sorted), dtype=np.float64)
        if is_cplx_w
        else None
    )
    cheb_tabs = (
        build_cheb_tables_c(partition, plan.q_ord)
        if backend == "loopty-c"
        else None
    )

    if not is_mrhs:
        q_re = _run_anterp_real(
            partition,
            plan,
            w_re,
            backend=backend,
            queue=queue,
            transform=transform,
            cheb_tables=cheb_tabs,
        )
        q_im = (
            _run_anterp_real(
                partition,
                plan,
                w_im,
                backend=backend,
                queue=queue,
                transform=transform,
                cheb_tables=cheb_tabs,
            )
            if w_im is not None
            else None
        )
        t1 = time.perf_counter()

        u_re = _apply_real_smooth_orbits(
            q_re, plan, "re", backend=backend, queue=queue, transform=transform
        )
        u_im: np.ndarray | None = None
        if is_cplx_k:
            u_im = _apply_real_smooth_orbits(
                q_re, plan, "im", backend=backend, queue=queue, transform=transform
            )
        if q_im is not None:
            u_im_from_re = _apply_real_smooth_orbits(
                q_im, plan, "re", backend=backend, queue=queue, transform=transform
            )
            u_im = u_im_from_re if u_im is None else (u_im + u_im_from_re)
            if is_cplx_k:
                u_re = u_re - _apply_real_smooth_orbits(
                    q_im,
                    plan,
                    "im",
                    backend=backend,
                    queue=queue,
                    transform=transform,
                )
        t2 = time.perf_counter()

        kz_re = float(np.real(k_zero_val))
        kz_im = float(np.imag(k_zero_val))
        pot_re = _run_interp_real(
            partition,
            plan,
            w_re,
            u_re,
            kz_re,
            backend=backend,
            queue=queue,
            transform=transform,
            cheb_tables=cheb_tabs,
        )
        if w_im is not None and kz_im != 0.0:
            pot_re = pot_re + kz_im * w_im

        pot_im: np.ndarray | None = None
        if u_im is not None:
            pot_im = _run_interp_real(
                partition,
                plan,
                w_re if w_im is None else w_im,
                u_im,
                kz_im if w_im is None else kz_re,
                backend=backend,
                queue=queue,
                transform=transform,
                cheb_tables=cheb_tabs,
            )
            if w_im is not None and kz_im != 0.0:
                pot_im = pot_im - kz_im * w_re
        t3 = time.perf_counter()

        pot_re = _run_microcore_real(
            plan,
            w_re,
            pot_re,
            backend=backend,
            queue=queue,
            transform=transform,
            precision=precision,
        )
        if w_im is not None:
            assert pot_im is not None
            pot_im = _run_microcore_real(
                plan,
                w_im,
                pot_im,
                backend=backend,
                queue=queue,
                transform=transform,
                precision=precision,
            )
        t4 = time.perf_counter()
    else:
        n_rhs = w_re.shape[1]
        q_re = np.stack(
            [
                _run_anterp_real(
                    partition,
                    plan,
                    np.ascontiguousarray(w_re[:, r]),
                    backend=backend,
                    queue=queue,
                    transform=transform,
                    cheb_tables=cheb_tabs,
                )
                for r in range(n_rhs)
            ],
            axis=0,
        )
        q_im = (
            np.stack(
                [
                    _run_anterp_real(
                        partition,
                        plan,
                        np.ascontiguousarray(w_im[:, r]),
                        backend=backend,
                        queue=queue,
                        transform=transform,
                        cheb_tables=cheb_tabs,
                    )
                    for r in range(n_rhs)
                ],
                axis=0,
            )
            if w_im is not None
            else None
        )
        t1 = time.perf_counter()

        u_re = _apply_real_smooth_orbits_mrhs(
            q_re, plan, "re", backend=backend, queue=queue, transform=transform
        )
        u_im = None
        if is_cplx_k:
            u_im = _apply_real_smooth_orbits_mrhs(
                q_re, plan, "im", backend=backend, queue=queue, transform=transform
            )
        if q_im is not None:
            u_im_from_re = _apply_real_smooth_orbits_mrhs(
                q_im, plan, "re", backend=backend, queue=queue, transform=transform
            )
            u_im = u_im_from_re if u_im is None else (u_im + u_im_from_re)
            if is_cplx_k:
                u_re = u_re - _apply_real_smooth_orbits_mrhs(
                    q_im,
                    plan,
                    "im",
                    backend=backend,
                    queue=queue,
                    transform=transform,
                )
        t2 = time.perf_counter()

        kz_re = float(np.real(k_zero_val))
        kz_im = float(np.imag(k_zero_val))
        pot_re = np.column_stack(
            [
                _run_interp_real(
                    partition,
                    plan,
                    np.ascontiguousarray(w_re[:, r]),
                    u_re[r],
                    kz_re,
                    backend=backend,
                    queue=queue,
                    transform=transform,
                    cheb_tables=cheb_tabs,
                )
                for r in range(n_rhs)
            ]
        )
        if w_im is not None and kz_im != 0.0:
            pot_re = pot_re + kz_im * w_im

        pot_im = None
        if u_im is not None:
            pot_im = np.column_stack(
                [
                    _run_interp_real(
                        partition,
                        plan,
                        np.ascontiguousarray(
                            w_re[:, r] if w_im is None else w_im[:, r]
                        ),
                        u_im[r],
                        kz_im if w_im is None else kz_re,
                        backend=backend,
                        queue=queue,
                        transform=transform,
                        cheb_tables=cheb_tabs,
                    )
                    for r in range(n_rhs)
                ]
            )
            if w_im is not None and kz_im != 0.0:
                pot_im = pot_im - kz_im * w_re
        t3 = time.perf_counter()

        pot_re = _run_microcore_real(
            plan,
            w_re,
            pot_re,
            backend=backend,
            queue=queue,
            transform=transform,
            precision=precision,
        )
        if w_im is not None:
            assert pot_im is not None
            pot_im = _run_microcore_real(
                plan,
                w_im,
                pot_im,
                backend=backend,
                queue=queue,
                transform=transform,
                precision=precision,
            )
        t4 = time.perf_counter()

    pot = (pot_re + 1j * pot_im) if pot_im is not None else pot_re
    if not exclude_self:
        if plan.dim == 1:
            k_short_zero = float(
                np.real(plan.window.eval_short(np.array([0.0]))[0])
            )
            pot = pot + k_short_zero * weights_sorted
        else:
            raise ValueError(
                "exclude_self=False is only defined for finite self-kernels "
                "(dim=1); 2D/3D point kernels are singular at r=0"
            )
    stages = {
        "anterp_ms": (t1 - t0) * 1e3,
        "smooth_orbit_ms": (t2 - t1) * 1e3,
        "interp_ms": (t3 - t2) * 1e3,
        "micro_p2p_ms": (t4 - t3) * 1e3,
        "total_list1_ms": (t4 - t0) * 1e3,
    }
    return pot, stages


# ---------------------------------------------------------------------------
# 5. Direct 3^d-Box List-1 P2P Evaluator (Zero-Gather AVX-512 SIMD & OpenCL)
# ---------------------------------------------------------------------------


def apply_direct_list1(
    partition: BoxPartition,
    weights_sorted: np.ndarray,
    *,
    kernel_type: KernelKind = "laplace",
    param: float = 0.0,
    backend: Literal["loopty-c", "opencl"] = "loopty-c",
    queue: cl.CommandQueue | None = None,
    transform: str = "auto",
    precision: Literal["fp64", "fp32"] = "fp64",
    exclude_self: bool = True,
    tol: float | None = None,
    use_cheb_poly: bool = True,
    min_r: float | None = None,
) -> tuple[np.ndarray, float]:
    """Evaluate exact direct :math:`3^d`-box List-1 P2P via zero-gather SIMD.

    When *min_r* is positive, pairs with :math:`r \\le r_{\\min}` are masked out
    so local-ball singular quadrature can handle :math:`r < r_{\\mathrm{ball}}`
    exclusively.
    """
    if backend == "opencl":
        _require_pyopencl()
        if queue is None:
            raise ValueError(
                "apply_direct_list1(backend='opencl') requires an OpenCL queue."
            )
    t0 = time.perf_counter()
    dim = partition.dim
    if min_r is not None and min_r < 0.0:
        raise ValueError(f"min_r must be non-negative, got {min_r!r}")
    if not exclude_self and dim != 1:
        raise ValueError(
            "exclude_self=False is only defined for finite self-kernels "
            "(dim=1); 2D/3D point kernels are singular at r=0"
        )
    cg = partition.direct_chunks
    blk = cg.blk
    is_mrhs = weights_sorted.ndim == 2
    n_pts = weights_sorted.shape[0]
    is_cplx_w = bool(np.iscomplexobj(weights_sorted))
    kernel_id = {"laplace": 0, "yukawa": 1, "helmholtz": 2}[kernel_type]

    # 2D Yukawa/Helmholtz: exact polynomial-Bessel SIMD on s = r^2 / R_max^2
    r_max_2d = 2.0 * math.sqrt(2.0) * partition.h * 1.001
    use_2d_poly = dim == 2 and kernel_id in (1, 2)
    poly_2d_log: np.ndarray | None = None
    poly_2d_reg: np.ndarray | None = None
    deg_2d = 16
    if use_2d_poly:
        z_max = abs(param) * r_max_2d
        if z_max <= 9.0:
            deg_2d = 16 if z_max <= 3.5 else 24
            poly_2d_log, poly_2d_reg = _fit_2d_bessel_poly(
                "yukawa" if kernel_id == 1 else "helmholtz",
                float(param),
                r_max_2d,
                deg_2d,
            )
        else:
            # Extreme high-frequency fallback (k*h > 3.2)
            is_cplx_out = is_cplx_w or kernel_id == 2
            out_shape = (n_pts, weights_sorted.shape[1]) if is_mrhs else (n_pts,)
            pot = np.zeros(
                out_shape, dtype=np.complex128 if is_cplx_out else np.float64
            )
            pts = partition.pts_sorted
            c_idx = cg.pt_to_slot // blk
            cnbr_vals = np.asarray(cg.chunk_nbrs.values)
            cnbr_offs = np.asarray(cg.chunk_nbrs.offsets)
            slot_to_pt = np.full(cg.n_chunks * blk, -1, dtype=np.int32)
            slot_to_pt[cg.pt_to_slot] = np.arange(n_pts, dtype=np.int32)
            r_min_eff = max(1e-14, 0.0 if min_r is None else float(min_r))
            for tc in range(cg.n_chunks):
                t_pts = slot_to_pt[tc * blk : (tc + 1) * blk]
                t_pts = t_pts[t_pts >= 0]
                if len(t_pts) == 0:
                    continue
                nbr_c = cnbr_vals[int(cnbr_offs[tc]) : int(cnbr_offs[tc + 1])]
                s_list = [slot_to_pt[sc * blk : (sc + 1) * blk] for sc in nbr_c]
                s_pts = (
                    np.concatenate(s_list)
                    if s_list
                    else np.empty(0, dtype=np.int32)
                )
                s_pts = s_pts[s_pts >= 0]
                if len(s_pts) == 0:
                    continue
                diff = pts[t_pts, None, :] - pts[None, s_pts, :]
                dist = np.linalg.norm(diff, axis=-1)
                nz = dist > r_min_eff
                safe = np.where(nz, dist, 1.0)
                k_mat = np.where(
                    nz,
                    eval_free_space_kernel(
                        safe, dim=dim, kernel_type=kernel_type, param=param
                    ),
                    0.0,
                )
                pot[t_pts] = k_mat @ weights_sorted[s_pts]
            return pot, (time.perf_counter() - t0) * 1e3

    # High-degree 2D polynomial-Bessel Horner requires FP64 to avoid FP32
    # monomial cancellation on large s = r^2 / R_max^2.
    dt_str = (
        "float32"
        if (precision == "fp32" and backend == "loopty-c" and not use_2d_poly)
        else "float64"
    )
    dt = np.dtype(dt_str)

    # 3D Yukawa / Helmholtz: zero-gather register-resident Chebyshev/Estrin P2P
    r_max_3d = 2.0 * math.sqrt(3.0) * partition.h * 1.001
    r_max2_3d = r_max_3d * r_max_3d
    u_max_3d = float(param) * r_max_3d
    poly_3d_yuk: np.ndarray | None = None
    yuk_n_sq = 0
    poly_3d_cos: np.ndarray | None = None
    poly_3d_sin: np.ndarray | None = None
    helm_use_rr = 0
    use_3d_yuk_poly = (
        dim == 3
        and kernel_id == 1
        and use_cheb_poly
        and float(param) > 0.0
        and 0.0 < u_max_3d <= 500.0
    )
    use_3d_helm_poly = (
        dim == 3
        and kernel_id == 2
        and use_cheb_poly
        and float(param) > 0.0
        and 0.0 < u_max_3d <= (200.0 if dt_str == "float32" else 1e5)
    )
    if use_3d_yuk_poly or use_3d_helm_poly:
        if dt_str == "float32":
            poly_target = max(
                min(0.05 * float(tol), 1e-4) if tol is not None else 1e-5,
                1e-5,
            )
        else:
            poly_target = max(
                min(0.05 * float(tol), 1e-4) if tol is not None else 1e-13,
                1e-13,
            )
        if use_3d_yuk_poly:
            poly_3d_yuk, yuk_n_sq, yuk_fit_err = _fit_3d_yukawa_poly(
                float(param), r_max_3d, poly_target
            )
            if yuk_fit_err > poly_target:
                use_3d_yuk_poly = False
                poly_3d_yuk = None
        else:
            poly_3d_cos, poly_3d_sin, helm_use_rr, helm_fit_err = (
                _fit_3d_helmholtz_poly(float(param), r_max_3d, poly_target)
            )
            if helm_fit_err > poly_target:
                use_3d_helm_poly = False
                poly_3d_cos = None
                poly_3d_sin = None

    if dt_str == "float32":
        cw_c1_val = math.ldexp(round(math.ldexp(2.0 * math.pi, 9)), -9)
        cw_c2_val = 2.0 * math.pi - cw_c1_val
    else:
        # Exact 77-bit Cody--Waite split of 2*pi: cw_c1_val is the exact FP32
        # rounding of 2*pi (29 trailing zero bits in FP64) and cw_c2_val holds
        # the full 53-bit residual 2*pi - cw_c1_val computed in extended precision.
        cw_c1_val = 6.2831854820251465
        cw_c2_val = -1.748455600074497e-07
    helm_scale_z = (
        (2.0 / (math.pi * math.pi)) if helm_use_rr else (2.0 / r_max2_3d)
    )

    eps_r2_val = 1e-28 if min_r is None else max(1e-28, float(min_r) * float(min_r))
    eps_r2 = dt.type(eps_r2_val)
    one = dt.type(1.0)
    zero = dt.type(0.0)
    c_axes = [
        np.ascontiguousarray(a, dtype=dt) if a.dtype != dt else a
        for a in cg.chunk_axes
    ]
    c_idx = cg.pt_to_slot // blk
    l_idx = cg.pt_to_slot % blk

    def _run_real_w(w_real: np.ndarray) -> tuple[np.ndarray, np.ndarray | None]:
        has_im = (dim in (1, 2, 3)) and (kernel_id == 2)
        if is_mrhs:
            n_rhs = w_real.shape[1]
            cw = np.zeros((cg.n_chunks, n_rhs, blk), dtype=dt)
            cw[c_idx, :, l_idx] = w_real.astype(dt, copy=False)
            pre = np.empty((cg.n_chunks, n_rhs, blk), dtype=dt)
            pim = np.empty((cg.n_chunks, n_rhs, blk), dtype=dt)

            if backend == "loopty-c" and dim == 3 and use_3d_yuk_poly:
                assert poly_3d_yuk is not None
                fn = compile_direct_p2p_3d_yukawa_poly_mrhs_c(
                    len(poly_3d_yuk), yuk_n_sq, blk, dt_str
                )
                fn(
                    c_axes[0],
                    c_axes[1],
                    c_axes[2],
                    cw,
                    cg.chunk_nbrs,
                    np.ascontiguousarray(poly_3d_yuk, dtype=dt),
                    dt.type(r_max2_3d),
                    dt.type(2.0 / r_max_3d),
                    dt.type(1.0 / (4.0 * math.pi)),
                    eps_r2,
                    one,
                    zero,
                    pre,
                )
                out_re = np.ascontiguousarray(pre[c_idx, :, l_idx], dtype=np.float64)
                return out_re, None

            if backend == "loopty-c" and dim == 3 and use_3d_helm_poly:
                assert poly_3d_cos is not None and poly_3d_sin is not None
                fn = compile_direct_p2p_3d_helmholtz_poly_mrhs_c(
                    len(poly_3d_cos), helm_use_rr, blk, dt_str
                )
                fn(
                    c_axes[0],
                    c_axes[1],
                    c_axes[2],
                    cw,
                    cg.chunk_nbrs,
                    np.ascontiguousarray(poly_3d_cos, dtype=dt),
                    np.ascontiguousarray(poly_3d_sin, dtype=dt),
                    dt.type(r_max2_3d),
                    dt.type(helm_scale_z),
                    dt.type(param),
                    dt.type(1.0 / (2.0 * math.pi)),
                    dt.type(cw_c1_val),
                    dt.type(cw_c2_val),
                    dt.type(1.0 / (4.0 * math.pi)),
                    eps_r2,
                    one,
                    zero,
                    pre,
                    pim,
                )
                out_re = np.ascontiguousarray(pre[c_idx, :, l_idx], dtype=np.float64)
                out_im = np.ascontiguousarray(pim[c_idx, :, l_idx], dtype=np.float64)
                return out_re, out_im

            if backend == "loopty-c" and dim == 3:
                fn = compile_direct_p2p_mrhs_c(3, kernel_id, blk, dt_str)
                fn(
                    c_axes[0],
                    c_axes[1],
                    c_axes[2],
                    cw,
                    cg.chunk_nbrs,
                    dt.type(param),
                    dt.type(1.0 / (4.0 * math.pi)),
                    eps_r2,
                    one,
                    zero,
                    pre,
                    pim,
                )
                out_re = np.ascontiguousarray(pre[c_idx, :, l_idx], dtype=np.float64)
                out_im = (
                    np.ascontiguousarray(pim[c_idx, :, l_idx], dtype=np.float64)
                    if has_im
                    else None
                )
                return out_re, out_im

            if backend == "loopty-c" and dim == 2 and use_2d_poly:
                assert poly_2d_log is not None and poly_2d_reg is not None
                fn = compile_direct_p2p_mrhs_c(
                    2, kernel_id, blk, dt_str, deg_p1=deg_2d + 1
                )
                fn(
                    c_axes[0],
                    c_axes[1],
                    cw,
                    cg.chunk_nbrs,
                    np.ascontiguousarray(poly_2d_log, dtype=dt),
                    np.ascontiguousarray(poly_2d_reg, dtype=dt),
                    dt.type(1.0 / (r_max_2d * r_max_2d)),
                    dt.type(-1.0 / (4.0 * math.pi)),
                    dt.type(0.25),
                    eps_r2,
                    one,
                    zero,
                    pre,
                    pim,
                )
                out_re = np.ascontiguousarray(pre[c_idx, :, l_idx], dtype=np.float64)
                out_im = (
                    np.ascontiguousarray(pim[c_idx, :, l_idx], dtype=np.float64)
                    if has_im
                    else None
                )
                return out_re, out_im

            # General fallback: loop over RHS columns
            re_cols = []
            im_cols = []
            for r in range(n_rhs):
                r_re, _ = apply_direct_list1(
                    partition,
                    np.ascontiguousarray(w_real[:, r], dtype=np.float64),
                    kernel_type=kernel_type,
                    param=param,
                    backend=backend,
                    queue=queue,
                    transform=transform,
                    precision=precision,
                    tol=tol,
                    use_cheb_poly=use_cheb_poly,
                    min_r=min_r,
                )
                if np.iscomplexobj(r_re):
                    re_cols.append(np.real(r_re))
                    im_cols.append(np.imag(r_re))
                else:
                    re_cols.append(r_re)
            return (
                np.ascontiguousarray(np.column_stack(re_cols), dtype=np.float64),
                np.ascontiguousarray(np.column_stack(im_cols), dtype=np.float64)
                if im_cols
                else None,
            )

        cw_flat = np.zeros(cg.n_chunks * blk, dtype=dt)
        cw_flat[cg.pt_to_slot] = w_real.astype(dt, copy=False)
        cw_2d = cw_flat.reshape(cg.n_chunks, blk)
        pre_2d = np.empty((cg.n_chunks, blk), dtype=dt)
        pim_2d = np.empty((cg.n_chunks, blk), dtype=dt)

        if backend == "loopty-c":
            if dim == 3 and use_3d_yuk_poly:
                assert poly_3d_yuk is not None
                fn = compile_direct_p2p_3d_yukawa_poly_c(
                    len(poly_3d_yuk), yuk_n_sq, blk, dt_str
                )
                fn(
                    c_axes[0],
                    c_axes[1],
                    c_axes[2],
                    cw_2d,
                    cg.chunk_nbrs,
                    np.ascontiguousarray(poly_3d_yuk, dtype=dt),
                    dt.type(r_max2_3d),
                    dt.type(2.0 / r_max_3d),
                    dt.type(1.0 / (4.0 * math.pi)),
                    eps_r2,
                    one,
                    zero,
                    pre_2d,
                )
                out_re = np.ascontiguousarray(
                    pre_2d.ravel()[cg.pt_to_slot], dtype=np.float64
                )
                return out_re, None

            if dim == 3 and use_3d_helm_poly:
                assert poly_3d_cos is not None and poly_3d_sin is not None
                fn = compile_direct_p2p_3d_helmholtz_poly_c(
                    len(poly_3d_cos), helm_use_rr, blk, dt_str
                )
                fn(
                    c_axes[0],
                    c_axes[1],
                    c_axes[2],
                    cw_2d,
                    cg.chunk_nbrs,
                    np.ascontiguousarray(poly_3d_cos, dtype=dt),
                    np.ascontiguousarray(poly_3d_sin, dtype=dt),
                    dt.type(r_max2_3d),
                    dt.type(helm_scale_z),
                    dt.type(param),
                    dt.type(1.0 / (2.0 * math.pi)),
                    dt.type(cw_c1_val),
                    dt.type(cw_c2_val),
                    dt.type(1.0 / (4.0 * math.pi)),
                    eps_r2,
                    one,
                    zero,
                    pre_2d,
                    pim_2d,
                )
                out_re = np.ascontiguousarray(
                    pre_2d.ravel()[cg.pt_to_slot], dtype=np.float64
                )
                out_im = np.ascontiguousarray(
                    pim_2d.ravel()[cg.pt_to_slot], dtype=np.float64
                )
                return out_re, out_im

            fn = compile_direct_p2p_c(
                dim, kernel_id, blk, dt_str, deg_p1=deg_2d + 1
            )
            if dim == 1:
                inv_2p = 1.0 / (2.0 * param) if abs(param) > 1e-15 else 0.0
                fn(
                    c_axes[0],
                    cw_2d,
                    cg.chunk_nbrs,
                    dt.type(param),
                    dt.type(inv_2p),
                    dt.type(-0.5),
                    eps_r2,
                    one,
                    zero,
                    pre_2d,
                    pim_2d,
                )
            elif dim == 2 and kernel_id == 0:
                fn(
                    c_axes[0],
                    c_axes[1],
                    cw_2d,
                    cg.chunk_nbrs,
                    dt.type(-1.0 / (4.0 * math.pi)),
                    eps_r2,
                    one,
                    zero,
                    pre_2d,
                )
            elif dim == 2:
                assert poly_2d_log is not None and poly_2d_reg is not None
                fn(
                    c_axes[0],
                    c_axes[1],
                    cw_2d,
                    cg.chunk_nbrs,
                    np.ascontiguousarray(poly_2d_log, dtype=dt),
                    np.ascontiguousarray(poly_2d_reg, dtype=dt),
                    dt.type(1.0 / (r_max_2d * r_max_2d)),
                    dt.type(-1.0 / (4.0 * math.pi)),
                    dt.type(0.25),
                    eps_r2,
                    one,
                    zero,
                    pre_2d,
                    pim_2d,
                )
            else:
                fn(
                    c_axes[0],
                    c_axes[1],
                    c_axes[2],
                    cw_2d,
                    cg.chunk_nbrs,
                    dt.type(param),
                    dt.type(1.0 / (4.0 * math.pi)),
                    eps_r2,
                    one,
                    zero,
                    pre_2d,
                    pim_2d,
                )
            out_re = np.ascontiguousarray(
                pre_2d.ravel()[cg.pt_to_slot], dtype=np.float64
            )
            out_im = (
                np.ascontiguousarray(pim_2d.ravel()[cg.pt_to_slot], dtype=np.float64)
                if has_im
                else None
            )
            return out_re, out_im

        _, cla = _require_pyopencl()
        assert queue is not None
        cnbr_dev = Rows(
            to_cl(queue, np.asarray(cg.chunk_nbrs.values)),
            offsets=to_cl(queue, np.asarray(cg.chunk_nbrs.offsets)),
        )
        cx_dev = [to_cl(queue, a) for a in c_axes]
        p_re_dev = cla.empty(queue, (cg.n_chunks, blk), dtype=dt)
        p_im_dev = cla.empty(queue, (cg.n_chunks, blk), dtype=dt)
        args: dict[str, Any] = {
            "cx": cx_dev[0],
            "cw": to_cl(queue, cw_2d),
            "cnbrs": cnbr_dev,
            "eps_r2": eps_r2,
            "one": one,
            "zero": zero,
        }
        ocl_deg_p1 = deg_2d + 1
        ocl_n_sq = 0
        ocl_rr = 0
        ocl_use_poly = False
        if dim == 1:
            args["param"] = dt.type(param)
            args["pot_re"] = p_re_dev
            args["pot_im"] = p_im_dev
        elif dim == 2 and kernel_id == 0:
            args["cy"] = cx_dev[1]
            args["neg_inv_4pi"] = dt.type(-1.0 / (4.0 * math.pi))
            args["pot_out"] = p_re_dev
        elif dim == 2:
            assert poly_2d_log is not None and poly_2d_reg is not None
            args["cy"] = cx_dev[1]
            args["poly_log"] = to_cl(
                queue, np.ascontiguousarray(poly_2d_log, dtype=dt)
            )
            args["poly_reg"] = to_cl(
                queue, np.ascontiguousarray(poly_2d_reg, dtype=dt)
            )
            args["inv_rmax2"] = dt.type(1.0 / (r_max_2d * r_max_2d))
            args["neg_inv_4pi"] = dt.type(-1.0 / (4.0 * math.pi))
            args["quarter"] = dt.type(0.25)
            args["pot_re"] = p_re_dev
            args["pot_im"] = p_im_dev
        elif use_3d_yuk_poly:
            assert poly_3d_yuk is not None
            ocl_deg_p1 = len(poly_3d_yuk)
            ocl_n_sq = yuk_n_sq
            ocl_use_poly = True
            args["cy"] = cx_dev[1]
            args["cz"] = cx_dev[2]
            args["poly_c"] = to_cl(
                queue, np.ascontiguousarray(poly_3d_yuk, dtype=dt)
            )
            args["r_max2"] = dt.type(r_max2_3d)
            args["scale_r"] = dt.type(2.0 / r_max_3d)
            args["inv_4pi"] = dt.type(1.0 / (4.0 * math.pi))
            args["pot_re"] = p_re_dev
        elif use_3d_helm_poly:
            assert poly_3d_cos is not None and poly_3d_sin is not None
            ocl_deg_p1 = len(poly_3d_cos)
            ocl_rr = helm_use_rr
            ocl_use_poly = True
            args["cy"] = cx_dev[1]
            args["cz"] = cx_dev[2]
            args["poly_cos"] = to_cl(
                queue, np.ascontiguousarray(poly_3d_cos, dtype=dt)
            )
            args["poly_sin"] = to_cl(
                queue, np.ascontiguousarray(poly_3d_sin, dtype=dt)
            )
            args["r_max2"] = dt.type(r_max2_3d)
            args["scale_z"] = dt.type(helm_scale_z)
            args["param"] = dt.type(param)
            args["inv_2pi"] = dt.type(1.0 / (2.0 * math.pi))
            args["cw_c1"] = dt.type(cw_c1_val)
            args["cw_c2"] = dt.type(cw_c2_val)
            args["inv_4pi"] = dt.type(1.0 / (4.0 * math.pi))
            args["pot_re"] = p_re_dev
            args["pot_im"] = p_im_dev
        else:
            args["cy"] = cx_dev[1]
            args["cz"] = cx_dev[2]
            args["param"] = dt.type(param)
            args["inv_4pi"] = dt.type(1.0 / (4.0 * math.pi))
            args["pot_re"] = p_re_dev
            args["pot_im"] = p_im_dev
        evt = launch_opencl_2d(
            lambda tk, wg=32, owg=1: unified_direct_p2p_schedule(
                dim,
                kernel_id,
                tk,
                wg,
                owg,
                deg_p1=ocl_deg_p1,
                n_sq=ocl_n_sq,
                use_range_reduce=ocl_rr,
                use_poly=ocl_use_poly,
            ),
            queue,
            transform,
            blk,
            cg.n_chunks,
            dt,
            args,
        )
        evt.wait()
        out_re = np.ascontiguousarray(
            np.asarray(to_host(queue, p_re_dev), dtype=np.float64).ravel()[
                cg.pt_to_slot
            ],
            dtype=np.float64,
        )
        out_im = (
            np.ascontiguousarray(
                np.asarray(to_host(queue, p_im_dev), dtype=np.float64).ravel()[
                    cg.pt_to_slot
                ],
                dtype=np.float64,
            )
            if has_im
            else None
        )
        return out_re, out_im

    w_re = np.ascontiguousarray(np.real(weights_sorted), dtype=np.float64)
    p_re, p_im = _run_real_w(w_re)
    if is_cplx_w:
        w_im = np.ascontiguousarray(np.imag(weights_sorted), dtype=np.float64)
        q_re, q_im = _run_real_w(w_im)
        if p_im is not None and q_im is not None:
            out = (p_re - q_im) + 1j * (p_im + q_re)
        else:
            out = p_re + 1j * q_re
    else:
        out = (p_re + 1j * p_im) if p_im is not None else p_re
    if not exclude_self and dim == 1:
        if kernel_id == 1:
            k_zero_1d: float | complex = 1.0 / (2.0 * param)
        elif kernel_id == 2:
            k_zero_1d = 1j / (2.0 * param)
        else:
            k_zero_1d = 0.0
        out = out + k_zero_1d * weights_sorted
    return out, (time.perf_counter() - t0) * 1e3


__all__ = [
    "MAX_PROXY_NODAL_POINTS",
    "VALID_LIST1_MODES",
    "BoxPartition",
    "ChunkedPointGrid",
    "List1Mode",
    "ProxyWindowedList1Plan",
    "SubCellGrid",
    "apply_direct_list1",
    "apply_proxy_list1",
    "build_ball_modes",
    "build_box_partition",
    "build_cheb_tables_c",
    "build_proxy_list1_plan",
    "canonical_bd_offset",
    "select_list1_mode",
]
