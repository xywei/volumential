# SPDX-License-Identifier: MIT
"""Device-resident multilevel DMK boxtree solver powered by transformed Loopy kernels.

Implements :class:`DMKBoxTreeSolver`, a Dual-Space Multilevel Kernel-Splitting
(DMK) solver operating directly on Volumential's :class:`boxtree.Tree`
(uniform or 2:1 graded adaptive boxtrees in 2D and 3D) for both scalar
(Laplace, Yukawa, Helmholtz) and vector/dyadic (Stokes, Maxwell) kernels.

Adaptive 2:1 telescoping rule
-----------------------------
At each level :math:`\\ell \\in \\{0, \\dots, L_{\\max} - 1\\}`, the smooth
difference kernel :math:`D_\\ell = W_{\\sigma_{\\ell+1}} - W_{\\sigma_\\ell}` is
applied to every colleague pair :math:`(B_t, B_s)` at level :math:`\\ell` where
at least one of :math:`B_t, B_s` is a non-leaf box.  Under this symmetric rule:

* Every non-List-1 pair of leaves :math:`(A, B)` interacts at the finest level
  where their ancestors are colleagues and receives :math:`W_{\\sigma_s}` with
  :math:`\\operatorname{dist}(A, B) \\ge b_s \\ge r_{\\mathrm{cut}}(\\sigma_s)`.
* Every List-1 pair of leaves :math:`(A, B)` (same level or 2:1 adjacent)
  receives :math:`W_{\\sigma_{\\max(\\ell_A, \\ell_B)}}` from the multilevel pass
  and completes exact telescoping via
  :math:`G_{\\mathrm{local}}(\\sigma_{\\max(\\ell_A, \\ell_B)})`.
"""

from __future__ import annotations

import inspect
import itertools
import math
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Any, Protocol, runtime_checkable

import numpy as np

import pyopencl as cl
import pyopencl.array as cla
import pyopencl.tools as cl_tools
from modepy import LegendreGaussQuadrature

from volumential.dmk.loopy_kernels import (
    gather_boxes,
    gather_leaf_particles,
    pw_colleague_translate,
    pw_directional_colleague_translate,
    scatter_add_leaf_particles,
    scatter_boxes,
    tensor_contract_nd,
)
from volumential.lagrange import evaluate_lagrange_basis_1d_all


@runtime_checkable
class DMKKernelProtocol(Protocol):
    """Protocol implemented by DMK kernel definitions (scalar or vector/dyadic)."""

    dim: int
    n_in: int
    n_out: int
    is_complex: bool

    def eval_local_residual(self, r_vec: np.ndarray, sigma: float) -> np.ndarray:
        """Evaluate local residual :math:`G_{\\mathrm{local}}(\\mathbf{r}; \\sigma)`."""
        ...

    def eval_diff_fourier(
        self, k_vec: np.ndarray, sigma_coarse: float, sigma_fine: float
    ) -> np.ndarray:
        """Evaluate difference symbol :math:`\\hat{D}(\\mathbf{k}; \\sigma_c, \\sigma_f)`."""
        ...

    def eval_root_fourier(
        self, k_vec: np.ndarray, sigma_root: float, *args: Any, **kwargs: Any
    ) -> np.ndarray:
        """Evaluate windowed root symbol :math:`\\hat{G}_{\\mathrm{root}}(\\mathbf{k}; \\sigma_0)`."""
        ...


@dataclass(frozen=True)
class DMKPlanSpec:
    """Parameter plan for :class:`DMKBoxTreeSolver`.

    Any duck-typed plan object (such as one returned by
    ``volumential.dmk.splitting.select_dmk_parameters``) carrying compatible
    attributes or per-level grid hooks is accepted directly by
    :class:`DMKBoxTreeSolver`.
    """

    eps: float
    dim: int
    n_proxy: int
    n_pw: int
    sigma_factor: float
    pw_period_factor: float = 3.0
    n_pw_root: int | None = None
    root_period_factor: float | None = None
    root_window_factor: float | None = None
    proxy_basis: str = "chebyshev"
    pw_grid_kind: str = "auto"


@dataclass(frozen=True)
class _PWSlabPlan:
    """Precomputed axis-0 slab descriptor for memory-bounded directional PW pass."""

    halo_proxy_slots_dev: cla.Array  # (n_halo,) int32
    tgt_proxy_slots_dev: cla.Array  # (n_inner,) int32
    inner_offset: int
    inner_count: int
    nbr_minus_dev: tuple[cla.Array, ...]
    nbr_plus_dev: tuple[cla.Array, ...]


@dataclass(frozen=True)
class _PWCSRChunkPlan:
    """Precomputed target-box chunk descriptor for memory-bounded CSR PW pass."""

    src_proxy_slots_dev: cla.Array  # (n_src_chunk,) int32
    tgt_proxy_slots_dev: cla.Array  # (n_tgt_chunk,) int32
    csr_starts_dev: cla.Array  # (n_tgt_chunk + 1,) int32
    pair_sbox_dev: cla.Array  # (max(n_pairs_chunk, 1),) int32
    pair_shift_ids_dev: cla.Array  # (max(n_pairs_chunk, 1), dim) int32


@dataclass(frozen=True)
class _LevelPWPlan:
    """Precomputed device-resident data for one DMK plane-wave level."""

    level: int
    box_extent: float
    n_active: int
    n_pairs: int
    active_boxes_host: np.ndarray  # (n_active,) int32 tree box IDs
    active_boxes_dev: cla.Array  # (n_active,) int32 proxy slot IDs
    csr_starts_dev: cla.Array  # (n_active + 1,) int32
    pair_sbox_dev: cla.Array  # (max(n_pairs, 1),) int32
    pair_shift_ids_dev: cla.Array  # (max(n_pairs, 1), dim) int32
    shifts_1d_dev: tuple[cla.Array, ...]  # dim arrays of (n_codes, n_pw_a)
    symbol_dev: cla.Array  # (n_out, n_in, *pw_shape)
    proxy2pw_mats_dev: tuple[cla.Array, ...]  # dim arrays of (n_pw_a, n_proxy)
    pw2proxy_mats_dev: tuple[cla.Array, ...]  # dim arrays of (n_proxy, n_pw_a)
    zero_val_host: np.ndarray  # (n_out, n_in) exact D_ell(0) from Fourier sum
    nbr_minus_dev: tuple[cla.Array, ...] | None = None
    nbr_plus_dev: tuple[cla.Array, ...] | None = None
    shifts_minus_dev: tuple[cla.Array, ...] | None = None
    shifts_plus_dev: tuple[cla.Array, ...] | None = None
    grid_spans: tuple[int, ...] | None = None
    csr_starts_host: np.ndarray | None = None
    pair_sbox_host: np.ndarray | None = None
    pair_shift_ids_host: np.ndarray | None = None
    slabs: tuple[_PWSlabPlan, ...] | None = None
    csr_chunks: tuple[_PWCSRChunkPlan, ...] | None = None


@dataclass(frozen=True)
class _OctantLevelMap:
    """Per-octant child/parent index arrays at a tree level."""

    level: int
    slot_children_dev: tuple[cla.Array | None, ...]  # len 2**dim
    slot_parents_dev: tuple[cla.Array | None, ...]  # len 2**dim


def _to_host(arr: Any, queue: cl.CommandQueue | None = None) -> np.ndarray:
    """Convert a PyOpenCL array (frozen or queue-bound) or array-like to NumPy."""
    if isinstance(arr, cla.Array):
        return arr.get(queue=queue)
    return np.asarray(arr)


def _proxy_nodes_1d(n_proxy: int, basis: str = "chebyshev") -> np.ndarray:
    """Return sorted 1D proxy interpolation nodes in ``[-1, 1]``."""
    if n_proxy < 1:
        raise ValueError(f"n_proxy must be >= 1, got {n_proxy!r}")
    if basis == "chebyshev":
        if n_proxy == 1:
            return np.zeros(1, dtype=np.float64)
        j = np.arange(n_proxy, dtype=np.float64)
        nodes = -np.cos((2.0 * j + 1.0) * math.pi / (2.0 * n_proxy))
        return np.ascontiguousarray(nodes, dtype=np.float64)
    if basis == "chebyshev_lobatto":
        if n_proxy == 1:
            return np.zeros(1, dtype=np.float64)
        j = np.arange(n_proxy, dtype=np.float64)
        nodes = -np.cos(j * math.pi / (n_proxy - 1.0))
        return np.ascontiguousarray(nodes, dtype=np.float64)
    if basis == "legendre":
        quad = LegendreGaussQuadrature(n_proxy - 1, force_dim_axis=True)
        return np.ascontiguousarray(np.asarray(quad.nodes, dtype=np.float64).ravel())
    raise ValueError(
        f"unknown proxy_basis={basis!r}; expected 'chebyshev', 'chebyshev_lobatto', or 'legendre'"
    )


def _uniform_pw_grid_1d(
    n_pw: int,
    h_pw: float,
    grid_kind: str = "auto",
) -> tuple[np.ndarray, np.ndarray]:
    """Return symmetric 1D trapezoidal Fourier nodes ``k_1d`` and weights ``w_1d``."""
    if n_pw < 1:
        raise ValueError(f"n_pw must be >= 1, got {n_pw!r}")
    if h_pw <= 0.0:
        raise ValueError(f"h_pw must be > 0, got {h_pw!r}")

    if grid_kind == "auto":
        kind = "centered" if (n_pw % 2 == 1) else "midpoint"
    else:
        kind = grid_kind

    if kind == "centered":
        half = (n_pw - 1) / 2.0
        m = np.arange(n_pw, dtype=np.float64) - half
    elif kind == "midpoint":
        half = n_pw / 2.0
        m = (np.arange(n_pw, dtype=np.float64) - half) + 0.5
    else:
        raise ValueError(
            f"unknown pw_grid_kind={grid_kind!r}; expected 'auto', 'centered', or 'midpoint'"
        )

    k_1d = np.ascontiguousarray(m * h_pw, dtype=np.float64)
    w_1d = np.full(n_pw, h_pw / (2.0 * math.pi), dtype=np.float64)
    return k_1d, w_1d


def _normalize_kernel_eval(
    arr: np.ndarray,
    n_out: int,
    n_in: int,
    tail_shape: tuple[int, ...],
) -> np.ndarray:
    """Normalize kernel evaluation output to shape ``(n_out, n_in, *tail_shape)``."""
    arr = np.asarray(arr)
    if arr.shape == (n_out, n_in, *tail_shape):
        return np.ascontiguousarray(arr)
    if n_out == 1 and n_in == 1 and arr.shape == tail_shape:
        return np.ascontiguousarray(arr.reshape(1, 1, *tail_shape))
    if arr.shape == (*tail_shape, n_out, n_in):
        return np.ascontiguousarray(np.moveaxis(arr, (-2, -1), (0, 1)))
    raise ValueError(
        f"kernel returned shape {arr.shape}; expected "
        f"{(n_out, n_in, *tail_shape)} (or {tail_shape} for scalar)"
    )


def _call_root_fourier(
    kernel: Any,
    k_grids: tuple[np.ndarray, ...],
    k_vec: np.ndarray,
    sigma_root: float,
    window_radius: float,
) -> np.ndarray:
    """Invoke ``kernel.eval_root_fourier`` supporting both tuple and stacked k-grids."""
    fn = kernel.eval_root_fourier
    sig = inspect.signature(fn)
    params = list(sig.parameters.values())
    first_name = params[0].name if params else ""
    k_arg: Any = k_grids if first_name == "k_grid" else k_vec
    has_var_pos = any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in params)
    has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params)
    pos_params = [
        p
        for p in params
        if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]
    if "window_radius" in sig.parameters:
        return fn(k_arg, sigma_root, window_radius=window_radius)
    if "r_trunc" in sig.parameters:
        return fn(k_arg, sigma_root, r_trunc=window_radius)
    if has_var_pos or len(pos_params) >= 3:
        return fn(k_arg, sigma_root, window_radius)
    if has_var_kw:
        return fn(k_arg, sigma_root, window_radius=window_radius)
    return fn(k_arg, sigma_root)


def _call_diff_fourier(
    kernel: Any,
    k_grids: tuple[np.ndarray, ...],
    k_vec: np.ndarray,
    sigma_fine: float,
    sigma_coarse: float,
) -> np.ndarray:
    """Invoke ``kernel.eval_diff_fourier`` honoring parameter order and k-grid shape."""
    fn = kernel.eval_diff_fourier
    sig = inspect.signature(fn)
    params = list(sig.parameters.values())
    first_name = params[0].name if params else ""
    second_name = params[1].name if len(params) >= 2 else ""
    k_arg: Any = k_grids if first_name == "k_grid" else k_vec
    if second_name == "sigma_coarse":
        return fn(k_arg, sigma_coarse, sigma_fine)
    return fn(k_arg, sigma_fine, sigma_coarse)


def _resolve_plan_sigma(plan: Any, level: int, box_extent: float) -> float:
    """Extract splitting scale :math:`\\sigma_\\ell` for *level* from *plan*."""
    if hasattr(plan, "root_level") and hasattr(plan, "diff_levels"):
        if level == 0:
            return float(plan.root_level.sigma_fine)
        diff_levels = plan.diff_levels
        if level - 1 < len(diff_levels):
            return float(diff_levels[level - 1].sigma_fine)
        return float(plan.root_level.sigma_fine) * (0.5**level)
    if hasattr(plan, "sigma_for_level") and callable(plan.sigma_for_level):
        fn = plan.sigma_for_level
        n_params = len(inspect.signature(fn).parameters)
        return float(fn(level, box_extent) if n_params >= 2 else fn(level))
    sigma_levels = getattr(plan, "sigma_levels", None)
    if sigma_levels is not None:
        return float(sigma_levels[level])
    sigma_factor = getattr(plan, "sigma_factor", None)
    if sigma_factor is None:
        sigma_factor = getattr(plan, "sigma_over_b", None)
    if sigma_factor is None:
        raise AttributeError(
            "plan must provide root_level/diff_levels, sigma_for_level, sigma_levels, "
            "sigma_factor, or sigma_over_b"
        )
    return float(sigma_factor) * float(box_extent)


def _resolve_plan_pw_grid(
    plan: Any,
    dim: int,
    level: int,
    box_extent: float,
    *,
    is_root: bool,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Return ``(k_1d, w_1d, window_radius)`` for a root or difference level."""
    if hasattr(plan, "root_level") and hasattr(plan, "diff_levels"):
        plan_root_ext = getattr(plan, "root_extent", None)
        if plan_root_ext is not None and is_root:
            if not math.isclose(
                float(plan_root_ext), float(box_extent), rel_tol=1e-9, abs_tol=1e-12
            ):
                raise ValueError(
                    f"DMK plan root_extent ({float(plan_root_ext)!r}) does not match "
                    f"tree root_extent ({float(box_extent)!r})"
                )
        if is_root:
            lvl = plan.root_level
            r_trunc = math.sqrt(dim) * float(box_extent)
            return (
                np.asarray(lvl.k_1d, dtype=np.float64),
                np.asarray(lvl.w_1d, dtype=np.float64) / (2.0 * math.pi),
                r_trunc,
            )
        lvl = plan.diff_levels[level]
        if not math.isclose(
            float(lvl.box_extent), float(box_extent), rel_tol=1e-9, abs_tol=1e-12
        ):
            raise ValueError(
                f"DMK plan level {level} box_extent ({float(lvl.box_extent)!r}) does not "
                f"match tree box_extent ({float(box_extent)!r})"
            )
        return (
            np.asarray(lvl.k_1d, dtype=np.float64),
            np.asarray(lvl.w_1d, dtype=np.float64) / (2.0 * math.pi),
            0.0,
        )

    grid_kind = getattr(plan, "pw_grid_kind", "auto")
    if is_root:
        if hasattr(plan, "root_pw_grid") and callable(plan.root_pw_grid):
            res = plan.root_pw_grid(box_extent)
            if len(res) == 3:
                return (
                    np.asarray(res[0], dtype=np.float64),
                    np.asarray(res[1], dtype=np.float64),
                    float(res[2]),
                )
            k_1d, w_1d = res
            win_fac = getattr(plan, "root_window_factor", None)
            win_r = float(win_fac) * box_extent if win_fac is not None else math.sqrt(dim) * box_extent
            return np.asarray(k_1d, dtype=np.float64), np.asarray(w_1d, dtype=np.float64), win_r

        n_pw = getattr(plan, "n_pw_root", None)
        if n_pw is None:
            n_pw = getattr(plan, "n_pw", None) or getattr(plan, "pw_order", None)
        if n_pw is None:
            raise AttributeError("plan must provide n_pw (or n_pw_root / pw_order)")
        win_fac = getattr(plan, "root_window_factor", None)
        window_radius = (
            float(win_fac) * box_extent
            if win_fac is not None
            else (math.sqrt(dim) + 0.05) * box_extent
        )
        period_fac = getattr(plan, "root_period_factor", None)
        if period_fac is None:
            base_pf = float(getattr(plan, "pw_period_factor", 3.0))
            period_fac = max(base_pf, (window_radius / box_extent) + 1.05)
        h_pw = (2.0 * math.pi) / (float(period_fac) * box_extent)
        k_1d, w_1d = _uniform_pw_grid_1d(int(n_pw), h_pw, grid_kind=grid_kind)
        return k_1d, w_1d, window_radius

    if hasattr(plan, "level_pw_grid") and callable(plan.level_pw_grid):
        k_1d, w_1d = plan.level_pw_grid(level, box_extent)
        return np.asarray(k_1d, dtype=np.float64), np.asarray(w_1d, dtype=np.float64), 0.0

    n_pw = getattr(plan, "n_pw", None) or getattr(plan, "pw_order", None)
    if n_pw is None:
        raise AttributeError("plan must provide n_pw or pw_order")
    h_pw_factor = getattr(plan, "h_pw_factor", None)
    if h_pw_factor is not None:
        h_pw = float(h_pw_factor) / box_extent
    else:
        period_fac = float(getattr(plan, "pw_period_factor", 3.0))
        h_pw = (2.0 * math.pi) / (period_fac * box_extent)
    k_1d, w_1d = _uniform_pw_grid_1d(int(n_pw), h_pw, grid_kind=grid_kind)
    return k_1d, w_1d, 0.0


def _build_leaf_gather_indices(
    tree_sources: np.ndarray,
    leaf_boxes: np.ndarray,
    box_centers: np.ndarray,
    box_levels: np.ndarray,
    box_source_starts: np.ndarray,
    box_source_counts: np.ndarray,
    root_extent: float,
    q_nodes_1d: np.ndarray,
) -> np.ndarray:
    """Build ``(n_leaves, n_q)`` int64 gather indices mapping points to tensor order."""
    dim = int(tree_sources.shape[0])
    q_order = int(q_nodes_1d.size)
    n_q = q_order**dim
    n_leaves = int(leaf_boxes.size)

    gather_idx = np.empty((n_leaves, n_q), dtype=np.int64)
    strides = np.array([q_order ** (dim - 1 - ax) for ax in range(dim)], dtype=np.int64)

    for li, bid in enumerate(leaf_boxes.tolist()):
        cnt = int(box_source_counts[bid])
        if cnt != n_q:
            raise ValueError(
                f"leaf box {bid} has {cnt} points, expected q_order**dim = {n_q}"
            )
        beg = int(box_source_starts[bid])
        pts = tree_sources[:, beg : beg + n_q]  # (dim, n_q)
        b_ext = root_extent * (0.5 ** int(box_levels[bid]))
        center = box_centers[:, bid]
        ref = 2.0 * (pts - center[:, None]) / b_ext  # (dim, n_q) in [-1, 1]

        # Match each coordinate to its nearest 1D quadrature node index
        local_flat = np.zeros(n_q, dtype=np.int64)
        for ax in range(dim):
            diffs = np.abs(ref[ax, :, None] - q_nodes_1d[None, :])
            idx_ax = np.argmin(diffs, axis=1)
            if float(np.max(diffs[np.arange(n_q), idx_ax])) > 1e-6:
                raise ValueError(
                    f"leaf box {bid} points do not lie on the {q_order}-point "
                    "tensor-product Gauss-Legendre grid"
                )
            local_flat += idx_ax * strides[ax]

        # Invert permutation: gather_idx[li, tensor_id] = tree_particle_id
        order = np.empty(n_q, dtype=np.int64)
        order[local_flat] = np.arange(beg, beg + n_q, dtype=np.int64)
        gather_idx[li] = order

    return np.ascontiguousarray(gather_idx, dtype=np.int64)


def _find_colleagues_at_level(
    level_boxes: np.ndarray,
    box_centers: np.ndarray,
    is_leaf: np.ndarray,
    box_extent: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build symmetric Rule-B colleague CSR for *level_boxes*.

    Includes every colleague pair ``(bt, bs)`` at the level (including self
    ``bt == bs``) satisfying ``max_a |c_a(bt) - c_a(bs)| <= 1.01 * box_extent``
    where at least one of ``bt, bs`` is a non-leaf box.

    :returns: ``(active_boxes, csr_starts, pair_sbox_local, pair_shift_ids)``.
    """
    dim = int(box_centers.shape[0])
    n_lev = int(level_boxes.size)
    if n_lev == 0:
        return (
            np.empty(0, dtype=np.int32),
            np.zeros(1, dtype=np.int32),
            np.zeros(1, dtype=np.int32),
            np.zeros((1, dim), dtype=np.int32),
        )

    centers = box_centers[:, level_boxes].T  # (n_lev, dim)
    # Integer lattice coordinates at this level (exact for boxtree grids!)
    origin = np.min(centers, axis=0)
    grid_idx = np.rint((centers - origin[None, :]) / box_extent).astype(np.int64)
    key_to_pos: dict[tuple[int, ...], int] = {
        tuple(int(v) for v in grid_idx[i]): i for i in range(n_lev)
    }

    # Precompute neighbor offsets in {-1, 0, +1}^dim
    offsets = np.array(
        np.meshgrid(*([(-1, 0, 1)] * dim), indexing="ij"), dtype=np.int64
    ).reshape(dim, -1).T  # (3**dim, dim)

    lev_is_leaf = is_leaf[level_boxes]
    if np.all(lev_is_leaf):
        return (
            np.empty(0, dtype=np.int32),
            np.zeros(1, dtype=np.int32),
            np.zeros(1, dtype=np.int32),
            np.zeros((1, dim), dtype=np.int32),
        )

    # First pass: collect pairs in level-local positions
    t_list: list[int] = []
    s_list: list[int] = []
    sid_list: list[tuple[int, ...]] = []

    for pos_t in range(n_lev):
        gt = grid_idx[pos_t]
        t_leaf = bool(lev_is_leaf[pos_t])
        for off in offsets:
            # source lattice = target - off  =>  c_t - c_s = +off * box_extent
            gs = tuple(int(gt[a] - off[a]) for a in range(dim))
            pos_s = key_to_pos.get(gs)
            if pos_s is None:
                continue
            if t_leaf and bool(lev_is_leaf[pos_s]):
                continue
            # Double check geometric tolerance
            if np.max(np.abs(centers[pos_t] - centers[pos_s])) > 1.01 * box_extent:
                continue
            t_list.append(pos_t)
            s_list.append(pos_s)
            sid_list.append(tuple(int(off[a]) + 1 for a in range(dim)))

    if not t_list:
        return (
            np.empty(0, dtype=np.int32),
            np.zeros(1, dtype=np.int32),
            np.zeros(1, dtype=np.int32),
            np.zeros((1, dim), dtype=np.int32),
        )

    t_arr = np.asarray(t_list, dtype=np.int32)
    s_arr = np.asarray(s_list, dtype=np.int32)
    sid_arr = np.asarray(sid_list, dtype=np.int32)

    active_pos = np.unique(np.concatenate([t_arr, s_arr]))
    n_active = int(active_pos.size)
    pos_to_act = np.full(n_lev, -1, dtype=np.int32)
    pos_to_act[active_pos] = np.arange(n_active, dtype=np.int32)

    t_act = pos_to_act[t_arr]
    s_act = pos_to_act[s_arr]
    order = np.argsort(t_act, kind="stable")
    t_act = t_act[order]
    s_act = np.ascontiguousarray(s_act[order], dtype=np.int32)
    sid_arr = np.ascontiguousarray(sid_arr[order], dtype=np.int32)

    counts = np.bincount(t_act, minlength=n_active).astype(np.int32)
    csr_starts = np.empty(n_active + 1, dtype=np.int32)
    csr_starts[0] = 0
    np.cumsum(counts, out=csr_starts[1:])

    active_boxes = np.ascontiguousarray(level_boxes[active_pos], dtype=np.int32)
    return active_boxes, csr_starts, s_act, sid_arr


def _build_cartesian_neighbors(
    spans: tuple[int, ...],
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Build per-axis ``(nbr_minus, nbr_plus)`` arrays for a C-ordered Cartesian grid."""
    dim = len(spans)
    n_total = int(math.prod(spans))
    strides = [int(math.prod(spans[a + 1 :])) for a in range(dim)]
    idx = np.arange(n_total, dtype=np.int32)
    nbr_minus: list[np.ndarray] = []
    nbr_plus: list[np.ndarray] = []
    for ax in range(dim):
        st = strides[ax]
        sp = spans[ax]
        coord = (idx // st) % sp
        nm = np.where(coord > 0, idx - st, -1).astype(np.int32)
        np_ = np.where(coord + 1 < sp, idx + st, -1).astype(np.int32)
        nbr_minus.append(np.ascontiguousarray(nm))
        nbr_plus.append(np.ascontiguousarray(np_))
    return nbr_minus, nbr_plus


def _try_build_directional_neighbors(
    active_boxes: np.ndarray,
    box_centers: np.ndarray,
    is_leaf: np.ndarray,
    box_extent: float,
) -> tuple[np.ndarray, tuple[int, ...], list[np.ndarray], list[np.ndarray]] | None:
    """Build C-ordered Cartesian grid metadata if *active_boxes* form a complete
    non-leaf lattice rectangle.

    Returns ``(ordered_active_boxes, spans, nbr_minus, nbr_plus)`` where
    *ordered_active_boxes* is sorted lexicographically by ``(x_0, ..., x_{d-1})``
    so axis-0 slabs are contiguous, or ``None`` on mixed/sparse adaptive levels.
    """
    n_active = int(active_boxes.size)
    if n_active <= 1 or np.any(is_leaf[active_boxes]):
        return None
    dim = int(box_centers.shape[0])
    centers = box_centers[:, active_boxes].T  # (n_active, dim)
    origin = np.min(centers, axis=0)
    coords = np.rint((centers - origin[None, :]) / box_extent).astype(np.int64)
    if np.max(np.abs((centers - origin[None, :]) - coords * box_extent)) > 1e-4 * box_extent:
        return None
    spans_arr = np.max(coords, axis=0) + 1
    spans = tuple(int(s) for s in spans_arr)
    if int(math.prod(spans)) != n_active:
        return None

    strides = np.array(
        [int(math.prod(spans[a + 1 :])) for a in range(dim)], dtype=np.int64
    )
    flat_keys = coords @ strides
    if np.unique(flat_keys).size != n_active:
        return None

    perm = np.argsort(flat_keys, kind="stable")
    ordered_active = np.ascontiguousarray(active_boxes[perm], dtype=np.int32)
    nbr_minus, nbr_plus = _build_cartesian_neighbors(spans)
    return ordered_active, spans, nbr_minus, nbr_plus


def _try_hermitian_halfspace_axis(
    k_1d: np.ndarray,
    w_1d: np.ndarray,
    *,
    is_complex: bool,
    dim: int,
    n_out: int,
    n_in: int,
    eval_probe: Callable[[tuple[np.ndarray, ...], np.ndarray], np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(k_last, w_last)`` sliced to the Hermitian half-space when exact.

    For real kernels whose Fourier symbol is real and even
    (:math:`\\hat{S}(-\\mathbf{k}) = \\hat{S}(\\mathbf{k})`), keeping only
    :math:`k_{d-1} \\ge 0` on the last axis with doubled weights for
    :math:`k_{d-1} > 0` reproduces the full inverse sum identically after
    taking the real part.
    """
    n_pw = int(k_1d.size)
    if is_complex or n_pw < 3:
        return k_1d, w_1d
    if not (
        np.allclose(k_1d, -k_1d[::-1], atol=1e-12, rtol=1e-12)
        and np.allclose(w_1d, w_1d[::-1], atol=1e-12, rtol=1e-12)
    ):
        return k_1d, w_1d

    # Probe symbol parity and reality on 3 asymmetric nonzero wavevectors
    k_scale = float(k_1d[-1]) if float(k_1d[-1]) > 0.0 else 1.0
    p_vecs = np.array(
        [[(0.25 + 0.17 * a + 0.21 * j) * k_scale for j in range(3)] for a in range(dim)],
        dtype=np.float64,
    )
    k_pos = tuple(p_vecs[a] for a in range(dim))
    k_neg = tuple(-p_vecs[a] for a in range(dim))
    s_pos = _normalize_kernel_eval(eval_probe(k_pos, p_vecs), n_out, n_in, (3,))
    s_neg = _normalize_kernel_eval(eval_probe(k_neg, -p_vecs), n_out, n_in, (3,))
    if np.iscomplexobj(s_pos) and float(np.max(np.abs(np.imag(s_pos)))) > 1e-12 * max(
        float(np.max(np.abs(s_pos))), 1.0
    ):
        return k_1d, w_1d
    if not np.allclose(s_pos, s_neg, atol=1e-12, rtol=1e-11):
        return k_1d, w_1d

    mid = n_pw // 2
    if n_pw % 2 == 1 and abs(float(k_1d[mid])) <= 1e-14 * max(k_scale, 1.0):
        k_half = np.ascontiguousarray(k_1d[mid:], dtype=np.float64)
        w_half = np.ascontiguousarray(w_1d[mid:], dtype=np.float64).copy()
        w_half[1:] *= 2.0
        return k_half, w_half
    if n_pw % 2 == 0 and float(k_1d[mid]) > 0.0:
        k_half = np.ascontiguousarray(k_1d[mid:], dtype=np.float64)
        w_half = np.ascontiguousarray(2.0 * w_1d[mid:], dtype=np.float64)
        return k_half, w_half
    return k_1d, w_1d


def _build_list1_leaf_pairs(
    leaf_boxes: np.ndarray,
    box_centers: np.ndarray,
    box_levels: np.ndarray,
    root_extent: float,
    trav: Any | None,
    queue: cl.CommandQueue | None = None,
) -> list[tuple[int, int]]:
    """Return all List 1 leaf pairs ``(leaf_pos_t, leaf_pos_s)``."""
    n_leaves = int(leaf_boxes.size)
    n_boxes = int(box_levels.size)
    box_to_leaf = np.full(n_boxes, -1, dtype=np.int32)
    box_to_leaf[leaf_boxes] = np.arange(n_leaves, dtype=np.int32)

    if trav is not None:
        tboxes = _to_host(trav.target_boxes, queue).astype(np.int32)
        starts = _to_host(trav.neighbor_source_boxes_starts, queue).astype(np.int64)
        lists = _to_host(trav.neighbor_source_boxes_lists, queue).astype(np.int32)
        pairs: list[tuple[int, int]] = []
        for idx, tb in enumerate(tboxes.tolist()):
            lt = int(box_to_leaf[tb])
            if lt < 0:
                continue
            a, b = int(starts[idx]), int(starts[idx + 1])
            for sb in lists[a:b].tolist():
                ls = int(box_to_leaf[sb])
                if ls >= 0:
                    pairs.append((lt, ls))
        return pairs

    # Geometric List 1 fallback: O(N_leaves) level + integer lattice hash lookup.
    # Two closed leaf boxes intersect iff max_a |c_a(A) - c_a(B)| <= 0.5*(b_A + b_B) + tol.
    if n_leaves == 0:
        return []
    centers = box_centers[:, leaf_boxes].T  # (n_leaves, dim)
    dim = int(centers.shape[1])
    leaf_levs = box_levels[leaf_boxes].astype(np.int32)
    extents = root_extent * np.exp2(-leaf_levs.astype(np.float64))
    root_origin = box_centers[:, 0] - 0.5 * root_extent

    grid_by_lev: dict[int, dict[tuple[int, ...], int]] = {}
    leaves_by_lev: dict[int, list[int]] = {}
    coords_all: list[tuple[int, ...]] = []
    for lt in range(n_leaves):
        lev = int(leaf_levs[lt])
        b_ext = float(extents[lt])
        coord = tuple(int(math.floor((centers[lt, a] - root_origin[a]) / b_ext)) for a in range(dim))
        coords_all.append(coord)
        grid_by_lev.setdefault(lev, {})[coord] = lt
        leaves_by_lev.setdefault(lev, []).append(lt)

    same_offsets = list(itertools.product((-1, 0, 1), repeat=dim))
    fine_offsets = list(itertools.product((-1, 0, 1, 2), repeat=dim))
    levels_present = sorted(grid_by_lev)

    pairs = []
    for lt in range(n_leaves):
        lev_t = int(leaf_levs[lt])
        ext_t = float(extents[lt])
        c_t = centers[lt]
        coord_t = coords_all[lt]

        for lev_s in levels_present:
            g_s = grid_by_lev[lev_s]
            if lev_s == lev_t:
                for off in same_offsets:
                    ls = g_s.get(tuple(coord_t[a] + off[a] for a in range(dim)))
                    if ls is not None:
                        thresh = ext_t + 1e-10 * ext_t
                        if float(np.max(np.abs(centers[ls] - c_t))) <= thresh:
                            pairs.append((lt, ls))
            elif lev_s == lev_t - 1:
                p_coord = tuple(coord_t[a] >> 1 for a in range(dim))
                ext_s = float(root_extent * (0.5**lev_s))
                thresh = 0.5 * (ext_t + ext_s) + 1e-10 * min(ext_t, ext_s)
                for off in same_offsets:
                    ls = g_s.get(tuple(p_coord[a] + off[a] for a in range(dim)))
                    if ls is not None and float(np.max(np.abs(centers[ls] - c_t))) <= thresh:
                        pairs.append((lt, ls))
            elif lev_s == lev_t + 1:
                ext_s = float(root_extent * (0.5**lev_s))
                thresh = 0.5 * (ext_t + ext_s) + 1e-10 * min(ext_t, ext_s)
                for off in fine_offsets:
                    ls = g_s.get(tuple((coord_t[a] << 1) + off[a] for a in range(dim)))
                    if ls is not None and float(np.max(np.abs(centers[ls] - c_t))) <= thresh:
                        pairs.append((lt, ls))
            else:
                # Non-2:1 graded level jump fallback for just that distant level
                ext_s = float(root_extent * (0.5**lev_s))
                thresh = 0.5 * (ext_t + ext_s) + 1e-10 * min(ext_t, ext_s)
                for ls in leaves_by_lev[lev_s]:
                    if float(np.max(np.abs(centers[ls] - c_t))) <= thresh:
                        pairs.append((lt, ls))
    return pairs


class DMKBoxTreeSolver:
    """Device-resident multilevel DMK solver on a Volumential boxtree.

    :arg queue: OpenCL command queue.
    :arg tree: :class:`boxtree.Tree` carrying tensor-product leaf quadrature
        nodes (e.g. from :func:`volumential.meshgen.build_geometry_info` or
        :func:`volumential.tree_interactive_build.build_particle_tree_from_box_tree`).
    :arg kernel: DMK kernel object implementing :class:`DMKKernelProtocol`.
    :arg plan: :class:`DMKPlanSpec` (or duck-typed plan from
        ``volumential.dmk.splitting.select_dmk_parameters``).
    :arg trav: optional :class:`boxtree.traversal.FMMTraversalInfo` providing
        List 1 neighbor lists (computed geometrically when omitted).
    :arg q_order: optional 1D Gauss-Legendre quadrature order per leaf axis
        (inferred automatically from leaf point counts when omitted).
    :arg transform: Loopy transform choice (``'auto'``, ``'cpu'``, or ``'gpu'``).
    :arg local_evaluator: optional custom List 1 residual callback
        ``local_evaluator(solver, charges_tree_dev, out_pot_tree_dev, queue)``
        (e.g. wrapping Volumential's precomputed ``NearFieldInteractionTable``).
    :arg exclude_self: if True (default), the built-in direct local residual
        evaluator excludes the singular self-particle term ``i == j`` by
        subtracting the exact smooth self-value :math:`W_{\\sigma}(\\mathbf{0})`.
        Set to False for non-singular smooth kernels where ``i == j`` is included.
    :arg volume_projection: if True, replace point-charge ``P2Proxy`` with the
        exact 1D Lagrange-to-proxy mass projection
        :math:`\\int_{B_s} \\psi_m(\\mathbf{y}) \\phi_j(\\mathbf{y})\\,d\\mathbf{y}`
        so Stages 1--6 integrate the smooth kernel :math:`W_\\sigma` analytically
        against the degree-``(q_order - 1)`` leaf polynomial (used by Box-DMK).
    :arg dtype: floating-point precision for proxy and potential buffers
        (default ``np.float64``).
    :arg max_workspace_bytes: soft cap (bytes, default 256 MiB) for temporary
        leaf-streaming chunks and plane-wave slab/chunk buffers on device.
    """

    def __init__(
        self,
        queue: cl.CommandQueue,
        tree: Any,
        kernel: DMKKernelProtocol,
        plan: Any,
        *,
        trav: Any | None = None,
        q_order: int | None = None,
        n_proxy: int | None = None,
        transform: str = "auto",
        local_evaluator: Callable[..., Any] | None = None,
        exclude_self: bool = True,
        volume_projection: bool = False,
        dtype: np.dtype | type = np.float64,
        max_workspace_bytes: int = 256 << 20,
    ) -> None:
        self.queue = queue
        self.tree = tree
        self.trav = trav
        self.kernel = kernel
        self.plan = plan
        self.transform = transform
        self.local_evaluator = local_evaluator
        self.exclude_self = bool(exclude_self)
        self.volume_projection = bool(volume_projection)
        if int(max_workspace_bytes) < 1:
            raise ValueError(
                f"max_workspace_bytes must be >= 1, got {max_workspace_bytes!r}"
            )
        if bool(
            getattr(queue, "properties", 0)
            & cl.command_queue_properties.OUT_OF_ORDER_EXEC_MODE_ENABLE
        ):
            raise ValueError(
                "DMKBoxTreeSolver requires an in-order OpenCL command queue "
                "(OUT_OF_ORDER_EXEC_MODE_ENABLE is not supported with ImmediateAllocator)"
            )
        self.max_workspace_bytes = int(max_workspace_bytes)
        self._dmk_executors: dict[tuple[Any, ...], Any] = {}
        self._mem_pool = cl_tools.MemoryPool(cl_tools.ImmediateAllocator(queue))

        self.dim = int(kernel.dim)
        self.n_in = int(kernel.n_in)
        self.n_out = int(kernel.n_out)
        self.is_complex = bool(kernel.is_complex)

        real_dtype = np.dtype(dtype)
        if real_dtype not in (np.dtype(np.float32), np.dtype(np.float64)):
            raise ValueError(f"dtype must be float32 or float64, got {dtype!r}")
        self.real_dtype = real_dtype
        self.complex_dtype = (
            np.dtype(np.complex64)
            if real_dtype == np.dtype(np.float32)
            else np.dtype(np.complex128)
        )
        self.proxy_dtype = self.complex_dtype if self.is_complex else self.real_dtype

        # Extract tree arrays to host once during precomputation.
        self.root_extent = float(tree.root_extent)
        box_levels = _to_host(tree.box_levels, queue).astype(np.int32)
        n_boxes = int(box_levels.size)
        box_centers = _to_host(tree.box_centers, queue)[:, :n_boxes].astype(np.float64)
        box_child_ids = _to_host(tree.box_child_ids, queue)[:, :n_boxes].astype(np.int32)
        box_source_starts = _to_host(tree.box_source_starts, queue).astype(np.int64)
        box_source_counts = _to_host(tree.box_source_counts_nonchild, queue).astype(
            np.int32
        )

        if box_centers.shape[0] != self.dim:
            raise ValueError(
                f"tree dimension {box_centers.shape[0]} != kernel.dim {self.dim}"
            )

        self.n_boxes = n_boxes
        self.max_level = int(np.max(box_levels)) if n_boxes > 0 else 0
        self.box_levels_host = box_levels
        self.box_centers_host = box_centers
        self.is_leaf_host = np.all(box_child_ids == 0, axis=0)
        self.leaf_boxes_host = np.flatnonzero(self.is_leaf_host).astype(np.int32)
        self.n_leaves = int(self.leaf_boxes_host.size)

        # Extract tree-ordered source coordinates (dim, n_pts)
        tree_sources = np.ascontiguousarray(
            np.stack(
                [_to_host(c, queue).astype(np.float64) for c in tree.sources], axis=0
            )
        )
        self.tree_sources_host = tree_sources
        self.n_pts = int(tree_sources.shape[1])

        # User <-> tree particle order permutations
        if getattr(tree, "user_source_ids", None) is not None:
            self.user_source_ids_host = _to_host(tree.user_source_ids, queue).astype(
                np.int64
            )
        else:
            self.user_source_ids_host = np.arange(self.n_pts, dtype=np.int64)
        if getattr(tree, "sorted_target_ids", None) is not None:
            self.sorted_target_ids_host = _to_host(
                tree.sorted_target_ids, queue
            ).astype(np.int64)
        else:
            inv = np.empty(self.n_pts, dtype=np.int64)
            inv[self.user_source_ids_host] = np.arange(self.n_pts, dtype=np.int64)
            self.sorted_target_ids_host = inv

        # Determine 1D leaf quadrature order q_order
        if q_order is None:
            if self.n_leaves == 0:
                raise ValueError("tree has no leaf boxes")
            n_q0 = int(box_source_counts[self.leaf_boxes_host[0]])
            q_guess = round(n_q0 ** (1.0 / self.dim))
            if q_guess**self.dim != n_q0:
                raise ValueError(
                    f"leaf point count {n_q0} is not a {self.dim}D tensor power; "
                    "pass q_order explicitly"
                )
            q_order = q_guess
        self.q_order = int(q_order)
        self.n_q = self.q_order**self.dim

        q_quad = LegendreGaussQuadrature(self.q_order - 1, force_dim_axis=True)
        q_nodes_1d = np.ascontiguousarray(
            np.asarray(q_quad.nodes, dtype=np.float64).ravel()
        )
        self.leaf_gather_idx_host = _build_leaf_gather_indices(
            tree_sources,
            self.leaf_boxes_host,
            box_centers,
            box_levels,
            box_source_starts,
            box_source_counts,
            self.root_extent,
            q_nodes_1d,
        )
        self._leaf_gather_idx_dev_cache: cla.Array | None = None
        self.leaf_boxes_dev = cla.to_device(queue, self.leaf_boxes_host)

        # Precompute per-level splitting scales sigma_0, ..., sigma_{max_level}
        self.sigma_levels: list[float] = [
            _resolve_plan_sigma(plan, lev, self.root_extent * (0.5**lev))
            for lev in range(self.max_level + 1)
        ]

        # Precompute 1D proxy nodes & P2Proxy / Proxy2P / Parent2Child / Proxy2Parent
        resolved_n_proxy = n_proxy
        if resolved_n_proxy is None:
            resolved_n_proxy = getattr(plan, "n_proxy", None)
        if resolved_n_proxy is None:
            resolved_n_proxy = getattr(plan, "proxy_order", None)
        if resolved_n_proxy is None and hasattr(plan, "root_level") and hasattr(plan, "diff_levels"):
            import scipy.special as sp

            from volumential.dmk.kernels import DMKKernel

            # Use the radial symbol-weighted envelope only for built-in isotropic
            # DMKKernel subclasses; retain the conservative frequency-only bound for
            # arbitrary custom DMKKernelProtocol implementations.
            use_radial_env = isinstance(kernel, DMKKernel)
            eps_tol = float(getattr(plan, "eps", 1e-6))
            level_profiles: list[tuple[np.ndarray, np.ndarray]] = []

            # Root level 1D profile
            b0 = float(self.root_extent)
            k1_r, _, win_r = _resolve_plan_pw_grid(plan, self.dim, 0, b0, is_root=True)
            k_pos_r = np.abs(k1_r[k1_r >= 0.0])
            if use_radial_env:
                k_r_grids = tuple(
                    k_pos_r if a == 0 else np.zeros_like(k_pos_r)
                    for a in range(self.dim)
                )
                k_r_vec = np.stack(k_r_grids, axis=0)
                sr_raw = _normalize_kernel_eval(
                    _call_root_fourier(
                        kernel, k_r_grids, k_r_vec, self.sigma_levels[0], win_r
                    ),
                    self.n_out,
                    self.n_in,
                    (k_pos_r.size,),
                )
                sr_env = np.max(np.abs(sr_raw), axis=(0, 1))
                sr_max = float(np.max(sr_env)) if sr_env.size else 1.0
                env_r = sr_env / max(sr_max, 1e-300)
            else:
                env_r = np.ones_like(k_pos_r)
            level_profiles.append((0.5 * b0 * k_pos_r, env_r))

            # Difference levels actually present in the tree
            n_tree_diff_levels = min(self.max_level, len(plan.diff_levels))
            for lev in range(n_tree_diff_levels):
                b_l = self.root_extent * (0.5**lev)
                k1_l, _, _ = _resolve_plan_pw_grid(plan, self.dim, lev, b_l, is_root=False)
                k_pos_l = np.abs(k1_l[k1_l >= 0.0])
                if use_radial_env:
                    k_l_grids = tuple(
                        k_pos_l if a == 0 else np.zeros_like(k_pos_l)
                        for a in range(self.dim)
                    )
                    k_l_vec = np.stack(k_l_grids, axis=0)
                    sc_l = self.sigma_levels[lev]
                    sf_l = self.sigma_levels[lev + 1]
                    sl_raw = _normalize_kernel_eval(
                        _call_diff_fourier(kernel, k_l_grids, k_l_vec, sf_l, sc_l),
                        self.n_out,
                        self.n_in,
                        (k_pos_l.size,),
                    )
                    sl_env = np.max(np.abs(sl_raw), axis=(0, 1))
                    sl_max = float(np.max(sl_env)) if sl_env.size else 1.0
                    env_l = sl_env / max(sl_max, 1e-300)
                else:
                    env_l = np.ones_like(k_pos_l)
                level_profiles.append((0.5 * b_l * k_pos_l, env_l))

            p_cand = max(self.q_order, 4)
            # Account for 2 * dim 1D Chebyshev interpolations (source + target per axis).
            proxy_tol = eps_tol / (20.0 * self.dim)
            while p_cand < 512:
                worst = max(
                    float(np.max(2.0 * np.abs(sp.jv(p_cand, om)) * env))
                    for om, env in level_profiles
                    if om.size > 0
                )
                if worst <= proxy_tol:
                    break
                p_cand += 1
            resolved_n_proxy = p_cand
        if resolved_n_proxy is None:
            raise AttributeError("plan must provide n_proxy, proxy_order, or root_level/diff_levels")
        self.n_proxy = int(resolved_n_proxy)
        self.proxy_basis = str(getattr(plan, "proxy_basis", "chebyshev"))
        proxy_nodes = _proxy_nodes_1d(self.n_proxy, self.proxy_basis)
        self.proxy_nodes_host = proxy_nodes

        m_proxy2p_base = np.ascontiguousarray(
            evaluate_lagrange_basis_1d_all(proxy_nodes, q_nodes_1d),
            dtype=np.float64,
        )  # (n_proxy, q_order)
        m_proxy2p = np.ascontiguousarray(m_proxy2p_base.T, dtype=self.real_dtype)

        self._default_gl_weights_tree_dev: cla.Array | None = None
        if self.volume_projection:
            q_weights_1d = np.ascontiguousarray(
                np.asarray(q_quad.weights, dtype=np.float64).ravel()
            )
            # Exact 1D Lagrange-to-proxy mass matrix on [-1, 1]:
            # M_vol[m, j] = int_{-1}^{1} psi_m(t) * phi_j(t) dt, divided by w_j
            # so multiplying by q_weights = (b_s/2)^d * prod(w_j) yields the
            # exact volume integral over each leaf box B_s.
            n_gl_proj = max(self.q_order, (self.n_proxy + self.q_order) // 2 + 2)
            t_g, w_g = np.polynomial.legendre.leggauss(n_gl_proj)
            psi_g = evaluate_lagrange_basis_1d_all(proxy_nodes, t_g)
            phi_g = evaluate_lagrange_basis_1d_all(q_nodes_1d, t_g)
            m_vol = (psi_g * w_g[None, :]) @ phi_g.T
            m_p2proxy = np.ascontiguousarray(
                m_vol / q_weights_1d[None, :], dtype=self.real_dtype
            )

            # Precompute exact tree-order leaf Gauss-Legendre weights for calls
            # that omit q_weights.
            w_nd_unit = q_weights_1d
            for _ in range(self.dim - 1):
                w_nd_unit = np.multiply.outer(w_nd_unit, q_weights_1d)
            w_nd_flat = w_nd_unit.ravel()
            leaf_half = 0.5 * self.root_extent * np.exp2(
                -box_levels[self.leaf_boxes_host].astype(np.float64)
            )
            w_tree_host = np.zeros(self.n_pts, dtype=self.real_dtype)
            leaf_scales = (leaf_half**self.dim).astype(np.float64)
            w_tree_host[self.leaf_gather_idx_host] = (
                leaf_scales[:, None] * w_nd_flat[None, :]
            ).astype(self.real_dtype)
            self._default_gl_weights_tree_dev = cla.to_device(queue, w_tree_host)
        else:
            m_p2proxy = np.ascontiguousarray(m_proxy2p_base, dtype=self.real_dtype)

        m_p2proxy_dev = cla.to_device(queue, m_p2proxy)
        m_proxy2p_dev = cla.to_device(queue, m_proxy2p)
        self.p2proxy_mats_dev = tuple([m_p2proxy_dev] * self.dim)
        self.proxy2p_mats_dev = tuple([m_proxy2p_dev] * self.dim)

        # Two 1D refinement/coarsening matrices (left half s=0, right half s=1)
        m_refine_1d_host: list[np.ndarray] = []
        m_coarsen_1d_host: list[np.ndarray] = []
        m_refine_1d = []
        m_coarsen_1d = []
        for s in (0, 1):
            mapped = 0.5 * (proxy_nodes + (2 * s - 1))
            mat_r_f64 = np.ascontiguousarray(
                evaluate_lagrange_basis_1d_all(proxy_nodes, mapped).T,
                dtype=np.float64,
            )  # (n_proxy, n_proxy)
            m_refine_1d_host.append(mat_r_f64)
            m_coarsen_1d_host.append(np.ascontiguousarray(mat_r_f64.T))
            m_refine_1d.append(
                cla.to_device(queue, np.ascontiguousarray(mat_r_f64, dtype=self.real_dtype))
            )
            m_coarsen_1d.append(
                cla.to_device(
                    queue, np.ascontiguousarray(mat_r_f64.T, dtype=self.real_dtype)
                )
            )

        # Fused 1D leaf-to-parent (M_coarsen @ M_p2proxy) and parent-to-leaf
        # (M_proxy2p @ M_refine) matrices used to stream finest-level leaves
        # directly into non-leaf parents without storing leaf proxy buffers.
        m_p2proxy_f64 = m_p2proxy.astype(np.float64, copy=False)
        m_proxy2p_f64 = m_proxy2p.astype(np.float64, copy=False)
        m_l2p_1d = [
            cla.to_device(
                queue,
                np.ascontiguousarray(m_coarsen_1d_host[s] @ m_p2proxy_f64, dtype=self.real_dtype),
            )
            for s in (0, 1)
        ]
        m_p2l_1d = [
            cla.to_device(
                queue,
                np.ascontiguousarray(m_proxy2p_f64 @ m_refine_1d_host[s], dtype=self.real_dtype),
            )
            for s in (0, 1)
        ]

        # Per-octant tuple of dim 1D matrices for Parent2Child, Proxy2Parent,
        # and fused Leaf2Parent / Parent2Leaf streaming.
        n_octants = 1 << self.dim
        self.parent2child_mats_dev: tuple[tuple[cla.Array, ...], ...] = tuple(
            tuple(m_refine_1d[(slot >> ax) & 1] for ax in range(self.dim))
            for slot in range(n_octants)
        )
        self.proxy2parent_mats_dev: tuple[tuple[cla.Array, ...], ...] = tuple(
            tuple(m_coarsen_1d[(slot >> ax) & 1] for ax in range(self.dim))
            for slot in range(n_octants)
        )
        self.leaf2parent_mats_dev: tuple[tuple[cla.Array, ...], ...] = tuple(
            tuple(m_l2p_1d[(slot >> ax) & 1] for ax in range(self.dim))
            for slot in range(n_octants)
        )
        self.parent2leaf_mats_dev: tuple[tuple[cla.Array, ...], ...] = tuple(
            tuple(m_p2l_1d[(slot >> ax) & 1] for ax in range(self.dim))
            for slot in range(n_octants)
        )

        # Precompute Root level (G_root) and Difference levels (D_0 .. D_{L-1})
        # PW plans first so we know exactly which boxes participate in PW passes.
        self.root_pw_plan = self._build_root_pw_plan(queue, proxy_nodes)
        raw_diff_plans = [
            self._build_diff_pw_plan(queue, lev, proxy_nodes)
            for lev in range(self.max_level)
        ]

        # Compact proxy box table: allocate proxy_q / proxy_u ONLY for non-leaf
        # boxes (plus root box 0 and any coarse adaptive leaf appearing in a
        # Rule-B difference-level colleague pair). On uniform 3D trees this cuts
        # proxy memory by ~8x (and eliminates leaf-level Proxy2Parent/Parent2Child).
        needs_proxy = (~self.is_leaf_host).copy()
        if self.n_boxes > 0:
            needs_proxy[0] = True
        for lp_plan in raw_diff_plans:
            if lp_plan.n_active > 0:
                needs_proxy[lp_plan.active_boxes_host] = True

        self.proxy_boxes_host = np.flatnonzero(needs_proxy).astype(np.int32)
        self.n_proxy_boxes = int(self.proxy_boxes_host.size)
        box_to_proxy_slot = np.full(self.n_boxes, -1, dtype=np.int32)
        box_to_proxy_slot[self.proxy_boxes_host] = np.arange(
            self.n_proxy_boxes, dtype=np.int32
        )
        self.box_to_proxy_slot_host = box_to_proxy_slot

        # Finalize diff PW plans with compact proxy slot indices + optional
        # memory-bounded slabs (directional) or target chunks (CSR).
        self.diff_pw_plans: list[Any] = [
            self._finalize_pw_plan(queue, lp_plan, box_to_proxy_slot)
            for lp_plan in raw_diff_plans
        ]

        # Build compact per-level octant child/parent index maps (only for
        # children stored in proxy_q/proxy_u) and record parent/octant for every
        # streamed leaf box.
        child_parent_host = np.full(self.n_boxes, -1, dtype=np.int32)
        child_octant_host = np.full(self.n_boxes, -1, dtype=np.int32)
        self.octant_levels: list[Any] = []
        for lev in range(1, self.max_level + 1):
            slot_ch: list[list[int]] = [[] for _ in range(n_octants)]
            slot_pa: list[list[int]] = [[] for _ in range(n_octants)]
            parents_at_prev = np.flatnonzero(
                (box_levels == lev - 1) & (~self.is_leaf_host)
            )
            for pid in parents_at_prev.tolist():
                p_center = box_centers[:, pid]
                p_slot = int(box_to_proxy_slot[pid])
                for raw_cid in box_child_ids[:, pid].tolist():
                    cid = int(raw_cid)
                    if cid == 0:
                        continue
                    c_center = box_centers[:, cid]
                    slot = 0
                    for ax in range(self.dim):
                        if c_center[ax] > p_center[ax]:
                            slot |= 1 << ax
                    child_parent_host[cid] = pid
                    child_octant_host[cid] = slot
                    c_slot = int(box_to_proxy_slot[cid])
                    if c_slot >= 0:
                        slot_ch[slot].append(c_slot)
                        slot_pa[slot].append(p_slot)

            if any(slot_ch):
                self.octant_levels.append(
                    _OctantLevelMap(
                        level=lev,
                        slot_children_dev=tuple(
                            cla.to_device(queue, np.asarray(ch, dtype=np.int32))
                            if ch
                            else None
                            for ch in slot_ch
                        ),
                        slot_parents_dev=tuple(
                            cla.to_device(queue, np.asarray(pa, dtype=np.int32))
                            if pa
                            else None
                            for pa in slot_pa
                        ),
                    )
                )

        # Partition leaf boxes into stored leaves (have proxy slots, e.g., root-
        # only tree or adaptive boundary coarse leaves) vs. streamed leaves
        # (fused Leaf2Parent / Parent2Leaf grouped by octant).
        stored_leaf_pos: list[int] = []
        stored_leaf_slots: list[int] = []
        streamed_pos_by_slot: list[list[int]] = [[] for _ in range(n_octants)]
        streamed_pa_by_slot: list[list[int]] = [[] for _ in range(n_octants)]

        for li, bid in enumerate(self.leaf_boxes_host.tolist()):
            pslot = int(box_to_proxy_slot[bid])
            if pslot >= 0:
                stored_leaf_pos.append(li)
                stored_leaf_slots.append(pslot)
            else:
                pid = int(child_parent_host[bid])
                oct_s = int(child_octant_host[bid])
                if pid < 0 or oct_s < 0 or int(box_to_proxy_slot[pid]) < 0:
                    raise RuntimeError(
                        f"streamed leaf box {bid} has invalid parent {pid} / octant {oct_s}"
                    )
                streamed_pos_by_slot[oct_s].append(li)
                streamed_pa_by_slot[oct_s].append(int(box_to_proxy_slot[pid]))

        if stored_leaf_pos:
            self._stored_leaf_gather_idx_dev: cla.Array | None = cla.to_device(
                queue,
                np.ascontiguousarray(
                    self.leaf_gather_idx_host[stored_leaf_pos], dtype=np.int64
                ),
            )
            self._stored_leaf_proxy_slots_dev: cla.Array | None = cla.to_device(
                queue, np.asarray(stored_leaf_slots, dtype=np.int32)
            )
            self._n_stored_leaves = len(stored_leaf_pos)
        else:
            self._stored_leaf_gather_idx_dev = None
            self._stored_leaf_proxy_slots_dev = None
            self._n_stored_leaves = 0

        self._streamed_slot_gather_idx_dev: tuple[cla.Array | None, ...] = tuple(
            cla.to_device(
                queue,
                np.ascontiguousarray(self.leaf_gather_idx_host[pos_list], dtype=np.int64),
            )
            if pos_list
            else None
            for pos_list in streamed_pos_by_slot
        )
        self._streamed_slot_parent_slots_dev: tuple[cla.Array | None, ...] = tuple(
            cla.to_device(queue, np.asarray(pa_list, dtype=np.int32))
            if pa_list
            else None
            for pa_list in streamed_pa_by_slot
        )

        # Persistent compact proxy buffers (reused across evaluate() calls)
        proxy_shape = (self.n_proxy,) * self.dim
        self._proxy_q_dev = cla.empty(
            queue,
            (self.n_proxy_boxes, self.n_in, *proxy_shape),
            dtype=self.proxy_dtype,
            allocator=self._mem_pool,
        )
        self._proxy_u_dev = cla.empty(
            queue,
            (self.n_proxy_boxes, self.n_out, *proxy_shape),
            dtype=self.proxy_dtype,
            allocator=self._mem_pool,
        )

        # Exact cumulative W_{sigma_s}(0) = G_root(0) + sum_{ell < s} D_ell(0)
        # used for exact self-exclusion on discrete point sums.
        w_zero = [self.root_pw_plan.zero_val_host.copy()]
        for lev in range(self.max_level):
            w_zero.append(w_zero[-1] + self.diff_pw_plans[lev].zero_val_host)
        self.w_smooth_at_zero: list[np.ndarray] = w_zero

        # Precompute List 1 leaf neighbor pairs for local residual evaluation
        self.list1_leaf_pairs = _build_list1_leaf_pairs(
            self.leaf_boxes_host,
            box_centers,
            box_levels,
            self.root_extent,
            trav,
            queue=queue,
        )

    @property
    def leaf_gather_idx_dev(self) -> cla.Array:
        """Device ``(n_leaves, n_q)`` gather-index table (uploaded lazily on first access)."""
        if self._leaf_gather_idx_dev_cache is None:
            if (
                self._n_stored_leaves == self.n_leaves
                and self._stored_leaf_gather_idx_dev is not None
            ):
                self._leaf_gather_idx_dev_cache = self._stored_leaf_gather_idx_dev
            else:
                self._leaf_gather_idx_dev_cache = cla.to_device(
                    self.queue, self.leaf_gather_idx_host
                )
        return self._leaf_gather_idx_dev_cache

    @property
    def proxy_memory_bytes(self) -> int:
        """Total device bytes held by persistent ``proxy_q`` and ``proxy_u`` buffers."""
        return int(self._proxy_q_dev.nbytes + self._proxy_u_dev.nbytes)

    def free_workspace(self) -> None:
        """Release pooled temporary device buffers held by this solver."""
        self._mem_pool.free_held()

    def _build_root_pw_plan(
        self, queue: cl.CommandQueue, proxy_nodes: np.ndarray
    ) -> Any:
        """Precompute root smooth kernel :math:`G_{\\mathrm{root}}` device plan."""
        b0 = self.root_extent
        k_1d, w_1d, win_r = _resolve_plan_pw_grid(
            self.plan, self.dim, 0, b0, is_root=True
        )
        k_last, w_last = _try_hermitian_halfspace_axis(
            k_1d,
            w_1d,
            is_complex=self.is_complex,
            dim=self.dim,
            n_out=self.n_out,
            n_in=self.n_in,
            eval_probe=lambda kg, kv: _call_root_fourier(
                self.kernel, kg, kv, self.sigma_levels[0], win_r
            ),
        )
        k_axes = (*([k_1d] * (self.dim - 1)), k_last)
        w_axes = (*([w_1d] * (self.dim - 1)), w_last)
        pw_shape = tuple(int(k.size) for k in k_axes)

        k_grids = tuple(np.meshgrid(*k_axes, indexing="ij"))
        k_vec = np.stack(k_grids, axis=0)  # (dim, *pw_shape)
        w_nd = np.prod(np.stack(np.meshgrid(*w_axes, indexing="ij"), axis=0), axis=0)

        sym_raw = _call_root_fourier(self.kernel, k_grids, k_vec, self.sigma_levels[0], win_r)
        sym = _normalize_kernel_eval(sym_raw, self.n_out, self.n_in, pw_shape)
        sym_weighted = sym * w_nd[None, None, ...]
        zero_val = np.sum(sym_weighted, axis=tuple(range(2, 2 + self.dim)))
        if not self.is_complex:
            zero_val = np.real(zero_val)

        sym_dtype = self.complex_dtype if np.iscomplexobj(sym_weighted) else self.real_dtype
        sym_dev = cla.to_device(queue, np.ascontiguousarray(sym_weighted, dtype=sym_dtype))

        phase_full = np.outer(k_1d, 0.5 * b0 * proxy_nodes)
        m_p2pw_dev = cla.to_device(
            queue, np.ascontiguousarray(np.exp(-1j * phase_full), dtype=self.complex_dtype)
        )
        m_pw2p_dev = cla.to_device(
            queue, np.ascontiguousarray(np.exp(+1j * phase_full).T, dtype=self.complex_dtype)
        )
        if k_last is k_1d:
            m_p2pw_last_dev = m_p2pw_dev
            m_pw2p_last_dev = m_pw2p_dev
        else:
            phase_last = np.outer(k_last, 0.5 * b0 * proxy_nodes)
            m_p2pw_last_dev = cla.to_device(
                queue, np.ascontiguousarray(np.exp(-1j * phase_last), dtype=self.complex_dtype)
            )
            m_pw2p_last_dev = cla.to_device(
                queue, np.ascontiguousarray(np.exp(+1j * phase_last).T, dtype=self.complex_dtype)
            )

        shift_one_full = cla.to_device(
            queue, np.ones((1, int(k_1d.size)), dtype=self.complex_dtype)
        )
        shift_one_last = (
            shift_one_full
            if k_last is k_1d
            else cla.to_device(queue, np.ones((1, int(k_last.size)), dtype=self.complex_dtype))
        )
        return _LevelPWPlan(
            level=0,
            box_extent=b0,
            n_active=1,
            n_pairs=1,
            active_boxes_host=np.array([0], dtype=np.int32),
            active_boxes_dev=cla.to_device(queue, np.array([0], dtype=np.int32)),
            csr_starts_dev=cla.to_device(queue, np.array([0, 1], dtype=np.int32)),
            pair_sbox_dev=cla.to_device(queue, np.array([0], dtype=np.int32)),
            pair_shift_ids_dev=cla.to_device(
                queue, np.zeros((1, self.dim), dtype=np.int32)
            ),
            shifts_1d_dev=(*([shift_one_full] * (self.dim - 1)), shift_one_last),
            symbol_dev=sym_dev,
            proxy2pw_mats_dev=(*([m_p2pw_dev] * (self.dim - 1)), m_p2pw_last_dev),
            pw2proxy_mats_dev=(*([m_pw2p_dev] * (self.dim - 1)), m_pw2p_last_dev),
            zero_val_host=np.asarray(zero_val),
        )

    def _build_diff_pw_plan(
        self, queue: cl.CommandQueue, level: int, proxy_nodes: np.ndarray
    ) -> Any:
        """Precompute difference kernel :math:`D_\\ell` device plan at *level*."""
        b_ell = self.root_extent * (0.5**level)
        k_1d, w_1d, _ = _resolve_plan_pw_grid(
            self.plan, self.dim, level, b_ell, is_root=False
        )
        sigma_c = self.sigma_levels[level]
        sigma_f = self.sigma_levels[level + 1]
        k_last, w_last = _try_hermitian_halfspace_axis(
            k_1d,
            w_1d,
            is_complex=self.is_complex,
            dim=self.dim,
            n_out=self.n_out,
            n_in=self.n_in,
            eval_probe=lambda kg, kv: _call_diff_fourier(
                self.kernel, kg, kv, sigma_f, sigma_c
            ),
        )
        k_axes = (*([k_1d] * (self.dim - 1)), k_last)
        w_axes = (*([w_1d] * (self.dim - 1)), w_last)
        pw_shape = tuple(int(k.size) for k in k_axes)

        k_grids = tuple(np.meshgrid(*k_axes, indexing="ij"))
        k_vec = np.stack(k_grids, axis=0)
        w_nd = np.prod(np.stack(np.meshgrid(*w_axes, indexing="ij"), axis=0), axis=0)

        sym_raw = _call_diff_fourier(self.kernel, k_grids, k_vec, sigma_f, sigma_c)
        sym = _normalize_kernel_eval(sym_raw, self.n_out, self.n_in, pw_shape)
        sym_weighted = sym * w_nd[None, None, ...]
        zero_val = np.sum(sym_weighted, axis=tuple(range(2, 2 + self.dim)))
        if not self.is_complex:
            zero_val = np.real(zero_val)

        sym_dtype = self.complex_dtype if np.iscomplexobj(sym_weighted) else self.real_dtype
        sym_dev = cla.to_device(queue, np.ascontiguousarray(sym_weighted, dtype=sym_dtype))

        phase_full = np.outer(k_1d, 0.5 * b_ell * proxy_nodes)
        m_p2pw_dev = cla.to_device(
            queue, np.ascontiguousarray(np.exp(-1j * phase_full), dtype=self.complex_dtype)
        )
        m_pw2p_dev = cla.to_device(
            queue, np.ascontiguousarray(np.exp(+1j * phase_full).T, dtype=self.complex_dtype)
        )
        if k_last is k_1d:
            m_p2pw_last_dev = m_p2pw_dev
            m_pw2p_last_dev = m_pw2p_dev
        else:
            phase_last = np.outer(k_last, 0.5 * b_ell * proxy_nodes)
            m_p2pw_last_dev = cla.to_device(
                queue, np.ascontiguousarray(np.exp(-1j * phase_last), dtype=self.complex_dtype)
            )
            m_pw2p_last_dev = cla.to_device(
                queue, np.ascontiguousarray(np.exp(+1j * phase_last).T, dtype=self.complex_dtype)
            )

        # 3 shift codes {-1, 0, +1} -> exp(+i * k * b_ell * delta)
        deltas = np.array([-1.0, 0.0, 1.0], dtype=np.float64)
        shifts_full = np.ascontiguousarray(
            np.exp(1j * np.outer(deltas * b_ell, k_1d)), dtype=self.complex_dtype
        )
        shifts_dev = cla.to_device(queue, shifts_full)
        if k_last is k_1d:
            shifts_last = shifts_full
            shifts_last_dev = shifts_dev
        else:
            shifts_last = np.ascontiguousarray(
                np.exp(1j * np.outer(deltas * b_ell, k_last)), dtype=self.complex_dtype
            )
            shifts_last_dev = cla.to_device(queue, shifts_last)

        level_boxes = np.flatnonzero(self.box_levels_host == level).astype(np.int32)
        active_boxes, csr_starts, pair_sbox, pair_sids = _find_colleagues_at_level(
            level_boxes,
            self.box_centers_host,
            self.is_leaf_host,
            b_ell,
        )
        n_active = int(active_boxes.size)
        n_pairs = int(csr_starts[-1]) if n_active > 0 else 0

        dir_nbrs = _try_build_directional_neighbors(
            active_boxes, self.box_centers_host, self.is_leaf_host, b_ell
        )
        nbr_minus_dev = None
        nbr_plus_dev = None
        shifts_minus_dev = None
        shifts_plus_dev = None
        grid_spans: tuple[int, ...] | None = None
        if dir_nbrs is not None:
            ordered_active, grid_spans, nm_list, np_list = dir_nbrs
            active_boxes = ordered_active
            nbr_minus_dev = tuple(cla.to_device(queue, arr) for arr in nm_list)
            nbr_plus_dev = tuple(cla.to_device(queue, arr) for arr in np_list)
            # Source at target - e_a (nbr_minus) has c_t - c_s = +b_ell -> shift code +1 (index 2).
            # Source at target + e_a (nbr_plus)  has c_t - c_s = -b_ell -> shift code -1 (index 0).
            sh_m_full = cla.to_device(queue, np.ascontiguousarray(shifts_full[2]))
            sh_p_full = cla.to_device(queue, np.ascontiguousarray(shifts_full[0]))
            if k_last is k_1d:
                sh_m_last, sh_p_last = sh_m_full, sh_p_full
            else:
                sh_m_last = cla.to_device(queue, np.ascontiguousarray(shifts_last[2]))
                sh_p_last = cla.to_device(queue, np.ascontiguousarray(shifts_last[0]))
            shifts_minus_dev = (*([sh_m_full] * (self.dim - 1)), sh_m_last)
            shifts_plus_dev = (*([sh_p_full] * (self.dim - 1)), sh_p_last)

        return _LevelPWPlan(
            level=level,
            box_extent=b_ell,
            n_active=n_active,
            n_pairs=n_pairs,
            active_boxes_host=active_boxes,
            active_boxes_dev=cla.to_device(
                queue, active_boxes if n_active > 0 else np.zeros(1, dtype=np.int32)
            ),
            csr_starts_dev=cla.to_device(queue, csr_starts),
            pair_sbox_dev=cla.to_device(queue, pair_sbox),
            pair_shift_ids_dev=cla.to_device(queue, pair_sids),
            shifts_1d_dev=(*([shifts_dev] * (self.dim - 1)), shifts_last_dev),
            symbol_dev=sym_dev,
            proxy2pw_mats_dev=(*([m_p2pw_dev] * (self.dim - 1)), m_p2pw_last_dev),
            pw2proxy_mats_dev=(*([m_pw2p_dev] * (self.dim - 1)), m_pw2p_last_dev),
            zero_val_host=np.asarray(zero_val),
            nbr_minus_dev=nbr_minus_dev,
            nbr_plus_dev=nbr_plus_dev,
            shifts_minus_dev=shifts_minus_dev,
            shifts_plus_dev=shifts_plus_dev,
            grid_spans=grid_spans,
            csr_starts_host=None if dir_nbrs is not None else csr_starts,
            pair_sbox_host=None if dir_nbrs is not None else pair_sbox,
            pair_shift_ids_host=None if dir_nbrs is not None else pair_sids,
        )

    def _finalize_pw_plan(
        self,
        queue: cl.CommandQueue,
        lp_plan: _LevelPWPlan,
        box_to_proxy_slot: np.ndarray,
    ) -> _LevelPWPlan:
        """Remap *lp_plan* to compact proxy slots and precompute memory-bounded slabs/chunks."""
        if lp_plan.n_active == 0 or lp_plan.n_pairs == 0:
            return lp_plan

        active_slots = np.ascontiguousarray(
            box_to_proxy_slot[lp_plan.active_boxes_host], dtype=np.int32
        )
        active_slots_dev = cla.to_device(queue, active_slots)

        pw_shape = tuple(int(s) for s in lp_plan.symbol_dev.shape[2:])
        n_k = int(math.prod(pw_shape))
        bytes_per_box = (
            max(self.n_in, self.n_out) * n_k * self.complex_dtype.itemsize
        )
        # Concurrent PW tensors during directional translation:
        # 4 in 3D (src_pw + 2 alternating directional intermediates + out_pw),
        # 3 in 2D (src_pw + 1 intermediate + out_pw).
        n_pw_tensors = 4 if self.dim == 3 else 3
        total_pw_bytes = n_pw_tensors * lp_plan.n_active * bytes_per_box
        slabs: tuple[_PWSlabPlan, ...] | None = None
        csr_chunks: tuple[_PWCSRChunkPlan, ...] | None = None

        if total_pw_bytes > self.max_workspace_bytes:
            max_boxes = max(
                1, self.max_workspace_bytes // max(1, n_pw_tensors * bytes_per_box)
            )
            if lp_plan.grid_spans is not None and lp_plan.grid_spans[0] >= 2:
                nx = lp_plan.grid_spans[0]
                tail_spans = lp_plan.grid_spans[1:]
                plane_size = int(math.prod(tail_spans))
                # Account for up to 2 halo planes along axis 0
                slab_w = max(1, min(nx, max(1, (max_boxes // max(1, plane_size)) - 2)))
                if slab_w < nx:
                    slab_list: list[_PWSlabPlan] = []
                    for x0 in range(0, nx, slab_w):
                        x1 = min(nx, x0 + slab_w)
                        h0 = max(0, x0 - 1)
                        h1 = min(nx, x1 + 1)
                        h_spans = (h1 - h0, *tail_spans)
                        nm_s, np_s = _build_cartesian_neighbors(h_spans)
                        halo_slots = active_slots[h0 * plane_size : h1 * plane_size]
                        tgt_slots = active_slots[x0 * plane_size : x1 * plane_size]
                        slab_list.append(
                            _PWSlabPlan(
                                halo_proxy_slots_dev=cla.to_device(
                                    queue, np.ascontiguousarray(halo_slots)
                                ),
                                tgt_proxy_slots_dev=cla.to_device(
                                    queue, np.ascontiguousarray(tgt_slots)
                                ),
                                inner_offset=(x0 - h0) * plane_size,
                                inner_count=(x1 - x0) * plane_size,
                                nbr_minus_dev=tuple(
                                    cla.to_device(queue, arr) for arr in nm_s
                                ),
                                nbr_plus_dev=tuple(
                                    cla.to_device(queue, arr) for arr in np_s
                                ),
                            )
                        )
                    slabs = tuple(slab_list)
            elif (
                lp_plan.nbr_minus_dev is None
                and lp_plan.csr_starts_host is not None
                and lp_plan.pair_sbox_host is not None
                and lp_plan.pair_shift_ids_host is not None
            ):
                starts_h = lp_plan.csr_starts_host
                sbox_h = lp_plan.pair_sbox_host
                sids_h = lp_plan.pair_shift_ids_host
                # Total box-PW tensors that fit inside max_workspace_bytes.
                # Peak live tensors for a CSR chunk with n_src unique sources and
                # n_tgt targets is max(2 * n_src, n_src + n_tgt, 2 * n_tgt).
                tensor_budget = max(
                    1, self.max_workspace_bytes // max(1, bytes_per_box)
                )
                chunk_ranges: list[tuple[int, int]] = []
                t0 = 0
                while t0 < lp_plan.n_active:
                    src_set: set[int] = set()
                    t1 = t0
                    while t1 < lp_plan.n_active:
                        row_srcs = sbox_h[int(starts_h[t1]) : int(starts_h[t1 + 1])]
                        cand_n_src = len(src_set)
                        for s_id in row_srcs.tolist():
                            if s_id not in src_set:
                                cand_n_src += 1
                        cand_n_tgt = (t1 - t0) + 1
                        peak_tensors = max(
                            2 * cand_n_src,
                            cand_n_src + cand_n_tgt,
                            2 * cand_n_tgt,
                        )
                        if t1 > t0 and peak_tensors > tensor_budget:
                            break
                        src_set.update(row_srcs.tolist())
                        t1 += 1
                    chunk_ranges.append((t0, t1))
                    t0 = t1

                if len(chunk_ranges) > 1:
                    chunk_list: list[_PWCSRChunkPlan] = []
                    for t0, t1 in chunk_ranges:
                        p0 = int(starts_h[t0])
                        p1 = int(starts_h[t1])
                        local_starts = (starts_h[t0 : t1 + 1] - p0).astype(np.int32)
                        sub_sbox = sbox_h[p0:p1]
                        sub_sids = sids_h[p0:p1]
                        if sub_sbox.size > 0:
                            u_src, inv = np.unique(sub_sbox, return_inverse=True)
                            src_slots = active_slots[u_src]
                            local_sbox = inv.astype(np.int32)
                        else:
                            src_slots = np.zeros(1, dtype=np.int32)
                            local_sbox = np.zeros(1, dtype=np.int32)
                            sub_sids = np.zeros((1, self.dim), dtype=np.int32)
                        chunk_list.append(
                            _PWCSRChunkPlan(
                                src_proxy_slots_dev=cla.to_device(
                                    queue, np.ascontiguousarray(src_slots, dtype=np.int32)
                                ),
                                tgt_proxy_slots_dev=cla.to_device(
                                    queue,
                                    np.ascontiguousarray(active_slots[t0:t1], dtype=np.int32),
                                ),
                                csr_starts_dev=cla.to_device(
                                    queue, np.ascontiguousarray(local_starts, dtype=np.int32)
                                ),
                                pair_sbox_dev=cla.to_device(
                                    queue, np.ascontiguousarray(local_sbox, dtype=np.int32)
                                ),
                                pair_shift_ids_dev=cla.to_device(
                                    queue, np.ascontiguousarray(sub_sids, dtype=np.int32)
                                ),
                            )
                        )
                    csr_chunks = tuple(chunk_list)

        return replace(
            lp_plan,
            active_boxes_dev=active_slots_dev,
            slabs=slabs,
            csr_chunks=csr_chunks,
        )

    def _eval_local_direct(
        self,
        charges_tree_host: np.ndarray,
    ) -> np.ndarray:
        """Evaluate List 1 local residual :math:`G_{\\mathrm{local}}` directly on host."""
        out_dtype = self.complex_dtype if self.is_complex else self.real_dtype
        out = np.zeros((self.n_out, self.n_pts), dtype=out_dtype)

        pts = self.tree_sources_host  # (dim, n_pts)
        leaf_levels = self.box_levels_host[self.leaf_boxes_host]
        gidx = self.leaf_gather_idx_host  # (n_leaves, n_q)

        for lt, ls in self.list1_leaf_pairs:
            t_ids = gidx[lt]
            s_ids = gidx[ls]
            lev_max = max(int(leaf_levels[lt]), int(leaf_levels[ls]))
            sigma = self.sigma_levels[lev_max]

            xt = pts[:, t_ids]  # (dim, n_q)
            xs = pts[:, s_ids]  # (dim, n_q)
            r_vec = xt[:, :, None] - xs[:, None, :]  # (dim, n_q, n_q)

            if lt == ls and self.exclude_self:
                # Avoid division by zero on diagonal before replacing with -W_sigma(0)
                diag = np.arange(self.n_q)
                r_eval = r_vec.copy()
                r_eval[0, diag, diag] = 1.0
                k_raw = self.kernel.eval_local_residual(
                    r_eval.reshape(self.dim, -1), sigma
                )
                k_mat = _normalize_kernel_eval(
                    k_raw, self.n_out, self.n_in, (self.n_q * self.n_q,)
                ).reshape(self.n_out, self.n_in, self.n_q, self.n_q).astype(
                    out_dtype, copy=True
                )
                w0 = self.w_smooth_at_zero[lev_max].astype(out_dtype, copy=False)
                k_mat[:, :, diag, diag] = -w0[:, :, None]
            else:
                k_raw = self.kernel.eval_local_residual(
                    r_vec.reshape(self.dim, -1), sigma
                )
                k_mat = _normalize_kernel_eval(
                    k_raw, self.n_out, self.n_in, (self.n_q * self.n_q,)
                ).reshape(self.n_out, self.n_in, self.n_q, self.n_q).astype(
                    out_dtype, copy=False
                )

            qs = charges_tree_host[:, s_ids]  # (n_in, n_q)
            # out[:, t_ids] += sum_{ci, j} k_mat[co, ci, i, j] * qs[ci, j]
            out[:, t_ids] += np.einsum("oijm,im->oj", k_mat, qs)

        return out

    def evaluate(
        self,
        charges: cla.Array | np.ndarray,
        *,
        q_weights: cla.Array | np.ndarray | None = None,
        in_tree_order: bool = False,
        include_local: bool = True,
        transform: str | None = None,
        return_device: bool = False,
    ) -> cla.Array | np.ndarray:
        """Evaluate the DMK potential for input *charges*.

        :arg charges: charge (or density, if *q_weights* is provided) array of
            shape ``(n_pts,)`` for scalar kernels or ``(n_in, n_pts)``.
        :arg q_weights: optional shape ``(n_pts,)`` quadrature weights
            multiplied into *charges* on device.  When ``volume_projection=True``
            and *q_weights* is omitted, the canonical leaf Gauss-Legendre
            weights are applied automatically; if provided, *q_weights* should
            match the canonical leaf Gauss-Legendre weights for standard
            volume integrals.
        :arg in_tree_order: if True, *charges* (and *q_weights*) are already in
            ``tree`` particle order and the output is returned in tree order;
            otherwise user order (``tree.user_source_ids`` /
            ``tree.sorted_target_ids``) is used.
        :arg include_local: if True (default), add the List 1 local residual
            :math:`G_{\\mathrm{local}}`; set to False to return only the smooth
            multilevel contribution :math:`W_\\sigma`.
        :arg transform: override default Loopy transform (``'auto'``, ``'cpu'``,
            or ``'gpu'``).
        :arg return_device: if True, return a :class:`pyopencl.array.Array`;
            otherwise return a host :class:`numpy.ndarray`.
        :returns: potential of shape ``(n_pts,)`` when ``n_out == 1`` and input
            was 1D, or ``(n_out, n_pts)``.
        """
        tf = self.transform if transform is None else transform
        queue = self.queue

        # Normalize input shape to (n_in, n_pts)
        is_1d_input = False
        if isinstance(charges, cla.Array):
            q_in_host = None
            q_arr_in = charges
            if q_arr_in.ndim == 1:
                if self.n_in != 1:
                    raise ValueError(
                        f"1D charges require n_in=1, got n_in={self.n_in}"
                    )
                is_1d_input = True
                q_arr_in = q_arr_in.reshape(1, self.n_pts)
        else:
            q_np = np.asarray(charges)
            if q_np.ndim == 1:
                if self.n_in != 1:
                    raise ValueError(
                        f"1D charges require n_in=1, got n_in={self.n_in}"
                    )
                is_1d_input = True
                q_np = q_np.reshape(1, self.n_pts)
            q_in_host = q_np
            q_arr_in = None

        target_in_dtype = self.complex_dtype if self.is_complex else self.real_dtype
        if q_arr_in is not None:
            if q_arr_in.shape != (self.n_in, self.n_pts):
                raise ValueError(
                    f"charges shape {q_arr_in.shape} != {(self.n_in, self.n_pts)}"
                )
            if in_tree_order and np.dtype(q_arr_in.dtype) == target_in_dtype:
                charges_tree_dev = (
                    q_arr_in if q_arr_in.flags.c_contiguous else q_arr_in.copy(queue=queue)
                )
            else:
                q_np = q_arr_in.get(queue=queue)
                if not in_tree_order:
                    q_np = q_np[:, self.user_source_ids_host]
                charges_tree_dev = cla.to_device(
                    queue, np.ascontiguousarray(q_np, dtype=target_in_dtype)
                )
        else:
            assert q_in_host is not None
            if q_in_host.shape != (self.n_in, self.n_pts):
                raise ValueError(
                    f"charges shape {q_in_host.shape} != {(self.n_in, self.n_pts)}"
                )
            q_np = (
                q_in_host
                if in_tree_order
                else q_in_host[:, self.user_source_ids_host]
            )
            charges_tree_dev = cla.to_device(
                queue, np.ascontiguousarray(q_np, dtype=target_in_dtype)
            )

        weights_tree_dev: cla.Array | None = None
        if q_weights is not None:
            if isinstance(q_weights, cla.Array):
                if q_weights.size != self.n_pts:
                    raise ValueError(f"q_weights size {q_weights.size} != {self.n_pts}")
                if (
                    in_tree_order
                    and np.dtype(q_weights.dtype) == self.real_dtype
                    and q_weights.flags.c_contiguous
                ):
                    weights_tree_dev = (
                        q_weights
                        if q_weights.shape == (self.n_pts,)
                        else q_weights.reshape(self.n_pts)
                    )
                else:
                    w_np = q_weights.get(queue=queue).ravel()
                    if not in_tree_order:
                        w_np = w_np[self.user_source_ids_host]
                    weights_tree_dev = cla.to_device(
                        queue, np.ascontiguousarray(w_np, dtype=self.real_dtype)
                    )
            else:
                w_np = _to_host(q_weights, queue).ravel()
                if w_np.size != self.n_pts:
                    raise ValueError(f"q_weights size {w_np.size} != {self.n_pts}")
                if not in_tree_order:
                    w_np = w_np[self.user_source_ids_host]
                weights_tree_dev = cla.to_device(
                    queue, np.ascontiguousarray(w_np, dtype=self.real_dtype)
                )
        elif self.volume_projection:
            weights_tree_dev = self._default_gl_weights_tree_dev

        proxy_shape = (self.n_proxy,) * self.dim
        q_shape = (self.q_order,) * self.dim
        alloc = self._mem_pool

        # Peak per-leaf workspace across Stages 1 & 6: two concurrent tensors
        # along tensor_contract_nd sweeps between q_order^d and n_proxy^d.
        n_max_side = max(self.q_order, self.n_proxy)
        bytes_per_leaf_work = (
            2
            * max(self.n_in, self.n_out)
            * (n_max_side**self.dim)
            * self.proxy_dtype.itemsize
        )
        leaf_chunk = max(1, self.max_workspace_bytes // max(1, bytes_per_leaf_work))

        # ------------------------------------------------------------------
        # Stage 1: Stored leaf P2Proxy + fused streamed Leaf2Parent
        # ------------------------------------------------------------------
        proxy_q_dev = self._proxy_q_dev
        proxy_q_dev.fill(0, queue=queue)
        evt = cl.enqueue_marker(
            queue, wait_for=list(getattr(proxy_q_dev, "events", ()))
        )

        if (
            self._stored_leaf_gather_idx_dev is not None
            and self._stored_leaf_proxy_slots_dev is not None
        ):
            n_st = self._n_stored_leaves
            for c0 in range(0, n_st, leaf_chunk):
                c1 = min(n_st, c0 + leaf_chunk)
                leaf_q_flat, evt = gather_leaf_particles(
                    queue,
                    charges_tree_dev,
                    self._stored_leaf_gather_idx_dev[c0:c1],
                    weights_dev=weights_tree_dev,
                    transform=tf,
                    cache_owner=self,
                    wait_for=[evt],
                    allocator=alloc,
                )
                leaf_q_nd = leaf_q_flat.reshape(c1 - c0, self.n_in, *q_shape)
                leaf_proxy_q, evt = tensor_contract_nd(
                    queue,
                    leaf_q_nd,
                    self.p2proxy_mats_dev,
                    transform=tf,
                    cache_owner=self,
                    wait_for=[evt],
                    allocator=alloc,
                )
                del leaf_q_flat, leaf_q_nd
                _, evt = scatter_boxes(
                    queue,
                    leaf_proxy_q,
                    self._stored_leaf_proxy_slots_dev[c0:c1],
                    proxy_q_dev,
                    accumulate=True,
                    transform=tf,
                    cache_owner=self,
                    wait_for=[evt],
                )
                del leaf_proxy_q

        did_chunk_work = False
        for slot, (gidx_dev, pa_slots_dev) in enumerate(
            zip(
                self._streamed_slot_gather_idx_dev,
                self._streamed_slot_parent_slots_dev,
                strict=True,
            )
        ):
            if gidx_dev is None or pa_slots_dev is None:
                continue
            n_sl = int(pa_slots_dev.size)
            if n_sl > leaf_chunk:
                did_chunk_work = True
            for c0 in range(0, n_sl, leaf_chunk):
                c1 = min(n_sl, c0 + leaf_chunk)
                leaf_q_flat, evt = gather_leaf_particles(
                    queue,
                    charges_tree_dev,
                    gidx_dev[c0:c1],
                    weights_dev=weights_tree_dev,
                    transform=tf,
                    cache_owner=self,
                    wait_for=[evt],
                    allocator=alloc,
                )
                leaf_q_nd = leaf_q_flat.reshape(c1 - c0, self.n_in, *q_shape)
                coarsened_q, evt = tensor_contract_nd(
                    queue,
                    leaf_q_nd,
                    self.leaf2parent_mats_dev[slot],
                    transform=tf,
                    cache_owner=self,
                    wait_for=[evt],
                    allocator=alloc,
                )
                del leaf_q_flat, leaf_q_nd
                _, evt = scatter_boxes(
                    queue,
                    coarsened_q,
                    pa_slots_dev[c0:c1],
                    proxy_q_dev,
                    accumulate=True,
                    transform=tf,
                    cache_owner=self,
                    wait_for=[evt],
                )
                del coarsened_q
        if did_chunk_work and alloc.held_blocks >= 24:
            evt.wait()
            alloc.free_held()

        # ------------------------------------------------------------------
        # Stage 2: Upward pass Proxy2Parent on stored proxy boxes
        # ------------------------------------------------------------------
        for oct_map in reversed(self.octant_levels):
            for slot, (ch_dev, pa_dev) in enumerate(
                zip(oct_map.slot_children_dev, oct_map.slot_parents_dev, strict=True)
            ):
                if ch_dev is None or pa_dev is None:
                    continue
                child_q, evt = gather_boxes(
                    queue,
                    proxy_q_dev,
                    ch_dev,
                    transform=tf,
                    cache_owner=self,
                    wait_for=[evt],
                    allocator=alloc,
                )
                coarsened_q, evt = tensor_contract_nd(
                    queue,
                    child_q,
                    self.proxy2parent_mats_dev[slot],
                    transform=tf,
                    cache_owner=self,
                    wait_for=[evt],
                    allocator=alloc,
                )
                _, evt = scatter_boxes(
                    queue,
                    coarsened_q,
                    pa_dev,
                    proxy_q_dev,
                    accumulate=True,
                    transform=tf,
                    cache_owner=self,
                    wait_for=[evt],
                )

        # ------------------------------------------------------------------
        # Stage 3: Root level smooth pass G_root at level 0
        # ------------------------------------------------------------------
        proxy_u_dev = self._proxy_u_dev
        proxy_u_dev.fill(0, queue=queue)
        evt = cl.enqueue_marker(
            queue, wait_for=[evt, *getattr(proxy_u_dev, "events", ())]
        )
        rp = self.root_pw_plan
        root_pw_src, evt = tensor_contract_nd(
            queue,
            proxy_q_dev[0:1],
            rp.proxy2pw_mats_dev,
            transform=tf,
            cache_owner=self,
            wait_for=[evt],
            allocator=alloc,
        )
        root_pw_loc, evt = pw_colleague_translate(
            queue,
            root_pw_src,
            rp.symbol_dev,
            rp.shifts_1d_dev,
            rp.csr_starts_dev,
            rp.pair_sbox_dev,
            rp.pair_shift_ids_dev,
            transform=tf,
            cache_owner=self,
            wait_for=[evt],
            allocator=alloc,
        )
        _, evt = tensor_contract_nd(
            queue,
            root_pw_loc,
            rp.pw2proxy_mats_dev,
            out_dev=proxy_u_dev[0:1],
            out_dtype=self.proxy_dtype,
            accumulate=True,
            transform=tf,
            cache_owner=self,
            wait_for=[evt],
            allocator=alloc,
        )

        # ------------------------------------------------------------------
        # Stage 4: Multilevel difference pass D_ell (levels 0 .. max_level-1)
        # ------------------------------------------------------------------
        heavy_workspace = False
        for lp_plan in self.diff_pw_plans:
            if lp_plan.n_active == 0 or lp_plan.n_pairs == 0:
                continue
            if (
                lp_plan.slabs is not None
                and lp_plan.shifts_minus_dev is not None
                and lp_plan.shifts_plus_dev is not None
            ):
                did_chunk_work = True
                max_halo_n = max(
                    int(s.halo_proxy_slots_dev.size) for s in lp_plan.slabs
                )
                pw_b = (
                    max(self.n_in, self.n_out)
                    * int(math.prod(lp_plan.symbol_dev.shape[2:]))
                    * self.complex_dtype.itemsize
                )
                n_pw_tensors = 4 if self.dim == 3 else 3
                level_heavy = (
                    n_pw_tensors * max_halo_n * pw_b
                ) > self.max_workspace_bytes
                if level_heavy:
                    heavy_workspace = True
                prev_halo_n: int | None = None
                for slab in lp_plan.slabs:
                    cur_halo_n = int(slab.halo_proxy_slots_dev.size)
                    if (
                        level_heavy
                        and prev_halo_n is not None
                        and cur_halo_n != prev_halo_n
                    ):
                        evt.wait()
                        alloc.free_held()
                    prev_halo_n = cur_halo_n
                    src_proxy, evt = gather_boxes(
                        queue,
                        proxy_q_dev,
                        slab.halo_proxy_slots_dev,
                        transform=tf,
                        cache_owner=self,
                        wait_for=[evt],
                        allocator=alloc,
                    )
                    src_pw, evt = tensor_contract_nd(
                        queue,
                        src_proxy,
                        lp_plan.proxy2pw_mats_dev,
                        transform=tf,
                        cache_owner=self,
                        wait_for=[evt],
                        allocator=alloc,
                    )
                    del src_proxy
                    loc_pw, evt = pw_directional_colleague_translate(
                        queue,
                        src_pw,
                        lp_plan.symbol_dev,
                        lp_plan.shifts_minus_dev,
                        lp_plan.shifts_plus_dev,
                        slab.nbr_minus_dev,
                        slab.nbr_plus_dev,
                        transform=tf,
                        cache_owner=self,
                        wait_for=[evt],
                        allocator=alloc,
                    )
                    del src_pw
                    loc_inner = loc_pw[
                        slab.inner_offset : slab.inner_offset + slab.inner_count
                    ]
                    loc_proxy, evt = tensor_contract_nd(
                        queue,
                        loc_inner,
                        lp_plan.pw2proxy_mats_dev,
                        out_dtype=self.proxy_dtype,
                        transform=tf,
                        cache_owner=self,
                        wait_for=[evt],
                        allocator=alloc,
                    )
                    del loc_pw, loc_inner
                    _, evt = scatter_boxes(
                        queue,
                        loc_proxy,
                        slab.tgt_proxy_slots_dev,
                        proxy_u_dev,
                        accumulate=True,
                        transform=tf,
                        cache_owner=self,
                        wait_for=[evt],
                    )
                    del loc_proxy
                if level_heavy or alloc.held_blocks >= 24:
                    evt.wait()
                    alloc.free_held()
            elif lp_plan.csr_chunks is not None:
                did_chunk_work = True
                max_csr_tensors = max(
                    max(
                        2 * int(c.src_proxy_slots_dev.size),
                        int(c.src_proxy_slots_dev.size)
                        + int(c.tgt_proxy_slots_dev.size),
                        2 * int(c.tgt_proxy_slots_dev.size),
                    )
                    for c in lp_plan.csr_chunks
                )
                pw_b = (
                    max(self.n_in, self.n_out)
                    * int(math.prod(lp_plan.symbol_dev.shape[2:]))
                    * self.complex_dtype.itemsize
                )
                level_heavy = (max_csr_tensors * pw_b) > self.max_workspace_bytes
                if level_heavy:
                    heavy_workspace = True
                prev_csr_shape: tuple[int, int] | None = None
                for ch_plan in lp_plan.csr_chunks:
                    cur_csr_shape = (
                        int(ch_plan.src_proxy_slots_dev.size),
                        int(ch_plan.tgt_proxy_slots_dev.size),
                    )
                    if (
                        level_heavy
                        and prev_csr_shape is not None
                        and cur_csr_shape != prev_csr_shape
                    ):
                        evt.wait()
                        alloc.free_held()
                    prev_csr_shape = cur_csr_shape
                    src_proxy, evt = gather_boxes(
                        queue,
                        proxy_q_dev,
                        ch_plan.src_proxy_slots_dev,
                        transform=tf,
                        cache_owner=self,
                        wait_for=[evt],
                        allocator=alloc,
                    )
                    src_pw, evt = tensor_contract_nd(
                        queue,
                        src_proxy,
                        lp_plan.proxy2pw_mats_dev,
                        transform=tf,
                        cache_owner=self,
                        wait_for=[evt],
                        allocator=alloc,
                    )
                    del src_proxy
                    loc_pw, evt = pw_colleague_translate(
                        queue,
                        src_pw,
                        lp_plan.symbol_dev,
                        lp_plan.shifts_1d_dev,
                        ch_plan.csr_starts_dev,
                        ch_plan.pair_sbox_dev,
                        ch_plan.pair_shift_ids_dev,
                        transform=tf,
                        cache_owner=self,
                        wait_for=[evt],
                        allocator=alloc,
                    )
                    del src_pw
                    loc_proxy, evt = tensor_contract_nd(
                        queue,
                        loc_pw,
                        lp_plan.pw2proxy_mats_dev,
                        out_dtype=self.proxy_dtype,
                        transform=tf,
                        cache_owner=self,
                        wait_for=[evt],
                        allocator=alloc,
                    )
                    del loc_pw
                    _, evt = scatter_boxes(
                        queue,
                        loc_proxy,
                        ch_plan.tgt_proxy_slots_dev,
                        proxy_u_dev,
                        accumulate=True,
                        transform=tf,
                        cache_owner=self,
                        wait_for=[evt],
                    )
                    del loc_proxy
                if level_heavy or alloc.held_blocks >= 24:
                    evt.wait()
                    alloc.free_held()
            else:
                src_proxy, evt = gather_boxes(
                    queue,
                    proxy_q_dev,
                    lp_plan.active_boxes_dev,
                    transform=tf,
                    cache_owner=self,
                    wait_for=[evt],
                    allocator=alloc,
                )
                src_pw, evt = tensor_contract_nd(
                    queue,
                    src_proxy,
                    lp_plan.proxy2pw_mats_dev,
                    transform=tf,
                    cache_owner=self,
                    wait_for=[evt],
                    allocator=alloc,
                )
                del src_proxy
                if (
                    lp_plan.nbr_minus_dev is not None
                    and lp_plan.nbr_plus_dev is not None
                    and lp_plan.shifts_minus_dev is not None
                    and lp_plan.shifts_plus_dev is not None
                ):
                    loc_pw, evt = pw_directional_colleague_translate(
                        queue,
                        src_pw,
                        lp_plan.symbol_dev,
                        lp_plan.shifts_minus_dev,
                        lp_plan.shifts_plus_dev,
                        lp_plan.nbr_minus_dev,
                        lp_plan.nbr_plus_dev,
                        transform=tf,
                        cache_owner=self,
                        wait_for=[evt],
                        allocator=alloc,
                    )
                else:
                    loc_pw, evt = pw_colleague_translate(
                        queue,
                        src_pw,
                        lp_plan.symbol_dev,
                        lp_plan.shifts_1d_dev,
                        lp_plan.csr_starts_dev,
                        lp_plan.pair_sbox_dev,
                        lp_plan.pair_shift_ids_dev,
                        transform=tf,
                        cache_owner=self,
                        wait_for=[evt],
                        allocator=alloc,
                    )
                del src_pw
                loc_proxy, evt = tensor_contract_nd(
                    queue,
                    loc_pw,
                    lp_plan.pw2proxy_mats_dev,
                    out_dtype=self.proxy_dtype,
                    transform=tf,
                    cache_owner=self,
                    wait_for=[evt],
                    allocator=alloc,
                )
                del loc_pw
                _, evt = scatter_boxes(
                    queue,
                    loc_proxy,
                    lp_plan.active_boxes_dev,
                    proxy_u_dev,
                    accumulate=True,
                    transform=tf,
                    cache_owner=self,
                    wait_for=[evt],
                )
                del loc_proxy

        # ------------------------------------------------------------------
        # Stage 5: Downward pass Parent2Child on stored proxy boxes
        # ------------------------------------------------------------------
        for oct_map in self.octant_levels:
            for slot, (ch_dev, pa_dev) in enumerate(
                zip(oct_map.slot_children_dev, oct_map.slot_parents_dev, strict=True)
            ):
                if ch_dev is None or pa_dev is None:
                    continue
                parent_u, evt = gather_boxes(
                    queue,
                    proxy_u_dev,
                    pa_dev,
                    transform=tf,
                    cache_owner=self,
                    wait_for=[evt],
                    allocator=alloc,
                )
                child_u, evt = tensor_contract_nd(
                    queue,
                    parent_u,
                    self.parent2child_mats_dev[slot],
                    transform=tf,
                    cache_owner=self,
                    wait_for=[evt],
                    allocator=alloc,
                )
                _, evt = scatter_boxes(
                    queue,
                    child_u,
                    ch_dev,
                    proxy_u_dev,
                    accumulate=True,
                    transform=tf,
                    cache_owner=self,
                    wait_for=[evt],
                )

        # ------------------------------------------------------------------
        # Stage 6: Stored leaf Proxy2P + fused streamed Parent2Leaf
        # ------------------------------------------------------------------
        out_pot_tree_dev = cla.zeros(
            queue, (self.n_out, self.n_pts), dtype=self.proxy_dtype
        )
        evt = cl.enqueue_marker(
            queue, wait_for=[evt, *getattr(out_pot_tree_dev, "events", ())]
        )

        if (
            self._stored_leaf_gather_idx_dev is not None
            and self._stored_leaf_proxy_slots_dev is not None
        ):
            n_st = self._n_stored_leaves
            for c0 in range(0, n_st, leaf_chunk):
                c1 = min(n_st, c0 + leaf_chunk)
                leaf_proxy_u, evt = gather_boxes(
                    queue,
                    proxy_u_dev,
                    self._stored_leaf_proxy_slots_dev[c0:c1],
                    transform=tf,
                    cache_owner=self,
                    wait_for=[evt],
                    allocator=alloc,
                )
                leaf_u_nd, evt = tensor_contract_nd(
                    queue,
                    leaf_proxy_u,
                    self.proxy2p_mats_dev,
                    transform=tf,
                    cache_owner=self,
                    wait_for=[evt],
                    allocator=alloc,
                )
                del leaf_proxy_u
                _, evt = scatter_add_leaf_particles(
                    queue,
                    leaf_u_nd.reshape(c1 - c0, self.n_out, self.n_q),
                    self._stored_leaf_gather_idx_dev[c0:c1],
                    out_pot_tree_dev,
                    accumulate=False,
                    transform=tf,
                    cache_owner=self,
                    wait_for=[evt],
                )
                del leaf_u_nd

        for slot, (gidx_dev, pa_slots_dev) in enumerate(
            zip(
                self._streamed_slot_gather_idx_dev,
                self._streamed_slot_parent_slots_dev,
                strict=True,
            )
        ):
            if gidx_dev is None or pa_slots_dev is None:
                continue
            n_sl = int(pa_slots_dev.size)
            for c0 in range(0, n_sl, leaf_chunk):
                c1 = min(n_sl, c0 + leaf_chunk)
                parent_u, evt = gather_boxes(
                    queue,
                    proxy_u_dev,
                    pa_slots_dev[c0:c1],
                    transform=tf,
                    cache_owner=self,
                    wait_for=[evt],
                    allocator=alloc,
                )
                leaf_u_nd, evt = tensor_contract_nd(
                    queue,
                    parent_u,
                    self.parent2leaf_mats_dev[slot],
                    transform=tf,
                    cache_owner=self,
                    wait_for=[evt],
                    allocator=alloc,
                )
                del parent_u
                _, evt = scatter_add_leaf_particles(
                    queue,
                    leaf_u_nd.reshape(c1 - c0, self.n_out, self.n_q),
                    gidx_dev[c0:c1],
                    out_pot_tree_dev,
                    accumulate=False,
                    transform=tf,
                    cache_owner=self,
                    wait_for=[evt],
                )
                del leaf_u_nd

        # ------------------------------------------------------------------
        # Stage 7: Leaf local residual G_local on List 1
        # ------------------------------------------------------------------
        if include_local:
            if self.local_evaluator is not None:
                evt.wait()
                if heavy_workspace or alloc.held_blocks >= 24:
                    alloc.free_held()
                if weights_tree_dev is None:
                    weighted_dev = charges_tree_dev
                else:
                    # Apply 1D (n_pts,) quadrature weights across every input channel
                    # without allocating intermediate unpooled arrays.
                    weighted_dev = cla.empty(
                        queue,
                        (self.n_in, self.n_pts),
                        dtype=charges_tree_dev.dtype,
                        allocator=alloc,
                    )
                    w_1d = weights_tree_dev.with_queue(queue)
                    c_q = charges_tree_dev.with_queue(queue)
                    for ch in range(self.n_in):
                        weighted_dev[ch] = c_q[ch]
                        weighted_dev[ch] *= w_1d
                _missing = object()
                prev_tf = getattr(self, "_active_transform", _missing)
                self._active_transform = tf
                try:
                    self.local_evaluator(self, weighted_dev, out_pot_tree_dev, queue)
                finally:
                    del weighted_dev
                    if heavy_workspace or alloc.held_blocks >= 24:
                        alloc.free_held()
                    if prev_tf is _missing:
                        if hasattr(self, "_active_transform"):
                            delattr(self, "_active_transform")
                    else:
                        self._active_transform = prev_tf
            else:
                if self.volume_projection:
                    raise ValueError(
                        "volume_projection=True requires a volume-consistent "
                        "local_evaluator (such as BoxDMKLocalEvaluator) when "
                        "include_local=True; pass include_local=False to evaluate "
                        "only the smooth volume pass"
                    )
                evt.wait()
                q_host = charges_tree_dev.get(queue=queue)
                if weights_tree_dev is not None:
                    q_host = q_host * weights_tree_dev.get(queue=queue)[None, :]
                local_host = self._eval_local_direct(q_host)
                pot_tree_host = out_pot_tree_dev.get(queue=queue) + local_host
                if not in_tree_order:
                    pot_out_host = pot_tree_host[:, self.sorted_target_ids_host]
                else:
                    pot_out_host = pot_tree_host
                if is_1d_input and self.n_out == 1:
                    pot_out_host = pot_out_host.reshape(self.n_pts)
                if return_device:
                    return cla.to_device(queue, np.ascontiguousarray(pot_out_host))
                return pot_out_host
        else:
            evt.wait()

        if return_device and in_tree_order:
            if is_1d_input and self.n_out == 1:
                return out_pot_tree_dev.reshape(self.n_pts)
            return out_pot_tree_dev

        pot_tree_host = out_pot_tree_dev.get(queue=queue)
        pot_out_host = (
            pot_tree_host
            if in_tree_order
            else pot_tree_host[:, self.sorted_target_ids_host]
        )
        if is_1d_input and self.n_out == 1:
            pot_out_host = pot_out_host.reshape(self.n_pts)
        if return_device:
            return cla.to_device(queue, np.ascontiguousarray(pot_out_host))
        return pot_out_host
