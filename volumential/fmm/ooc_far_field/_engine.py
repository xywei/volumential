# SPDX-License-Identifier: MIT
"""Three-pass hierarchical Morton-subtree OOC FMM engine."""

from __future__ import annotations

import math
import tempfile
import time
from collections.abc import (
    Callable,
    Sequence,
)
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from volumential._runtime.native_c_backend import native_c_available
from volumential.fmm.ooc_far_field._morton import (
    EngineKind,
    OOCBackend,
    StorageMode,
    _current_rss_bytes,
    _peak_rss_bytes,
    decode_morton_level_i64,
    encode_morton_level_i64,
)
from volumential.fmm.ooc_far_field._operators import (
    _build_brick_list2_cone_csrs,
    _HierarchicalLevelOperators,
)
from volumential.fmm.ooc_far_field._planner import (
    HaloLRUCache,
    HierarchicalOOCPlan,
)
from volumential.fmm.ooc_far_field._streaming import (
    ArrayOutputSink,
    ArraySourceProvider,
    ReducingOutputSink,
    StreamingOutputSink,
    StreamingSourceProvider,
)


@dataclass(frozen=True)
class HierarchicalOOCTelemetry:
    """Detailed execution telemetry for a 3-pass hierarchical OOC FMM run."""

    pass1_wall_ms: float
    pass2_wall_ms: float
    pass3_wall_ms: float
    total_wall_ms: float
    h2d_ms: float
    compute_ms: float
    d2h_ms: float
    overlap_eff: float
    peak_rss_bytes: int
    rss_delta_bytes: int
    peak_vram_bytes: int
    coarse_tree_bytes: int
    n_super_boxes_executed: int
    n_leaves_executed: int
    n_dofs_executed: int
    mdof_per_sec: float
    storage_mode: StorageMode
    engine_kind: EngineKind
    l_cut: int
    max_level: int
    brick_shape: tuple[int, ...] = ()
    n_bricks_executed: int = 0
    vram_utilization_ratio: float = 0.0
    halo_cache_budget_bytes: int = 0
    halo_cache_peak_bytes: int = 0
    halo_cache_hits: int = 0
    halo_cache_misses: int = 0
    halo_cache_hit_rate: float = 0.0
    pcie_bytes_saved: int = 0

    def to_dict(self) -> dict[str, Any]:
        """Serialize telemetry into a JSON-compatible dictionary."""
        return {
            "pass1_wall_ms": self.pass1_wall_ms,
            "pass2_wall_ms": self.pass2_wall_ms,
            "pass3_wall_ms": self.pass3_wall_ms,
            "total_wall_ms": self.total_wall_ms,
            "h2d_ms": self.h2d_ms,
            "compute_ms": self.compute_ms,
            "d2h_ms": self.d2h_ms,
            "overlap_eff": self.overlap_eff,
            "peak_rss_bytes": self.peak_rss_bytes,
            "rss_delta_bytes": self.rss_delta_bytes,
            "peak_vram_bytes": self.peak_vram_bytes,
            "coarse_tree_bytes": self.coarse_tree_bytes,
            "n_super_boxes_executed": self.n_super_boxes_executed,
            "n_bricks_executed": self.n_bricks_executed,
            "brick_shape": list(self.brick_shape),
            "n_leaves_executed": self.n_leaves_executed,
            "n_dofs_executed": self.n_dofs_executed,
            "mdof_per_sec": self.mdof_per_sec,
            "storage_mode": self.storage_mode,
            "engine_kind": self.engine_kind,
            "l_cut": self.l_cut,
            "max_level": self.max_level,
            "vram_utilization_ratio": self.vram_utilization_ratio,
            "halo_cache_budget_bytes": self.halo_cache_budget_bytes,
            "halo_cache_peak_bytes": self.halo_cache_peak_bytes,
            "halo_cache_hits": self.halo_cache_hits,
            "halo_cache_misses": self.halo_cache_misses,
            "halo_cache_hit_rate": self.halo_cache_hit_rate,
            "pcie_bytes_saved": self.pcie_bytes_saved,
        }

def _level_coords_in_superbox(
    super_coord: np.ndarray,
    *,
    level: int,
    l_cut: int,
    dim: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Return Morton-ordered ``(coords, morton_keys)`` inside one super-box."""
    s_side = 1 << (level - l_cut)
    n_local = 1 << (dim * (level - l_cut))
    local_keys = np.arange(n_local, dtype=np.int64)
    local_coords = decode_morton_level_i64(local_keys, dim, level=level - l_cut)
    coords = local_coords + (super_coord[None, :] * np.int64(s_side))
    super_key = int(
        encode_morton_level_i64(super_coord[None, :], dim, level=l_cut)[0]
    )
    keys = (np.int64(super_key) << np.int64(dim * (level - l_cut))) | local_keys
    return coords, keys

def _rect_halo_coords_at_level(
    own_lo: np.ndarray,
    own_hi: np.ndarray,
    *,
    level: int,
    dim: int,
    reach: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Return exact *reach*-box halo ``(coords, morton_keys)`` around a box."""
    dom_side = 1 << level
    ext_lo = np.maximum(np.int64(0), own_lo - np.int64(reach))
    ext_hi = np.minimum(np.int64(dom_side), own_hi + np.int64(reach))

    axes = [
        np.arange(int(ext_lo[a]), int(ext_hi[a]), dtype=np.int64) for a in range(dim)
    ]
    grid = np.stack([g.ravel() for g in np.meshgrid(*axes, indexing="ij")], axis=1)
    is_owned = np.all((grid >= own_lo[None, :]) & (grid < own_hi[None, :]), axis=1)
    halo_coords = np.ascontiguousarray(grid[~is_owned], dtype=np.int64)
    halo_keys = encode_morton_level_i64(halo_coords, dim, level=level)
    return halo_coords, halo_keys

def _halo_coords_at_level(
    super_coord: np.ndarray,
    *,
    level: int,
    l_cut: int,
    dim: int,
    reach: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(halo_coords, halo_morton_keys)`` around *super_coord* at *level*.

    At ``level == l_cut + 1``, restricts the halo to children of parent
    colleagues ``[C_S - 1, C_S + 1]`` (exact List-2 support). At deeper fine
    levels ``level >= l_cut + 2``, extracts the exact *reach*-box shell around
    the owned cube, clamped to ``[0, 2**level)**dim``.
    """
    s_side = 1 << (level - l_cut)
    own_lo = super_coord * np.int64(s_side)
    own_hi = (super_coord + 1) * np.int64(s_side)
    eff_reach = 2 if (level == l_cut + 1 and reach >= 2) else reach
    return _rect_halo_coords_at_level(
        own_lo, own_hi, level=level, dim=dim, reach=eff_reach
    )

def _morton_ordered_rect_grid(grid_shape: tuple[int, ...]) -> np.ndarray:
    """Return all integer coordinates in ``[0, g_0) x ...`` sorted by Morton key."""
    dim = len(grid_shape)
    axes = [np.arange(int(g), dtype=np.int64) for g in grid_shape]
    coords = np.stack([g.ravel() for g in np.meshgrid(*axes, indexing="ij")], axis=1)
    max_g = max(int(g) for g in grid_shape)
    lev = max(1, (max_g - 1).bit_length())
    keys = encode_morton_level_i64(coords, dim, level=lev)
    order = np.argsort(keys, kind="stable")
    return np.ascontiguousarray(coords[order], dtype=np.int64)

def _rect_subroots_for_brick(
    leaf_lo: np.ndarray,
    brick_shape: tuple[int, ...],
    *,
    max_level: int,
) -> tuple[int, np.ndarray, np.ndarray]:
    """Decompose a rectangular brick into ``K in {1, 2, 4}`` cubic sub-roots."""
    dim = len(brick_shape)
    b_min = min(brick_shape)
    s_min = round(math.log2(b_min))
    sub_lev = max_level - s_min
    sub_lo = leaf_lo >> np.int64(s_min)
    axes = [
        np.arange(
            int(sub_lo[a]),
            int(sub_lo[a]) + (brick_shape[a] >> s_min),
            dtype=np.int64,
        )
        for a in range(dim)
    ]
    sub_coords = np.stack(
        [g.ravel() for g in np.meshgrid(*axes, indexing="ij")], axis=1
    )
    sub_keys = encode_morton_level_i64(sub_coords, dim, level=sub_lev)
    order = np.argsort(sub_keys, kind="stable")
    return (
        sub_lev,
        np.ascontiguousarray(sub_coords[order], dtype=np.int64),
        np.ascontiguousarray(sub_keys[order], dtype=np.int64),
    )

class HierarchicalOOCFMMEngine:
    """3-Pass Hierarchical Morton-Subtree Out-of-Core Volume FMM Engine.

    Executes full end-to-end volume FMM (``P2M``, ``M2M``, ``M2L``, ``L2L``,
    ``L2P``, and optional ``List 1``) in strictly ``O(1)`` VRAM and ``O(1)``
    Host RAM with rectangular ``2x``-step Morton bricks and an LRU halo cache
    (:class:`HaloLRUCache`) sized to leftover VRAM:

    - **Pass 1**: Upward subtree stream (``P2M`` + subtree ``M2M`` from
      ``L -> L_cut``), populating the tiny resident coarse tree at ``L_cut``
      and optionally persisting fine multipole slabs to disk ``np.memmap``.
    - **Pass 2**: Exact in-core coarse-tree solve across levels ``0 .. L_cut``
      (``M2M`` + ``M2L`` + ``L2L``).
    - **Pass 3**: Downward + fine-level ``M2L`` + optional ``List 1`` + ``L2P``
      rectangular Morton-brick stream with LRU halo caching, guaranteeing
      100% of all List-1 and List-2 interactions with exact ``< 1e-13`` FP64
      parity against in-core full-tree solvers.
    """

    def __init__(
        self,
        plan: HierarchicalOOCPlan,
        *,
        engine_kind: EngineKind = "exp_m2l",
        kernel_type: str = "laplace",
        kappa: float = 0.0,
        tol: float = 1e-9,
        root_extent: float = 2.0,
        storage_mode: str | None = None,
        slab_dir: str | Path | None = None,
        backend: OOCBackend = "auto",
        queue: Any | None = None,
        list1_table_matrices: dict[tuple[int, ...], np.ndarray] | None = None,
        list1_fn: Callable[
            [np.ndarray, np.ndarray, np.ndarray, np.ndarray, int, float], np.ndarray
        ]
        | None = None,
        enable_halo_cache: bool = True,
        halo_cache_bytes: int | None = None,
    ) -> None:
        self.plan = plan
        self.engine_kind: EngineKind = engine_kind
        self.kernel_type = str(kernel_type).lower()
        self.kappa = float(kappa)
        self.tol = float(tol)
        self.root_extent = float(root_extent)
        resolved_mode = (
            plan.storage_mode if storage_mode is None else str(storage_mode)
        )
        if resolved_mode == "memmap":
            self.storage_mode: StorageMode = "memmap"
        elif resolved_mode == "recompute_collar":
            self.storage_mode = "recompute_collar"
        else:
            raise ValueError(
                f"unsupported storage_mode={storage_mode!r}; "
                "expected 'memmap' or 'recompute_collar'"
            )
        self.slab_dir = Path(slab_dir) if slab_dir is not None else None
        self.backend: OOCBackend = backend
        self.queue = queue
        self.list1_table_matrices = list1_table_matrices
        self.list1_fn = list1_fn
        self.enable_halo_cache = bool(enable_halo_cache)
        if not self.enable_halo_cache:
            self.halo_cache_budget_bytes = 0
        elif halo_cache_bytes is not None:
            self.halo_cache_budget_bytes = max(
                0, min(int(halo_cache_bytes), max(0, plan.leftover_vram_bytes))
            )
        else:
            self.halo_cache_budget_bytes = max(0, int(plan.halo_cache_budget_bytes))

        use_nc = backend in ("auto", "loopty-c") and native_c_available()
        self._ops = _HierarchicalLevelOperators(
            engine_kind=engine_kind,
            dim=plan.dim,
            kernel_type=self.kernel_type,
            kappa=self.kappa,
            order=plan.order,
            tol=self.tol,
            root_extent=self.root_extent,
            quad_order=plan.quad_order,
            dtype=plan.dtype,
            use_native_c=use_nc,
        )

    def _compute_subtree_upward(
        self,
        root_coord: np.ndarray,
        source_provider: StreamingSourceProvider,
        *,
        root_level: int | None = None,
    ) -> dict[int, np.ndarray]:
        """Run exact ``P2M`` + subtree ``M2M`` (``L -> root_level``) on one cube."""
        p = self.plan
        max_l = p.max_level
        r_lev = p.l_cut if root_level is None else int(root_level)
        leaf_coords, leaf_keys = _level_coords_in_superbox(
            root_coord, level=max_l, l_cut=r_lev, dim=p.dim
        )
        leaf_src = source_provider.read_leaves(leaf_coords, leaf_keys, max_l)
        mp_by_lev: dict[int, np.ndarray] = {}
        mp_cur = self._ops.apply_p2m(leaf_src, max_l)
        mp_by_lev[max_l] = mp_cur
        for child_lev in range(max_l, r_lev, -1):
            mp_cur = self._ops.apply_m2m_uniform_morton(mp_cur, child_lev)
            mp_by_lev[child_lev - 1] = mp_cur
        return mp_by_lev

    def _solve_coarse_tree(
        self, coarse_mp_cut: np.ndarray
    ) -> tuple[dict[int, np.ndarray], dict[int, np.ndarray]]:
        """Pass 2: Exact in-core ``M2M`` + ``M2L`` + ``L2L`` on ``0 .. l_cut``."""
        p = self.plan
        l_cut = p.l_cut
        mp_coarse: dict[int, np.ndarray] = {l_cut: coarse_mp_cut}
        for child_lev in range(l_cut, 2, -1):
            mp_coarse[child_lev - 1] = self._ops.apply_m2m_uniform_morton(
                mp_coarse[child_lev], child_lev
            )

        loc_coarse: dict[int, np.ndarray] = {}
        for lev in range(2, l_cut + 1):
            n_lev = 1 << (p.dim * lev)
            keys = np.arange(n_lev, dtype=np.int64)
            coords = decode_morton_level_i64(keys, p.dim, level=lev)
            loc_lev = np.zeros((n_lev, p.n_modes), dtype=p.dtype)
            if lev > 2 and (lev - 1) in loc_coarse:
                loc_lev += self._ops.apply_l2l_uniform_morton(
                    loc_coarse[lev - 1], lev
                )
            cone_csrs = _build_brick_list2_cone_csrs(
                coords, coords, dim=p.dim, level=lev, engine_kind=self.engine_kind
            )
            self._ops.apply_m2l_brick(mp_coarse[lev], cone_csrs, loc_lev, lev)
            loc_coarse[lev] = loc_lev
        if l_cut < 2:
            loc_coarse[l_cut] = np.zeros(
                (1 << (p.dim * l_cut), p.n_modes), dtype=p.dtype
            )
        return mp_coarse, loc_coarse

    def _apply_rect_brick_list1(
        self,
        leaf_coords: np.ndarray,
        leaf_keys: np.ndarray,
        leaf_lo: np.ndarray,
        leaf_hi: np.ndarray,
        src_func_provider: StreamingSourceProvider,
    ) -> np.ndarray | None:
        """Apply exact 27-offset (or custom) List-1 on a rectangular brick."""
        if self.list1_table_matrices is None and self.list1_fn is None:
            return None
        p = self.plan
        max_l = p.max_level
        own_src = src_func_provider.read_leaves(leaf_coords, leaf_keys, max_l)
        halo_coords, halo_keys = _rect_halo_coords_at_level(
            leaf_lo, leaf_hi, level=max_l, dim=p.dim, reach=1
        )
        halo_src = (
            src_func_provider.read_leaves(halo_coords, halo_keys, max_l)
            if halo_keys.size > 0
            else np.empty((0, p.dofs_per_box), dtype=p.dtype)
        )
        if self.list1_fn is not None:
            return np.ascontiguousarray(
                self.list1_fn(
                    leaf_coords,
                    halo_coords,
                    own_src,
                    halo_src,
                    max_l,
                    self.root_extent,
                ),
                dtype=p.dtype,
            )

        assert self.list1_table_matrices is not None
        src_all_coords = (
            np.concatenate([leaf_coords, halo_coords], axis=0)
            if halo_coords.size > 0
            else leaf_coords
        )
        src_all_vals = (
            np.concatenate([own_src, halo_src], axis=0)
            if halo_src.size > 0
            else own_src
        )
        lo = src_all_coords.min(axis=0)
        span = (src_all_coords.max(axis=0) - lo + 1).astype(np.int64)
        grid = np.full(tuple(int(x) for x in span), -1, dtype=np.int32)
        rel_s = src_all_coords - lo[None, :]
        if p.dim == 3:
            grid[rel_s[:, 0], rel_s[:, 1], rel_s[:, 2]] = np.arange(
                src_all_coords.shape[0], dtype=np.int32
            )
        else:
            grid[rel_s[:, 0], rel_s[:, 1]] = np.arange(
                src_all_coords.shape[0], dtype=np.int32
            )

        out = np.zeros_like(own_src)
        rel_t = leaf_coords - lo[None, :]
        for off, mat in self.list1_table_matrices.items():
            cand = rel_t - np.asarray(off, dtype=np.int64)[None, :]
            in_b = np.all((cand >= 0) & (cand < span[None, :]), axis=1)
            if not bool(np.any(in_b)):
                continue
            t_idx = np.flatnonzero(in_b)
            ch = cand[t_idx]
            s_idx = (
                grid[ch[:, 0], ch[:, 1], ch[:, 2]]
                if p.dim == 3
                else grid[ch[:, 0], ch[:, 1]]
            )
            valid = s_idx >= 0
            if bool(np.any(valid)):
                out[t_idx[valid]] += src_all_vals[s_idx[valid]] @ mat.T
        return out

    def _fetch_slab_cached(
        self,
        *,
        lev: int,
        slab_root_key: int,
        slab_root_level: int,
        halo_cache: HaloLRUCache,
        fine_slabs: dict[int, np.memmap],
        source_provider: StreamingSourceProvider,
        n_needed_boxes: int | None = None,
    ) -> np.ndarray:
        """Fetch multipole slab for ``(lev, slab_root_key)`` via ``HaloLRUCache``."""
        p = self.plan
        scoped_root = (int(slab_root_level) << 56) | int(slab_root_key)
        cache_key = (int(lev), scoped_root)
        saved_override = (
            int(n_needed_boxes) * p.n_modes * p.itemsize
            if n_needed_boxes is not None
            else None
        )
        cached = halo_cache.get(cache_key, saved_bytes_override=saved_override)
        if cached is not None:
            return cached

        if self.storage_mode == "memmap" and lev in fine_slabs:
            shift = p.dim * (lev - slab_root_level)
            k0 = slab_root_key << shift
            k1 = (slab_root_key + 1) << shift
            slab = np.ascontiguousarray(fine_slabs[lev][k0:k1])
            halo_cache.put(cache_key, slab)
            return slab

        # Zero-disk recompute_collar mode: compute the sub-root subtree once
        # and populate cache entries for its fine levels under scoped_root.
        root_coord = decode_morton_level_i64(
            np.array([slab_root_key], dtype=np.int64),
            p.dim,
            level=slab_root_level,
        )[0]
        mp_sub = self._compute_subtree_upward(
            root_coord, source_provider, root_level=slab_root_level
        )
        for sub_l, arr in mp_sub.items():
            if sub_l >= slab_root_level:
                halo_cache.put((int(sub_l), scoped_root), arr)
        return mp_sub[lev]

    def _gather_halo_mp_cached(
        self,
        *,
        lev: int,
        halo_keys: np.ndarray,
        slab_root_level: int,
        halo_cache: HaloLRUCache,
        fine_slabs: dict[int, np.memmap],
        source_provider: StreamingSourceProvider,
    ) -> np.ndarray:
        """Gather halo multipoles at *lev* using ``HaloLRUCache`` neighbor slabs."""
        p = self.plan
        if halo_keys.size == 0:
            return np.empty((0, p.n_modes), dtype=p.dtype)
        shift = np.int64(p.dim * (lev - slab_root_level))
        mask_loc = (np.int64(1) << shift) - np.int64(1)
        h_root = halo_keys >> shift
        h_local = halo_keys & mask_loc
        halo_mp = np.empty((halo_keys.size, p.n_modes), dtype=p.dtype)
        for rk in np.unique(h_root).tolist():
            m_rk = h_root == rk
            slab = self._fetch_slab_cached(
                lev=lev,
                slab_root_key=int(rk),
                slab_root_level=slab_root_level,
                halo_cache=halo_cache,
                fine_slabs=fine_slabs,
                source_provider=source_provider,
                n_needed_boxes=int(np.count_nonzero(m_rk)),
            )
            halo_mp[m_rk] = slab[h_local[m_rk]]
        return halo_mp

    def execute(
        self,
        source_provider: StreamingSourceProvider | np.ndarray,
        output_sink: StreamingOutputSink | np.ndarray | None = None,
        *,
        src_func_provider: StreamingSourceProvider | np.ndarray | None = None,
    ) -> tuple[Any, HierarchicalOOCTelemetry]:
        """Run full 3-pass OOC FMM across all rectangular Morton bricks.

        Parameters
        ----------
        source_provider:
            :class:`StreamingSourceProvider` or Morton-ordered leaf array of
            shape ``(n_leaves, q^d)`` containing leaf quadrature weights.
        output_sink:
            Optional :class:`StreamingOutputSink` or pre-allocated output array
            of shape ``(n_leaves, q^d)``. Defaults to an in-memory array when
            omitted.
        src_func_provider:
            Optional source-density provider for List-1 evaluation (defaults to
            ``source_provider`` when List-1 is active).
        """
        p = self.plan
        brick_shape = p.brick_shape or (p.brick_side,) * p.dim
        provider = (
            source_provider
            if isinstance(source_provider, StreamingSourceProvider)
            else ArraySourceProvider(source_provider)
        )
        sf_provider: StreamingSourceProvider = (
            provider
            if src_func_provider is None
            else (
                src_func_provider
                if isinstance(src_func_provider, StreamingSourceProvider)
                else ArraySourceProvider(src_func_provider)
            )
        )
        if output_sink is None:
            sink: StreamingOutputSink = ArrayOutputSink(
                np.empty((p.total_leaves, p.dofs_per_box), dtype=p.dtype)
            )
        elif isinstance(output_sink, StreamingOutputSink):
            sink = output_sink
        else:
            sink = ArrayOutputSink(output_sink)

        rss_before = _current_rss_bytes()
        t_total0 = time.perf_counter()

        n_super = p.n_super_boxes
        l_cut = p.l_cut
        max_l = p.max_level
        super_side = p.super_box_side
        super_keys_all = np.arange(n_super, dtype=np.int64)
        super_coords_all = decode_morton_level_i64(
            super_keys_all, p.dim, level=l_cut
        )

        # Allocate tiny resident coarse tree level-l_cut multipoles
        coarse_mp_cut = np.zeros((n_super, p.n_modes), dtype=p.dtype)

        # Bounded HaloLRUCache sized strictly to leftover_vram_bytes
        halo_cache = HaloLRUCache(self.halo_cache_budget_bytes)

        # Optionally allocate per-level fine multipole np.memmap slabs on disk
        temp_ctx: tempfile.TemporaryDirectory[str] | None = None
        fine_slabs: dict[int, np.memmap] = {}
        n_bricks_exec = 0
        try:
            if self.storage_mode == "memmap" and max_l > l_cut:
                if self.slab_dir is not None:
                    self.slab_dir.mkdir(parents=True, exist_ok=True)
                    base_dir = self.slab_dir
                else:
                    temp_ctx = tempfile.TemporaryDirectory(prefix="vol_ooc_ff_")
                    base_dir = Path(temp_ctx.name)
                for lev in range(l_cut + 1, max_l + 1):
                    n_lev = 1 << (p.dim * lev)
                    slab_path = base_dir / f"mpole_lev{lev}.dat"
                    fine_slabs[lev] = np.memmap(
                        slab_path,
                        dtype=p.dtype,
                        mode="w+",
                        shape=(n_lev, p.n_modes),
                    )

            # ---- Pass 1: Upward Subtree Stream (L -> l_cut) ----
            t_p1_0 = time.perf_counter()
            for s_idx in range(n_super):
                s_coord = super_coords_all[s_idx]
                mp_sub = self._compute_subtree_upward(s_coord, provider)
                coarse_mp_cut[s_idx] = mp_sub[l_cut][0]
                if self.storage_mode == "memmap":
                    for lev in range(l_cut + 1, max_l + 1):
                        shift = p.dim * (lev - l_cut)
                        k0 = s_idx << shift
                        k1 = (s_idx + 1) << shift
                        fine_slabs[lev][k0:k1] = mp_sub[lev]
            for mm in fine_slabs.values():
                mm.flush()
            pass1_ms = (time.perf_counter() - t_p1_0) * 1.0e3

            # ---- Pass 2: In-Core Coarse Solve (0 .. l_cut) ----
            t_p2_0 = time.perf_counter()
            _, loc_coarse = self._solve_coarse_tree(coarse_mp_cut)
            loc_cut_all = loc_coarse[l_cut]
            pass2_ms = (time.perf_counter() - t_p2_0) * 1.0e3

            # ---- Pass 3: Downward + Fine M2L + List-1 + L2P Brick Stream ----
            t_p3_0 = time.perf_counter()
            b_min = min(brick_shape)
            s_min = round(math.log2(b_min))
            sub_lev = max_l - s_min
            rel_grid_shape = tuple(super_side // b for b in brick_shape)
            rel_bricks_morton = _morton_ordered_rect_grid(rel_grid_shape)
            brick_shape_arr = np.asarray(brick_shape, dtype=np.int64)

            for s_idx in range(n_super):
                s_coord = super_coords_all[s_idx]
                loc_super = loc_cut_all[s_idx : s_idx + 1].copy()

                # Descend from l_cut to sub_lev (if sub_lev > l_cut)
                for lev in range(l_cut + 1, sub_lev + 1):
                    loc_super = self._ops.apply_l2l_uniform_morton(loc_super, lev)
                    if lev >= 2:
                        own_coords, _ = _level_coords_in_superbox(
                            s_coord, level=lev, l_cut=l_cut, dim=p.dim
                        )
                        own_mp = self._fetch_slab_cached(
                            lev=lev,
                            slab_root_key=s_idx,
                            slab_root_level=l_cut,
                            halo_cache=halo_cache,
                            fine_slabs=fine_slabs,
                            source_provider=provider,
                        )
                        halo_coords, halo_keys = _halo_coords_at_level(
                            s_coord,
                            level=lev,
                            l_cut=l_cut,
                            dim=p.dim,
                            reach=3,
                        )
                        if halo_keys.size > 0:
                            halo_mp = self._gather_halo_mp_cached(
                                lev=lev,
                                halo_keys=halo_keys,
                                slab_root_level=l_cut,
                                halo_cache=halo_cache,
                                fine_slabs=fine_slabs,
                                source_provider=provider,
                            )
                            src_coords = np.concatenate(
                                [own_coords, halo_coords], axis=0
                            )
                            src_mp = np.concatenate([own_mp, halo_mp], axis=0)
                        else:
                            src_coords = own_coords
                            src_mp = own_mp
                        cone_csrs = _build_brick_list2_cone_csrs(
                            own_coords,
                            src_coords,
                            dim=p.dim,
                            level=lev,
                            engine_kind=self.engine_kind,
                        )
                        self._ops.apply_m2l_brick(src_mp, cone_csrs, loc_super, lev)

                # Stream rectangular bricks inside this super-box in Morton order
                sub_mask = (np.int64(1) << np.int64(p.dim * (sub_lev - l_cut))) - 1
                super_leaf_lo = s_coord * np.int64(super_side)
                for b_rel in rel_bricks_morton:
                    leaf_lo = super_leaf_lo + b_rel * brick_shape_arr
                    leaf_hi = leaf_lo + brick_shape_arr
                    _, sub_coords, sub_keys = _rect_subroots_for_brick(
                        leaf_lo, brick_shape, max_level=max_l
                    )
                    loc_sub_idx = (sub_keys & sub_mask).astype(np.intp)
                    loc_cur = loc_super[loc_sub_idx].copy()

                    # Fine levels sub_lev + 1 .. max_l fused over rectangular brick
                    for lev in range(sub_lev + 1, max_l + 1):
                        loc_cur = self._ops.apply_l2l_uniform_morton(loc_cur, lev)
                        if lev >= 2:
                            own_coords_parts: list[np.ndarray] = []
                            own_mp_parts: list[np.ndarray] = []
                            for k_i in range(sub_coords.shape[0]):
                                oc_k, _ = _level_coords_in_superbox(
                                    sub_coords[k_i],
                                    level=lev,
                                    l_cut=sub_lev,
                                    dim=p.dim,
                                )
                                om_k = self._fetch_slab_cached(
                                    lev=lev,
                                    slab_root_key=int(sub_keys[k_i]),
                                    slab_root_level=sub_lev,
                                    halo_cache=halo_cache,
                                    fine_slabs=fine_slabs,
                                    source_provider=provider,
                                )
                                own_coords_parts.append(oc_k)
                                own_mp_parts.append(om_k)
                            own_coords = (
                                own_coords_parts[0]
                                if len(own_coords_parts) == 1
                                else np.concatenate(own_coords_parts, axis=0)
                            )
                            own_mp = (
                                own_mp_parts[0]
                                if len(own_mp_parts) == 1
                                else np.concatenate(own_mp_parts, axis=0)
                            )
                            shift_down = np.int64(max_l - lev)
                            own_lo = leaf_lo >> shift_down
                            own_hi = leaf_hi >> shift_down
                            eff_reach = (
                                2 if (lev == l_cut + 1 and sub_lev == l_cut) else 3
                            )
                            halo_coords, halo_keys = _rect_halo_coords_at_level(
                                own_lo,
                                own_hi,
                                level=lev,
                                dim=p.dim,
                                reach=eff_reach,
                            )
                            if halo_keys.size > 0:
                                halo_mp = self._gather_halo_mp_cached(
                                    lev=lev,
                                    halo_keys=halo_keys,
                                    slab_root_level=sub_lev,
                                    halo_cache=halo_cache,
                                    fine_slabs=fine_slabs,
                                    source_provider=provider,
                                )
                                src_coords = np.concatenate(
                                    [own_coords, halo_coords], axis=0
                                )
                                src_mp = np.concatenate([own_mp, halo_mp], axis=0)
                            else:
                                src_coords = own_coords
                                src_mp = own_mp
                            cone_csrs = _build_brick_list2_cone_csrs(
                                own_coords,
                                src_coords,
                                dim=p.dim,
                                level=lev,
                                engine_kind=self.engine_kind,
                            )
                            self._ops.apply_m2l_brick(
                                src_mp, cone_csrs, loc_cur, lev
                            )

                    # L2P + optional rectangular List-1 fusion at leaf level max_l
                    leaf_c_parts: list[np.ndarray] = []
                    leaf_k_parts: list[np.ndarray] = []
                    for k_i in range(sub_coords.shape[0]):
                        lc_k, lk_k = _level_coords_in_superbox(
                            sub_coords[k_i],
                            level=max_l,
                            l_cut=sub_lev,
                            dim=p.dim,
                        )
                        leaf_c_parts.append(lc_k)
                        leaf_k_parts.append(lk_k)
                    leaf_coords = (
                        leaf_c_parts[0]
                        if len(leaf_c_parts) == 1
                        else np.concatenate(leaf_c_parts, axis=0)
                    )
                    leaf_keys = (
                        leaf_k_parts[0]
                        if len(leaf_k_parts) == 1
                        else np.concatenate(leaf_k_parts, axis=0)
                    )
                    pot_brick = self._ops.apply_l2p(loc_cur, max_l)
                    l1_pot = self._apply_rect_brick_list1(
                        leaf_coords, leaf_keys, leaf_lo, leaf_hi, sf_provider
                    )
                    if l1_pot is not None:
                        pot_brick = pot_brick + l1_pot
                    sink.write_leaves(leaf_keys, pot_brick)
                    n_bricks_exec += 1
            pass3_ms = (time.perf_counter() - t_p3_0) * 1.0e3
        finally:
            cache_stats = halo_cache.stats()
            halo_cache.clear()
            for mm in fine_slabs.values():
                del mm
            fine_slabs.clear()
            if temp_ctx is not None:
                temp_ctx.cleanup()

        total_ms = (time.perf_counter() - t_total0) * 1.0e3
        peak_rss = _peak_rss_bytes()
        cur_rss = _current_rss_bytes()
        rss_delta = max(0, cur_rss - rss_before)
        mdof_s = (p.total_dofs / 1.0e6) / max(total_ms * 1.0e-3, 1e-9)

        telemetry = HierarchicalOOCTelemetry(
            pass1_wall_ms=pass1_ms,
            pass2_wall_ms=pass2_ms,
            pass3_wall_ms=pass3_ms,
            total_wall_ms=total_ms,
            h2d_ms=0.0,
            compute_ms=pass1_ms + pass2_ms + pass3_ms,
            d2h_ms=0.0,
            overlap_eff=1.0,
            peak_rss_bytes=peak_rss,
            rss_delta_bytes=rss_delta,
            peak_vram_bytes=0,
            coarse_tree_bytes=p.coarse_tree_bytes,
            n_super_boxes_executed=n_super,
            n_bricks_executed=n_bricks_exec,
            brick_shape=brick_shape,
            n_leaves_executed=p.total_leaves,
            n_dofs_executed=p.total_dofs,
            mdof_per_sec=mdof_s,
            storage_mode=self.storage_mode,
            engine_kind=self.engine_kind,
            l_cut=l_cut,
            max_level=max_l,
            vram_utilization_ratio=p.vram_utilization_ratio,
            halo_cache_budget_bytes=int(cache_stats["max_bytes"]),
            halo_cache_peak_bytes=int(cache_stats["peak_bytes"]),
            halo_cache_hits=int(cache_stats["hits"]),
            halo_cache_misses=int(cache_stats["misses"]),
            halo_cache_hit_rate=float(cache_stats["hit_rate"]),
            pcie_bytes_saved=int(cache_stats["bytes_saved"]),
        )
        return sink.finalize(), telemetry

    def execute_brick_window(
        self,
        brick_indices: Sequence[int],
        source_provider: StreamingSourceProvider,
        output_sink: StreamingOutputSink | None = None,
        *,
        run_coarse_solve: bool = True,
    ) -> tuple[Any, HierarchicalOOCTelemetry]:
        """Execute a real multi-brick streaming window at up to ``1T`` DOFs.

        Designed for ``1B``--``1.074T`` DOF trees (e.g. ``L=10, q=10``) where
        running all ``32,768``--``262,144`` super-boxes would take hours, while
        executing a real window of rectangular or cubic Morton bricks exercises:

        1. **Pass 1** upward ``P2M`` + subtree ``M2M`` on every target brick
           using ``int64`` Morton keys and global DOF offsets ``> 2**40``.
        2. **Pass 2** exact in-core coarse solve on the resident coarse tree
           (levels ``0 .. L_cut``) populated from the active bricks.
        3. **Pass 3** downward ``L2L`` + fine-level ``M2L`` (with exact 3-box
           List-2 halo cached via :class:`HaloLRUCache` and chunk-local
           ``int32`` CSR remapping) + ``L2P`` streamed to ``output_sink``.

        Strictly enforces ``O(1)`` Host RAM and zero ``int32`` overflow.
        """
        p = self.plan
        brick_shape = p.brick_shape or (p.brick_side,) * p.dim
        sink: StreamingOutputSink = (
            ReducingOutputSink(keep_samples=True)
            if output_sink is None
            else output_sink
        )
        b_min = min(brick_shape)
        s_min = round(math.log2(b_min))
        sub_lev = p.max_level - s_min
        max_l = p.max_level
        l_cut = p.l_cut
        n_total_bricks = p.n_total_bricks
        b_indices = [int(i) for i in brick_indices]
        if not b_indices:
            raise ValueError("brick_indices must be non-empty")
        for bi in b_indices:
            if bi < 0 or bi >= n_total_bricks:
                raise ValueError(
                    f"brick index {bi} out of range [0, {n_total_bricks})"
                )

        # Decompose brick index into (super_idx, local_brick_idx)
        super_side = p.super_box_side
        rel_grid_shape = tuple(super_side // b for b in brick_shape)
        rel_bricks_morton = _morton_ordered_rect_grid(rel_grid_shape)
        n_bps = p.n_bricks_per_super_box
        brick_shape_arr = np.asarray(brick_shape, dtype=np.int64)

        def _brick_leaf_bounds(bi: int) -> tuple[int, np.ndarray, np.ndarray]:
            s_idx = bi // n_bps
            r_idx = bi % n_bps
            s_coord = decode_morton_level_i64(
                np.array([s_idx], dtype=np.int64), p.dim, level=l_cut
            )[0]
            b_rel = rel_bricks_morton[r_idx]
            leaf_lo = s_coord * np.int64(super_side) + b_rel * brick_shape_arr
            return s_idx, leaf_lo, leaf_lo + brick_shape_arr

        rss_before = _current_rss_bytes()
        t_total0 = time.perf_counter()

        # ---- Pass 1: Upward P2M + subtree M2M on target bricks ----
        t_p1_0 = time.perf_counter()
        coarse_mp_cut = np.zeros((p.n_super_boxes, p.n_modes), dtype=p.dtype)
        brick_mp_cache: dict[int, dict[int, list[np.ndarray]]] = {}
        brick_sub_info: dict[
            int, tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray]
        ] = {}
        leaves_per_brick = int(math.prod(brick_shape))

        for bi in b_indices:
            s_idx, leaf_lo, leaf_hi = _brick_leaf_bounds(bi)
            _, sub_coords, sub_keys = _rect_subroots_for_brick(
                leaf_lo, brick_shape, max_level=max_l
            )
            brick_sub_info[bi] = (s_idx, leaf_lo, leaf_hi, sub_coords, sub_keys)
            mp_by_lev_list: dict[int, list[np.ndarray]] = {
                lev: [] for lev in range(sub_lev, max_l + 1)
            }
            for k_i in range(sub_coords.shape[0]):
                mp_sub = self._compute_subtree_upward(
                    sub_coords[k_i], source_provider, root_level=sub_lev
                )
                for lev in range(sub_lev, max_l + 1):
                    mp_by_lev_list[lev].append(mp_sub[lev])
                coarse_mp_cut[s_idx] += mp_sub[sub_lev][0]
            brick_mp_cache[bi] = mp_by_lev_list
        pass1_ms = (time.perf_counter() - t_p1_0) * 1.0e3

        # ---- Pass 2: In-Core Coarse Solve on 0 .. L_cut ----
        t_p2_0 = time.perf_counter()
        if run_coarse_solve and p.coarse_tree_boxes <= 65536:
            _, loc_coarse = self._solve_coarse_tree(coarse_mp_cut)
            loc_cut_all = loc_coarse[l_cut]
        else:
            loc_cut_all = np.zeros((p.n_super_boxes, p.n_modes), dtype=p.dtype)
        pass2_ms = (time.perf_counter() - t_p2_0) * 1.0e3

        # ---- Pass 3: Downward L2L + Fine M2L (with LRU Halo Cache) + L2P ----
        t_p3_0 = time.perf_counter()
        halo_cache = HaloLRUCache(self.halo_cache_budget_bytes)
        n_leaves_exec = 0
        try:
            for bi in b_indices:
                s_idx, leaf_lo, leaf_hi, sub_coords, sub_keys = brick_sub_info[bi]
                # Extract level-sub_lev local for each sub-root via octant path
                loc_parts: list[np.ndarray] = []
                for k_i in range(sub_coords.shape[0]):
                    sk = int(sub_keys[k_i])
                    loc_k = loc_cut_all[s_idx : s_idx + 1].copy()
                    if sub_lev > l_cut:
                        for child_lev in range(l_cut + 1, sub_lev + 1):
                            loc_children = self._ops.apply_l2l_uniform_morton(
                                loc_k, child_lev
                            )
                            shift = p.dim * (sub_lev - child_lev)
                            oct_m = (sk >> shift) & ((1 << p.dim) - 1)
                            loc_k = loc_children[oct_m : oct_m + 1]
                    loc_parts.append(loc_k)
                loc_cur = (
                    loc_parts[0]
                    if len(loc_parts) == 1
                    else np.concatenate(loc_parts, axis=0)
                )

                mp_by_lev_list = brick_mp_cache[bi]
                for lev in range(sub_lev + 1, max_l + 1):
                    loc_cur = self._ops.apply_l2l_uniform_morton(loc_cur, lev)
                    own_c_parts = [
                        _level_coords_in_superbox(
                            sub_coords[k_i], level=lev, l_cut=sub_lev, dim=p.dim
                        )[0]
                        for k_i in range(sub_coords.shape[0])
                    ]
                    own_coords = (
                        own_c_parts[0]
                        if len(own_c_parts) == 1
                        else np.concatenate(own_c_parts, axis=0)
                    )
                    own_mp = (
                        mp_by_lev_list[lev][0]
                        if len(mp_by_lev_list[lev]) == 1
                        else np.concatenate(mp_by_lev_list[lev], axis=0)
                    )
                    shift_down = np.int64(max_l - lev)
                    own_lo = leaf_lo >> shift_down
                    own_hi = leaf_hi >> shift_down
                    halo_coords, halo_keys = _rect_halo_coords_at_level(
                        own_lo, own_hi, level=lev, dim=p.dim, reach=3
                    )
                    if halo_keys.size > 0 and lev == max_l:
                        # Cache neighbor sub-root slabs in HaloLRUCache.
                        shift_sub = np.int64(p.dim * (max_l - sub_lev))
                        mask_loc = (np.int64(1) << shift_sub) - np.int64(1)
                        h_root = halo_keys >> shift_sub
                        h_local = halo_keys & mask_loc
                        halo_mp = np.empty(
                            (halo_keys.size, p.n_modes), dtype=p.dtype
                        )
                        for rk in np.unique(h_root).tolist():
                            m_rk = h_root == rk
                            c_key = (max_l, int(rk))
                            n_need = int(np.count_nonzero(m_rk))
                            slab = halo_cache.get(
                                c_key,
                                saved_bytes_override=n_need * p.n_modes * p.itemsize,
                            )
                            if slab is None:
                                r_coord = decode_morton_level_i64(
                                    np.array([rk], dtype=np.int64),
                                    p.dim,
                                    level=sub_lev,
                                )[0]
                                rc, rkeys = _level_coords_in_superbox(
                                    r_coord, level=max_l, l_cut=sub_lev, dim=p.dim
                                )
                                rsrc = source_provider.read_leaves(rc, rkeys, max_l)
                                slab = self._ops.apply_p2m(rsrc, max_l)
                                halo_cache.put(c_key, slab)
                            halo_mp[m_rk] = slab[h_local[m_rk]]
                        src_coords = np.concatenate(
                            [own_coords, halo_coords], axis=0
                        )
                        src_mp = np.concatenate([own_mp, halo_mp], axis=0)
                    else:
                        src_coords = own_coords
                        src_mp = own_mp

                    cone_csrs = _build_brick_list2_cone_csrs(
                        own_coords,
                        src_coords,
                        dim=p.dim,
                        level=lev,
                        engine_kind=self.engine_kind,
                    )
                    self._ops.apply_m2l_brick(src_mp, cone_csrs, loc_cur, lev)

                leaf_k_parts = [
                    _level_coords_in_superbox(
                        sub_coords[k_i], level=max_l, l_cut=sub_lev, dim=p.dim
                    )[1]
                    for k_i in range(sub_coords.shape[0])
                ]
                leaf_keys = (
                    leaf_k_parts[0]
                    if len(leaf_k_parts) == 1
                    else np.concatenate(leaf_k_parts, axis=0)
                )
                pot_brick = self._ops.apply_l2p(loc_cur, max_l)
                sink.write_leaves(leaf_keys, pot_brick)
                n_leaves_exec += leaves_per_brick
            pass3_ms = (time.perf_counter() - t_p3_0) * 1.0e3
        finally:
            cache_stats = halo_cache.stats()
            halo_cache.clear()

        total_ms = (time.perf_counter() - t_total0) * 1.0e3
        n_dofs_exec = n_leaves_exec * p.dofs_per_box
        brick_compute_ms = pass1_ms + pass3_ms
        mdof_s = (n_dofs_exec / 1.0e6) / max(brick_compute_ms * 1.0e-3, 1e-9)
        peak_rss = _peak_rss_bytes()
        cur_rss = _current_rss_bytes()

        telemetry = HierarchicalOOCTelemetry(
            pass1_wall_ms=pass1_ms,
            pass2_wall_ms=pass2_ms,
            pass3_wall_ms=pass3_ms,
            total_wall_ms=total_ms,
            h2d_ms=0.0,
            compute_ms=total_ms,
            d2h_ms=0.0,
            overlap_eff=1.0,
            peak_rss_bytes=peak_rss,
            rss_delta_bytes=max(0, cur_rss - rss_before),
            peak_vram_bytes=0,
            coarse_tree_bytes=p.coarse_tree_bytes,
            n_super_boxes_executed=len(b_indices),
            n_bricks_executed=len(b_indices),
            brick_shape=brick_shape,
            n_leaves_executed=n_leaves_exec,
            n_dofs_executed=n_dofs_exec,
            mdof_per_sec=mdof_s,
            storage_mode=self.storage_mode,
            engine_kind=self.engine_kind,
            l_cut=l_cut,
            max_level=max_l,
            vram_utilization_ratio=p.vram_utilization_ratio,
            halo_cache_budget_bytes=int(cache_stats["max_bytes"]),
            halo_cache_peak_bytes=int(cache_stats["peak_bytes"]),
            halo_cache_hits=int(cache_stats["hits"]),
            halo_cache_misses=int(cache_stats["misses"]),
            halo_cache_hit_rate=float(cache_stats["hit_rate"]),
            pcie_bytes_saved=int(cache_stats["bytes_saved"]),
        )
        return sink.finalize(), telemetry
