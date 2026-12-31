# SPDX-License-Identifier: MIT
"""Morton coding, 3-pass OOC planner, streaming I/O, and FMM engine."""

from __future__ import annotations

import itertools
import math
import resource
import tempfile
import time
from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
from numpy.polynomial.legendre import leggauss

from volumential._runtime.native_c_backend import native_c_available
from volumential._runtime.out_of_core import (
    INT32_MAX,
    HaloLRUCache,
    VRAMBudgetExceeded,
    _box_ids_to_array_selector,
    open_memmap_slab,
    resolve_vram_budget_bytes,
)
from volumential._runtime.traversal import (
    MAX_MORTON_LEVEL_2D,
    MAX_MORTON_LEVEL_3D,
    NativeTreeGeometry,
    decode_morton_level_i64,
    encode_morton_level_i64,
)
from volumential.fmm.ooc_far_field._operators import (
    EngineKind,
    _build_brick_list2_cone_csrs,
    _HierarchicalLevelOperators,
    _n_modes_for_order,
)


StorageMode = Literal["memmap", "recompute_collar"]
OOCBackend = Literal["auto", "cpu", "loopty-c", "opencl"]


def _proc_rss_bytes(prefix: str) -> int:
    try:
        for line in Path("/proc/self/status").read_text("utf-8").splitlines():
            if line.startswith(prefix):
                return int(line.split()[1]) * 1024
    except OSError:
        pass
    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * 1024


def _current_rss_bytes() -> int:
    return _proc_rss_bytes("VmRSS:")


def _peak_rss_bytes() -> int:
    return _proc_rss_bytes("VmHWM:")


def _concat(parts: list[np.ndarray]) -> np.ndarray:
    return parts[0] if len(parts) == 1 else np.concatenate(parts, axis=0)


def _grid_coords(axes: list[np.ndarray]) -> np.ndarray:
    return np.stack([g.ravel() for g in np.meshgrid(*axes, indexing="ij")], axis=1)


def _tree_boxes(dim: int, max_level: int) -> int:
    b = 1 << dim
    return ((b ** (max_level + 1)) - 1) // (b - 1)


def _rect_halo(dom_side: int, shape: tuple[int, ...], reach: int) -> int:
    if all(b >= dom_side for b in shape):
        return 0
    return max(
        0, math.prod(min(dom_side, b + 2 * reach) for b in shape) - math.prod(shape)
    )


def _enum_shapes(dim: int, super_side: int) -> list[tuple[int, ...]]:
    out: list[tuple[int, ...]] = []
    for e in range(round(math.log2(super_side)), -1, -1):
        s = 1 << e
        if 2 * s <= super_side:
            out.extend(
                ((s, 2 * s, 2 * s), (s, s, 2 * s)) if dim == 3 else ((s, 2 * s),)
            )
        out.append((s,) * dim)
    return out


def _val_shape(bshape: Sequence[int], dim: int, super_side: int) -> tuple[int, ...]:
    sh = tuple(int(b) for b in bshape)
    if len(sh) != dim or max(sh) > 2 * min(sh) or any(
        b < 1 or (b & (b - 1)) != 0 or b > super_side for b in sh
    ):
        raise ValueError(f"invalid brick_shape={sh!r} for dim={dim}")
    return sh


@dataclass(frozen=True)
class HierarchicalOOCPlan:
    """Verified 3-pass hierarchical Morton-subtree out-of-core FMM plan."""

    dim: int
    nlevels: int
    max_level: int
    quad_order: int
    order: int
    n_modes: int
    dofs_per_box: int
    dtype: np.dtype[Any]
    itemsize: int
    l_cut: int
    brick_level: int
    super_box_side: int
    brick_side: int
    n_super_boxes: int
    n_bricks_per_super_box: int
    n_total_bricks: int
    list1_halo_thickness: int
    list2_fine_halo_thickness: int
    list2_cut_collar_superboxes: int
    n_ring_slots: int
    vram_budget_bytes: int
    host_ram_budget_bytes: int
    coarse_tree_boxes: int
    coarse_tree_bytes: int
    peak_ring_vram_bytes: int
    peak_host_ram_bytes: int
    list1_halo_ratio: float
    list2_halo_ratio: float
    pcie_bytes_per_box: float
    total_pcie_bytes: int
    total_leaves: int
    total_dofs: int
    max_morton_key: int
    full_problem_bytes: int
    vram_reduction_ratio: float
    requires_int64_global_ids: bool
    requires_int64_dofs: bool
    storage_mode: Literal["memmap", "recompute_collar"]
    feasible: bool
    infeasibility_reason: str | None = None
    brick_shape: tuple[int, ...] = ()
    brick_leaves: int = 0
    vram_utilization_ratio: float = 0.0
    leftover_vram_bytes: int = 0
    halo_cache_budget_bytes: int = 0
    halo_cache_max_entries: int = 0
    total_vram_utilization_ratio: float = 0.0

    @property
    def is_cubic_brick(self) -> bool:
        """Return ``True`` when all axes of ``brick_shape`` are equal."""
        return len(set(self.brick_shape or (self.brick_side,) * self.dim)) == 1

    def to_dict(self) -> dict[str, Any]:
        """Serialize the plan to a JSON-compatible summary dictionary."""
        d, sh = asdict(self), self.brick_shape or (self.brick_side,) * self.dim
        d.pop("itemsize", None)
        return d | {
            "dtype": str(self.dtype), "brick_shape": list(sh),
            "brick_leaves": self.brick_leaves or int(math.prod(sh)),
            "is_cubic_brick": self.is_cubic_brick,
        }


def _plan_rank(c: HierarchicalOOCPlan) -> tuple[int, float, int, int, int]:
    fl = int(all(b == c.super_box_side for b in c.brick_shape))
    return (c.brick_leaves, -c.list2_halo_ratio, c.l_cut, fl, int(c.is_cubic_brick))


def plan_hierarchical_ooc_fmm(
    dim: int, nlevels: int, q: int, order: int, dtype: Any = "float64",
    vram_budget_bytes: int | str | None = "auto",
    host_ram_budget_bytes: int | str | None = "auto", *,
    device: Any | None = None, queue: Any | None = None,
    vram_fraction: float = 0.80, n_ring_slots: int = 3,
    operator_bytes: int = 16 * 1024 * 1024, l_cut: int | None = None,
    brick_side: int | None = None, brick_shape: Sequence[int] | None = None,
    pde_order: int = 2,
    storage_mode: Literal["memmap", "recompute_collar"] = "memmap",
    coarse_tree_ram_cap_bytes: int = 512 * 1024 * 1024,
    raise_on_infeasible: bool = False,
) -> HierarchicalOOCPlan:
    """Automatically plan ``L_cut`` and ``2x``-step Morton brick shape."""
    d, max_l = int(dim), int(nlevels) - 1
    if d not in (2, 3) or nlevels < 2 or q < 1 or n_ring_slots not in (2, 3):
        raise ValueError("invalid planner dimensions/levels/slots")
    if max_l > (MAX_MORTON_LEVEL_3D if d == 3 else MAX_MORTON_LEVEL_2D):
        raise OverflowError(f"max_level={max_l} exceeds {d}D int64 limit")
    if storage_mode not in ("memmap", "recompute_collar"):
        raise ValueError(f"unsupported storage_mode={storage_mode!r}")
    if brick_side is not None and brick_shape is not None:
        raise ValueError("specify at most one of brick_side or brick_shape")
    vram = resolve_vram_budget_bytes(
        vram_budget_bytes, device=device, queue=queue, vram_fraction=vram_fraction
    )
    if isinstance(host_ram_budget_bytes, bool):
        raise TypeError("host_ram_budget_bytes must be int, 'auto', or None")
    if host_ram_budget_bytes in (None, "auto"):
        hram = max(32 << 30, 2 * vram)
    elif isinstance(host_ram_budget_bytes, int) and host_ram_budget_bytes > 0:
        hram = int(host_ram_budget_bytes)
    else:
        raise ValueError(f"invalid host_ram_budget_bytes={host_ram_budget_bytes!r}")
    dt, n_m = np.dtype(dtype), _n_modes_for_order(order, d, pde_order)
    dofs, isz = int(q) ** d, int(dt.itemsize)
    cap = min(int(coarse_tree_ram_cap_bytes), max(1, hram // 2))
    if l_cut is not None and not (0 <= l_cut <= max_l):
        raise ValueError(f"l_cut={l_cut} out of [0, {max_l}]")
    req_sh = (
        tuple(int(b) for b in brick_shape) if brick_shape is not None
        else ((int(brick_side),) * d if brick_side is not None else None)
    )
    dom, branch, op_b = 1 << max_l, 1 << d, int(operator_bytes)
    tot_l, tot_b = 1 << (d * max_l), _tree_boxes(d, max_l)
    tot_d, full_b = tot_l * dofs, 2 * tot_l * dofs * isz + 2 * tot_b * n_m * isz
    lb, eb, bf = float(dofs * isz), float(n_m * isz), branch / float(branch - 1)
    best = fb = None
    for lc in ([int(l_cut)] if l_cut is not None else range(max_l, -1, -1)):
        s_side = 1 << (max_l - lc)
        if req_sh is not None:
            if l_cut is None and any(b > s_side for b in req_sh):
                continue
            shapes = [_val_shape(req_sh, d, s_side)]
        else:
            shapes = _enum_shapes(d, s_side)
        c_boxes, n_sup = _tree_boxes(d, lc), 1 << (d * lc)
        c_bytes = c_boxes * n_m * isz * 2
        p1_d2h = eb * bf if storage_mode == "memmap" else eb / max(1, s_side**d)
        for bsh in shapes:
            b_min, b_dep = min(bsh), round(math.log2(min(bsh)))
            b_lev, sub_cnt = max_l - b_dep, math.prod(b // b_min for b in bsh)
            n_bps = math.prod(s_side // b for b in bsh)
            n_tot_b, b_lvs = n_sup * n_bps, int(math.prod(bsh))
            l1_h, l2_h = _rect_halo(dom, bsh, 1), _rect_halo(dom, bsh, 3)
            leaf_sb = (2 * b_lvs + l1_h) * dofs * isz
            sub_b = sub_cnt * (_tree_boxes(d, b_dep) if b_dep else 1)
            pslot = (
                max(leaf_sb, (2 * sub_b + l2_h) * n_m * isz)
                + (b_lvs + l2_h) * n_m * isz
            )
            act = min(n_ring_slots, max(1, n_tot_b))
            peak_v = act * pslot + op_b
            left, one_s = max(0, vram - peak_v), max(1, (b_min**d) * n_m * isz)
            hc_ent = left // one_s
            hc_bud = hc_ent * one_s
            id_ = max(0, b_lev - lc)
            ib = _tree_boxes(d, id_) if id_ else 1
            peak_r = c_bytes + (
                2 * ib + _rect_halo(1 << b_lev, (1 << id_,) * d, 3)
            ) * n_m * isz + act * pslot
            l1_r, l2_r = l1_h / max(1, b_lvs), l2_h / max(1, b_lvs)
            pcie = lb + p1_d2h + (1.0 + l2_r) * eb * bf + (1.0 + l1_r) * lb + lb
            rs = [m for cond, m in (
                (b_lvs + l2_h > INT32_MAX, "brick owned+halo > INT32_MAX"),
                (c_bytes > cap, "coarse_tree_bytes > cap"),
                (peak_v > vram, "peak_ring_vram > vram_budget"),
                (peak_r > hram, "peak_host_ram > host_ram_budget"),
            ) if cond]
            c = HierarchicalOOCPlan(
                d, int(nlevels), max_l, int(q), int(order), n_m, dofs, dt, isz,
                lc, b_lev, s_side, b_min, n_sup, n_bps, n_tot_b, 1, 3,
                1 if all(b == s_side for b in bsh) else 2, n_ring_slots, vram, hram,
                c_boxes, c_bytes, peak_v, peak_r, l1_r, l2_r, pcie,
                round(pcie * tot_l), tot_l, tot_d, tot_l - 1, full_b,
                full_b / max(1, peak_v), tot_b > INT32_MAX, tot_d > INT32_MAX,
                storage_mode, not rs, "; ".join(rs) or None, bsh, b_lvs,
                peak_v / max(1, vram), left, hc_bud, hc_ent,
                (peak_v + hc_bud) / max(1, vram),
            )
            if fb is None or c.peak_ring_vram_bytes < fb.peak_ring_vram_bytes:
                fb = c
            if c.feasible and (best is None or _plan_rank(c) > _plan_rank(best)):
                best = c
    chosen = best if best is not None else fb
    assert chosen is not None
    if raise_on_infeasible and not chosen.feasible:
        raise VRAMBudgetExceeded(f"No feasible plan: {chosen.infeasibility_reason}")
    return chosen


def mesh_tree_to_morton_leaf_slabs(
    tree: Any, geom: NativeTreeGeometry, user_values: np.ndarray,
    quad_order: int, queue: Any | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Reorder uniform-tree user DOF array into Morton ``(N_leaves, q^d)`` slabs."""
    from volumential._runtime.device import to_host

    d, q = int(geom.dim), int(quad_order)
    n_q = q**d
    assert geom.leaf_box_ids is not None
    lids = np.asarray(geom.leaf_box_ids, dtype=np.int64)
    max_l = int((llevs := geom.box_levels[lids])[0])
    if not bool(np.all(llevs == max_l)):
        raise ValueError("mesh_tree_to_morton_leaf_slabs requires uniform leaves")
    mkeys = encode_morton_level_i64(geom.box_coords[lids], d, level=max_l)
    uid = np.asarray(to_host(queue, tree.user_source_ids), dtype=np.int64)
    v_tree = np.asarray(user_values, dtype=np.float64)[uid]
    b_st = np.asarray(to_host(queue, tree.box_source_starts), dtype=np.int64)
    b_ct = np.asarray(to_host(queue, tree.box_centers), dtype=np.float64)
    srcs = np.asarray([to_host(queue, c) for c in tree.sources], dtype=np.float64)
    b_l, xi_u = float(tree.root_extent) * (0.5**max_l), 0.5 * leggauss(q)[0]
    strides = np.array([q ** (d - 1 - ax) for ax in range(d)], dtype=np.int64)
    n_l = 1 << (d * max_l)
    slabs, gidx = np.zeros((n_l, n_q), v_tree.dtype), np.empty((n_l, n_q), np.int64)
    for bid, mk in zip(lids.tolist(), mkeys.tolist(), strict=True):
        s0 = int(b_st[bid])
        pr = (srcs[:, s0 : s0 + n_q] - b_ct[:, bid : bid + 1]) / b_l
        c_pos = sum(
            np.argmin(np.abs(pr[ax, :, None] - xi_u[None]), axis=1) * strides[ax]
            for ax in range(d)
        )
        inv = np.empty(n_q, dtype=np.int64)
        inv[c_pos] = np.arange(s0, s0 + n_q, dtype=np.int64)
        gidx[mk], slabs[mk] = inv, v_tree[inv]
    return slabs, {
        "user_source_ids": uid, "tree_gidx_by_morton": gidx,
        "n_pts": int(v_tree.size), "level": max_l, "dim": d, "quad_order": q,
        "root_extent": float(tree.root_extent),
    }


def morton_leaf_slabs_to_tree_order(
    slabs: np.ndarray, meta: dict[str, Any]
) -> np.ndarray:
    """Invert :func:`mesh_tree_to_morton_leaf_slabs` back to user DOF order."""
    pot_t = np.empty(int(meta["n_pts"]), dtype=slabs.dtype)
    pot_t[meta["tree_gidx_by_morton"].ravel()] = slabs.ravel()
    pot_u = np.empty_like(pot_t)
    pot_u[meta["user_source_ids"]] = pot_t
    return pot_u


def extract_uniform_list1_table_matrices(
    near_field_table: Any, *, level: int, root_extent: float,
    kernel_type: str = "laplace", dim: int = 3,
) -> dict[tuple[int, ...], np.ndarray]:
    """Extract all ``3**dim`` same-level ``(q^d, q^d)`` List-1 table matrices."""
    tbl = (
        near_field_table[0] if isinstance(near_field_table, (list, tuple))
        else near_field_table
    )
    ratio = (float(root_extent) * (0.5 ** int(level))) / float(tbl.source_box_extent)
    sc = (
        1.0 if str(kernel_type).lower() == "yukawa" and abs(ratio - 1.0) < 1e-12
        else ratio**2
    )
    n_q, td = int(tbl.n_q_points), np.asarray(tbl.data, dtype=np.float64)
    v2c = {
        tuple(round(float(x)) for x in np.asarray(v, np.float64)): i
        for i, v in enumerate(tbl.interaction_case_vecs)
    }
    return {
        off: np.ascontiguousarray(sc * np.array([
            [td[int(tbl.get_entry_index(s, t, cid))] for s in range(n_q)]
            for t in range(n_q)
        ], np.float64), np.float64)
        for off in itertools.product((-1, 0, 1), repeat=int(dim))
        if (cid := v2c.get(off, v2c.get(tuple(2 * v for v in off)))) is not None
    }


class StreamingSourceProvider(ABC):
    """Abstract provider supplying leaf box source DOFs by Morton key/coords."""

    @abstractmethod
    def read_leaves(
        self, coords: np.ndarray, morton_keys: np.ndarray, level: int
    ) -> np.ndarray:
        """Return contiguous ``(len(morton_keys), dofs_per_box)`` leaf sources."""


class ArraySourceProvider(StreamingSourceProvider):
    """Source provider backed by an in-memory ``np.ndarray`` or ``np.memmap``."""

    def __init__(self, leaf_values: np.ndarray) -> None:
        if np.asarray(leaf_values).ndim != 2:
            raise ValueError("leaf_values must have shape (n_leaves, dofs_per_box)")
        self.array = leaf_values

    def read_leaves(
        self, coords: np.ndarray, morton_keys: np.ndarray, level: int
    ) -> np.ndarray:
        """Gather requested Morton-indexed leaf rows into a contiguous array."""
        _ = (coords, level)
        if not morton_keys.size:
            return np.empty((0, self.array.shape[1]), dtype=self.array.dtype)
        k0, k1 = int(morton_keys[0]), int(morton_keys[-1])
        if k0 < 0 or k1 >= int(self.array.shape[0]):
            raise IndexError(f"Morton key range [{k0}, {k1}] out of bounds")
        return np.ascontiguousarray(
            self.array[_box_ids_to_array_selector(morton_keys, None)]
        )


class MemmapSourceProvider(ArraySourceProvider):
    """Disk-backed ``np.memmap`` source provider for bounded Host RAM streaming."""

    def __init__(
        self, path: str | Path, shape: tuple[int, int], dtype: Any = "float64",
        *, mode: Literal["r", "r+", "w+", "c"] = "r+",
    ) -> None:
        self.path = Path(path)
        super().__init__(open_memmap_slab(self.path, shape, dtype, mode=mode))

    def flush(self) -> None:
        """Flush any pending memmap writes to disk."""
        if isinstance(self.array, np.memmap):
            self.array.flush()


class ProceduralSourceProvider(StreamingSourceProvider):
    """Callback-driven procedural source provider for ``100B-1T`` DOF streaming."""

    def __init__(
        self,
        eval_fn: Callable[[np.ndarray, np.ndarray, int, float, int], np.ndarray],
        *, root_extent: float = 2.0, quad_order: int = 4, dtype: Any = "float64",
    ) -> None:
        self._fn, self._ext = eval_fn, float(root_extent)
        self._q, self._dt = int(quad_order), np.dtype(dtype)

    def read_leaves(
        self, coords: np.ndarray, morton_keys: np.ndarray, level: int
    ) -> np.ndarray:
        """Procedurally generate leaf source DOFs for the requested Morton brick."""
        return np.ascontiguousarray(
            self._fn(coords, morton_keys, int(level), self._ext, self._q), self._dt
        )


class StreamingOutputSink(ABC):
    """Abstract sink receiving evaluated leaf potentials brick by brick."""

    @abstractmethod
    def write_leaves(self, morton_keys: np.ndarray, values: np.ndarray) -> None:
        """Commit a contiguous brick of evaluated leaf potentials."""

    @abstractmethod
    def finalize(self) -> Any:
        """Flush and return the finalized output object or summary."""


class ArrayOutputSink(StreamingOutputSink):
    """In-memory ``np.ndarray`` or ``np.memmap`` output sink."""

    def __init__(self, out_array: np.ndarray) -> None:
        if out_array.ndim != 2:
            raise ValueError("out_array must have shape (n_leaves, dofs_per_box)")
        self.array = out_array

    def write_leaves(self, morton_keys: np.ndarray, values: np.ndarray) -> None:
        """Write leaf brick potentials into ``out_array`` at ``morton_keys``."""
        if morton_keys.size:
            self.array[_box_ids_to_array_selector(morton_keys, None)] = values

    def finalize(self) -> np.ndarray:
        """Flush (if memmap) and return the output array."""
        if isinstance(self.array, np.memmap):
            self.array.flush()
        return self.array


class MemmapOutputSink(ArrayOutputSink):
    """Disk-backed ``np.memmap`` output sink keeping Host RAM strictly bounded."""

    def __init__(
        self, path: str | Path, shape: tuple[int, int], dtype: Any = "float64"
    ) -> None:
        self.path = Path(path)
        super().__init__(open_memmap_slab(self.path, shape, dtype, mode="w+"))


class ReducingOutputSink(StreamingOutputSink):
    """Constant-RAM streaming reduction sink for ``100B-1T`` DOF verification."""

    def __init__(self, *, keep_samples: bool = False) -> None:
        self.l2_norm_sq = self.max_abs = 0.0
        self.n_leaves_written = self.n_dofs_written = 0
        self.min_morton_key: int | None = None
        self.max_morton_key: int | None = None
        self._keep, self.samples = bool(keep_samples), {}

    def write_leaves(self, morton_keys: np.ndarray, values: np.ndarray) -> None:
        """Accumulate streaming norms and optional sample rows."""
        if not morton_keys.size:
            return
        v64 = np.asarray(values, dtype=np.float64)
        self.l2_norm_sq += float(np.sum(v64 * v64))
        self.max_abs = max(self.max_abs, float(np.max(np.abs(v64))))
        self.n_leaves_written += int(morton_keys.size)
        self.n_dofs_written += int(values.size)
        lo, hi = int(morton_keys.min()), int(morton_keys.max())
        mk, xk = self.min_morton_key, self.max_morton_key
        self.min_morton_key = lo if mk is None else min(mk, lo)
        self.max_morton_key = hi if xk is None else max(xk, hi)
        if self._keep:
            self.samples[int(morton_keys[0])] = np.array(values, copy=True)

    def finalize(self) -> dict[str, Any]:
        """Return summary statistics of all streamed leaf potentials."""
        return {
            "l2_norm": math.sqrt(self.l2_norm_sq), "max_abs": self.max_abs,
            "n_leaves_written": self.n_leaves_written,
            "n_dofs_written": self.n_dofs_written,
            "min_morton_key": self.min_morton_key,
            "max_morton_key": self.max_morton_key,
        }


def _as_prov(src: StreamingSourceProvider | np.ndarray) -> StreamingSourceProvider:
    return src if isinstance(src, StreamingSourceProvider) else ArraySourceProvider(
        src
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
    storage_mode: Literal["memmap", "recompute_collar"]
    engine_kind: Literal["exp_m2l", "taylor_m2l"]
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
        return asdict(self) | {"brick_shape": list(self.brick_shape)}


def _level_coords_in_superbox(
    super_coord: np.ndarray, *, level: int, l_cut: int, dim: int
) -> tuple[np.ndarray, np.ndarray]:
    """Return Morton-ordered ``(coords, morton_keys)`` inside one super-box."""
    dl = level - l_cut
    lk = np.arange(1 << (dim * dl), dtype=np.int64)
    c = decode_morton_level_i64(lk, dim, dl) + super_coord[None] * np.int64(1 << dl)
    sk = int(encode_morton_level_i64(super_coord[None, :], dim, l_cut)[0])
    return c, (np.int64(sk) << np.int64(dim * dl)) | lk


def _rect_halo_coords_at_level(
    own_lo: np.ndarray, own_hi: np.ndarray, *, level: int, dim: int, reach: int
) -> tuple[np.ndarray, np.ndarray]:
    e_lo = np.maximum(np.int64(0), own_lo - np.int64(reach))
    e_hi = np.minimum(np.int64(1 << level), own_hi + np.int64(reach))
    g = _grid_coords([
        np.arange(int(e_lo[a]), int(e_hi[a]), dtype=np.int64) for a in range(dim)
    ])
    m = ~np.all((g >= own_lo[None, :]) & (g < own_hi[None, :]), axis=1)
    hc = np.ascontiguousarray(g[m], np.int64)
    return hc, encode_morton_level_i64(hc, dim, level=level)


def _halo_coords_at_level(
    super_coord: np.ndarray, *, level: int, l_cut: int, dim: int, reach: int
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(halo_coords, halo_morton_keys)`` around *super_coord*."""
    s = np.int64(1 << (level - l_cut))
    eff = 2 if (level == l_cut + 1 and reach >= 2) else reach
    return _rect_halo_coords_at_level(
        super_coord * s, (super_coord + 1) * s, level=level, dim=dim, reach=eff
    )


def _morton_ordered_rect_grid(grid_shape: tuple[int, ...]) -> np.ndarray:
    c = _grid_coords([np.arange(int(g), dtype=np.int64) for g in grid_shape])
    lev = max(1, (max(int(g) for g in grid_shape) - 1).bit_length())
    ks = encode_morton_level_i64(c, len(grid_shape), level=lev)
    return np.ascontiguousarray(c[np.argsort(ks, kind="stable")], np.int64)


def _rect_subroots_for_brick(
    leaf_lo: np.ndarray, brick_shape: tuple[int, ...], *, max_level: int
) -> tuple[int, np.ndarray, np.ndarray]:
    s_min, i64 = round(math.log2(min(brick_shape))), np.int64
    sub_lev, lo = max_level - s_min, leaf_lo >> i64(s_min)
    sc = _grid_coords([
        np.arange(int(lo[a]), int(lo[a]) + (brick_shape[a] >> s_min), dtype=i64)
        for a in range(len(brick_shape))
    ])
    sk = encode_morton_level_i64(sc, len(brick_shape), level=sub_lev)
    od = np.argsort(sk, kind="stable")
    return sub_lev, np.ascontiguousarray(sc[od], i64), np.ascontiguousarray(
        sk[od], i64
    )


class HierarchicalOOCFMMEngine:
    """3-Pass Hierarchical Morton-Subtree Out-of-Core Volume FMM Engine."""

    def __init__(
        self, plan: HierarchicalOOCPlan, *,
        engine_kind: Literal["exp_m2l", "taylor_m2l"] = "exp_m2l",
        kernel_type: str = "laplace", kappa: float = 0.0, tol: float = 1e-9,
        root_extent: float = 2.0, storage_mode: str | None = None,
        slab_dir: str | Path | None = None,
        backend: Literal["auto", "cpu", "loopty-c", "opencl"] = "auto",
        queue: Any | None = None,
        list1_table_matrices: dict[tuple[int, ...], np.ndarray] | None = None,
        list1_fn: Callable[
            [np.ndarray, np.ndarray, np.ndarray, np.ndarray, int, float], np.ndarray
        ] | None = None,
        enable_halo_cache: bool = True, halo_cache_bytes: int | None = None,
    ) -> None:
        self.plan = plan
        self.engine_kind: EngineKind = engine_kind
        self.kernel_type = str(kernel_type).lower()
        self.kappa, self.tol = float(kappa), float(tol)
        self.root_extent = float(root_extent)
        mode = plan.storage_mode if storage_mode is None else str(storage_mode)
        if mode not in ("memmap", "recompute_collar"):
            raise ValueError(f"unsupported storage_mode={storage_mode!r}")
        self.storage_mode: StorageMode = mode  # type: ignore[assignment]
        self.slab_dir = Path(slab_dir) if slab_dir is not None else None
        self.backend, self.queue = backend, queue
        self.list1_table_matrices, self.list1_fn = list1_table_matrices, list1_fn
        self.enable_halo_cache = bool(enable_halo_cache)
        cap = max(0, plan.leftover_vram_bytes)
        hb = plan.halo_cache_budget_bytes if halo_cache_bytes is None else min(
            int(halo_cache_bytes), cap
        )
        self.halo_cache_budget_bytes = (
            max(0, int(hb)) if self.enable_halo_cache else 0
        )
        use_c = bool(backend in ("auto", "loopty-c") and native_c_available())
        self._ops = _HierarchicalLevelOperators(
            engine_kind=engine_kind, dim=plan.dim, kernel_type=self.kernel_type,
            kappa=self.kappa, order=plan.order, tol=self.tol,
            root_extent=self.root_extent, quad_order=plan.quad_order,
            dtype=plan.dtype, use_native_c=use_c,
        )

    def _brick_grid(self) -> tuple[tuple[int, ...], int, np.ndarray, np.ndarray]:
        p = self.plan
        bsh = p.brick_shape or (p.brick_side,) * p.dim
        sub_lev = p.max_level - round(math.log2(min(bsh)))
        rel_b = _morton_ordered_rect_grid(tuple(p.super_box_side // b for b in bsh))
        return bsh, sub_lev, rel_b, np.asarray(bsh, dtype=np.int64)

    def _compute_subtree_upward(
        self, root_coord: np.ndarray, provider: StreamingSourceProvider,
        *, root_level: int | None = None,
    ) -> dict[int, np.ndarray]:
        p = self.plan
        r_lev = p.l_cut if root_level is None else int(root_level)
        lc, lk = _level_coords_in_superbox(
            root_coord, level=p.max_level, l_cut=r_lev, dim=p.dim
        )
        lvs = provider.read_leaves(lc, lk, p.max_level)
        mp = self._ops.apply_p2m(lvs, p.max_level)
        out: dict[int, np.ndarray] = {p.max_level: mp}
        for clev in range(p.max_level, r_lev, -1):
            out[clev - 1] = mp = self._ops.apply_m2m_uniform_morton(mp, clev)
        return out

    def _pass2(
        self, coarse_mp: np.ndarray, run_solve: bool = True
    ) -> tuple[np.ndarray, float]:
        p, t0 = self.plan, time.perf_counter()
        if not run_solve or p.l_cut < 2:
            loc = np.zeros((1 << (p.dim * p.l_cut), p.n_modes), dtype=p.dtype)
            return loc, (time.perf_counter() - t0) * 1e3
        mp_c: dict[int, np.ndarray] = {p.l_cut: coarse_mp}
        for clev in range(p.l_cut, 2, -1):
            mp_c[clev - 1] = self._ops.apply_m2m_uniform_morton(mp_c[clev], clev)
        loc_c: dict[int, np.ndarray] = {}
        for lev in range(2, p.l_cut + 1):
            n_lev = 1 << (p.dim * lev)
            c = decode_morton_level_i64(np.arange(n_lev, dtype=np.int64), p.dim, lev)
            loc = np.zeros((n_lev, p.n_modes), dtype=p.dtype)
            if lev > 2 and (lev - 1) in loc_c:
                loc += self._ops.apply_l2l_uniform_morton(loc_c[lev - 1], lev)
            csrs = _build_brick_list2_cone_csrs(
                c, c, dim=p.dim, level=lev, engine_kind=self.engine_kind
            )
            self._ops.apply_m2l_brick(mp_c[lev], csrs, loc, lev)
            loc_c[lev] = loc
        return loc_c[p.l_cut], (time.perf_counter() - t0) * 1e3

    def _apply_rect_list1(
        self, lc: np.ndarray, lk: np.ndarray, l_lo: np.ndarray,
        l_hi: np.ndarray, sf_prov: StreamingSourceProvider,
    ) -> np.ndarray | None:
        if self.list1_table_matrices is None and self.list1_fn is None:
            return None
        p = self.plan
        own_s = sf_prov.read_leaves(lc, lk, p.max_level)
        hc, hk = _rect_halo_coords_at_level(
            l_lo, l_hi, level=p.max_level, dim=p.dim, reach=1
        )
        hal_s = (
            sf_prov.read_leaves(hc, hk, p.max_level) if hk.size
            else np.empty((0, p.dofs_per_box), dtype=p.dtype)
        )
        if self.list1_fn is not None:
            r = self.list1_fn(lc, hc, own_s, hal_s, p.max_level, self.root_extent)
            return np.ascontiguousarray(r, p.dtype)
        assert self.list1_table_matrices is not None
        sc = np.concatenate([lc, hc], 0) if hc.size else lc
        sv = np.concatenate([own_s, hal_s], 0) if hal_s.size else own_s
        lo = sc.min(axis=0)
        span = (sc.max(axis=0) - lo + 1).astype(np.int64)
        grid = np.full(tuple(int(x) for x in span), -1, dtype=np.int32)
        grid[tuple((sc - lo[None]).T)] = np.arange(sc.shape[0], dtype=np.int32)
        out, rel_t = np.zeros_like(own_s), lc - lo[None]
        for off, mat in self.list1_table_matrices.items():
            cand = rel_t - np.asarray(off, np.int64)[None]
            ti = np.flatnonzero(np.all((cand >= 0) & (cand < span[None]), 1))
            if ti.size and bool(np.any(v := (si := grid[tuple(cand[ti].T)]) >= 0)):
                out[ti[v]] += sv[si[v]] @ mat.T
        return out

    def _fetch_slab(
        self, lev: int, rkey: int, rlev: int, cache: HaloLRUCache,
        slabs: dict[int, np.memmap], prov: StreamingSourceProvider,
        n_need: int | None = None, *, leaf_only: bool = False,
    ) -> np.ndarray:
        p, scoped = self.plan, (int(rlev) << 56) | int(rkey)
        ck = (int(lev), scoped)
        ov = None if n_need is None else int(n_need) * p.n_modes * p.itemsize
        if (hit := cache.get(ck, saved_bytes_override=ov)) is not None:
            return hit
        if not leaf_only and self.storage_mode == "memmap" and lev in slabs:
            sh = p.dim * (lev - rlev)
            slab = np.ascontiguousarray(slabs[lev][rkey << sh : (rkey + 1) << sh])
            cache.put(ck, slab)
            return slab
        rc = decode_morton_level_i64(np.array([rkey], np.int64), p.dim, rlev)[0]
        if leaf_only:
            co, ks = _level_coords_in_superbox(rc, level=lev, l_cut=rlev, dim=p.dim)
            slab = self._ops.apply_p2m(prov.read_leaves(co, ks, lev), lev)
            cache.put(ck, slab)
            return slab
        mp_sub = self._compute_subtree_upward(rc, prov, root_level=rlev)
        for sl, arr in mp_sub.items():
            if sl >= rlev:
                cache.put((int(sl), scoped), arr)
        return mp_sub[lev]

    def _gather_halo(
        self, lev: int, hk: np.ndarray, rlev: int, cache: HaloLRUCache,
        slabs: dict[int, np.memmap], prov: StreamingSourceProvider,
        leaf_only: bool = False,
    ) -> np.ndarray:
        p = self.plan
        if not hk.size:
            return np.empty((0, p.n_modes), dtype=p.dtype)
        sh = np.int64(p.dim * (lev - rlev))
        h_r, h_l = hk >> sh, hk & ((np.int64(1) << sh) - np.int64(1))
        out = np.empty((hk.size, p.n_modes), dtype=p.dtype)
        for rk in np.unique(h_r).tolist():
            m = h_r == rk
            nn = int(np.count_nonzero(m))
            out[m] = self._fetch_slab(
                lev, int(rk), rlev, cache, slabs, prov, nn, leaf_only=leaf_only
            )[h_l[m]]
        return out

    def _m2l_at_level(
        self, oc: np.ndarray, om: np.ndarray, hc: np.ndarray,
        hm: np.ndarray | None, loc: np.ndarray, lev: int,
    ) -> None:
        sc = np.concatenate([oc, hc], 0) if hm is not None and hc.size else oc
        sm = np.concatenate([om, hm], 0) if hm is not None and hc.size else om
        csrs = _build_brick_list2_cone_csrs(
            oc, sc, dim=self.plan.dim, level=lev, engine_kind=self.engine_kind
        )
        self._ops.apply_m2l_brick(sm, csrs, loc, lev)

    def _eval_brick_fine(
        self, loc_cur: np.ndarray, sub_c: np.ndarray, sub_lev: int,
        l_lo: np.ndarray, l_hi: np.ndarray,
        get_own_mp: Callable[[int], np.ndarray], cache: HaloLRUCache,
        slabs: dict[int, np.memmap], prov: StreamingSourceProvider,
        sf_prov: StreamingSourceProvider | None, sink: StreamingOutputSink,
        *, window_mode: bool,
    ) -> None:
        p, max_l = self.plan, self.plan.max_level
        for lev in range(sub_lev + 1, max_l + 1):
            loc_cur = self._ops.apply_l2l_uniform_morton(loc_cur, lev)
            if lev < 2:
                continue
            oc = _concat([
                _level_coords_in_superbox(c, level=lev, l_cut=sub_lev, dim=p.dim)[0]
                for c in sub_c
            ])
            sh_d = np.int64(max_l - lev)
            r = 2 if (not window_mode and lev == p.l_cut + 1 == sub_lev + 1) else 3
            hc, hk = _rect_halo_coords_at_level(
                l_lo >> sh_d, l_hi >> sh_d, level=lev, dim=p.dim, reach=r
            )
            hm = (
                self._gather_halo(
                    lev, hk, sub_lev, cache, slabs, prov, leaf_only=window_mode
                )
                if hk.size and (not window_mode or lev == max_l) else None
            )
            self._m2l_at_level(oc, get_own_mp(lev), hc, hm, loc_cur, lev)
        lp = [
            _level_coords_in_superbox(c, level=max_l, l_cut=sub_lev, dim=p.dim)
            for c in sub_c
        ]
        lc, lk = _concat([x[0] for x in lp]), _concat([x[1] for x in lp])
        pot = self._ops.apply_l2p(loc_cur, max_l)
        if sf_prov is not None and (
            l1 := self._apply_rect_list1(lc, lk, l_lo, l_hi, sf_prov)
        ) is not None:
            pot = pot + l1
        sink.write_leaves(lk, pot)

    def _build_tel(
        self, p1: float, p2: float, p3: float, tot: float, comp: float,
        rss0: int, n_sup: int, n_b: int, bsh: tuple[int, ...],
        n_lvs: int, n_dofs: int, mdof_ms: float, cache: HaloLRUCache,
    ) -> HierarchicalOOCTelemetry:
        p, cs = self.plan, cache.stats()
        return HierarchicalOOCTelemetry(
            p1, p2, p3, tot, 0.0, comp, 0.0, 1.0, _peak_rss_bytes(),
            max(0, _current_rss_bytes() - rss0), 0, p.coarse_tree_bytes, n_sup,
            n_lvs, n_dofs, (n_dofs / 1e6) / max(mdof_ms * 1e-3, 1e-9),
            self.storage_mode, self.engine_kind, p.l_cut, p.max_level, bsh, n_b,
            p.vram_utilization_ratio, int(cs["max_bytes"]), int(cs["peak_bytes"]),
            int(cs["hits"]), int(cs["misses"]), float(cs["hit_rate"]),
            int(cs["bytes_saved"]),
        )

    def execute(
        self, source_provider: StreamingSourceProvider | np.ndarray,
        output_sink: StreamingOutputSink | np.ndarray | None = None,
        *, src_func_provider: StreamingSourceProvider | np.ndarray | None = None,
    ) -> tuple[Any, HierarchicalOOCTelemetry]:
        """Run full 3-pass OOC FMM across all rectangular Morton bricks."""
        p, clk = self.plan, time.perf_counter
        bsh, sub_lev, rel_b, b_arr = self._brick_grid()
        prov = _as_prov(source_provider)
        sf_prov = prov if src_func_provider is None else _as_prov(src_func_provider)
        sink: StreamingOutputSink = (
            output_sink if isinstance(output_sink, StreamingOutputSink)
            else ArrayOutputSink(
                np.empty((p.total_leaves, p.dofs_per_box), p.dtype)
                if output_sink is None else output_sink
            )
        )
        rss0, t_tot0 = _current_rss_bytes(), clk()
        n_sup, l_cut, max_l = p.n_super_boxes, p.l_cut, p.max_level
        s_coords = decode_morton_level_i64(
            np.arange(n_sup, dtype=np.int64), p.dim, l_cut
        )
        coarse_mp = np.zeros((n_sup, p.n_modes), dtype=p.dtype)
        cache = HaloLRUCache(self.halo_cache_budget_bytes)
        use_mm = self.storage_mode == "memmap" and max_l > l_cut
        tmp = (
            tempfile.TemporaryDirectory(prefix="vol_ooc_ff_")
            if use_mm and self.slab_dir is None else None
        )
        slabs: dict[int, np.memmap] = {}
        n_bricks = 0
        try:
            if use_mm:
                base = Path(tmp.name) if tmp is not None else self.slab_dir
                assert base is not None
                slabs = {
                    lv: open_memmap_slab(
                        base / f"mpole_lev{lv}.dat",
                        (1 << (p.dim * lv), p.n_modes), p.dtype,
                    )
                    for lv in range(l_cut + 1, max_l + 1)
                }
            t1 = clk()
            for si in range(n_sup):
                mp_sub = self._compute_subtree_upward(s_coords[si], prov)
                coarse_mp[si] = mp_sub[l_cut][0]
                for lv, mm in slabs.items():
                    sh = p.dim * (lv - l_cut)
                    mm[si << sh : (si + 1) << sh] = mp_sub[lv]
            for mm in slabs.values():
                mm.flush()
            p1_ms = (clk() - t1) * 1e3
            loc_cut, p2_ms = self._pass2(coarse_mp)
            t3 = clk()
            sub_mask = (np.int64(1) << np.int64(p.dim * (sub_lev - l_cut))) - 1
            for si in range(n_sup):
                sc, loc_sup = s_coords[si], loc_cut[si : si + 1].copy()
                for lev in range(l_cut + 1, sub_lev + 1):
                    loc_sup = self._ops.apply_l2l_uniform_morton(loc_sup, lev)
                    if lev >= 2:
                        oc, _ = _level_coords_in_superbox(
                            sc, level=lev, l_cut=l_cut, dim=p.dim
                        )
                        hc, hk = _halo_coords_at_level(
                            sc, level=lev, l_cut=l_cut, dim=p.dim, reach=3
                        )
                        self._m2l_at_level(
                            oc, self._fetch_slab(lev, si, l_cut, cache, slabs, prov),
                            hc, self._gather_halo(lev, hk, l_cut, cache, slabs, prov)
                            if hk.size else None, loc_sup, lev,
                        )
                sup_lo = sc * np.int64(p.super_box_side)
                for b_rel in rel_b:
                    l_lo = sup_lo + b_rel * b_arr
                    _, sub_c, sub_k = _rect_subroots_for_brick(
                        l_lo, bsh, max_level=max_l
                    )
                    self._eval_brick_fine(
                        loc_sup[(sub_k & sub_mask).astype(np.intp)].copy(),
                        sub_c, sub_lev, l_lo, l_lo + b_arr,
                        lambda lv, sk=sub_k: _concat([
                            self._fetch_slab(lv, int(k), sub_lev, cache, slabs, prov)
                            for k in sk
                        ]),
                        cache, slabs, prov, sf_prov, sink, window_mode=False,
                    )
                    n_bricks += 1
            p3_ms = (clk() - t3) * 1e3
        finally:
            cache.clear()
            slabs.clear()
            if tmp is not None:
                tmp.cleanup()
        tot = (clk() - t_tot0) * 1e3
        return sink.finalize(), self._build_tel(
            p1_ms, p2_ms, p3_ms, tot, p1_ms + p2_ms + p3_ms, rss0, n_sup,
            n_bricks, bsh, p.total_leaves, p.total_dofs, tot, cache,
        )

    def execute_brick_window(
        self, brick_indices: Sequence[int], source_provider: StreamingSourceProvider,
        output_sink: StreamingOutputSink | None = None,
        *, run_coarse_solve: bool = True,
    ) -> tuple[Any, HierarchicalOOCTelemetry]:
        """Execute a real multi-brick streaming window at up to ``1T`` DOFs."""
        p, clk = self.plan, time.perf_counter
        bsh, sub_lev, rel_b, b_arr = self._brick_grid()
        sink = (
            ReducingOutputSink(keep_samples=True)
            if output_sink is None else output_sink
        )
        b_idx = [int(i) for i in brick_indices]
        if not b_idx or any(not (0 <= bi < p.n_total_bricks) for bi in b_idx):
            raise ValueError("brick_indices must be non-empty and in valid range")
        max_l, l_cut, lpb = p.max_level, p.l_cut, int(math.prod(bsh))
        rss0, t_tot0, t1 = _current_rss_bytes(), clk(), clk()
        coarse_mp = np.zeros((p.n_super_boxes, p.n_modes), dtype=p.dtype)
        bricks: list[tuple[int, Any, Any, Any, Any, Any]] = []
        for bi in b_idx:
            si, ri = divmod(bi, p.n_bricks_per_super_box)
            sc = decode_morton_level_i64(np.array([si], np.int64), p.dim, l_cut)[0]
            l_lo = sc * np.int64(p.super_box_side) + rel_b[ri] * b_arr
            _, sub_c, sub_k = _rect_subroots_for_brick(l_lo, bsh, max_level=max_l)
            ups = [
                self._compute_subtree_upward(c, source_provider, root_level=sub_lev)
                for c in sub_c
            ]
            for ms in ups:
                coarse_mp[si] += ms[sub_lev][0]
            mp_l = {lv: [ms[lv] for ms in ups] for lv in range(sub_lev, max_l + 1)}
            bricks.append((si, l_lo, l_lo + b_arr, sub_c, sub_k, mp_l))
        p1_ms = (clk() - t1) * 1e3
        loc_cut, p2_ms = self._pass2(
            coarse_mp, run_coarse_solve and p.coarse_tree_boxes <= 65536
        )
        t3, n_lvs, mask_d = clk(), 0, (1 << p.dim) - 1
        cache = HaloLRUCache(self.halo_cache_budget_bytes)
        try:
            for si, l_lo, l_hi, sub_c, sub_k, mp_l in bricks:
                l_parts = []
                for sk in sub_k:
                    lk = loc_cut[si : si + 1].copy()
                    for clev in range(l_cut + 1, sub_lev + 1):
                        om = (int(sk) >> (p.dim * (sub_lev - clev))) & mask_d
                        lk = self._ops.apply_l2l_uniform_morton(lk, clev)[
                            om : om + 1
                        ]
                    l_parts.append(lk)
                self._eval_brick_fine(
                    _concat(l_parts), sub_c, sub_lev, l_lo, l_hi,
                    lambda lv, bm=mp_l: _concat(bm[lv]),
                    cache, {}, source_provider, None, sink, window_mode=True,
                )
                n_lvs += lpb
            p3_ms = (clk() - t3) * 1e3
        finally:
            cache.clear()
        tot = (clk() - t_tot0) * 1e3
        return sink.finalize(), self._build_tel(
            p1_ms, p2_ms, p3_ms, tot, tot, rss0, len(b_idx), len(b_idx),
            bsh, n_lvs, n_lvs * p.dofs_per_box, p1_ms + p3_ms, cache,
        )
