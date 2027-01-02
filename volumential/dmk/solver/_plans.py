# SPDX-License-Identifier: MIT
"""DMK kernel protocol, plane-wave plan dataclasses, and topology builders."""

from __future__ import annotations

import itertools
import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

import numpy as np

from volumential._runtime.device import to_host
from volumential.dmk.ops import dmk_verify_uniform_leaf_axis
from volumential.dmk.solver._device_cache import (
    _SMALL_TREE_LEAF_THRESHOLD,
    _require_pyopencl,
)
from volumential.dmk.splitting import DMKPlanSpec


if TYPE_CHECKING:
    import pyopencl as cl


@runtime_checkable
class DMKKernelProtocol(Protocol):
    """Protocol implemented by DMK kernel definitions (scalar or vector/dyadic)."""

    dim: int
    n_in: int
    n_out: int
    is_complex: bool

    def eval_local_residual(self, dx: np.ndarray, sigma: float) -> np.ndarray:
        """Evaluate local residual :math:`G_{\\mathrm{local}}`."""
        ...

    def eval_diff_fourier(
        self, k_grid: tuple[np.ndarray, ...], sigma_fine: float, sigma_coarse: float
    ) -> np.ndarray:
        """Evaluate difference symbol :math:`\\hat{D}`."""
        ...

    def eval_root_fourier(
        self, k_grid: tuple[np.ndarray, ...], sigma_root: float, r_trunc: float
    ) -> np.ndarray:
        """Evaluate windowed root symbol :math:`\\hat{G}_{\\mathrm{root}}`."""
        ...


@dataclass(frozen=True)
class _PWSlabPlan:
    """Precomputed axis-0 slab descriptor for memory-bounded directional PW pass."""

    halo_proxy_slots_dev: Any
    tgt_proxy_slots_dev: Any
    inner_offset: int
    inner_count: int
    nbr_self_0_dev: Any
    nbr_minus_dev: tuple[Any, ...]
    has_minus_dev: tuple[Any, ...]
    nbr_plus_dev: tuple[Any, ...]
    has_plus_dev: tuple[Any, ...]
    halo_start: int = 0
    halo_stop: int = 0
    plane_size: int = 0
    tgt_slice: tuple[int, int] | None = None


@dataclass(frozen=True)
class _PWCSRChunkPlan:
    """Precomputed target-box chunk descriptor for memory-bounded CSR PW pass."""

    src_proxy_slots_dev: Any
    tgt_proxy_slots_dev: Any
    csr_starts_dev: Any
    pair_sbox_dev: Any
    pair_sids_1d_dev: tuple[Any, ...]


@dataclass(frozen=True)
class _LevelPWPlan:
    """Precomputed host/device data for one DMK plane-wave level."""

    level: int
    box_extent: float
    n_active: int
    n_pairs: int
    active_boxes_host: np.ndarray
    active_boxes_dev: Any
    csr_starts_dev: Any
    pair_sbox_dev: Any
    pair_sids_1d_dev: tuple[Any, ...]
    shifts_1d_dev: tuple[Any, ...]
    symbol_dev: Any
    proxy2pw_mats_dev: tuple[Any, ...]
    pw2proxy_mats_dev: tuple[Any, ...]
    zero_val_host: np.ndarray
    nbr_minus_dev: tuple[Any, ...] | None = None
    has_minus_dev: tuple[Any, ...] | None = None
    nbr_plus_dev: tuple[Any, ...] | None = None
    has_plus_dev: tuple[Any, ...] | None = None
    shifts_minus_dev: tuple[Any, ...] | None = None
    shifts_plus_dev: tuple[Any, ...] | None = None
    grid_spans: tuple[int, ...] | None = None
    csr_starts_host: np.ndarray | None = None
    pair_sbox_host: np.ndarray | None = None
    pair_shift_ids_host: np.ndarray | None = None
    slabs: tuple[_PWSlabPlan, ...] | None = None
    csr_chunks: tuple[_PWCSRChunkPlan, ...] | None = None
    sym_real_mats_dev: tuple[Any, ...] | None = None
    active_slice: tuple[int, int] | None = None
    k_axes_host: tuple[np.ndarray, ...] | None = None
    symbol_host: np.ndarray | None = None


@dataclass(frozen=True)
class _OctantLevelMap:
    """Per-octant child/parent index arrays at a tree level."""

    level: int
    slot_children_dev: tuple[Any | None, ...]
    slot_parents_dev: tuple[Any | None, ...]
    shared_parents_dev: Any | None = None
    shared_parents_slice: tuple[int, int] | None = None
    oct_children_dev: Any | None = None


def _normalize_kernel_eval(
    arr: np.ndarray, n_out: int, n_in: int, tail_shape: tuple[int, ...]
) -> np.ndarray:
    """Normalize kernel output to shape ``(n_out, n_in, *tail_shape)``."""
    arr = np.asarray(arr)
    if arr.shape == (n_out, n_in, *tail_shape):
        return np.ascontiguousarray(arr)
    if n_out == 1 and n_in == 1 and arr.shape == tail_shape:
        return np.ascontiguousarray(arr.reshape(1, 1, *tail_shape))
    if arr.shape == (*tail_shape, n_out, n_in):
        return np.ascontiguousarray(np.moveaxis(arr, (-2, -1), (0, 1)))
    raise ValueError(f"kernel shape {arr.shape} != {(n_out, n_in, *tail_shape)}")


def _resolve_plan_sigma(
    plan: DMKPlanSpec, level: int, box_extent: float | None = None
) -> float:
    """Extract splitting scale :math:`\\sigma_\\ell` for *level* from *plan*."""
    _ = box_extent
    if level == 0:
        return float(plan.root_level.sigma_fine)
    if level - 1 < len(plan.diff_levels):
        return float(plan.diff_levels[level - 1].sigma_fine)
    return float(plan.root_level.sigma_fine) * (0.5**level)


def _resolve_plan_pw_grid(
    plan: DMKPlanSpec, dim: int, level: int, box_extent: float, *, is_root: bool
) -> tuple[np.ndarray, np.ndarray, float]:
    """Return ``(k_1d, w_1d, window_radius)`` for a root or difference level."""
    lvl = plan.root_level if is_root else plan.diff_levels[level]
    ref_ext = float(plan.root_extent if is_root else lvl.box_extent)
    if not math.isclose(ref_ext, float(box_extent), rel_tol=1e-9, abs_tol=1e-12):
        raise ValueError(
            f"DMK plan root_extent ({ref_ext!r}) != "
            f"tree root_extent ({float(box_extent)!r})"
        )
    w_1d = np.asarray(lvl.w_1d, dtype=np.float64) / (2.0 * math.pi)
    r_win = math.sqrt(dim) * float(box_extent) if is_root else 0.0
    return np.asarray(lvl.k_1d, dtype=np.float64), w_1d, r_win


def _default_workspace_bytes(queue: cl.CommandQueue | None) -> int:
    """Choose a portable device-scaled default DMK workspace budget (bytes)."""
    dev = getattr(queue, "device", None)
    if dev is None:
        return 256 << 20
    cl, _ = _require_pyopencl()
    gmem = int(getattr(dev, "global_mem_size", 0))
    max_a = int(getattr(dev, "max_mem_alloc_size", 0))
    if bool(dev.type & cl.device_type.GPU):
        tgt = max(256 << 20, min(gmem // 6, 8 << 30)) if gmem > 0 else (256 << 20)
        return max(1 << 20, int(min(max_a // 2, tgt) if max_a > 0 else tgt))
    tgt = max(512 << 20, min(gmem // 16, 4 << 30)) if gmem > 0 else (512 << 20)
    return max(1 << 20, int(min(max_a // 4, tgt) if max_a > 0 else tgt))


def _build_leaf_gather_indices(
    tree_sources: np.ndarray,
    leaf_boxes: np.ndarray,
    box_centers: np.ndarray,
    box_levels: np.ndarray,
    box_source_starts: np.ndarray,
    box_source_counts: np.ndarray,
    root_extent: float,
    q_nodes_1d: np.ndarray,
    *,
    order: str = "C",
    check_unique: bool = False,
) -> np.ndarray:
    """Build ``(n_leaves, n_q)`` int64 gather indices in tensor order."""
    dim, q_ord = int(tree_sources.shape[0]), int(q_nodes_1d.size)
    n_leaves, n_q = int(leaf_boxes.size), q_ord**dim
    if n_leaves == 0:
        return np.empty((0, n_q), dtype=np.int64)
    counts = box_source_counts[leaf_boxes]
    bad = np.flatnonzero(counts != n_q)
    if bad.size > 0:
        raise ValueError(
            f"leaf box {int(leaf_boxes[bad[0]])} has {int(counts[bad[0]])} pts"
        )
    gather_idx = np.empty((n_leaves, n_q), dtype=np.int64)
    strides = np.array(
        [
            q_ord**ax if order == "F" else q_ord ** (dim - 1 - ax)
            for ax in range(dim)
        ],
        dtype=np.int64,
    )
    begs = box_source_starts[leaf_boxes].astype(np.int64, copy=False)
    leaf_ext = root_extent * np.exp2(-box_levels[leaf_boxes].astype(np.float64))
    q_rng = np.arange(n_q, dtype=np.int64)[None, :]
    chunk = max(1, min(n_leaves, (64 << 20) // max(1, n_q * q_ord * 8)))

    for c0 in range(0, n_leaves, chunk):
        c1 = min(n_leaves, c0 + chunk)
        nc, sub = c1 - c0, leaf_boxes[c0:c1]
        raw_i = begs[c0:c1, None] + q_rng
        inv_h = (2.0 / leaf_ext[c0:c1])[:, None]
        ctrs = box_centers[:, sub]
        loc_f = np.zeros((nc, n_q), dtype=np.int64)
        for ax in range(dim):
            ref = (tree_sources[ax, raw_i] - ctrs[ax, :, None]) * inv_h
            diffs = np.abs(ref[:, :, None] - q_nodes_1d[None, None, :])
            idx_ax = np.argmin(diffs, axis=2)
            best = np.take_along_axis(diffs, idx_ax[:, :, None], 2)
            if float(np.max(best)) > 1e-6:
                raise ValueError(
                    f"leaf points do not lie on {q_ord}-pt tensor GL grid"
                )
            loc_f += idx_ax * strides[ax]
        if check_unique:
            seen = np.zeros((nc, n_q), dtype=bool)
            seen[np.arange(nc, dtype=np.int64)[:, None], loc_f] = True
            if not bool(np.all(seen)):
                raise ValueError("leaf contains duplicate or missing nodes")
        ord_c = np.empty((nc, n_q), dtype=np.int64)
        ord_c[np.arange(nc, dtype=np.int64)[:, None], loc_f] = raw_i
        gather_idx[c0:c1] = ord_c
    return np.ascontiguousarray(gather_idx, dtype=np.int64)


def _try_build_leaf_gather_indices_device(
    queue: cl.CommandQueue | None,
    tree: Any,
    leaf_boxes: np.ndarray,
    box_centers: np.ndarray,
    box_levels: np.ndarray,
    box_source_starts: np.ndarray,
    box_source_counts: np.ndarray,
    root_extent: float,
    q_nodes_1d: np.ndarray,
    *,
    n_pts: int,
    idx_dtype: np.dtype,
    transform: str = "auto",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
    """Fast gather-index builder for uniform intra-leaf ordering."""
    _ = idx_dtype
    if queue is None:
        return None
    _, cla = _require_pyopencl()
    dim, q_ord = int(box_centers.shape[0]), int(q_nodes_1d.size)
    n_leaves, n_q = int(leaf_boxes.size), q_ord**dim
    if (
        n_leaves == 0 or n_leaves * n_q != int(n_pts) or len(tree.sources) != dim
        or not all(
            isinstance(c, cla.Array) and c.flags.c_contiguous for c in tree.sources
        )
        or np.any(box_source_counts[leaf_boxes] != n_q)
    ):
        return None
    begs = box_source_starts[leaf_boxes].astype(np.int64, copy=False)
    if np.any((begs < 0) | ((begs % n_q) != 0)):
        return None
    leaf_blks = (begs // n_q).astype(np.int64, copy=False)
    if int(leaf_blks.max()) >= n_leaves:
        return None
    seen_blk = np.zeros(n_leaves, dtype=bool)
    seen_blk[leaf_blks] = True
    if not bool(np.all(seen_blk)):
        return None

    small = n_leaves < _SMALL_TREE_LEAF_THRESHOLD
    src_h = (
        [
            np.asarray(tree.sources[a].with_queue(queue).get(queue), np.float64)
            for a in range(dim)
        ]
        if small else None
    )
    bid0, beg0 = int(leaf_boxes[0]), int(begs[0])
    inv_h0 = 2.0 / (float(root_extent) * (0.5 ** int(box_levels[bid0])))
    strides = np.array([q_ord ** (dim - 1 - ax) for ax in range(dim)], np.int64)
    loc_f0, idx_ax0 = np.zeros(n_q, dtype=np.int64), []
    for ax in range(dim):
        p0 = (
            src_h[ax][beg0 : beg0 + n_q]
            if src_h is not None
            else np.asarray(
                tree.sources[ax].with_queue(queue)[beg0 : beg0 + n_q].get(queue),
                np.float64,
            )
        )
        ref0 = (p0 - float(box_centers[ax, bid0])) * inv_h0
        diffs = np.abs(ref0[:, None] - q_nodes_1d[None, :])
        iax = np.argmin(diffs, axis=1)
        if float(np.max(diffs[np.arange(n_q), iax])) > 1e-6:
            return None
        loc_f0 += iax * strides[ax]
        idx_ax0.append(iax)

    seen_q = np.zeros(n_q, dtype=bool)
    seen_q[loc_f0] = True
    if not bool(np.all(seen_q)):
        return None
    perm0 = np.empty(n_q, dtype=np.int64)
    perm0[loc_f0] = np.arange(n_q, dtype=np.int64)
    ref_nd = np.stack([q_nodes_1d[idx_ax0[a][perm0]] for a in range(dim)], axis=0)
    inv_hl = 2.0 / (
        root_extent * np.exp2(-box_levels[leaf_boxes].astype(np.float64))
    )
    if src_h is not None:
        for ax in range(dim):
            pts_a = src_h[ax].reshape(n_leaves, n_q)[leaf_blks][:, perm0]
            err = (pts_a - box_centers[ax, leaf_boxes][:, None]) * inv_hl[:, None]
            if float(np.max(np.abs(err - ref_nd[ax][None, :]))) > 1e-6:
                return None
    else:
        inv_d = cla.to_device(queue, np.ascontiguousarray(inv_hl, dtype=np.float64))
        blk_d = cla.to_device(queue, np.ascontiguousarray(leaf_blks, dtype=np.int32))
        prm_d = cla.to_device(queue, np.ascontiguousarray(perm0, dtype=np.int32))
        for ax in range(dim):
            c_arr = np.ascontiguousarray(box_centers[ax, leaf_boxes], np.float64)
            c_d = cla.to_device(queue, c_arr)
            r_d = cla.to_device(queue, np.ascontiguousarray(ref_nd[ax]))
            bad_d, evt = dmk_verify_uniform_leaf_axis(
                queue, tree.sources[ax].with_queue(queue).reshape(n_leaves, n_q),
                blk_d, prm_d, c_d, inv_d, r_d, tol=1e-6, transform=transform,
            )
            evt.wait()
            if bool(np.any(bad_d.get(queue=queue) != 0)):
                return None
    return perm0, loc_f0, leaf_blks.astype(np.int32, copy=False), begs


def _find_colleagues_at_level(
    level_boxes: np.ndarray,
    box_centers: np.ndarray,
    is_leaf: np.ndarray,
    box_extent: float,
    *,
    periodic: bool = False,
    root_extent: float | None = None,
    root_origin: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build symmetric Rule-B colleague CSR for *level_boxes*."""
    dim, n_lev = int(box_centers.shape[0]), int(level_boxes.size)
    empty = (
        np.empty(0, dtype=np.int32), np.zeros(1, dtype=np.int32),
        np.empty(0, dtype=np.int32), np.empty((0, dim), dtype=np.int32),
    )
    if n_lev == 0 or bool(np.all(is_leaf[level_boxes])):
        return empty
    lev_leaf, ctrs = is_leaf[level_boxes], box_centers[:, level_boxes].T
    if periodic:
        r_ext = float(root_extent) if root_extent is not None else float(box_extent)
        r_org = (
            np.asarray(root_origin, dtype=np.float64)
            if root_origin is not None
            else (box_centers[:, 0] - 0.5 * r_ext)
        )
        n_per = max(1, round(r_ext / box_extent))
        g_idx = np.rint((ctrs - (r_org + 0.5 * box_extent)[None, :]) / box_extent)
        g_idx = g_idx.astype(np.int64) % n_per
        spans = np.full(dim, n_per, dtype=np.int64)
    else:
        n_per = 0
        g_idx = np.rint(
            (ctrs - np.min(ctrs, axis=0)[None, :]) / box_extent
        ).astype(np.int64)
        spans = np.max(g_idx, axis=0) + 3
    strides = np.array(
        [int(math.prod(spans[a + 1 :])) for a in range(dim)], np.int64
    )
    keys = (g_idx if periodic else (g_idx + 1)) @ strides
    s_ord = np.argsort(keys)
    s_keys, pos_all = keys[s_ord], np.arange(n_lev, dtype=np.int32)
    tol = 1.01 * box_extent
    t_parts, s_parts, sid_parts = [], [], []
    offs = (
        np.array(np.meshgrid(*([(-1, 0, 1)] * dim), indexing="ij"), np.int64)
        .reshape(dim, -1)
        .T
    )
    for off in offs:
        q_k = (
            ((g_idx - off[None, :]) % n_per) @ strides
            if periodic else (keys - int(off @ strides))
        )
        idx = np.searchsorted(s_keys, q_k)
        safe = np.where(idx < n_lev, idx, 0)
        hit = (idx < n_lev) & (s_keys[safe] == q_k)
        if not bool(np.any(hit)):
            continue
        pt, ps = pos_all[hit], s_ord[safe[hit]].astype(np.int32, copy=False)
        keep = ~(lev_leaf[pt] & lev_leaf[ps])
        pt, ps = pt[keep], ps[keep]
        if not periodic and pt.size:
            geo = np.max(np.abs(ctrs[pt] - ctrs[ps]), axis=1) <= tol
            pt, ps = pt[geo], ps[geo]
        if pt.size:
            t_parts.append(pt)
            s_parts.append(ps)
            sid_parts.append(
                np.broadcast_to((off + 1).astype(np.int32), (pt.size, dim))
            )
    if not t_parts:
        return empty
    t_a, s_a = np.concatenate(t_parts), np.concatenate(s_parts)
    sid_a = np.concatenate(sid_parts)
    act_p = np.unique(np.concatenate([t_a, s_a]))
    n_act = int(act_p.size)
    p2a = np.full(n_lev, -1, dtype=np.int32)
    p2a[act_p] = np.arange(n_act, dtype=np.int32)
    t_act = p2a[t_a]
    ord_i = np.argsort(t_act, kind="stable")
    csr_s = np.zeros(n_act + 1, dtype=np.int32)
    cnts = np.bincount(t_act[ord_i], minlength=n_act).astype(np.int32)
    np.cumsum(cnts, out=csr_s[1:])
    return (
        np.ascontiguousarray(level_boxes[act_p], dtype=np.int32),
        csr_s,
        np.ascontiguousarray(p2a[s_a][ord_i], dtype=np.int32),
        np.ascontiguousarray(sid_a[ord_i], dtype=np.int32),
    )


def _build_cartesian_neighbors(
    spans: tuple[int, ...], *, periodic: bool = False
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Build per-axis ``(nbr_minus, nbr_plus)`` arrays for a Cartesian grid."""
    dim = len(spans)
    idx = np.arange(int(math.prod(spans)), dtype=np.int32)
    strides = [int(math.prod(spans[a + 1 :])) for a in range(dim)]
    nm, np_ = [], []
    for ax in range(dim):
        st, sp = strides[ax], spans[ax]
        c = (idx // st) % sp
        m_a = (
            idx + (((c - 1) % sp) - c) * st
            if periodic else np.where(c > 0, idx - st, -1)
        )
        p_a = (
            idx + (((c + 1) % sp) - c) * st
            if periodic else np.where(c + 1 < sp, idx + st, -1)
        )
        nm.append(np.ascontiguousarray(m_a, dtype=np.int32))
        np_.append(np.ascontiguousarray(p_a, dtype=np.int32))
    return nm, np_


def _try_build_directional_neighbors(
    active_boxes: np.ndarray,
    box_centers: np.ndarray,
    is_leaf: np.ndarray,
    box_extent: float,
    *,
    periodic: bool = False,
    root_extent: float | None = None,
) -> tuple[np.ndarray, tuple[int, ...], list[np.ndarray], list[np.ndarray]] | None:
    """Build Cartesian grid metadata if *active_boxes* form a complete lattice."""
    n_act = int(active_boxes.size)
    if n_act < (1 if periodic else 2) or np.any(is_leaf[active_boxes]):
        return None
    dim, ctrs = int(box_centers.shape[0]), box_centers[:, active_boxes].T
    org = np.min(ctrs, axis=0)
    coords = np.rint((ctrs - org[None, :]) / box_extent).astype(np.int64)
    if np.max(np.abs((ctrs - org[None, :]) - coords * box_extent)) > (
        1e-4 * box_extent
    ):
        return None
    spans = tuple(int(s) for s in (np.max(coords, axis=0) + 1))
    if int(math.prod(spans)) != n_act:
        return None
    if periodic and root_extent is not None:
        exp_n = max(1, round(float(root_extent) / box_extent))
        if spans != (exp_n,) * dim:
            return None
    strides = np.array(
        [int(math.prod(spans[a + 1 :])) for a in range(dim)], np.int64
    )
    f_keys = coords @ strides
    if np.unique(f_keys).size != n_act:
        return None
    nm, np_ = _build_cartesian_neighbors(spans, periodic=periodic)
    ordered = np.ascontiguousarray(
        active_boxes[np.argsort(f_keys, kind="stable")], np.int32
    )
    return ordered, spans, nm, np_


def _try_hermitian_halfspace_axis(
    k_1d: np.ndarray,
    w_1d: np.ndarray,
    *,
    is_complex: bool,
    dim: int,
    n_out: int,
    n_in: int,
    eval_probe: Callable[[tuple[np.ndarray, ...]], np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(k_last, w_last)`` sliced to the Hermitian half-space when exact."""
    n_pw = int(k_1d.size)
    if is_complex or n_pw < 3 or not (
        np.allclose(k_1d, -k_1d[::-1], atol=1e-12, rtol=1e-12)
        and np.allclose(w_1d, w_1d[::-1], atol=1e-12, rtol=1e-12)
    ):
        return k_1d, w_1d
    ks = float(k_1d[-1]) if float(k_1d[-1]) > 0.0 else 1.0
    pv = np.array(
        [[(0.25 + 0.17 * a + 0.21 * j) * ks for j in range(3)] for a in range(dim)]
    )
    sp = _normalize_kernel_eval(eval_probe(tuple(pv)), n_out, n_in, (3,))
    sn = _normalize_kernel_eval(eval_probe(tuple(-pv)), n_out, n_in, (3,))
    sp_max = max(float(np.max(np.abs(sp))), 1.0)
    imag_bad = (
        np.iscomplexobj(sp) and float(np.max(np.abs(np.imag(sp)))) > 1e-12 * sp_max
    )
    if imag_bad or not np.allclose(sp, sn, atol=1e-12, rtol=1e-11):
        return k_1d, w_1d
    mid = n_pw // 2
    if n_pw % 2 == 1 and abs(float(k_1d[mid])) <= 1e-14 * max(ks, 1.0):
        w_h = np.ascontiguousarray(w_1d[mid:], dtype=np.float64).copy()
        w_h[1:] *= 2.0
        return np.ascontiguousarray(k_1d[mid:], dtype=np.float64), w_h
    if n_pw % 2 == 0 and float(k_1d[mid]) > 0.0:
        return (
            np.ascontiguousarray(k_1d[mid:], np.float64),
            np.ascontiguousarray(2.0 * w_1d[mid:], np.float64),
        )
    return k_1d, w_1d


def _build_list1_leaf_pairs(
    leaf_boxes: np.ndarray,
    box_centers: np.ndarray,
    box_levels: np.ndarray,
    root_extent: float,
    trav: Any | None,
    queue: cl.CommandQueue | None = None,
    *,
    periodic: bool = False,
) -> list[tuple[int, int]]:
    """Return all List 1 leaf pairs ``(leaf_pos_t, leaf_pos_s)``."""
    n_leaves = int(leaf_boxes.size)
    b2l = np.full(int(box_levels.size), -1, dtype=np.int32)
    b2l[leaf_boxes] = np.arange(n_leaves, dtype=np.int32)
    if trav is not None and not periodic:
        tb = to_host(queue, trav.target_boxes).astype(np.int32)
        st = to_host(queue, trav.neighbor_source_boxes_starts).astype(np.int64)
        ls = to_host(queue, trav.neighbor_source_boxes_lists).astype(np.int32)
        return [
            (int(b2l[t]), int(b2l[s]))
            for i, t in enumerate(tb.tolist()) if b2l[t] >= 0
            for s in ls[int(st[i]) : int(st[i + 1])].tolist() if b2l[s] >= 0
        ]
    if n_leaves == 0:
        return []
    ctrs = box_centers[:, leaf_boxes].T
    l_levs = box_levels[leaf_boxes].astype(np.int32)
    dim = int(ctrs.shape[1])
    exts = root_extent * np.exp2(-l_levs.astype(np.float64))
    r_org = box_centers[:, 0] - 0.5 * root_extent
    g_by_l: dict[int, dict[tuple[int, ...], int]] = {}
    l_by_l: dict[int, list[int]] = {}
    coords: list[tuple[int, ...]] = []
    for lt in range(n_leaves):
        lv = int(l_levs[lt])
        co = tuple(
            math.floor((ctrs[lt, a] - r_org[a]) / float(exts[lt]))
            for a in range(dim)
        )
        coords.append(co)
        g_by_l.setdefault(lv, {})[co] = lt
        l_by_l.setdefault(lv, []).append(lt)

    s_off = list(itertools.product((-1, 0, 1), repeat=dim))
    f_off = list(itertools.product((-1, 0, 1, 2), repeat=dim))
    pairs: list[tuple[int, int]] = []
    for lt in range(n_leaves):
        lev_t, ext_t = int(l_levs[lt]), float(exts[lt])
        c_t, ct = ctrs[lt], coords[lt]
        for lev_s in sorted(g_by_l):
            gs, n_per = g_by_l[lev_s], 1 << lev_s
            ext_s = float(root_extent * (0.5**lev_s))
            thresh = 0.5 * (ext_t + ext_s) + 1e-10 * min(ext_t, ext_s)
            if lev_s == lev_t:
                base, offs = ct, s_off
            elif lev_s == lev_t - 1:
                base, offs = tuple(ct[a] >> 1 for a in range(dim)), s_off
            elif lev_s == lev_t + 1:
                base, offs = tuple(ct[a] << 1 for a in range(dim)), f_off
            else:
                base, offs = None, None
            if base is not None and offs is not None:
                raw_c = (
                    tuple(
                        (base[a] + o[a]) % n_per if periodic else base[a] + o[a]
                        for a in range(dim)
                    )
                    for o in offs
                )
                uniq = dict.fromkeys(raw_c) if periodic else raw_c
                cands = (gs.get(c) for c in uniq)
            else:
                cands = iter(l_by_l[lev_s])
            for ls_i in cands:
                if ls_i is None:
                    continue
                diff = ctrs[ls_i] - c_t
                if periodic:
                    diff = diff - root_extent * np.rint(diff / root_extent)
                if float(np.max(np.abs(diff))) <= thresh:
                    pairs.append((lt, ls_i))
    return pairs


def _dedup_shared_parent_devs(
    pa_hosts: list[np.ndarray | None], pa_devs: list[Any | None]
) -> Any | None:
    """Return shared parent-slot array if all active octants match."""
    active = [(i, a) for i, a in enumerate(pa_hosts) if a is not None]
    if len(active) < 2 or not all(
        np.array_equal(active[0][1], a) for _, a in active[1:]
    ):
        return None
    shared = pa_devs[active[0][0]]
    for idx, _ in active[1:]:
        pa_devs[idx] = shared
    return shared
