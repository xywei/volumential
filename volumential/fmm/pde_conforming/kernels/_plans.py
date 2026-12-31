# SPDX-License-Identifier: MIT
"""Portable GPU/CPU packing, plans, and heuristic selection for PDE List 1."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np
from loopty import Rows

from volumential._runtime.device import collect_events
from volumential._runtime.schedule import iter_csr_degree_buckets, next_pow2_at_least


if TYPE_CHECKING:
    import pyopencl as cl
    import pyopencl.array

_STREAM_GEMM_L2_THRESHOLD_BYTES: int = 16 * 1024 * 1024
_OUTER_ACC_BUDGET_BYTES: int = 64
_MAX_I32: int = (1 << 31) - 1


def _compact_index_array(arr: np.ndarray) -> np.ndarray:
    """Return contiguous ``int32`` when entries fit in 32-bit, else ``int64``."""
    if (
        isinstance(arr, np.ndarray)
        and arr.dtype == np.int32
        and arr.flags.c_contiguous
    ):
        return arr
    a64 = np.asarray(arr, dtype=np.int64)
    fits = a64.size == 0 or (
        int(a64.max()) <= _MAX_I32 and int(a64.min()) >= -(_MAX_I32 + 1)
    )
    return np.ascontiguousarray(a64, dtype=np.int32 if fits else np.int64)


def _up(queue: Any, arr: Any, dtype: Any = None) -> Any:
    """Upload a contiguous copy of *arr* (optionally cast to *dtype*) to *queue*."""
    _, cla = _require_pyopencl()
    buf = (
        np.ascontiguousarray(arr)
        if dtype is None else np.ascontiguousarray(arr, dtype=dtype)
    )
    return cla.to_device(queue, buf)


@dataclass(frozen=True)
class PDEList1GPUBucket:
    """One dense degree bucket of target boxes for local GPU List 1."""

    tbox_idx_dev: pyopencl.array.Array
    pair_sbox_dev: pyopencl.array.Array
    pair_case_idx_dev: pyopencl.array.Array
    pair_scale_dev: pyopencl.array.Array


@dataclass(frozen=True)
class PDEList1CPUTileBucket(PDEList1GPUBucket):
    """One shared-stencil tile bucket for box-tiled List 1."""


@dataclass(frozen=True)
class PDEList1GPUPlan:
    """Cached degree-bucketed GPU List 1 plan."""

    buckets: tuple[PDEList1GPUBucket, ...]
    has_empty_boxes: bool


@dataclass(frozen=True)
class PDEList1CPUPlan:
    """Cached shared-stencil box-tiled plan for List 1."""

    tile_b: int
    buckets: tuple[PDEList1CPUTileBucket, ...]
    has_empty_boxes: bool
    rem_tbox_idx_dev: pyopencl.array.Array | None
    rem_csr_starts_dev: pyopencl.array.Array | None
    rem_pair_sbox_dev: pyopencl.array.Array | None
    rem_pair_case_idx_dev: pyopencl.array.Array | None
    rem_pair_scale_dev: pyopencl.array.Array | None


@dataclass(frozen=True)
class PDEList1StreamStep:
    """One conflict-free case round for double-buffered streamed List 1."""

    case_id: int
    n_pairs: int
    tbox_idx_dev: pyopencl.array.Array
    sbox_idx_dev: pyopencl.array.Array
    scale_dev: pyopencl.array.Array
    tiled_tbox_idx_dev: pyopencl.array.Array | None
    tiled_sbox_idx_dev: pyopencl.array.Array | None
    tiled_scale_dev: pyopencl.array.Array | None


@dataclass(frozen=True)
class PDEList1StreamPlan:
    """Case-grouped conflict-free streaming List 1 plan."""

    n_tboxes: int
    tile_b: int
    pad_rows: int
    steps: tuple[PDEList1StreamStep, ...]
    _tbox_buf: pyopencl.array.Array | None = None
    _sbox_buf: pyopencl.array.Array | None = None
    _scale_buf: pyopencl.array.Array | None = None


@dataclass(frozen=True)
class PDEList1SVDFactors:
    """Low-rank SVD factors ``T_case ≈ U_c @ V_c`` for compressed List 1 cases."""

    ranks: dict[int, int]
    factors_host: dict[int, tuple[np.ndarray, np.ndarray]] | None = None
    factors_dev: dict[
        int, tuple[pyopencl.array.Array, pyopencl.array.Array]
    ] | None = None
    dense_case_ids: frozenset[int] = frozenset()
    n_src: int = 0
    n_tgt: int = 0
    total_dense_bytes: int = 0
    total_effective_bytes: int = 0


@dataclass(frozen=True)
class PDEList1OrbitCSRGroup:
    """One target-transform CSR group for low-launch ``pde_orbit_list1_csr``."""

    tgt_transform_id: int
    perm_idx: int
    n_pairs: int
    csr_starts_dev: pyopencl.array.Array
    pair_sbox_dev: pyopencl.array.Array
    pair_oid_dev: pyopencl.array.Array
    pair_bcode_dev: pyopencl.array.Array
    pair_scale_dev: pyopencl.array.Array
    pair_sbox_rows: Any
    pair_oid_rows: Any
    pair_bcode_rows: Any
    pair_scale_rows: Any


@dataclass(frozen=True)
class PDEList1OrbitStep:
    """One conflict-free case round bound to a canonical orbit and :math:`B_d`."""

    case_id: int
    orbit_id: int
    b_code: int
    perm_idx: int
    tgt_transform_id: int
    n_pairs: int
    tbox_idx_dev: pyopencl.array.Array
    sbox_idx_dev: pyopencl.array.Array
    scale_dev: pyopencl.array.Array
    tiled_tbox_idx_dev: pyopencl.array.Array | None
    tiled_sbox_idx_dev: pyopencl.array.Array | None
    tiled_scale_dev: pyopencl.array.Array | None


@dataclass(frozen=True)
class PDEList1OrbitPlan:
    """Orbit-grouped conflict-free List 1 execution plan ordered for L2 residency."""

    n_tboxes: int
    tile_b: int
    pad_rows: int
    steps_by_tgt_tf: tuple[tuple[int, tuple[PDEList1OrbitStep, ...]], ...]
    csr_groups: tuple[PDEList1OrbitCSRGroup, ...] = ()
    box_range_dev: pyopencl.array.Array | None = None
    _stream_plan: PDEList1StreamPlan | None = None
    _reshaped_cache: dict[
        tuple[int, int],
        tuple[pyopencl.array.Array, pyopencl.array.Array, pyopencl.array.Array],
    ] = field(default_factory=dict, repr=False, compare=False)


def _dev_max_wg_l0(queue: cl.CommandQueue) -> int:
    """Return max local work-group size along axis 0 for *queue*."""
    dev = queue.device
    max_wg = int(getattr(dev, "max_work_group_size", 64))
    wi = getattr(dev, "max_work_item_sizes", None)
    return min(max_wg, int(wi[0])) if wi else max_wg


def _require_pyopencl() -> tuple[Any, Any]:
    """Lazily import ``pyopencl`` and ``pyopencl.array`` for OpenCL paths."""
    try:
        import pyopencl as cl_mod
        import pyopencl.array as cla_mod
    except ImportError as exc:
        raise ImportError(
            "Install volumential[gpu] for OpenCL support "
            "(optional dependency 'pyopencl' is not installed)."
        ) from exc
    return cl_mod, cla_mod


def _is_wg_error(exc: cl.LogicError) -> bool:
    """Return ``True`` if *exc* is an OpenCL work-group/work-item size error."""
    cl, _ = _require_pyopencl()
    return exc.code in (
        cl.status_code.INVALID_WORK_GROUP_SIZE,
        cl.status_code.INVALID_WORK_ITEM_SIZE,
    )


def _noop_marker(
    queue: cl.CommandQueue, target_dev: pyopencl.array.Array,
    wait_for: Sequence[cl.Event] | None, *arrays: Any,
) -> cl.Event:
    """Enqueue an OpenCL marker preserving event dependencies for empty launches."""
    cl, _ = _require_pyopencl()
    deps = collect_events(wait_for, *arrays, target_dev)
    evt = cl.enqueue_marker(queue, wait_for=deps or None)
    target_dev.add_event(evt)
    return evt


def _choose_svd_tile_b(
    queue: cl.CommandQueue, transform_kind: str, plan_tile_b: int,
    dtype: np.dtype[Any], *, use_tiled: bool,
) -> int:
    """Choose a zero-spill register tile width dividing *plan_tile_b*."""
    tb = int(plan_tile_b)
    if not use_tiled or tb <= 1:
        return 1
    if transform_kind == "cpu":
        cands: tuple[int, ...] = (4, 2, 1)
    else:
        dt = np.dtype(dtype)
        max_wg = int(getattr(queue.device, "max_work_group_size", 64))
        cands = (
            (16, 12, 8, 4, 2, 1) if dt == np.dtype(np.float32)
            else ((8, 4, 2, 1) if (dt == np.dtype(np.float64) or (
                dt == np.dtype(np.complex64) and max_wg >= 512
            )) else (4, 2, 1))
        )
    return next((c for c in cands if tb % c == 0), 1)


def _choose_gpu_gemm_list1_params(
    queue: cl.CommandQueue, n_src: int, n_tgt: int, dtype: np.dtype[Any], *,
    allow_small_gpu: bool = False,
) -> tuple[int, int, int, int, int] | None:
    """Return ``(reg_m, wg_m, reg_n, wg_n, bk)`` for 2D ``__local`` case-GEMM."""
    cl, _ = _require_pyopencl()
    dev = queue.device
    is_gpu = bool(int(getattr(dev, "type", 0)) & int(cl.device_type.GPU))
    max_wg = int(getattr(dev, "max_work_group_size", 64))
    wi = getattr(dev, "max_work_item_sizes", None)
    max_l0 = int(wi[0]) if wi and len(wi) >= 1 else max_wg
    max_l1 = int(wi[1]) if wi and len(wi) >= 2 else max_wg
    local_mem = int(getattr(dev, "local_mem_size", 0))
    if not allow_small_gpu and (
        not is_gpu or max_wg < 512 or int(n_tgt) < 128 or int(n_src) < 64
    ):
        return None
    dt = np.dtype(dtype)
    cands = (
        [(2, 8, 2, 8, 8)] if not is_gpu
        else ([(2, 16, 2, 16, 8)] if dt.kind == "c"
              else ([(4, 16, 4, 16, 16), (2, 16, 2, 16, 16)] if max_wg >= 512
                    else [(2, 16, 2, 16, 16)]))
    )
    for rm, wm, rn, wn, bk in cands:
        loc_b = (rm * wm * (bk + 1) + bk * (rn * wn + 1)) * int(dt.itemsize)
        if (
            max_wg >= wm * wn and max_l0 >= wm and max_l1 >= wn
            and int(n_tgt) >= rn * wn and local_mem >= loc_b * 2
        ):
            return (rm, wm, rn, wn, bk)
    return None


def _should_use_streamed_gemm(
    n_src_val: int, n_tgt_val: int, dtype: np.dtype[Any], *,
    force_gemm: bool = False,
    gemm_threshold_bytes: int = _STREAM_GEMM_L2_THRESHOLD_BYTES,
) -> bool:
    """Return ``True`` when dense streamed/hybrid cases should use 2D GEMM."""
    return bool(force_gemm) or (
        int(n_src_val) * int(n_tgt_val) * int(np.dtype(dtype).itemsize)
        > int(gemm_threshold_bytes)
    )


def _choose_gpu_stream_tile_b(
    queue: cl.CommandQueue, n_tgt: int, dtype: np.dtype[Any], *,
    n_src: int | None = None, force_gemm: bool = False,
    gemm_threshold_bytes: int = _STREAM_GEMM_L2_THRESHOLD_BYTES,
) -> int:
    """Choose box tile width ``tile_b`` for GPU case-grouped List 1."""
    if n_src is not None and _should_use_streamed_gemm(
        n_src, n_tgt, dtype, force_gemm=force_gemm,
        gemm_threshold_bytes=gemm_threshold_bytes,
    ):
        gp = _choose_gpu_gemm_list1_params(
            queue, n_src, n_tgt, dtype, allow_small_gpu=bool(force_gemm)
        )
        if gp is not None:
            return int(gp[0] * gp[1])
    dt, nt = np.dtype(dtype), int(n_tgt)
    max_wg = int(getattr(queue.device, "max_work_group_size", 64))
    if dt == np.dtype(np.float32) and nt >= 128:
        return 16
    if max_wg >= 512 and nt >= 128:
        return (
            8 if dt == np.dtype(np.complex128)
            else (12 if dt == np.dtype(np.complex64) else 16)
        )
    if dt == np.dtype(np.complex64) and nt >= 128:
        return 8
    return 4 if dt.kind == "c" else 8


def _choose_local_list1_params(
    queue: cl.CommandQueue, n_src: int, n_tgt: int, itemsize: int
) -> tuple[int, int, int] | None:
    """Choose portable ``(n_src_cap, n_tgt_cap, wg_size)`` for device limits."""
    if int(n_src) > 144 or int(n_tgt) > 64:
        return None
    max_wg, local_mem = _dev_max_wg_l0(queue), int(queue.device.local_mem_size)
    if max_wg < 1 or local_mem < 1:
        return None
    wg = max(min(32, 1 << (max_wg.bit_length() - 1)), 1)
    mc = max(32, 2 * wg)
    sc, tc = next_pow2_at_least(n_src, mc), next_pow2_at_least(n_tgt, mc)
    return (sc, tc, wg) if (sc + tc) * int(itemsize) <= local_mem // 2 else None


def _choose_gpu_outer_product_params(
    queue: cl.CommandQueue, plan_tile_b: int, n_col: int, dtype: np.dtype[Any],
    *, mode: str,
) -> tuple[int, int, int] | None:
    """Choose ``(sub_b, tile_h, wg_h)`` for 2D outer-product GPU List 1."""
    tb, nc = int(plan_tile_b), int(n_col)
    max_l0, dt = _dev_max_wg_l0(queue), np.dtype(dtype)
    if tb < 2 or nc < 64 or max_l0 < 32 or dt not in (
        np.dtype(np.float64), np.dtype(np.complex128)
    ):
        return None
    is_c128 = dt == np.dtype(np.complex128)
    wg_h = 64 if (max_l0 >= 512 and nc >= 128 and (nc % 128) * 8 <= nc) else 32
    if mode == "resident":
        if nc < (400 if is_c128 else 128):
            return None
    elif mode == "stream":
        if nc < 256 and not (nc >= 128 and nc % 64 == 0):
            return None
    elif mode in ("svd_proj", "svd_recon"):
        min_req = 256 if is_c128 else 512

        def _ok(wg_c: int) -> bool:
            bn = 2 * wg_c
            rem = nc % bn
            if rem != 0 and rem * 5 > nc:
                return False
            return (
                nc >= 2 * bn if mode == "svd_proj"
                else (nc >= min_req or (nc >= 256 and rem == 0))
            )

        if not _ok(wg_h):
            if wg_h == 64 and _ok(32):
                wg_h = 32
            else:
                return None
    else:
        raise ValueError(f"unknown outer-product mode: {mode!r}")
    sub_b, th = (2, 2) if is_c128 else (4, 2)
    ok = (
        tb % sub_b == 0 and sub_b * th * int(dt.itemsize) <= _OUTER_ACC_BUDGET_BYTES
        and nc >= th * wg_h
    )
    return (sub_b, th, wg_h) if ok else None


def _choose_gpu_tiled_list1_wg(queue: cl.CommandQueue, n_tgt: int) -> int:
    """Choose portable 1D work-group size along ``h`` for tiled GPU List 1."""
    max_wg = _dev_max_wg_l0(queue)
    if max_wg < 1:
        return 1
    max_pow2 = 1 << (max_wg.bit_length() - 1)
    tgt = (
        128 if (max_wg >= 512 and int(n_tgt) >= 128)
        else (64 if int(n_tgt) >= 64 else 32)
    )
    return max(min(tgt, max_pow2), 1)


def pad_2d_host_for_gemm(
    arr: np.ndarray, m_mult: int, n_mult: int, dtype: np.dtype[Any]
) -> np.ndarray:
    """Zero-pad a 2D host matrix to multiples of ``(m_mult, n_mult)``."""
    m, n = int(arr.shape[0]), int(arr.shape[1])
    mp = ((m + m_mult - 1) // m_mult) * m_mult
    np_ = ((n + n_mult - 1) // n_mult) * n_mult
    if mp == m and np_ == n and np.dtype(arr.dtype) == np.dtype(dtype):
        return np.ascontiguousarray(arr)
    out = np.zeros((mp, np_), dtype=dtype)
    out[:m, :n] = arr
    return out


def build_pde_list1_stream_plan(
    queue: cl.CommandQueue, csr_starts_host: np.ndarray,
    pair_sbox_host: np.ndarray, pair_case_idx_host: np.ndarray,
    pair_scale_host: np.ndarray, *, tile_b: int = 1,
) -> PDEList1StreamPlan:
    """Group List 1 CSR pairs by ``case_id`` into conflict-free rounds."""
    _require_pyopencl()
    tb = int(tile_b)
    if tb < 1:
        raise ValueError(f"tile_b must be >= 1, got {tile_b!r}")
    starts = np.asarray(csr_starts_host, dtype=np.int64)
    n_tb, n_p = max(int(starts.size) - 1, 0), (int(starts[-1]) if starts.size else 0)
    if n_tb == 0 or n_p == 0:
        return PDEList1StreamPlan(n_tboxes=n_tb, tile_b=tb, pad_rows=0, steps=())
    pair_tbox = np.repeat(np.arange(n_tb, dtype=np.int32), np.diff(starts))
    sbox_h = np.asarray(pair_sbox_host[:n_p], dtype=np.int32)
    cid_h = np.asarray(pair_case_idx_host[:n_p], dtype=np.int32)
    scale_h = np.asarray(pair_scale_host[:n_p])

    order = np.argsort(cid_h, kind="stable")
    cids_s, tbox_s, sbox_s, scale_s = (
        cid_h[order], pair_tbox[order], sbox_h[order], scale_h[order]
    )
    bounds = np.concatenate(([0], np.flatnonzero(np.diff(cids_s)) + 1, [n_p]))
    raw: list[tuple[int, int, int, np.ndarray, np.ndarray, np.ndarray]] = []
    pad_rows = 0
    for i in range(bounds.size - 1):
        a, b = int(bounds[i]), int(bounds[i + 1])
        cid = int(cids_s[a])
        tb_c, sb_c, sc_c = tbox_s[a:b], sbox_s[a:b], scale_s[a:b]
        if tb_c.size <= 1 or bool(np.all(tb_c[1:] != tb_c[:-1])):
            rounds = [(tb_c, sb_c, sc_c)]
        else:
            rs = np.concatenate(([0], np.flatnonzero(tb_c[1:] != tb_c[:-1]) + 1))
            rl = np.diff(np.concatenate((rs, [tb_c.size])))
            occ = np.arange(tb_c.size, dtype=np.int64) - rs[
                np.repeat(np.arange(rs.size, dtype=np.int64), rl)
            ]
            rounds = [
                (tb_c[occ == r], sb_c[occ == r], sc_c[occ == r])
                for r in range(int(occ.max()) + 1)
            ]
        for tb_r, sb_r, sc_r in rounds:
            n_r = int(tb_r.size)
            n_a = ((n_r + tb - 1) // tb) * tb if tb > 1 else n_r
            n_pad = n_a - n_r
            tb_u, sb_u, sc_u = tb_r, sb_r, sc_r
            if n_pad > 0:
                pad_rows = max(pad_rows, n_pad)
                tb_u = np.concatenate(
                    (tb_r, np.arange(n_tb, n_tb + n_pad, dtype=np.int32))
                )
                sb_u = np.concatenate((sb_r, np.zeros(n_pad, dtype=np.int32)))
                sc_u = np.concatenate((sc_r, np.zeros(n_pad, dtype=scale_h.dtype)))
            raw.append((cid, n_r, n_a, tb_u, sb_u, sc_u))

    tb_buf = _up(queue, np.concatenate([s[3] for s in raw]), np.int32)
    sb_buf = _up(queue, np.concatenate([s[4] for s in raw]), np.int32)
    sc_buf = _up(queue, np.concatenate([s[5] for s in raw]), scale_h.dtype)
    steps, off = [], 0
    for cid, n_r, n_a, _, _, _ in raw:
        sl, n_g = slice(off, off + n_a), n_a // tb
        steps.append(
            PDEList1StreamStep(
                cid, n_r, tb_buf[off : off + n_r], sb_buf[off : off + n_r],
                sc_buf[off : off + n_r],
                tb_buf[sl].reshape(n_g, tb) if tb > 1 else None,
                sb_buf[sl].reshape(n_g, tb) if tb > 1 else None,
                sc_buf[sl].reshape(n_g, tb) if tb > 1 else None,
            )
        )
        off += n_a
    return PDEList1StreamPlan(
        n_tb, tb, pad_rows, tuple(steps), tb_buf, sb_buf, sc_buf
    )


def build_pde_list1_gpu_plan(
    queue: cl.CommandQueue, csr_starts_host: np.ndarray,
    pair_sbox_host: np.ndarray, pair_case_idx_host: np.ndarray,
    pair_scale_host: np.ndarray,
) -> PDEList1GPUPlan:
    """Pack CSR List 1 pairs into vectorized degree buckets on *queue*."""
    starts = np.asarray(csr_starts_host, dtype=np.int64)
    counts = np.diff(starts)
    has_empty = bool(np.any(counts == 0))
    if not np.any(counts > 0):
        return PDEList1GPUPlan(buckets=(), has_empty_boxes=has_empty)
    buckets = tuple(
        PDEList1GPUBucket(
            _up(queue, rows, np.int32),
            _up(queue, sb), _up(queue, cid), _up(queue, sc),
        )
        for rows, (sb, cid, sc) in iter_csr_degree_buckets(
            starts,
            (
                np.asarray(pair_sbox_host, dtype=np.int32),
                np.asarray(pair_case_idx_host, dtype=np.int32),
                np.asarray(pair_scale_host),
            ),
            max_pad_fraction=0.125, min_bucket_boxes=64,
        )
    )
    return PDEList1GPUPlan(buckets=buckets, has_empty_boxes=has_empty)


def build_pde_list1_cpu_plan(
    queue: cl.CommandQueue, csr_starts_host: np.ndarray,
    pair_sbox_host: np.ndarray, pair_case_idx_host: np.ndarray,
    pair_scale_host: np.ndarray, *, tile_b: int = 4,
) -> PDEList1CPUPlan | None:
    """Pack CSR List 1 pairs into shared-stencil ``tile_b``-box buckets."""
    _require_pyopencl()
    tb = int(tile_b)
    if tb < 2:
        raise ValueError(f"tile_b must be >= 2, got {tile_b!r}")
    starts = np.asarray(csr_starts_host, dtype=np.int64)
    counts, total_pairs = np.diff(starts), (int(starts[-1]) if starts.size else 0)
    if total_pairs == 0 or counts.size < tb:
        return None
    has_empty = bool(np.any(counts == 0))
    sbox_h = np.asarray(pair_sbox_host, dtype=np.int32)
    cid_h = np.asarray(pair_case_idx_host, dtype=np.int32)
    scale_h = np.asarray(pair_scale_host)
    buckets: list[PDEList1CPUTileBucket] = []
    rem_rows_list: list[np.ndarray] = []
    tiled_pairs = 0

    for deg_i in map(int, np.unique(counts[counts > 0]).tolist()):
        rows = np.flatnonzero(counts == deg_i)
        if rows.size < tb:
            rem_rows_list.append(rows)
            continue
        g_idx = starts[rows][:, None] + np.arange(deg_i, dtype=np.int64)[None, :]
        cids_2d = cid_h[g_idx]
        if bool(np.all(cids_2d == cids_2d[0:1])):
            groups = [(rows, cids_2d[0])]
        else:
            uniq_c, inv = np.unique(cids_2d, axis=0, return_inverse=True)
            order = np.argsort(inv, kind="stable")
            inv_s, rows_s = inv[order], rows[order]
            gb = np.concatenate(
                ([0], np.flatnonzero(np.diff(inv_s)) + 1, [rows_s.size])
            )
            groups = [
                (rows_s[gb[i] : gb[i + 1]], uniq_c[inv_s[gb[i]]])
                for i in range(gb.size - 1)
            ]
        for grp_rows, case_seq in groups:
            n_g = int(grp_rows.size) // tb
            if n_g == 0:
                rem_rows_list.append(grp_rows)
                continue
            used = grp_rows[: n_g * tb]
            if grp_rows.size > used.size:
                rem_rows_list.append(grp_rows[used.size :])
            gi = starts[used][:, None] + np.arange(deg_i, dtype=np.int64)[None, :]
            sb_t = sbox_h[gi].reshape(n_g, tb, deg_i).transpose(0, 2, 1)
            sc_t = scale_h[gi].reshape(n_g, tb, deg_i).transpose(0, 2, 1)
            buckets.append(
                PDEList1CPUTileBucket(
                    _up(queue, used.reshape(n_g, tb), np.int32),
                    _up(queue, sb_t, np.int32),
                    _up(queue, case_seq, np.int32),
                    _up(queue, sc_t),
                )
            )
            tiled_pairs += n_g * tb * deg_i

    if not buckets or tiled_pairs * 2 < total_pairs:
        return None
    rem_tbox = rem_starts = rem_sbox = rem_cid = rem_scale = None
    if rem_rows_list:
        rem_rows = np.concatenate(rem_rows_list)
        rs_i64 = np.zeros(rem_rows.size + 1, dtype=np.int64)
        np.cumsum(counts[rem_rows].astype(np.int64, copy=False), out=rs_i64[1:])
        rem_flat = np.concatenate([
            np.arange(int(starts[r]), int(starts[r + 1]), dtype=np.int64)
            for r in rem_rows
        ])
        rem_tbox = _up(queue, rem_rows, np.int32)
        rem_starts = _up(queue, _compact_index_array(rs_i64))
        rem_sbox = _up(queue, sbox_h[rem_flat], np.int32)
        rem_cid = _up(queue, cid_h[rem_flat], np.int32)
        rem_scale = _up(queue, scale_h[rem_flat])
    return PDEList1CPUPlan(
        tb, tuple(buckets), has_empty,
        rem_tbox, rem_starts, rem_sbox, rem_cid, rem_scale,
    )


def _build_gpu_plan_from_dev(
    queue: cl.CommandQueue, csr_starts_dev: pyopencl.array.Array,
    sbox_vals: pyopencl.array.Array, cid_vals: pyopencl.array.Array,
    scale_vals: pyopencl.array.Array, n_pairs: int,
    wait_for: Sequence[cl.Event] | None = None,
) -> PDEList1GPUPlan:
    """Download device CSR arrays and construct a :class:`PDEList1GPUPlan`."""
    cl, _ = _require_pyopencl()
    deps = collect_events(wait_for, csr_starts_dev, sbox_vals, cid_vals, scale_vals)
    if deps:
        cl.wait_for_events(deps)
    starts_h = (
        np.empty(0, dtype=np.int32) if int(csr_starts_dev.size) == 0
        else csr_starts_dev.get(queue=queue)
    )
    if int(n_pairs) == 0 or int(sbox_vals.size) == 0:
        sbox_h = cid_h = np.empty(0, dtype=np.int32)
        scale_h = np.empty(0, dtype=scale_vals.dtype)
    else:
        sbox_h, cid_h, scale_h = (
            sbox_vals.get(queue=queue), cid_vals.get(queue=queue),
            scale_vals.get(queue=queue),
        )
    return build_pde_list1_gpu_plan(queue, starts_h, sbox_h, cid_h, scale_h)


def build_pde_list1_orbit_plan(
    queue: cl.CommandQueue, csr_starts_host: np.ndarray,
    pair_sbox_host: np.ndarray, pair_case_idx_host: np.ndarray,
    pair_scale_host: np.ndarray, orbit_tables: Any, *,
    tile_b: int = 8, prefer_csr: bool = True,
) -> PDEList1OrbitPlan:
    """Build an L2-cache-friendly conflict-free orbit-resident List 1 plan."""
    _require_pyopencl()
    case_oid, case_bc, case_tf = (
        orbit_tables.case_orbit_id, orbit_tables.case_b_code_u8,
        orbit_tables.case_tgt_transform_id,
    )
    use_csr = (
        bool(prefer_csr)
        and getattr(orbit_tables, "T_orbits_packed_dev", None) is not None
        and not orbit_tables.uses_svd and not orbit_tables.uses_fp16
    )
    if use_csr:
        starts_h = np.asarray(csr_starts_host, dtype=np.int64)
        n_tb = max(int(starts_h.size) - 1, 0)
        n_p = int(starts_h[-1]) if starts_h.size > 0 else 0
        csr_groups: list[PDEList1OrbitCSRGroup] = []
        if n_tb > 0 and n_p > 0:
            pair_tbox = np.repeat(np.arange(n_tb, dtype=np.int32), np.diff(starts_h))
            cids = np.asarray(pair_case_idx_host[:n_p], dtype=np.int32)
            sbox_h = np.asarray(pair_sbox_host[:n_p], dtype=np.int32)
            scale_h = np.asarray(pair_scale_host[:n_p])
            oids_h = np.asarray(case_oid[cids], dtype=np.int32)
            bcodes_h = np.asarray(case_bc[cids], dtype=np.uint8)
            tfs_h = np.asarray(case_tf[cids], dtype=np.int32)
            perms_h = (bcodes_h >> 3).astype(np.int32)
            keys = sorted({
                (int(t), int(p))
                for t, p in zip(tfs_h.tolist(), perms_h.tolist(), strict=True)
            })
            for tf_id, perm_idx in keys:
                idx = np.flatnonzero((tfs_h == tf_id) & (perms_h == perm_idx))
                if idx.size == 0:
                    continue
                idx_s = idx[np.lexsort((bcodes_h[idx], oids_h[idx], pair_tbox[idx]))]
                st_g = np.zeros(n_tb + 1, dtype=np.int64)
                np.cumsum(
                    np.bincount(pair_tbox[idx_s], minlength=n_tb).astype(np.int64),
                    out=st_g[1:],
                )
                st_d = _up(queue, _compact_index_array(st_g))
                sb_d = _up(queue, sbox_h[idx_s], np.int32)
                oi_d = _up(queue, oids_h[idx_s], np.int32)
                bc_d = _up(queue, bcodes_h[idx_s], np.uint8)
                sc_d = _up(queue, scale_h[idx_s])
                csr_groups.append(
                    PDEList1OrbitCSRGroup(
                        tf_id, perm_idx, int(idx_s.size),
                        st_d, sb_d, oi_d, bc_d, sc_d,
                        Rows(sb_d, offsets=st_d), Rows(oi_d, offsets=st_d),
                        Rows(bc_d, offsets=st_d), Rows(sc_d, offsets=st_d),
                    )
                )
        box_rng = (
            _up(queue, np.arange(n_tb, dtype=np.int32))
            if n_tb > 0 and any(g.tgt_transform_id != 0 for g in csr_groups)
            else None
        )
        return PDEList1OrbitPlan(
            n_tb, 1, 0, (), tuple(csr_groups), box_rng, None
        )

    splan = build_pde_list1_stream_plan(
        queue, csr_starts_host, pair_sbox_host, pair_case_idx_host,
        pair_scale_host, tile_b=tile_b,
    )
    by_tf: dict[int, list[PDEList1OrbitStep]] = {}
    for st in splan.steps:
        cid = int(st.case_id)
        bc, tf_id = int(case_bc[cid]), int(case_tf[cid])
        by_tf.setdefault(tf_id, []).append(
            PDEList1OrbitStep(
                cid, int(case_oid[cid]), bc, bc >> 3, tf_id, st.n_pairs,
                st.tbox_idx_dev, st.sbox_idx_dev, st.scale_dev,
                st.tiled_tbox_idx_dev, st.tiled_sbox_idx_dev, st.tiled_scale_dev,
            )
        )
    ordered = tuple(
        (tf_id, tuple(sorted(by_tf[tf_id], key=lambda s: (s.orbit_id, s.case_id))))
        for tf_id in sorted(by_tf)
    )
    box_rng = (
        _up(queue, np.arange(splan.n_tboxes, dtype=np.int32))
        if splan.n_tboxes > 0 and any(tf_id != 0 for tf_id, _ in ordered) else None
    )
    return PDEList1OrbitPlan(
        splan.n_tboxes, splan.tile_b, splan.pad_rows, ordered, (), box_rng, splan
    )
