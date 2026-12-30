# SPDX-License-Identifier: MIT
"""Portable GPU/CPU packing, plans, and heuristic parameter selection for PDE List 1.
"""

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

#: Per-case byte threshold above which streamed/hybrid dense List 1 cases use
#: the 2D ``__local`` K-tiled GEMM kernel instead of zero-barrier register
#: tiling (16 MiB keeps 3D ``q <= 14`` dense cases L2-resident and barrier-free).
_STREAM_GEMM_L2_THRESHOLD_BYTES: int = 16 * 1024 * 1024

#: Private-memory accumulator budget (bytes/thread) for GPU register-tiled and
#: 2D outer-product List 1 kernels (<= 16 32-bit registers/thread for ``acc``
#: across all dtypes, preventing local-memory spills on ``fp64``/``complex128``).
_OUTER_ACC_BUDGET_BYTES: int = 64

#: Maximum signed 32-bit integer (threshold above which indices stay ``int64``).
_MAX_I32: int = (1 << 31) - 1


def _compact_index_array(arr: np.ndarray) -> np.ndarray:
    """Return contiguous ``int32`` when all entries fit in signed 32-bit, else
    ``int64``.
    """
    if (
        isinstance(arr, np.ndarray)
        and arr.dtype == np.int32
        and arr.flags.c_contiguous
    ):
        return arr
    arr_i64 = np.asarray(arr, dtype=np.int64)
    if arr_i64.size == 0 or (
        int(arr_i64.max()) <= _MAX_I32 and int(arr_i64.min()) >= -(_MAX_I32 + 1)
    ):
        return np.ascontiguousarray(arr_i64, dtype=np.int32)
    return np.ascontiguousarray(arr_i64, dtype=np.int64)


@dataclass(frozen=True)
class PDEList1GPUBucket:
    """One dense degree bucket of target boxes for cooperative ``__local`` GPU List
    1.
    """

    tbox_idx_dev: pyopencl.array.Array
    pair_sbox_dev: pyopencl.array.Array
    pair_case_idx_dev: pyopencl.array.Array
    pair_scale_dev: pyopencl.array.Array


@dataclass(frozen=True)
class PDEList1GPUPlan:
    """Cached degree-bucketed GPU List 1 plan for ``pde_compressed_list1_local_gpu``.
    """

    buckets: tuple[PDEList1GPUBucket, ...]
    has_empty_boxes: bool


@dataclass(frozen=True)
class PDEList1CPUTileBucket:
    """One shared-stencil tile bucket for ``pde_compressed_list1_{cpu,gpu}_tiled``.
    """

    tbox_idx_dev: pyopencl.array.Array
    pair_sbox_dev: pyopencl.array.Array
    pair_case_idx_dev: pyopencl.array.Array
    pair_scale_dev: pyopencl.array.Array


@dataclass(frozen=True)
class PDEList1CPUPlan:
    """Cached shared-stencil box-tiled plan for
    ``pde_compressed_list1_{cpu,gpu}_tiled``.
    """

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
    """Case-grouped, conflict-free streaming List 1 plan for
    ``loopty.stream_batches``.
    """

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
    factors_dev: (
        dict[int, tuple[pyopencl.array.Array, pyopencl.array.Array]] | None
    ) = None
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
    """One conflict-free case round bound to a canonical orbit and 6-bit :math:`B_d`
    code.
    """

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
    wi_sizes = getattr(dev, "max_work_item_sizes", None)
    return min(max_wg, int(wi_sizes[0])) if wi_sizes else max_wg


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
    queue: cl.CommandQueue,
    target_dev: pyopencl.array.Array,
    wait_for: Sequence[cl.Event] | None,
    *arrays: Any,
) -> cl.Event:
    """Enqueue an OpenCL marker preserving event dependencies for empty launches."""
    cl, _ = _require_pyopencl()
    deps = collect_events(wait_for, *arrays, target_dev)
    evt = cl.enqueue_marker(queue, wait_for=deps or None)
    target_dev.add_event(evt)
    return evt


def _choose_svd_tile_b(
    queue: cl.CommandQueue,
    transform_kind: str,
    plan_tile_b: int,
    dtype: np.dtype[Any],
    *,
    use_tiled: bool,
) -> int:
    """Choose a zero-spill register tile width dividing *plan_tile_b* for SVD/tiled
    kernels.

    Enforces a ``<= 64 B`` per-thread private accumulator budget across all dtypes:
    ``float32`` stays at up to 16 (64 B), ``complex64`` / ``float64`` cap at 8 (64
    B),
    and ``complex128`` caps at 4 (64 B).
    """
    tb_plan = int(plan_tile_b)
    if not use_tiled or tb_plan <= 1:
        return 1
    if transform_kind == "cpu":
        candidates: tuple[int, ...] = (4, 2, 1)
    else:
        max_wg = int(getattr(queue.device, "max_work_group_size", 64))
        dt = np.dtype(dtype)
        if dt == np.dtype(np.float32):
            candidates = (16, 12, 8, 4, 2, 1)
        elif dt == np.dtype(np.complex64):
            candidates = (8, 4, 2, 1) if max_wg >= 512 else (4, 2, 1)
        elif dt == np.dtype(np.float64):
            candidates = (8, 4, 2, 1)
        else:
            candidates = (4, 2, 1)
    return next((c for c in candidates if tb_plan % c == 0), 1)


def _choose_gpu_gemm_list1_params(
    queue: cl.CommandQueue,
    n_src: int,
    n_tgt: int,
    dtype: np.dtype[Any],
    *,
    allow_small_gpu: bool = False,
) -> tuple[int, int, int, int, int] | None:
    """Return ``(reg_m, wg_m, reg_n, wg_n, bk)`` for 2D ``__local`` case-GEMM, or
    ``None``.
    """
    cl, _ = _require_pyopencl()
    dev = queue.device
    is_gpu = bool(int(getattr(dev, "type", 0)) & int(cl.device_type.GPU))
    max_wg = int(getattr(dev, "max_work_group_size", 64))
    wi_sizes = getattr(dev, "max_work_item_sizes", None)
    max_l0 = int(wi_sizes[0]) if wi_sizes and len(wi_sizes) >= 1 else max_wg
    max_l1 = int(wi_sizes[1]) if wi_sizes and len(wi_sizes) >= 2 else max_wg
    local_mem = int(getattr(dev, "local_mem_size", 0))
    if not allow_small_gpu and (
        not is_gpu or max_wg < 512 or int(n_tgt) < 128 or int(n_src) < 64
    ):
        return None
    dt = np.dtype(dtype)
    itemsize = int(dt.itemsize)
    if not is_gpu:
        candidates = [(2, 8, 2, 8, 8)]
    elif dt.kind == "c":
        candidates = [(2, 16, 2, 16, 8)]
    elif max_wg >= 512:
        candidates = [(4, 16, 4, 16, 16), (2, 16, 2, 16, 16)]
    else:
        candidates = [(2, 16, 2, 16, 16)]
    for rm, wm, rn, wn, bk in candidates:
        if max_wg < wm * wn or max_l0 < wm or max_l1 < wn or int(n_tgt) < rn * wn:
            continue
        loc_bytes = (rm * wm * (bk + 1) + bk * (rn * wn + 1)) * itemsize
        if local_mem >= loc_bytes * 2:
            return (rm, wm, rn, wn, bk)
    return None


def _should_use_streamed_gemm(
    n_src_val: int,
    n_tgt_val: int,
    dtype: np.dtype[Any],
    *,
    force_gemm: bool = False,
    gemm_threshold_bytes: int = _STREAM_GEMM_L2_THRESHOLD_BYTES,
) -> bool:
    """Return ``True`` when dense streamed/hybrid cases should use 2D ``__local``
    GEMM.
    """
    if force_gemm:
        return True
    return int(n_src_val) * int(n_tgt_val) * int(np.dtype(dtype).itemsize) > int(
        gemm_threshold_bytes
    )


def _choose_gpu_stream_tile_b(
    queue: cl.CommandQueue,
    n_tgt: int,
    dtype: np.dtype[Any],
    *,
    n_src: int | None = None,
    force_gemm: bool = False,
    gemm_threshold_bytes: int = _STREAM_GEMM_L2_THRESHOLD_BYTES,
) -> int:
    """Choose box tile width ``tile_b`` for GPU case-grouped List 1."""
    if n_src is not None and _should_use_streamed_gemm(
        n_src,
        n_tgt,
        dtype,
        force_gemm=force_gemm,
        gemm_threshold_bytes=gemm_threshold_bytes,
    ):
        gemm_params = _choose_gpu_gemm_list1_params(
            queue, n_src, n_tgt, dtype, allow_small_gpu=bool(force_gemm)
        )
        if gemm_params is not None:
            return int(gemm_params[0] * gemm_params[1])
    dt = np.dtype(dtype)
    max_wg = int(getattr(queue.device, "max_work_group_size", 64))
    if dt == np.dtype(np.float32) and int(n_tgt) >= 128:
        return 16
    if max_wg >= 512 and int(n_tgt) >= 128:
        if dt == np.dtype(np.complex128):
            return 8
        if dt == np.dtype(np.complex64):
            return 12
        return 16
    if dt == np.dtype(np.complex64) and int(n_tgt) >= 128:
        return 8
    return 4 if dt.kind == "c" else 8


def _choose_local_list1_params(
    queue: cl.CommandQueue, n_src: int, n_tgt: int, itemsize: int
) -> tuple[int, int, int] | None:
    """Choose portable ``(n_src_cap, n_tgt_cap, wg_size)`` respecting device limits.
    """
    if int(n_src) > 144 or int(n_tgt) > 64:
        return None
    max_wg = _dev_max_wg_l0(queue)
    local_mem = int(queue.device.local_mem_size)
    if max_wg < 1 or local_mem < 1:
        return None
    wg = max(min(32, 1 << (max_wg.bit_length() - 1)), 1)
    min_cap = max(32, 2 * wg)
    src_cap = next_pow2_at_least(n_src, min_cap)
    tgt_cap = next_pow2_at_least(n_tgt, min_cap)
    if (src_cap + tgt_cap) * int(itemsize) > local_mem // 2:
        return None
    return src_cap, tgt_cap, wg


def _choose_gpu_outer_product_params(
    queue: cl.CommandQueue,
    plan_tile_b: int,
    n_col: int,
    dtype: np.dtype[Any],
    *,
    mode: str,
) -> tuple[int, int, int] | None:
    """Choose ``(sub_b, tile_h, wg_h)`` for 2D outer-product GPU List 1, or ``None``.
    """
    tb_plan, nc = int(plan_tile_b), int(n_col)
    max_wg_l0 = _dev_max_wg_l0(queue)
    if tb_plan < 2 or nc < 64 or max_wg_l0 < 32:
        return None
    dt = np.dtype(dtype)
    if dt not in (np.dtype(np.float64), np.dtype(np.complex128)):
        return None

    is_c128 = dt == np.dtype(np.complex128)
    wg_h_val = (
        64 if (max_wg_l0 >= 512 and nc >= 128 and (nc % 128) * 8 <= nc) else 32
    )
    if mode == "resident":
        if is_c128:
            if nc < 400:
                return None
            cands: tuple[tuple[int, int], ...] = ((2, 2),)
        elif nc >= 128:
            cands = ((4, 2),)
        else:
            return None
    elif mode == "stream":
        if nc < 256 and not (nc >= 128 and nc % 64 == 0):
            return None
        cands = ((2, 2),) if is_c128 else ((4, 2),)
    elif mode in ("svd_proj", "svd_recon"):
        bn_svd = 2 * wg_h_val
        rem_svd = nc % bn_svd
        if mode == "svd_proj":
            if nc < 2 * 64 or (rem_svd != 0 and rem_svd * 5 > nc):
                if wg_h_val == 64:
                    wg_h_val = 32
                    bn_svd = 64
                    rem_svd = nc % bn_svd
                if nc < 2 * bn_svd or (rem_svd != 0 and rem_svd * 5 > nc):
                    return None
        else:
            min_recon = 256 if is_c128 else 512
            if (nc < min_recon and not (nc >= 256 and rem_svd == 0)) or (
                rem_svd != 0 and rem_svd * 5 > nc
            ):
                if wg_h_val == 64:
                    wg_h_val = 32
                    bn_svd = 64
                    rem_svd = nc % bn_svd
                if (nc < min_recon and not (nc >= 256 and rem_svd == 0)) or (
                    rem_svd != 0 and rem_svd * 5 > nc
                ):
                    return None
        cands = ((2, 2),) if is_c128 else ((4, 2),)
    else:
        raise ValueError(f"unknown outer-product mode: {mode!r}")

    itemsize = int(dt.itemsize)
    for sub_b, th in cands:
        if (
            tb_plan % sub_b == 0
            and sub_b * th * itemsize <= _OUTER_ACC_BUDGET_BYTES
            and nc >= th * wg_h_val
        ):
            return (sub_b, th, wg_h_val)
    return None


def _choose_gpu_tiled_list1_wg(queue: cl.CommandQueue, n_tgt: int) -> int:
    """Choose portable 1D work-group size along ``h`` for tiled GPU List 1."""
    max_wg = _dev_max_wg_l0(queue)
    if max_wg < 1:
        return 1
    max_wg_pow2 = 1 << (max_wg.bit_length() - 1)
    target_wg = (
        128
        if (max_wg >= 512 and int(n_tgt) >= 128)
        else (64 if int(n_tgt) >= 64 else 32)
    )
    return max(min(target_wg, max_wg_pow2), 1)


def pad_2d_host_for_gemm(
    arr: np.ndarray, m_mult: int, n_mult: int, dtype: np.dtype[Any]
) -> np.ndarray:
    """Zero-pad a 2D host matrix to ``(ceil(M/m_mult)*m_mult,
    ceil(N/n_mult)*n_mult)``.
    """
    m, n = int(arr.shape[0]), int(arr.shape[1])
    mp = ((m + m_mult - 1) // m_mult) * m_mult
    np_ = ((n + n_mult - 1) // n_mult) * n_mult
    if mp == m and np_ == n and np.dtype(arr.dtype) == np.dtype(dtype):
        return np.ascontiguousarray(arr)
    out = np.zeros((mp, np_), dtype=dtype)
    out[:m, :n] = arr
    return out


def build_pde_list1_stream_plan(
    queue: cl.CommandQueue,
    csr_starts_host: np.ndarray,
    pair_sbox_host: np.ndarray,
    pair_case_idx_host: np.ndarray,
    pair_scale_host: np.ndarray,
    *,
    tile_b: int = 1,
) -> PDEList1StreamPlan:
    """Group List 1 CSR pairs by ``case_id`` into conflict-free ``Distinct`` rounds.
    """
    _, cla = _require_pyopencl()
    tb = int(tile_b)
    if tb < 1:
        raise ValueError(f"tile_b must be >= 1, got {tile_b!r}")
    starts = np.asarray(csr_starts_host, dtype=np.int64)
    n_tboxes_val = max(int(starts.size) - 1, 0)
    n_pairs_val = int(starts[-1]) if starts.size else 0
    if n_tboxes_val == 0 or n_pairs_val == 0:
        return PDEList1StreamPlan(
            n_tboxes=n_tboxes_val, tile_b=tb, pad_rows=0, steps=()
        )

    pair_tbox = np.repeat(np.arange(n_tboxes_val, dtype=np.int32), np.diff(starts))
    sbox_h = np.asarray(pair_sbox_host[:n_pairs_val], dtype=np.int32)
    cid_h = np.asarray(pair_case_idx_host[:n_pairs_val], dtype=np.int32)
    scale_h = np.asarray(pair_scale_host[:n_pairs_val])

    order = np.argsort(cid_h, kind="stable")
    cids_s, tbox_s, sbox_s, scale_s = (
        cid_h[order],
        pair_tbox[order],
        sbox_h[order],
        scale_h[order],
    )
    bounds = np.concatenate(
        ([0], np.flatnonzero(np.diff(cids_s)) + 1, [n_pairs_val])
    )

    raw_steps: list[tuple[int, int, int, np.ndarray, np.ndarray, np.ndarray]] = []
    pad_rows = 0
    for i in range(bounds.size - 1):
        a, b = int(bounds[i]), int(bounds[i + 1])
        cid = int(cids_s[a])
        tb_c, sb_c, sc_c = tbox_s[a:b], sbox_s[a:b], scale_s[a:b]
        if tb_c.size <= 1 or bool(np.all(tb_c[1:] != tb_c[:-1])):
            rounds = [(tb_c, sb_c, sc_c)]
        else:
            run_starts = np.concatenate(
                ([0], np.flatnonzero(tb_c[1:] != tb_c[:-1]) + 1)
            )
            run_lens = np.diff(np.concatenate((run_starts, [tb_c.size])))
            occ = (
                np.arange(tb_c.size, dtype=np.int64)
                - run_starts[
                    np.repeat(np.arange(run_starts.size, dtype=np.int64), run_lens)
                ]
            )
            rounds = [
                (tb_c[occ == r], sb_c[occ == r], sc_c[occ == r])
                for r in range(int(occ.max()) + 1)
            ]

        for tb_r, sb_r, sc_r in rounds:
            n_r = int(tb_r.size)
            n_alloc = ((n_r + tb - 1) // tb) * tb if tb > 1 else n_r
            n_pad = n_alloc - n_r
            tb_use, sb_use, sc_use = tb_r, sb_r, sc_r
            if n_pad > 0:
                pad_rows = max(pad_rows, n_pad)
                tb_use = np.concatenate(
                    (
                        tb_r,
                        np.arange(
                            n_tboxes_val, n_tboxes_val + n_pad, dtype=np.int32
                        ),
                    )
                )
                sb_use = np.concatenate((sb_r, np.zeros(n_pad, dtype=np.int32)))
                sc_use = np.concatenate((sc_r, np.zeros(n_pad, dtype=scale_h.dtype)))
            raw_steps.append((cid, n_r, n_alloc, tb_use, sb_use, sc_use))

    tbox_buf = cla.to_device(
        queue,
        np.ascontiguousarray(
            np.concatenate([s[3] for s in raw_steps]), dtype=np.int32
        ),
    )
    sbox_buf = cla.to_device(
        queue,
        np.ascontiguousarray(
            np.concatenate([s[4] for s in raw_steps]), dtype=np.int32
        ),
    )
    scale_buf = cla.to_device(
        queue,
        np.ascontiguousarray(
            np.concatenate([s[5] for s in raw_steps]), dtype=scale_h.dtype
        ),
    )

    steps: list[PDEList1StreamStep] = []
    off = 0
    for cid, n_r, n_alloc, _, _, _ in raw_steps:
        n_g_val = n_alloc // tb
        steps.append(
            PDEList1StreamStep(
                case_id=cid,
                n_pairs=n_r,
                tbox_idx_dev=tbox_buf[off : off + n_r],
                sbox_idx_dev=sbox_buf[off : off + n_r],
                scale_dev=scale_buf[off : off + n_r],
                tiled_tbox_idx_dev=tbox_buf[off : off + n_alloc].reshape(n_g_val, tb)
                if tb > 1
                else None,
                tiled_sbox_idx_dev=sbox_buf[off : off + n_alloc].reshape(n_g_val, tb)
                if tb > 1
                else None,
                tiled_scale_dev=scale_buf[off : off + n_alloc].reshape(n_g_val, tb)
                if tb > 1
                else None,
            )
        )
        off += n_alloc

    return PDEList1StreamPlan(
        n_tboxes=n_tboxes_val,
        tile_b=tb,
        pad_rows=pad_rows,
        steps=tuple(steps),
        _tbox_buf=tbox_buf,
        _sbox_buf=sbox_buf,
        _scale_buf=scale_buf,
    )


def build_pde_list1_gpu_plan(
    queue: cl.CommandQueue,
    csr_starts_host: np.ndarray,
    pair_sbox_host: np.ndarray,
    pair_case_idx_host: np.ndarray,
    pair_scale_host: np.ndarray,
) -> PDEList1GPUPlan:
    """Pack CSR List 1 pairs into vectorized degree buckets on *queue*."""
    _, cla = _require_pyopencl()
    starts = np.asarray(csr_starts_host, dtype=np.int64)
    counts = np.diff(starts)
    has_empty = bool(np.any(counts == 0))
    if not np.any(counts > 0):
        return PDEList1GPUPlan(buckets=(), has_empty_boxes=has_empty)
    buckets = [
        PDEList1GPUBucket(
            tbox_idx_dev=cla.to_device(
                queue, np.ascontiguousarray(rows, dtype=np.int32)
            ),
            pair_sbox_dev=cla.to_device(queue, sbox_2d),
            pair_case_idx_dev=cla.to_device(queue, cid_2d),
            pair_scale_dev=cla.to_device(queue, scale_2d),
        )
        for rows, (sbox_2d, cid_2d, scale_2d) in iter_csr_degree_buckets(
            starts,
            (
                np.asarray(pair_sbox_host, dtype=np.int32),
                np.asarray(pair_case_idx_host, dtype=np.int32),
                np.asarray(pair_scale_host),
            ),
            max_pad_fraction=0.125,
            min_bucket_boxes=64,
        )
    ]
    return PDEList1GPUPlan(buckets=tuple(buckets), has_empty_boxes=has_empty)


def build_pde_list1_cpu_plan(
    queue: cl.CommandQueue,
    csr_starts_host: np.ndarray,
    pair_sbox_host: np.ndarray,
    pair_case_idx_host: np.ndarray,
    pair_scale_host: np.ndarray,
    *,
    tile_b: int = 4,
) -> PDEList1CPUPlan | None:
    """Pack CSR List 1 pairs into shared-stencil ``tile_b``-box buckets."""
    _, cla = _require_pyopencl()
    tb = int(tile_b)
    if tb < 2:
        raise ValueError(f"tile_b must be >= 2, got {tile_b!r}")
    starts = np.asarray(csr_starts_host, dtype=np.int64)
    counts = np.diff(starts)
    total_pairs = int(starts[-1]) if starts.size else 0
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
        gather = starts[rows][:, None] + np.arange(deg_i, dtype=np.int64)[None, :]
        cids_2d = cid_h[gather]
        if bool(np.all(cids_2d == cids_2d[0:1])):
            groups = [(rows, cids_2d[0])]
        else:
            uniq_cids, inv = np.unique(cids_2d, axis=0, return_inverse=True)
            order = np.argsort(inv, kind="stable")
            inv_s, rows_s = inv[order], rows[order]
            grp_bounds = np.concatenate(
                ([0], np.flatnonzero(np.diff(inv_s)) + 1, [rows_s.size])
            )
            groups = [
                (
                    rows_s[grp_bounds[i] : grp_bounds[i + 1]],
                    uniq_cids[inv_s[grp_bounds[i]]],
                )
                for i in range(grp_bounds.size - 1)
            ]

        for grp_rows, case_seq in groups:
            n_g_val = int(grp_rows.size) // tb
            if n_g_val == 0:
                rem_rows_list.append(grp_rows)
                continue
            used = grp_rows[: n_g_val * tb]
            if grp_rows.size > used.size:
                rem_rows_list.append(grp_rows[used.size :])
            g_idx = starts[used][:, None] + np.arange(deg_i, dtype=np.int64)[None, :]
            buckets.append(
                PDEList1CPUTileBucket(
                    tbox_idx_dev=cla.to_device(
                        queue,
                        np.ascontiguousarray(
                            used.reshape(n_g_val, tb), dtype=np.int32
                        ),
                    ),
                    pair_sbox_dev=cla.to_device(
                        queue,
                        np.ascontiguousarray(
                            sbox_h[g_idx]
                            .reshape(n_g_val, tb, deg_i)
                            .transpose(0, 2, 1),
                            dtype=np.int32,
                        ),
                    ),
                    pair_case_idx_dev=cla.to_device(
                        queue, np.ascontiguousarray(case_seq, dtype=np.int32)
                    ),
                    pair_scale_dev=cla.to_device(
                        queue,
                        np.ascontiguousarray(
                            scale_h[g_idx]
                            .reshape(n_g_val, tb, deg_i)
                            .transpose(0, 2, 1)
                        ),
                    ),
                )
            )
            tiled_pairs += n_g_val * tb * deg_i

    if not buckets or tiled_pairs * 2 < total_pairs:
        return None

    rem_tbox_dev = rem_starts_dev = rem_sbox_dev = rem_cid_dev = rem_scale_dev = None
    if rem_rows_list:
        rem_rows = np.concatenate(rem_rows_list)
        rem_starts_i64 = np.zeros(rem_rows.size + 1, dtype=np.int64)
        np.cumsum(
            counts[rem_rows].astype(np.int64, copy=False), out=rem_starts_i64[1:]
        )
        rem_starts = _compact_index_array(rem_starts_i64)
        rem_flat = np.concatenate(
            [np.arange(starts[r], starts[r + 1], dtype=np.int64) for r in rem_rows]
        )
        rem_tbox_dev = cla.to_device(
            queue, np.ascontiguousarray(rem_rows, dtype=np.int32)
        )
        rem_starts_dev = cla.to_device(queue, rem_starts)
        rem_sbox_dev = cla.to_device(
            queue, np.ascontiguousarray(sbox_h[rem_flat], dtype=np.int32)
        )
        rem_cid_dev = cla.to_device(
            queue, np.ascontiguousarray(cid_h[rem_flat], dtype=np.int32)
        )
        rem_scale_dev = cla.to_device(queue, np.ascontiguousarray(scale_h[rem_flat]))

    return PDEList1CPUPlan(
        tile_b=tb,
        buckets=tuple(buckets),
        has_empty_boxes=has_empty,
        rem_tbox_idx_dev=rem_tbox_dev,
        rem_csr_starts_dev=rem_starts_dev,
        rem_pair_sbox_dev=rem_sbox_dev,
        rem_pair_case_idx_dev=rem_cid_dev,
        rem_pair_scale_dev=rem_scale_dev,
    )


def _build_gpu_plan_from_dev(
    queue: cl.CommandQueue,
    csr_starts_dev: pyopencl.array.Array,
    sbox_vals: pyopencl.array.Array,
    cid_vals: pyopencl.array.Array,
    scale_vals: pyopencl.array.Array,
    n_pairs: int,
    wait_for: Sequence[cl.Event] | None = None,
) -> PDEList1GPUPlan:
    """Download device CSR arrays and construct a :class:`PDEList1GPUPlan`."""
    cl, _ = _require_pyopencl()
    deps = collect_events(wait_for, csr_starts_dev, sbox_vals, cid_vals, scale_vals)
    if deps:
        cl.wait_for_events(deps)
    starts_h = (
        np.empty(0, dtype=np.int32)
        if int(csr_starts_dev.size) == 0
        else csr_starts_dev.get(queue=queue)
    )
    if int(n_pairs) == 0 or int(sbox_vals.size) == 0:
        sbox_h = cid_h = np.empty(0, dtype=np.int32)
        scale_h = np.empty(0, dtype=scale_vals.dtype)
    else:
        sbox_h, cid_h, scale_h = (
            sbox_vals.get(queue=queue),
            cid_vals.get(queue=queue),
            scale_vals.get(queue=queue),
        )
    return build_pde_list1_gpu_plan(queue, starts_h, sbox_h, cid_h, scale_h)


def build_pde_list1_orbit_plan(
    queue: cl.CommandQueue,
    csr_starts_host: np.ndarray,
    pair_sbox_host: np.ndarray,
    pair_case_idx_host: np.ndarray,
    pair_scale_host: np.ndarray,
    orbit_tables: Any,
    *,
    tile_b: int = 8,
    prefer_csr: bool = True,
) -> PDEList1OrbitPlan:
    """Build an L2-cache-friendly conflict-free orbit-resident List 1 plan."""
    _, cla = _require_pyopencl()
    case_oid = orbit_tables.case_orbit_id
    case_bc = orbit_tables.case_b_code_u8
    case_tf = orbit_tables.case_tgt_transform_id

    use_csr = (
        bool(prefer_csr)
        and getattr(orbit_tables, "T_orbits_packed_dev", None) is not None
        and not orbit_tables.uses_svd
        and not orbit_tables.uses_fp16
    )
    if use_csr:
        starts_h = np.asarray(csr_starts_host, dtype=np.int64)
        n_tboxes = max(int(starts_h.size) - 1, 0)
        n_pairs_total = int(starts_h[-1]) if starts_h.size > 0 else 0
        csr_groups_list: list[PDEList1OrbitCSRGroup] = []
        if n_tboxes > 0 and n_pairs_total > 0:
            pair_tbox = np.repeat(
                np.arange(n_tboxes, dtype=np.int32), np.diff(starts_h)
            )
            cids = np.asarray(pair_case_idx_host[:n_pairs_total], dtype=np.int32)
            sbox_h = np.asarray(pair_sbox_host[:n_pairs_total], dtype=np.int32)
            scale_h = np.asarray(pair_scale_host[:n_pairs_total])
            oids_h = np.asarray(case_oid[cids], dtype=np.int32)
            bcodes_h = np.asarray(case_bc[cids], dtype=np.uint8)
            tfs_h = np.asarray(case_tf[cids], dtype=np.int32)
            perms_h = (bcodes_h >> 3).astype(np.int32)

            unique_keys = sorted(
                {
                    (int(tf_v), int(p_v))
                    for tf_v, p_v in zip(
                        tfs_h.tolist(), perms_h.tolist(), strict=True
                    )
                }
            )
            for tf_id, perm_idx in unique_keys:
                idx = np.flatnonzero((tfs_h == tf_id) & (perms_h == perm_idx))
                if idx.size == 0:
                    continue
                order = np.lexsort((bcodes_h[idx], oids_h[idx], pair_tbox[idx]))
                idx_s = idx[order]
                counts_g = np.bincount(pair_tbox[idx_s], minlength=n_tboxes).astype(
                    np.int64
                )
                starts_g_i64 = np.empty(n_tboxes + 1, dtype=np.int64)
                starts_g_i64[0] = 0
                np.cumsum(counts_g, out=starts_g_i64[1:])
                starts_g = _compact_index_array(starts_g_i64)
                starts_dev = cla.to_device(queue, starts_g)
                sbox_dev = cla.to_device(
                    queue, np.ascontiguousarray(sbox_h[idx_s], dtype=np.int32)
                )
                oid_dev = cla.to_device(
                    queue, np.ascontiguousarray(oids_h[idx_s], dtype=np.int32)
                )
                bcode_dev = cla.to_device(
                    queue, np.ascontiguousarray(bcodes_h[idx_s], dtype=np.uint8)
                )
                scale_dev = cla.to_device(
                    queue, np.ascontiguousarray(scale_h[idx_s])
                )
                csr_groups_list.append(
                    PDEList1OrbitCSRGroup(
                        tgt_transform_id=tf_id,
                        perm_idx=perm_idx,
                        n_pairs=int(idx_s.size),
                        csr_starts_dev=starts_dev,
                        pair_sbox_dev=sbox_dev,
                        pair_oid_dev=oid_dev,
                        pair_bcode_dev=bcode_dev,
                        pair_scale_dev=scale_dev,
                        pair_sbox_rows=Rows(sbox_dev, offsets=starts_dev),
                        pair_oid_rows=Rows(oid_dev, offsets=starts_dev),
                        pair_bcode_rows=Rows(bcode_dev, offsets=starts_dev),
                        pair_scale_rows=Rows(scale_dev, offsets=starts_dev),
                    )
                )
        box_range_dev = (
            cla.to_device(queue, np.arange(n_tboxes, dtype=np.int32))
            if n_tboxes > 0 and any(g.tgt_transform_id != 0 for g in csr_groups_list)
            else None
        )
        return PDEList1OrbitPlan(
            n_tboxes=n_tboxes,
            tile_b=1,
            pad_rows=0,
            steps_by_tgt_tf=(),
            csr_groups=tuple(csr_groups_list),
            box_range_dev=box_range_dev,
            _stream_plan=None,
        )

    splan = build_pde_list1_stream_plan(
        queue,
        csr_starts_host,
        pair_sbox_host,
        pair_case_idx_host,
        pair_scale_host,
        tile_b=tile_b,
    )

    by_tf: dict[int, list[PDEList1OrbitStep]] = {}
    for st in splan.steps:
        cid = int(st.case_id)
        oid = int(case_oid[cid])
        bc = int(case_bc[cid])
        tf_id = int(case_tf[cid])
        by_tf.setdefault(tf_id, []).append(
            PDEList1OrbitStep(
                case_id=cid,
                orbit_id=oid,
                b_code=bc,
                perm_idx=bc >> 3,
                tgt_transform_id=tf_id,
                n_pairs=st.n_pairs,
                tbox_idx_dev=st.tbox_idx_dev,
                sbox_idx_dev=st.sbox_idx_dev,
                scale_dev=st.scale_dev,
                tiled_tbox_idx_dev=st.tiled_tbox_idx_dev,
                tiled_sbox_idx_dev=st.tiled_sbox_idx_dev,
                tiled_scale_dev=st.tiled_scale_dev,
            )
        )

    ordered: list[tuple[int, tuple[PDEList1OrbitStep, ...]]] = []
    for tf_id in sorted(by_tf):
        grp = sorted(by_tf[tf_id], key=lambda s: (s.orbit_id, s.case_id))
        ordered.append((tf_id, tuple(grp)))

    box_range_dev = (
        cla.to_device(queue, np.arange(splan.n_tboxes, dtype=np.int32))
        if splan.n_tboxes > 0 and any(tf_id != 0 for tf_id, _ in ordered)
        else None
    )
    return PDEList1OrbitPlan(
        n_tboxes=splan.n_tboxes,
        tile_b=splan.tile_b,
        pad_rows=splan.pad_rows,
        steps_by_tgt_tf=tuple(ordered),
        csr_groups=(),
        box_range_dev=box_range_dev,
        _stream_plan=splan,
    )
