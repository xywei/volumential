# SPDX-License-Identifier: MIT
"""Fully device-resident 4-stage FMM tree construction and traversal (Layer 0).

Implements all four stages of device-resident FMM tree construction and
zero-CSR interaction-list traversal using verified, zero-refuted :mod:`loopty`
``@kernel`` definitions executing on both Native-C AVX-512 OpenMP CPUs
(``backend="loopty-c"``) and OpenCL GPUs/CPUs (``backend="opencl"``):

1. **Stage 1 — Device Tree Build** (:class:`DeviceTreeBuilder`,
   :func:`build_device_tree`): 64-bit Morton encoding, multi-pass 8-bit
   parallel radix sort (histogram -> device Blelloch exclusive scan -> scatter),
   Karras (2012) :math:`O(N)` parallel binary radix tree with duplicate-key
   index tie-breaker, and level-compressed 2D quadtree / 3D octree compaction
   with ``int64`` particle ranges ``box_starts`` / ``box_ends``.
2. **Stage 2 — Direct Colleague Neighbor Table** (:class:`ColleagueTable`,
   :func:`build_colleague_table`): Top-down level-by-level Loopty ``@kernel``
   building ``colleagues[box, 0..3^d-1]`` directly from
   ``colleagues[parent(box), :]`` via a static ``(2^d, 3^d)`` parent-colleague
   and child-octant lookup table (``36 B/box`` in 2D, ``108 B/box`` in 3D, zero
   hash probing, zero CSR pair buffers), plus direct List-1/2/3/4 queries.
3. **Stage 3 — 32-Lane Cooperative Fused Dual-Tree Walk**
   (:class:`DeviceCooperativeDualTree`, :func:`cooperative_dual_tree_eval`):
   1 cooperative 32-lane group per target leaf box walking a bounded
   ``< 1 KiB`` local/L1 stack (``top <= 7 * L_max + 1``), testing up to 32
   candidate source boxes in parallel via the multipole acceptance criterion
   (MAC) with portable 32-lane ballot compaction, and firing fused exact direct
   P2P and high-order multipole M2P directly for deeply unbalanced non-2:1
   clustered clouds (``max_level_jump >= 4``) at ``< 1e-12`` accuracy.
4. **Stage 4 — Unified Hybrid ``"auto"`` Dispatcher & OOC Brick Entry Points**
   (:func:`build_device_traversal_plan`, :func:`extract_brick_local_traversal`):
   Routes uniform / 2:1-balanced trees to Stage 1 + Stage 2
   (``"colleague"``) and deeply unbalanced non-2:1 clustered trees
   (``max_level_jump >= 2``) to Stage 1 + Stage 3
   (``"cooperative_dual_tree"``), exposing brick-local entry points compatible
   with out-of-core streaming.

This module sits strictly at Layer 0 (:mod:`volumential._runtime`) with zero
imports of ``boxtree``, ``sumpy``, ``pytential``, ``loopy``, or higher layers.
"""

from __future__ import annotations

import itertools
import math
import re
import time
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any, Literal

import loopty
import numpy as np
from loopty import (
    Arr,
    Const,
    Distinct,
    Fin,
    Int,
    Nat,
    Rows,
    Schedule,
    dims,
    kernel,
    math as lm,
    reduce_sum,
    scratch,
)

from volumential._runtime.device import (
    resolve_transform_kind,
    to_device,
    to_host,
)
from volumential._runtime.native_c_backend import (
    NativeCKernel,
    compile_native_c_schedule,
    native_c_available,
)
from volumential._runtime.schedule import (
    nat_size_handle,
    parallel_1d,
    select_1d_schedule,
)
from volumential._runtime.traversal import (
    CaseInteractionPairs,
    NativeTreeGeometry,
    _check_dim,
    _morton_dilation_lut,
    list1_case_specs_for_dim,
)


DeviceBackend = Literal["auto", "loopty-c", "opencl", "numpy"]
ResolvedDeviceBackend = Literal["loopty-c", "opencl", "numpy"]
DeviceTraversalMode = Literal[
    "colleague",
    "cooperative_dual_tree",
    "implicit_morton",
    "dual_tree",
    "explicit_csr",
    "auto",
]


# {{{ Upstream Loopty intrinsic detection & backend resolution

_HAS_LOOPTY_CLZ64: bool = hasattr(lm, "clz")
_HAS_LOOPTY_EXCLUSIVE_SCAN: bool = hasattr(loopty, "exclusive_scan")
_HAS_LOOPTY_SUBGROUP_BALLOT: bool = hasattr(loopty, "subgroup_ballot")

_RADIX_BITS = 8
_RADIX_BINS = 1 << _RADIX_BITS
_RADIX_BLOCK_SIZE_CPU = 1024
_RADIX_BLOCK_SIZE_GPU = 256
_SCAN_BLOCK_SIZE = 256
_COOP_LANES = 32
_COOP_STACK_CAP = 192  # 192 * 4 B = 768 B < 1 KiB; >= 7 * L_max + 1 for L_max <= 27
_MORTON_BITS_2D = 29  # 2 * 29 = 58 bits -> positive int64, pad = 6
_MORTON_BITS_3D = 20  # 3 * 20 = 60 bits -> positive int64, pad = 4
_MAX_LEVEL_2D = 28
_MAX_LEVEL_3D = 19
_C_WALK_LEAF_BATCH = 256


def detect_device_primitives() -> dict[str, bool]:
    """Report availability of upstream Loopty intrinsics vs portable fallbacks.

    Returns
    -------
    dict[str, bool]
        Flags indicating whether ``loopty`` exposes native ``clz64``,
        ``exclusive_scan``, and ``subgroup_ballot`` primitives, alongside
        whether the Native-C CPU backend is available on this host.
    """
    return {
        "loopty_clz64": _HAS_LOOPTY_CLZ64,
        "loopty_exclusive_scan": _HAS_LOOPTY_EXCLUSIVE_SCAN,
        "loopty_subgroup_ballot": _HAS_LOOPTY_SUBGROUP_BALLOT,
        "native_c_available": native_c_available(),
    }


def _reject_out_of_order_queue(queue: Any) -> None:
    """Raise ``ValueError`` if *queue* enables out-of-order OpenCL execution."""
    try:
        import pyopencl as cl
    except ImportError:
        return
    props = getattr(queue, "properties", 0)
    if props & cl.command_queue_properties.OUT_OF_ORDER_EXEC_MODE_ENABLE:
        raise ValueError(
            "backend='opencl' requires an in-order OpenCL command queue"
        )


def resolve_device_backend(
    backend: DeviceBackend = "auto",
    *,
    queue: Any | None = None,
) -> ResolvedDeviceBackend:
    """Resolve *backend* and optional OpenCL *queue* to a concrete backend."""
    if backend not in ("auto", "loopty-c", "opencl", "numpy"):
        raise ValueError(
            f"unknown backend={backend!r}; expected 'auto', 'loopty-c', "
            "'opencl', or 'numpy'"
        )
    if backend == "opencl":
        if queue is None:
            raise ValueError("backend='opencl' requires a PyOpenCL CommandQueue")
        _reject_out_of_order_queue(queue)
        return "opencl"
    if backend == "loopty-c":
        if not native_c_available():
            raise RuntimeError(
                "backend='loopty-c' requested but no C99 compiler is available"
            )
        return "loopty-c"
    if backend == "numpy":
        return "numpy"
    if queue is not None:
        _reject_out_of_order_queue(queue)
        return "opencl"
    return "loopty-c" if native_c_available() else "numpy"


def _clz64_portable(x: Any) -> Any:
    """Compute 64-bit leading-zero count using ``loopty.math.clz`` when present.

    Automatically uses Loopty's native ``clz`` intrinsic (lowering to
    ``__builtin_clzll`` on C and ``clz(long)`` on OpenCL) when available, and
    falls back to a bit-free 6-step halving chain on older Loopty versions.
    """
    if _HAS_LOOPTY_CLZ64:
        return lm.clz(x)
    # Portable bit-free fallback for non-negative int64 values.
    c0 = lm.where(x < 4294967296, 32, 0)
    x1 = lm.where(x < 4294967296, x, x // 4294967296)
    c1 = lm.where(x1 < 65536, 16, 0)
    x2 = lm.where(x1 < 65536, x1, x1 // 65536)
    c2 = lm.where(x2 < 256, 8, 0)
    x3 = lm.where(x2 < 256, x2, x2 // 256)
    c3 = lm.where(x3 < 16, 4, 0)
    x4 = lm.where(x3 < 16, x3, x3 // 16)
    c4 = lm.where(x4 < 4, 2, 0)
    x5 = lm.where(x4 < 4, x4, x4 // 4)
    c5 = lm.where(x5 < 2, 1, 0)
    return lm.where(x == 0, 64, c0 + c1 + c2 + c3 + c4 + c5)


# }}}


# {{{ Static lookup tables for Stage 2 colleague & List-1/2/3/4 queries


@lru_cache(maxsize=2)
def _colleague_lut(dim: int) -> tuple[np.ndarray, np.ndarray]:
    """Return static ``(parent_col_lut, child_oct_lut)`` of shape ``(2^d, 3^d)``.

    For a box at child octant ``oct`` (``0 .. 2^d - 1``, bit ``a`` giving
    parity along axis ``a``) and colleague slot ``s`` (``0 .. 3^d - 1`` in
    lexicographic order over ``delta in {-1, 0, +1}^d``), the same-level
    colleague at offset ``delta`` is child ``child_oct_lut[oct, s]`` of
    ``colleagues[parent(box), parent_col_lut[oct, s]]``.
    """
    d = _check_dim(dim)
    n_ch = 1 << d
    n_col = 3**d
    offsets = tuple(itertools.product((-1, 0, 1), repeat=d))
    off_to_slot: dict[tuple[int, ...], int] = {
        tuple(off): idx for idx, off in enumerate(offsets)
    }

    parent_col_lut = np.zeros((n_ch, n_col), dtype=np.int32)
    child_oct_lut = np.zeros((n_ch, n_col), dtype=np.int32)
    for oct_id in range(n_ch):
        o_bits = tuple((oct_id >> a) & 1 for a in range(d))
        for s_idx, delta in enumerate(offsets):
            p_delta = tuple((o_bits[a] + delta[a]) // 2 for a in range(d))
            c_bits = tuple((o_bits[a] + delta[a]) % 2 for a in range(d))
            parent_col_lut[oct_id, s_idx] = off_to_slot[p_delta]
            child_oct_lut[oct_id, s_idx] = sum(c_bits[a] << a for a in range(d))
    return parent_col_lut, child_oct_lut


@lru_cache(maxsize=2)
def _colleague_list2_lut(dim: int) -> tuple[np.ndarray, np.ndarray]:
    """Return static ``(pcol_slot_lut, coct_lut)`` of shape ``(2^d, 6^d - 3^d)``.

    Enumerates all same-level well-separated List-2 cousin slots for each child
    octant ``oct`` directly in terms of parent-colleague slot ``pcol_slot`` and
    child octant ``coct`` of that parent colleague — zero Morton hashing.
    """
    d = _check_dim(dim)
    n_ch = 1 << d
    n_slots = (6**d) - (3**d)
    p_offsets = tuple(itertools.product((-1, 0, 1), repeat=d))
    pcol_lut = np.zeros((n_ch, n_slots), dtype=np.int32)
    coct_lut = np.zeros((n_ch, n_slots), dtype=np.int32)
    for oct_id in range(n_ch):
        o_bits = tuple((oct_id >> a) & 1 for a in range(d))
        slot = 0
        for p_idx, dp in enumerate(p_offsets):
            for co in range(n_ch):
                q_bits = tuple((co >> a) & 1 for a in range(d))
                if (
                    max(abs(2 * dp[a] + q_bits[a] - o_bits[a]) for a in range(d))
                    >= 2
                ):
                    pcol_lut[oct_id, slot] = p_idx
                    coct_lut[oct_id, slot] = co
                    slot += 1
        assert slot == n_slots
    return pcol_lut, coct_lut


@lru_cache(maxsize=2)
def _colleague_list1_case_lut(
    dim: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Map every 2:1 List-1 case specification to direct colleague lookups.

    Returns ``(case_dlev, same_slot, coarser_slot_by_oct, finer_col_and_oct)``:
    - For ``dlev == 0``: ``same_slot[cid]`` is the colleague slot in ``0..3^d-1``.
    - For ``dlev == -1``: ``coarser_slot_by_oct[cid, oct]`` is the parent
      colleague slot if touching ``oct``, else ``-1``.
    - For ``dlev == +1``: ``finer_col_and_oct[cid]`` is ``(col_slot, child_oct)``
      giving the finer touching child directly from ``colleagues[b, col_slot]``.
    """
    d = _check_dim(dim)
    n_ch = 1 << d
    specs = list1_case_specs_for_dim(d)
    n_cases = len(specs)
    offsets = tuple(itertools.product((-1, 0, 1), repeat=d))
    off_to_slot: dict[tuple[int, ...], int] = {
        tuple(off): idx for idx, off in enumerate(offsets)
    }

    case_dlev = np.zeros(n_cases, dtype=np.int32)
    same_slot = np.full(n_cases, -1, dtype=np.int32)
    coarser_slot = np.full((n_cases, n_ch), -1, dtype=np.int32)
    finer_lookup = np.full((n_cases, 2), -1, dtype=np.int32)

    for cid, (dlev, off) in enumerate(specs):
        case_dlev[cid] = dlev
        if dlev == 0:
            same_slot[cid] = off_to_slot[off]
        elif dlev == -1:
            pslot = off_to_slot[off]
            for oct_id in range(n_ch):
                o_bits = tuple((oct_id >> a) & 1 for a in range(d))
                if all(off[a] * (2 * o_bits[a] - 1) >= 0 for a in range(d)):
                    coarser_slot[cid, oct_id] = pslot
        else:
            # Fine child at 2*c + off lies inside colleague at floor(off / 2),
            # at child octant (off % 2).
            col_off = tuple(off[a] // 2 for a in range(d))
            c_bits = tuple(off[a] % 2 for a in range(d))
            finer_lookup[cid, 0] = off_to_slot[col_off]
            finer_lookup[cid, 1] = sum(c_bits[a] << a for a in range(d))

    return case_dlev, same_slot, coarser_slot, finer_lookup


@lru_cache(maxsize=2)
def _colleague_list34_luts(
    dim: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return static LUTs for 2:1 List-3 (fine non-touching) and List-4.

    Returns ``(l3_col_slot, l3_child_oct, l4_non_touch_mask)`` where:
    - ``l3_col_slot``, ``l3_child_oct`` have length ``6^d - 4^d`` (36 in 2D,
      152 in 3D) enumerating every ``(colleague_slot, child_oct)`` of a
      non-center colleague that does NOT touch the target leaf.
    - ``l4_non_touch_mask`` has shape ``(2^d, 3^d)`` with ``1`` when parent
      colleague ``pslot`` does NOT touch child octant ``oct`` (and is non-zero).
    """
    d = _check_dim(dim)
    n_ch = 1 << d
    n_col = 3**d
    offsets = tuple(itertools.product((-1, 0, 1), repeat=d))

    l3_cols: list[int] = []
    l3_octs: list[int] = []
    for s_idx, delta in enumerate(offsets):
        if not any(delta):
            continue
        for co in range(n_ch):
            c_bits = tuple((co >> a) & 1 for a in range(d))
            fine_off = tuple(2 * delta[a] + c_bits[a] for a in range(d))
            # Touching fine children satisfy -1 <= fine_off[a] <= 2 for all a.
            if not all(-1 <= v <= 2 for v in fine_off):
                l3_cols.append(s_idx)
                l3_octs.append(co)

    l4_mask = np.zeros((n_ch, n_col), dtype=np.int32)
    for oct_id in range(n_ch):
        o_bits = tuple((oct_id >> a) & 1 for a in range(d))
        for p_idx, dp in enumerate(offsets):
            if not any(dp):
                continue
            touches = all(dp[a] * (2 * o_bits[a] - 1) >= 0 for a in range(d))
            if not touches:
                l4_mask[oct_id, p_idx] = 1

    return (
        np.asarray(l3_cols, dtype=np.int32),
        np.asarray(l3_octs, dtype=np.int32),
        l4_mask,
    )


# }}}


# {{{ Symbolic Loopty dimensions & pure tracing helpers

(
    n_pts_d,
    n_int_d,
    n_nodes_d,
    n_blocks_d,
    n_bins_d,
    n_boxes_d,
    n_lev_d,
    n_lev_boxes_d,
    n_col_d,
    n_ch_d,
    n_slots_d,
    n_leaves_d,
    n_query_d,
    dim_d,
    n_coeff_d,
    stack_cap_d,
    n_batch_d,
    emit_cnt_d,
) = dims(
    "n_pts_d n_int_d n_nodes_d n_blocks_d n_bins_d n_boxes_d n_lev_d "
    "n_lev_boxes_d n_col_d n_ch_d n_slots_d n_leaves_d n_query_d dim_d "
    "n_coeff_d stack_cap_d n_batch_d emit_cnt_d"
)


def _dilate_2d_29bit(x: Any, y: Any, lut2: Any) -> Any:
    """Bit-free 2D Morton dilation for 29-bit coordinates (58-bit int64)."""
    return (
        (lut2[x % 256] + 2 * lut2[y % 256])
        + 65536 * (lut2[(x // 256) % 256] + 2 * lut2[(y // 256) % 256])
        + 4294967296
        * (lut2[(x // 65536) % 256] + 2 * lut2[(y // 65536) % 256])
        + 281474976710656
        * (lut2[(x // 16777216) % 256] + 2 * lut2[(y // 16777216) % 256])
    )


def _dilate_3d_20bit(x: Any, y: Any, z: Any, lut3: Any) -> Any:
    """Bit-free 3D Morton dilation for 20-bit coordinates (60-bit int64)."""
    return (
        (lut3[x % 256] + 2 * lut3[y % 256] + 4 * lut3[z % 256])
        + 16777216
        * (
            lut3[(x // 256) % 256]
            + 2 * lut3[(y // 256) % 256]
            + 4 * lut3[(z // 256) % 256]
        )
        + 281474976710656
        * (
            lut3[(x // 65536) % 256]
            + 2 * lut3[(y // 65536) % 256]
            + 4 * lut3[(z // 65536) % 256]
        )
    )


def _karras_delta_expr(keys: Any, n_pts_sym: Any, i: Any, j: Any) -> Any:
    """Compute Karras (2012) longest-common-prefix ``delta(i, j)`` with tie-break."""
    in_b = (j >= 0) & (j < n_pts_sym)
    j_safe = lm.where(in_b, j, 0)
    ki = keys[i]
    kj = keys[j_safe]
    key_lcp = _clz64_portable(lm.bit_xor(ki, kj))
    tie_lcp = 64 + _clz64_portable(
        lm.bit_xor(lm.cast(i, np.int64), lm.cast(j_safe, np.int64))
    )
    return lm.where(in_b, lm.where(ki == kj, tie_lcp, key_lcp), -1)


# }}}


# {{{ Stage 1 Loopty @kernels: Morton encode, 8-bit Radix Sort, Blelloch Scan, Karras


@kernel
def device_morton_encode_2d_kernel(
    px: Arr[Fin[n_pts_d], np.float64],
    py: Arr[Fin[n_pts_d], np.float64],
    lut2: Arr[Fin[256], np.int64],
    out_keys: Arr[Fin[n_pts_d], np.int64],
    out_vals: Arr[Fin[n_pts_d], np.int32],
    orig_x: np.float64,
    orig_y: np.float64,
    inv_ext: np.float64,
    grid_scale: np.float64,
    max_coord: Int,
):
    """Encode 2D particle coordinates into 58-bit int64 Morton keys on device."""
    for i in px.dom:
        rx = lm.cast(lm.floor((px[i] - orig_x) * inv_ext * grid_scale), np.int64)
        ry = lm.cast(lm.floor((py[i] - orig_y) * inv_ext * grid_scale), np.int64)
        cx = lm.where(rx < 0, 0, lm.where(rx > max_coord, max_coord, rx))
        cy = lm.where(ry < 0, 0, lm.where(ry > max_coord, max_coord, ry))
        out_keys[i] = _dilate_2d_29bit(cx, cy, lut2)
        out_vals[i] = i


@kernel
def device_morton_encode_3d_kernel(
    px: Arr[Fin[n_pts_d], np.float64],
    py: Arr[Fin[n_pts_d], np.float64],
    pz: Arr[Fin[n_pts_d], np.float64],
    lut3: Arr[Fin[256], np.int64],
    out_keys: Arr[Fin[n_pts_d], np.int64],
    out_vals: Arr[Fin[n_pts_d], np.int32],
    orig_x: np.float64,
    orig_y: np.float64,
    orig_z: np.float64,
    inv_ext: np.float64,
    grid_scale: np.float64,
    max_coord: Int,
):
    """Encode 3D particle coordinates into 60-bit int64 Morton keys on device."""
    for i in px.dom:
        rx = lm.cast(lm.floor((px[i] - orig_x) * inv_ext * grid_scale), np.int64)
        ry = lm.cast(lm.floor((py[i] - orig_y) * inv_ext * grid_scale), np.int64)
        rz = lm.cast(lm.floor((pz[i] - orig_z) * inv_ext * grid_scale), np.int64)
        cx = lm.where(rx < 0, 0, lm.where(rx > max_coord, max_coord, rx))
        cy = lm.where(ry < 0, 0, lm.where(ry > max_coord, max_coord, ry))
        cz = lm.where(rz < 0, 0, lm.where(rz > max_coord, max_coord, rz))
        out_keys[i] = _dilate_3d_20bit(cx, cy, cz, lut3)
        out_vals[i] = i


@kernel(non_polyhedral=True)
def radix_histogram_8bit_kernel(
    keys: Arr[Fin[n_pts_d], np.int64],
    hist: Arr[Fin[n_bins_d], Fin[n_blocks_d], np.int32],
    blk_len: Nat,
    shift_bits: Int,
    *,
    block_stride: Const[int] = 1024,
):
    """Build per-block 256-bin 8-bit radix histogram in transposed layout."""
    for b in Fin[n_blocks_d]:
        for bin_i in Fin[n_bins_d]:
            hist[bin_i, b] = 0
        for off in Fin[blk_len]:
            idx = b * block_stride + off
            if off < block_stride and idx < n_pts_d and n_bins_d > 0:
                d = lm.bit_and(lm.rshift(keys[idx], shift_bits), 255)
                d_safe = lm.where((d >= 0) & (d < n_bins_d), d, 0)
                hist[d_safe, b] = hist[d_safe, b] + 1


@kernel
def blelloch_scan_blocks_i32_kernel(
    inp: Arr[Fin[n_pts_d], np.int32],
    out: Arr[Fin[n_pts_d], np.int32],
    block_sums: Arr[Fin[n_blocks_d], np.int32],
    blk_len: Nat,
    *,
    block_stride: Const[int] = 256,
):
    """Compute per-block exclusive prefix sum and block totals (int32)."""
    for b in Fin[n_blocks_d]:
        block_sums[b] = 0
        for off in Fin[blk_len]:
            idx = b * block_stride + off
            if off < block_stride and idx < n_pts_d:
                cur = block_sums[b]
                out[idx] = cur
                block_sums[b] = cur + inp[idx]


@kernel
def blelloch_add_offsets_i32_kernel(
    data: Arr[Fin[n_pts_d], np.int32],
    block_offsets: Arr[Fin[n_blocks_d], np.int32],
    *,
    block_stride: Const[int] = 256,
):
    """Add scanned block offsets to every element in parallel (int32)."""
    for i in data.dom:
        b = i // block_stride
        if b < n_blocks_d:
            data[i] = data[i] + block_offsets[b]


@kernel(non_polyhedral=True)
def radix_compute_pos_8bit_kernel(
    in_keys: Arr[Fin[n_pts_d], np.int64],
    offsets: Arr[Fin[n_bins_d], Fin[n_blocks_d], np.int32],
    out_pos: Arr[Fin[n_pts_d], np.int32],
    blk_len: Nat,
    shift_bits: Int,
    *,
    block_stride: Const[int] = 1024,
):
    """Compute stable global scatter positions from scanned per-block offsets."""
    for b in Fin[n_blocks_d]:
        for off in Fin[blk_len]:
            idx = b * block_stride + off
            if off < block_stride and idx < n_pts_d and n_bins_d > 0:
                d = lm.bit_and(lm.rshift(in_keys[idx], shift_bits), 255)
                d_safe = lm.where((d >= 0) & (d < n_bins_d), d, 0)
                pos = offsets[d_safe, b]
                out_pos[idx] = pos
                offsets[d_safe, b] = pos + 1


@kernel
def radix_apply_scatter_kernel(
    in_keys: Arr[Fin[n_pts_d], np.int64],
    in_vals: Arr[Fin[n_pts_d], np.int32],
    pos: Arr[Fin[n_pts_d], Distinct[Fin[n_pts_d]]],
    out_keys: Arr[Fin[n_pts_d], np.int64],
    out_vals: Arr[Fin[n_pts_d], np.int32],
):
    """Scatter ``(key, value)`` pairs using disjoint destination positions."""
    for i in in_keys.dom:
        p = pos[i]
        out_keys[p] = in_keys[i]
        out_vals[p] = in_vals[i]


@kernel
def karras_radix_tree_kernel(
    keys: Arr[Fin[n_pts_d], np.int64],
    out_left: Arr[Fin[n_int_d], np.int32],
    out_right: Arr[Fin[n_int_d], np.int32],
    out_left_leaf: Arr[Fin[n_int_d], np.int32],
    out_right_leaf: Arr[Fin[n_int_d], np.int32],
    out_delta: Arr[Fin[n_int_d], np.int32],
    out_lo: Arr[Fin[n_int_d], np.int32],
    out_hi: Arr[Fin[n_int_d], np.int32],
    n_log: Nat,
):
    """Construct Karras (2012) binary radix tree over sorted 64-bit Morton keys.

    Stores intermediate search registers inside the output buffers so both
    Native-C and OpenCL backends execute with O(1) per-thread registers and
    zero stack VLAs even for millions of particles.
    """
    for i in out_left.dom:
        if i < n_pts_d and n_pts_d > 1:
            d_plus = _karras_delta_expr(keys, n_pts_d, i, i + 1)
            d_minus = _karras_delta_expr(keys, n_pts_d, i, i - 1)
            out_left[i] = lm.where(d_plus > d_minus, 1, -1)
            out_right[i] = lm.where(d_plus > d_minus, d_minus, d_plus)
            out_lo[i] = 2
            for _e in Fin[n_log]:
                lm_cur = out_lo[i]
                d_dir = out_left[i]
                d_min = out_right[i]
                out_lo[i] = lm.where(
                    _karras_delta_expr(keys, n_pts_d, i, i + lm_cur * d_dir)
                    > d_min,
                    lm_cur * 2,
                    lm_cur,
                )
            out_hi[i] = out_lo[i] // 2
            out_lo[i] = 0
            for _b1 in Fin[n_log]:
                tc = out_hi[i]
                lc = out_lo[i]
                d_dir = out_left[i]
                d_min = out_right[i]
                cond1 = (tc >= 1) & (
                    _karras_delta_expr(keys, n_pts_d, i, i + (lc + tc) * d_dir)
                    > d_min
                )
                out_lo[i] = lm.where(cond1, lc + tc, lc)
                out_hi[i] = tc // 2
            j_end = i + out_lo[i] * out_left[i]
            out_delta[i] = _karras_delta_expr(keys, n_pts_d, i, j_end)
            out_left_leaf[i] = 0
            out_right_leaf[i] = (out_lo[i] + 1) // 2
            for _b2 in Fin[n_log]:
                tsc = out_right_leaf[i]
                sc = out_left_leaf[i]
                d_dir = out_left[i]
                d_node = out_delta[i]
                cond2 = (tsc >= 1) & (
                    _karras_delta_expr(keys, n_pts_d, i, i + (sc + tsc) * d_dir)
                    > d_node
                )
                out_left_leaf[i] = lm.where(cond2, sc + tsc, sc)
                out_right_leaf[i] = lm.where(tsc > 1, (tsc + 1) // 2, 0)
            out_hi[i] = i + out_lo[i] * out_left[i]
            out_right[i] = (
                i
                + out_left_leaf[i] * out_left[i]
                + lm.where(out_left[i] < 0, -1, 0)
            )
            out_left[i] = out_right[i]
            out_right[i] = out_left[i] + 1
            out_lo[i] = lm.where(i < out_hi[i], i, out_hi[i])
            out_hi[i] = lm.where(i > out_hi[i], i, out_hi[i])
            out_left_leaf[i] = lm.where(out_lo[i] == out_left[i], 1, 0)
            out_right_leaf[i] = lm.where(out_hi[i] == out_right[i], 1, 0)


@kernel
def iota_i32_kernel(out: Arr[Fin[n_pts_d], np.int32]):
    """Fill ``out[i] = i`` on device."""
    for i in out.dom:
        out[i] = i


@kernel
def karras_scatter_parents_side_kernel(
    child_ids: Arr[Fin[n_int_d], Distinct[Fin[n_pts_d]]],
    is_leaf: Arr[Fin[n_int_d], np.int32],
    internal_parent: Arr[Fin[n_int_d], np.int32],
    leaf_parent: Arr[Fin[n_pts_d], np.int32],
):
    """Scatter Karras parent pointers for one child side (left or right).

    Every Karras internal node owns a distinct split index ``gamma`` (left)
    and ``gamma + 1`` (right), so ``child_ids`` is ``Distinct`` and every write
    to ``internal_parent`` and ``leaf_parent`` is provably race-free.
    """
    for i in child_ids.dom:
        c = child_ids[i]
        if is_leaf[i] == 1:
            leaf_parent[c] = i
        elif c < n_int_d:
            internal_parent[c] = i


@kernel(non_polyhedral=True)
def karras_resolve_oct_rep_kernel(
    k_delta: Arr[Fin[n_int_d], np.int32],
    k_parent: Arr[Fin[n_int_d], np.int32],
    out_lev: Arr[Fin[n_int_d], np.int32],
    out_rep: Arr[Fin[n_int_d], np.int32],
    dim_val: Int,
    pad_bits: Int,
    max_level: Int,
):
    """Compute octree level and canonical octree representative per Karras node.

    Because at most ``dim`` binary Karras hops share the same octree level,
    two parent hops suffice for 2D/3D with zero unbounded loops.
    """
    for i in k_delta.dom:
        rl = (k_delta[i] - pad_bits) // dim_val
        out_lev[i] = lm.where(rl < 0, 0, lm.where(rl > max_level, max_level, rl))
        out_rep[i] = i
        for _hop in Fin[2]:
            cur = out_rep[i]
            cur_s = lm.where((cur >= 0) & (cur < n_int_d), cur, 0)
            par = k_parent[cur_s]
            par_s = lm.where((par >= 0) & (par < n_int_d), par, 0)
            prl = (k_delta[par_s] - pad_bits) // dim_val
            plev = lm.where(prl < 0, 0, lm.where(prl > max_level, max_level, prl))
            out_rep[i] = lm.where((cur > 0) & (plev == out_lev[i]), par_s, cur)


@kernel(non_polyhedral=True)
def karras_count_octree_boxes_kernel(
    k_lev: Arr[Fin[n_int_d], np.int32],
    k_rep: Arr[Fin[n_int_d], np.int32],
    k_lo: Arr[Fin[n_int_d], np.int32],
    k_hi: Arr[Fin[n_int_d], np.int32],
    k_parent: Arr[Fin[n_int_d], np.int32],
    leaf_parent: Arr[Fin[n_pts_d], np.int32],
    out_emit_cnt: Arr[Fin[n_nodes_d], np.int32],
    out_start_lev: Arr[Fin[n_nodes_d], np.int32],
    out_p_lo: Arr[Fin[n_nodes_d], np.int32],
    out_p_hi: Arr[Fin[n_nodes_d], np.int32],
    max_level: Int,
    max_ppl: Int,
):
    """Count octree/quadtree boxes emitted by each Karras internal or leaf node."""
    for idx in out_emit_cnt.dom:
        if (idx < n_int_d) & (n_int_d > 0):
            lev_u = k_lev[idx]
            cnt_u = k_hi[idx] - k_lo[idx] + 1
            p0 = k_parent[idx]
            p0_s = lm.where((p0 >= 0) & (p0 < n_int_d), p0, 0)
            p0_lev = k_lev[p0_s]
            rep_id = k_rep[p0_s]
            rep_s = lm.where((rep_id >= 0) & (rep_id < n_int_d), rep_id, 0)
            p_cnt = k_hi[rep_s] - k_lo[rep_s] + 1
            active = (p0_lev < lev_u) & (p0_lev < max_level) & (p_cnt > max_ppl)
            out_emit_cnt[idx] = lm.where(
                idx == 0,
                lm.where(cnt_u <= max_ppl, 1, lev_u + 1),
                lm.where(active, lm.where(cnt_u <= max_ppl, 1, lev_u - p0_lev), 0),
            )
            out_start_lev[idx] = lm.where(
                idx == 0, 0, lm.where(active, p0_lev + 1, 0)
            )
            out_p_lo[idx] = k_lo[idx]
            out_p_hi[idx] = k_hi[idx]
        else:
            leaf_i = idx - n_int_d
            if (leaf_i >= 0) & (leaf_i < n_pts_d) & (n_int_d > 0):
                p0 = leaf_parent[leaf_i]
                p0_s = lm.where((p0 >= 0) & (p0 < n_int_d), p0, 0)
                p0_lev = k_lev[p0_s]
                rep_id = k_rep[p0_s]
                rep_s = lm.where((rep_id >= 0) & (rep_id < n_int_d), rep_id, 0)
                p_cnt = k_hi[rep_s] - k_lo[rep_s] + 1
                active_l = (p0_lev < max_level) & (p_cnt > max_ppl)
                out_emit_cnt[idx] = lm.where(active_l, 1, 0)
                out_start_lev[idx] = lm.where(active_l, p0_lev + 1, 0)
                out_p_lo[idx] = leaf_i
                out_p_hi[idx] = leaf_i
            else:
                out_emit_cnt[idx] = 0
                out_start_lev[idx] = 0
                out_p_lo[idx] = 0
                out_p_hi[idx] = 0


@kernel
def karras_emit_octree_boxes_kernel(
    emit_cnt_d: Arr[Fin[n_nodes_d], Nat],
    start_lev: Arr[Fin[n_nodes_d], np.int32],
    p_lo: Arr[Fin[n_nodes_d], np.int32],
    p_hi: Arr[Fin[n_nodes_d], np.int32],
    out_sort_keys: Arr[Fin[n_nodes_d], Fin[emit_cnt_d], np.int64],
    out_levels: Arr[Fin[n_nodes_d], Fin[emit_cnt_d], np.int32],
    out_starts: Arr[Fin[n_nodes_d], Fin[emit_cnt_d], np.int64],
    out_ends: Arr[Fin[n_nodes_d], Fin[emit_cnt_d], np.int64],
):
    """Emit unsorted octree boxes into ragged CSR buffers via ``loopty.Rows``."""
    for idx in emit_cnt_d.dom:
        slev = start_lev[idx]
        lo64 = lm.cast(p_lo[idx], np.int64)
        hi64 = lm.cast(p_hi[idx], np.int64) + 1
        for k in out_sort_keys.dom[idx]:
            lv = slev + k
            out_sort_keys[idx, k] = lm.lshift(lm.cast(lv, np.int64), 32) + lo64
            out_levels[idx, k] = lv
            out_starts[idx, k] = lo64
            out_ends[idx, k] = hi64


@kernel(non_polyhedral=True)
def octree_gather_and_geom_kernel(
    order: Arr[Fin[n_boxes_d], Fin[n_boxes_d]],
    raw_levels: Arr[Fin[n_boxes_d], np.int32],
    raw_starts: Arr[Fin[n_boxes_d], np.int64],
    raw_ends: Arr[Fin[n_boxes_d], np.int64],
    sorted_morton: Arr[Fin[n_pts_d], np.int64],
    out_levels: Arr[Fin[n_boxes_d], np.int32],
    out_starts: Arr[Fin[n_boxes_d], np.int64],
    out_ends: Arr[Fin[n_boxes_d], np.int64],
    out_coords: Arr[Fin[n_boxes_d], Fin[dim_d], np.int64],
    out_centers: Arr[Fin[dim_d], Fin[n_boxes_d], np.float64],
    out_child_octant: Arr[Fin[n_boxes_d], np.int32],
    root_origin: Arr[Fin[dim_d], np.float64],
    root_extent: np.float64,
    n_bits_axis: Nat,
):
    """Gather level-Morton-sorted boxes and decode integer coords and centers."""
    for b in order.dom:
        src = order[b]
        lv = raw_levels[src]
        st = raw_starts[src]
        en = raw_ends[src]
        out_levels[b] = lv
        out_starts[b] = st
        out_ends[b] = en
        st_safe = lm.where((st >= 0) & (st < n_pts_d), st, 0)
        code = sorted_morton[st_safe]
        shift_lv = (n_bits_axis - lv) * dim_d
        code_lv = lm.where(
            lv > 0,
            lm.rshift(code, lm.where(shift_lv > 0, shift_lv, 0)),
            lm.cast(0, np.int64),
        )
        h = root_extent / lm.cast(lm.lshift(lm.cast(1, np.int64), lv), np.float64)
        for ax in Fin[dim_d]:
            c_ax = reduce_sum(
                lm.lshift(
                    lm.bit_and(lm.rshift(code_lv, bit * dim_d + ax), 1), bit
                )
                for bit in Fin[n_bits_axis]
            )
            out_coords[b, ax] = c_ax
            out_centers[ax, b] = (
                root_origin[ax] + (lm.cast(c_ax, np.float64) + 0.5) * h
            )
        oct_val = reduce_sum(
            lm.lshift(lm.bit_and(lm.rshift(code_lv, ax2), 1), ax2)
            for ax2 in Fin[dim_d]
        )
        out_child_octant[b] = lm.cast(oct_val, np.int32)


@kernel(non_polyhedral=True)
def octree_link_parents_kernel(
    box_levels: Arr[Fin[n_boxes_d], Fin[n_lev_d]],
    box_starts: Arr[Fin[n_boxes_d], np.int64],
    child_octant: Arr[Fin[n_boxes_d], Fin[8]],
    level_starts: Arr[Fin[n_lev_d], np.int32],
    out_parents: Arr[Fin[n_boxes_d], np.int32],
    out_child_flat_slot: Arr[Fin[n_boxes_d], np.int32],
    out_lo_tmp: Arr[Fin[n_boxes_d], np.int32],
    out_hi_tmp: Arr[Fin[n_boxes_d], np.int32],
    n_log: Nat,
):
    """Find each box's parent via parallel binary search and compute child slot."""
    for b in box_levels.dom:
        lv = box_levels[b]
        if lv == 0:
            out_parents[b] = 0
            out_child_flat_slot[b] = 0
            out_lo_tmp[b] = 0
            out_hi_tmp[b] = 0
        elif lv >= 1 and lv < n_lev_d:
            p_lev_s = lm.where(lv >= 1, lv - 1, 0)
            p_base = level_starts[p_lev_s]
            hi_lim = level_starts[lv]
            span = hi_lim - p_base
            out_lo_tmp[b] = p_base
            out_hi_tmp[b] = lm.where(span > 1, (span + 1) // 2, 0)
            st_b = box_starts[b]
            for _step in Fin[n_log]:
                step = out_hi_tmp[b]
                cand = out_lo_tmp[b] + step
                cand_s = lm.where((cand >= 0) & (cand < n_boxes_d), cand, 0)
                go_right = (
                    (step >= 1)
                    & (cand < hi_lim)
                    & (box_starts[cand_s] <= st_b)
                )
                out_lo_tmp[b] = lm.where(go_right, cand, out_lo_tmp[b])
                out_hi_tmp[b] = lm.where(step > 1, (step + 1) // 2, 0)
            p = out_lo_tmp[b]
            out_parents[b] = p
            out_child_flat_slot[b] = child_octant[b] * n_boxes_d + p
        else:
            out_parents[b] = 0
            out_child_flat_slot[b] = 0


@kernel
def scatter_children_unique_kernel(
    flat_slots: Arr[Fin[n_lev_boxes_d], Distinct[Fin[n_slots_d]]],
    box_ids: Arr[Fin[n_lev_boxes_d], np.int32],
    children_flat: Arr[Fin[n_slots_d], np.int32],
):
    """Scatter non-root box IDs into unique ``children[oct, parent]`` slots."""
    for i in flat_slots.dom:
        children_flat[flat_slots[i]] = box_ids[i]


@kernel
def reorder_points_kernel(
    pts_in: Arr[Fin[n_pts_d], Fin[dim_d], np.float64],
    perm: Arr[Fin[n_pts_d], Fin[n_pts_d]],
    pts_out: Arr[Fin[n_pts_d], Fin[dim_d], np.float64],
):
    """Gather particle coordinates into Morton-sorted order on device."""
    for i in perm.dom:
        src = perm[i]
        for ax in Fin[dim_d]:
            pts_out[i, ax] = pts_in[src, ax]


# }}}


# {{{ Stage 2 Loopty @kernels: Top-Down Colleague[3^d] Table & Zero-CSR Queries


@kernel(non_polyhedral=True)
def colleague_build_level_kernel(
    level_boxes: Arr[Fin[n_lev_boxes_d], Fin[n_boxes_d]],
    parents: Arr[Fin[n_boxes_d], Fin[n_boxes_d]],
    child_octant: Arr[Fin[n_boxes_d], Fin[n_ch_d]],
    children: Arr[Fin[n_ch_d], Fin[n_boxes_d], np.int32],
    parent_col_lut: Arr[Fin[n_ch_d], Fin[n_col_d], Fin[n_col_d]],
    child_oct_lut: Arr[Fin[n_ch_d], Fin[n_col_d], Fin[n_ch_d]],
    colleagues_in: Arr[Fin[n_boxes_d], Fin[n_col_d], np.int32],
    colleagues_out: Arr[Fin[n_lev_boxes_d], Fin[n_col_d], np.int32],
):
    """Fill one tree level of ``colleagues[box, 0..3^d-1]`` directly top-down.

    Uses only ``colleagues[parent(box), parent_col_lut[oct, s]]`` and
    ``children[child_oct_lut[oct, s], parent_colleague]`` — zero Morton
    re-encoding, zero hash probing, and 1-cycle lookup per slot.
    """
    for i in level_boxes.dom:
        b = level_boxes[i]
        p = parents[b]
        oct_b = child_octant[b]
        for s in Fin[n_col_d]:
            p_slot = parent_col_lut[oct_b, s]
            c_oct = child_oct_lut[oct_b, s]
            p_nbr = colleagues_in[p, p_slot]
            p_ok = (p_nbr >= 0) & (p_nbr < n_boxes_d)
            p_nbr_s = lm.where(p_ok, p_nbr, 0)
            ch = children[c_oct, p_nbr_s]
            colleagues_out[i, s] = lm.where(p_ok & (ch > 0), ch, -1)


@kernel(non_polyhedral=True)
def colleague_list1_case_kernel(
    leaf_ids: Arr[Fin[n_leaves_d], Fin[n_boxes_d]],
    box_levels: Arr[Fin[n_boxes_d], np.int32],
    parents: Arr[Fin[n_boxes_d], Fin[n_boxes_d]],
    child_octant: Arr[Fin[n_boxes_d], Fin[n_ch_d]],
    children: Arr[Fin[n_ch_d], Fin[n_boxes_d], np.int32],
    is_leaf: Arr[Fin[n_boxes_d], np.int32],
    colleagues: Arr[Fin[n_boxes_d], Fin[n_col_d], np.int32],
    coarser_slot_by_oct: Arr[Fin[n_ch_d], np.int32],
    out_hit_sbox: Arr[Fin[n_leaves_d], np.int32],
    case_dlev: Int,
    same_slot: Int,
    fine_col_slot: Int,
    fine_child_oct: Int,
):
    """Query one 2:1 List-1 stencil case directly from ``colleagues`` (0 hashing)."""
    for i in leaf_ids.dom:
        t = leaf_ids[i]
        if case_dlev == 0:
            if same_slot >= 0 and same_slot < n_col_d:
                c = colleagues[t, same_slot]
                c_s = lm.where((c >= 0) & (c < n_boxes_d), c, 0)
                out_hit_sbox[i] = lm.where(
                    (c >= 0) & (c < n_boxes_d) & (is_leaf[c_s] == 1), c, -1
                )
            else:
                out_hit_sbox[i] = -1
        elif case_dlev == -1:
            lv = box_levels[t]
            oct_t = child_octant[t]
            pslot = coarser_slot_by_oct[oct_t]
            if lv >= 1 and pslot >= 0 and pslot < n_col_d:
                p = parents[t]
                q = colleagues[p, pslot]
                q_s = lm.where((q >= 0) & (q < n_boxes_d), q, 0)
                out_hit_sbox[i] = lm.where(
                    (q >= 0) & (q < n_boxes_d) & (is_leaf[q_s] == 1), q, -1
                )
            else:
                out_hit_sbox[i] = -1
        elif (
            fine_col_slot >= 0
            and fine_col_slot < n_col_d
            and fine_child_oct >= 0
            and fine_child_oct < n_ch_d
        ):
            c = colleagues[t, fine_col_slot]
            if c >= 0 and c < n_boxes_d:
                ch = children[fine_child_oct, c]
                ch_s = lm.where((ch > 0) & (ch < n_boxes_d), ch, 0)
                out_hit_sbox[i] = lm.where(
                    (ch > 0) & (ch < n_boxes_d) & (is_leaf[ch_s] == 1), ch, -1
                )
            else:
                out_hit_sbox[i] = -1
        else:
            out_hit_sbox[i] = -1


@kernel(non_polyhedral=True)
def colleague_list2_query_kernel(
    query_boxes: Arr[Fin[n_query_d], Fin[n_boxes_d]],
    box_levels: Arr[Fin[n_boxes_d], np.int32],
    parents: Arr[Fin[n_boxes_d], Fin[n_boxes_d]],
    child_octant: Arr[Fin[n_boxes_d], Fin[n_ch_d]],
    children: Arr[Fin[n_ch_d], Fin[n_boxes_d], np.int32],
    colleagues: Arr[Fin[n_boxes_d], Fin[n_col_d], np.int32],
    pcol_lut: Arr[Fin[n_ch_d], Fin[n_slots_d], Fin[n_col_d]],
    coct_lut: Arr[Fin[n_ch_d], Fin[n_slots_d], Fin[n_ch_d]],
    out_sboxes: Arr[Fin[n_query_d], Fin[n_slots_d], np.int32],
):
    """Query all List-2 well-separated cousins directly from ``colleagues``."""
    for qi in query_boxes.dom:
        b = query_boxes[qi]
        lv = box_levels[b]
        p = parents[b]
        oct_b = child_octant[b]
        for slot in Fin[n_slots_d]:
            if lv >= 1:
                pslot = pcol_lut[oct_b, slot]
                co = coct_lut[oct_b, slot]
                p_nbr = colleagues[p, pslot]
                if p_nbr >= 0 and p_nbr < n_boxes_d:
                    ch = children[co, p_nbr]
                    out_sboxes[qi, slot] = lm.where(ch > 0, ch, -1)
                else:
                    out_sboxes[qi, slot] = -1
            else:
                out_sboxes[qi, slot] = -1


# }}}


# {{{ Stage 3 Loopty @kernels: 32-Lane Cooperative Fused Dual-Tree Walk (Bonsai++)


@kernel(non_polyhedral=True)
def coop_ballot_mac_step_kernel(
    target_leaves: Arr[Fin[n_leaves_d], Fin[n_boxes_d]],
    box_centers: Arr[Fin[dim_d], Fin[n_boxes_d], np.float64],
    box_radii: Arr[Fin[n_boxes_d], np.float64],
    packed_children: Arr[Fin[n_boxes_d], Fin[n_ch_d], np.int32],
    child_counts: Arr[Fin[n_boxes_d], np.int32],
    stk_in: Arr[Fin[n_leaves_d], Fin[stack_cap_d], np.int32],
    top_in: Arr[Fin[n_leaves_d], np.int32],
    stk_out: Arr[Fin[n_leaves_d], Fin[stack_cap_d], np.int32],
    top_out: Arr[Fin[n_leaves_d], np.int32],
    out_far: Arr[Fin[n_leaves_d], Fin[n_batch_d], np.int32],
    out_n_far: Arr[Fin[n_leaves_d], np.int32],
    out_p2p: Arr[Fin[n_leaves_d], Fin[n_batch_d], np.int32],
    out_n_p2p: Arr[Fin[n_leaves_d], np.int32],
    out_overflow: Arr[Fin[n_leaves_d], np.int32],
    inv_theta: np.float64,
    lanes: Nat,
):
    """Execute one 32-lane cooperative MAC test & portable ``__local`` ballot step.

    One 32-lane cooperative group processes each target leaf ``g``. Up to 32
    candidate source boxes are popped from the bounded stack, classified in
    parallel via the multipole acceptance criterion (MAC), compacted via a
    portable 32-lane ``__local`` ballot prefix-sum into ``out_far`` (M2P) and
    ``out_p2p`` (direct P2P), and non-leaf unaccepted sources push their
    children onto ``stk_out`` (switching to DFS pop-1 whenever
    ``top > stack_cap_d - 64`` and flagging ``out_overflow[g] = 1`` if a
    degenerate tree ever requires more than ``stack_cap_d`` slots).
    """
    cand_p = scratch((target_leaves.dom, Fin[lanes]), dtype=np.int32)
    cand = scratch((target_leaves.dom, Fin[lanes]), dtype=np.int32)
    cls = scratch((target_leaves.dom, Fin[lanes]), dtype=np.int32)
    far_off = scratch((target_leaves.dom, Fin[lanes]), dtype=np.int32)
    p2p_off = scratch((target_leaves.dom, Fin[lanes]), dtype=np.int32)
    push_off = scratch((target_leaves.dom, Fin[lanes]), dtype=np.int32)
    for g in target_leaves.dom:
        t = target_leaves[g]
        tp = top_in[g]
        # Switch to strict DFS pop-1 with 64 slots of headroom before stack_cap_d.
        pop_cap = lm.where(tp > stack_cap_d - 64, 1, lm.where(tp > 4, 4, tp))
        bt = lm.where(tp > pop_cap, tp - pop_cap, 0)
        rt = box_radii[t]
        # 32 lanes pop up to pop_cap * n_ch_d (<= 32) candidate boxes in parallel!
        for tid in Fin[lanes]:
            nch_safe = lm.where(n_ch_d > 0, n_ch_d, 1)
            p_idx = tid // nch_safe
            c_idx = tid % nch_safe
            active_lane = (tp > 0) & (p_idx < pop_cap) & (n_ch_d > 0)
            p_slot = bt + p_idx
            p_slot_s = lm.where(
                active_lane & (p_slot >= 0) & (p_slot < stack_cap_d),
                p_slot,
                0,
            )
            parent_s = lm.where(
                active_lane & (stack_cap_d > 0), stk_in[g, p_slot_s], -1
            )
            ps_s = lm.where(
                (parent_s >= 0) & (parent_s < n_boxes_d), parent_s, 0
            )
            n_ch_s = lm.where(n_boxes_d > 0, child_counts[ps_s], 0)
            c_idx_s = lm.where((c_idx >= 0) & (c_idx < n_ch_d), c_idx, 0)
            ch_val = lm.where(
                (n_boxes_d > 0) & (n_ch_d > 0),
                packed_children[ps_s, c_idx_s],
                -1,
            )
            cand_p[g, tid] = lm.where(
                active_lane,
                lm.where(
                    n_ch_s == 0,
                    lm.where(c_idx == 0, parent_s, -1),
                    lm.where(c_idx < n_ch_s, ch_val, -1),
                ),
                -1,
            )
            s_cand = cand_p[g, tid]
            cand[g, tid] = s_cand
            sc_valid = (s_cand >= 0) & (s_cand < n_boxes_d)
            sc_s = lm.where(sc_valid, s_cand, 0)
            d2 = reduce_sum(
                (box_centers[ax, t] - box_centers[ax, sc_s])
                * (box_centers[ax, t] - box_centers[ax, sc_s])
                for ax in Fin[dim_d]
            )
            rs = box_radii[sc_s]
            thresh = rt + rs * inv_theta
            accepted = (s_cand != t) & (d2 >= thresh * thresh)
            is_lf = child_counts[sc_s] == 0
            cls[g, tid] = lm.where(
                sc_valid, lm.where(accepted, 1, lm.where(is_lf, 2, 3)), 0
            )

        # Portable 32-lane __local ballot exclusive prefix sums for FAR, P2P, PUSH
        for l_i in Fin[lanes]:
            far_off[g, l_i] = reduce_sum(
                lm.where((k < l_i) & (cls[g, k] == 1), 1, 0) for k in Fin[lanes]
            )
            p2p_off[g, l_i] = reduce_sum(
                lm.where((k < l_i) & (cls[g, k] == 2), 1, 0) for k in Fin[lanes]
            )
            push_off[g, l_i] = reduce_sum(
                lm.where((k < l_i) & (cls[g, k] == 3), 1, 0) for k in Fin[lanes]
            )

        # Compact FAR & P2P lists across all 32 lanes
        for t_out in out_far.dom[g]:
            out_far[g, t_out] = (
                reduce_sum(
                    lm.where(
                        (cls[g, j] == 1) & (far_off[g, j] == t_out),
                        cand[g, j] + 1,
                        0,
                    )
                    for j in Fin[lanes]
                )
                - 1
            )
            out_p2p[g, t_out] = (
                reduce_sum(
                    lm.where(
                        (cls[g, j] == 2) & (p2p_off[g, j] == t_out),
                        cand[g, j] + 1,
                        0,
                    )
                    for j in Fin[lanes]
                )
                - 1
            )

        # Write remaining stack + compacted descending boxes into stk_out
        for s_i in stk_out.dom[g]:
            pushed = (
                reduce_sum(
                    lm.where(
                        (cls[g, j2] == 3) & (bt + push_off[g, j2] == s_i),
                        cand[g, j2] + 1,
                        0,
                    )
                    for j2 in Fin[lanes]
                )
                - 1
            )
            stk_out[g, s_i] = lm.where(s_i < bt, stk_in[g, s_i], pushed)

        for t_stat in Fin[lanes]:
            if t_stat == 0:
                out_n_far[g] = reduce_sum(
                    lm.where(cls[g, j3] == 1, 1, 0) for j3 in Fin[lanes]
                )
                out_n_p2p[g] = reduce_sum(
                    lm.where(cls[g, j4] == 2, 1, 0) for j4 in Fin[lanes]
                )
                n_push_tot = reduce_sum(
                    lm.where(cls[g, j5] == 3, 1, 0) for j5 in Fin[lanes]
                )
                nxt_tp = bt + n_push_tot
                out_overflow[g] = lm.where(
                    (tp > 0) & (nxt_tp > stack_cap_d), 1, 0
                )
                top_out[g] = lm.where(
                    tp > 0, lm.where(nxt_tp < stack_cap_d, nxt_tp, stack_cap_d), 0
                )


@kernel(non_polyhedral=True)
def fused_p2p_laplace_3d_kernel(
    target_pts: Arr[Fin[n_query_d], Distinct[Fin[n_pts_d]]],
    pt_leaf_slot: Arr[Fin[n_query_d], Fin[n_leaves_d]],
    p2p_boxes: Arr[Fin[n_leaves_d], Fin[n_batch_d], np.int32],
    n_p2p: Arr[Fin[n_leaves_d], np.int32],
    box_starts: Arr[Fin[n_boxes_d], np.int64],
    box_ends: Arr[Fin[n_boxes_d], np.int64],
    pts_x: Arr[Fin[n_pts_d], np.float64],
    pts_y: Arr[Fin[n_pts_d], np.float64],
    pts_z: Arr[Fin[n_pts_d], np.float64],
    charges: Arr[Fin[n_pts_d], np.float64],
    pot: Arr[Fin[n_pts_d], np.float64],
    max_ppl: Nat,
):
    """Evaluate exact 3D Laplace direct P2P per target particle (zero padding)."""
    for qi in target_pts.dom:
        pi = target_pts[qi]
        g = pt_leaf_slot[qi]
        np2p = n_p2p[g]
        if np2p > 0:
            tx = pts_x[pi]
            ty = pts_y[pi]
            tz = pts_z[pi]
            for bi in p2p_boxes.dom[g]:
                if (bi < np2p) & (p2p_boxes[g, bi] >= 0) & (
                    p2p_boxes[g, bi] < n_boxes_d
                ):
                    sb = p2p_boxes[g, bi]
                    s0 = box_starts[sb]
                    s1 = box_ends[sb]
                    pot[pi] = pot[pi] + reduce_sum(
                        lm.where(
                            (s0 + si < s1)
                            & (s0 + si >= 0)
                            & (s0 + si < n_pts_d)
                            & (s0 + si != pi),
                            charges[
                                lm.where(
                                    (s0 + si >= 0) & (s0 + si < n_pts_d),
                                    s0 + si,
                                    0,
                                )
                            ]
                            / lm.sqrt(
                                lm.where(
                                    (s0 + si != pi)
                                    & (s0 + si < s1)
                                    & (s0 + si >= 0)
                                    & (s0 + si < n_pts_d),
                                    (
                                        tx
                                        - pts_x[
                                            lm.where(
                                                (s0 + si >= 0)
                                                & (s0 + si < n_pts_d),
                                                s0 + si,
                                                0,
                                            )
                                        ]
                                    )
                                    * (
                                        tx
                                        - pts_x[
                                            lm.where(
                                                (s0 + si >= 0)
                                                & (s0 + si < n_pts_d),
                                                s0 + si,
                                                0,
                                            )
                                        ]
                                    )
                                    + (
                                        ty
                                        - pts_y[
                                            lm.where(
                                                (s0 + si >= 0)
                                                & (s0 + si < n_pts_d),
                                                s0 + si,
                                                0,
                                            )
                                        ]
                                    )
                                    * (
                                        ty
                                        - pts_y[
                                            lm.where(
                                                (s0 + si >= 0)
                                                & (s0 + si < n_pts_d),
                                                s0 + si,
                                                0,
                                            )
                                        ]
                                    )
                                    + (
                                        tz
                                        - pts_z[
                                            lm.where(
                                                (s0 + si >= 0)
                                                & (s0 + si < n_pts_d),
                                                s0 + si,
                                                0,
                                            )
                                        ]
                                    )
                                    * (
                                        tz
                                        - pts_z[
                                            lm.where(
                                                (s0 + si >= 0)
                                                & (s0 + si < n_pts_d),
                                                s0 + si,
                                                0,
                                            )
                                        ]
                                    ),
                                    1.0,
                                )
                            ),
                            0.0,
                        )
                        for si in Fin[max_ppl]
                    )


@kernel(non_polyhedral=True)
def fused_p2p_laplace_2d_kernel(
    target_pts: Arr[Fin[n_query_d], Distinct[Fin[n_pts_d]]],
    pt_leaf_slot: Arr[Fin[n_query_d], Fin[n_leaves_d]],
    p2p_boxes: Arr[Fin[n_leaves_d], Fin[n_batch_d], np.int32],
    n_p2p: Arr[Fin[n_leaves_d], np.int32],
    box_starts: Arr[Fin[n_boxes_d], np.int64],
    box_ends: Arr[Fin[n_boxes_d], np.int64],
    pts_x: Arr[Fin[n_pts_d], np.float64],
    pts_y: Arr[Fin[n_pts_d], np.float64],
    charges: Arr[Fin[n_pts_d], np.float64],
    pot: Arr[Fin[n_pts_d], np.float64],
    max_ppl: Nat,
):
    """Evaluate exact 2D Laplace ``-1/(2*pi) * log(r)`` P2P per target particle."""
    inv_4pi = -0.25 / math.pi
    for qi in target_pts.dom:
        pi = target_pts[qi]
        g = pt_leaf_slot[qi]
        np2p = n_p2p[g]
        if np2p > 0:
            tx = pts_x[pi]
            ty = pts_y[pi]
            for bi in p2p_boxes.dom[g]:
                if (bi < np2p) & (p2p_boxes[g, bi] >= 0) & (
                    p2p_boxes[g, bi] < n_boxes_d
                ):
                    sb = p2p_boxes[g, bi]
                    s0 = box_starts[sb]
                    s1 = box_ends[sb]
                    pot[pi] = pot[pi] + inv_4pi * reduce_sum(
                        lm.where(
                            (s0 + si < s1)
                            & (s0 + si >= 0)
                            & (s0 + si < n_pts_d)
                            & (s0 + si != pi),
                            charges[
                                lm.where(
                                    (s0 + si >= 0) & (s0 + si < n_pts_d),
                                    s0 + si,
                                    0,
                                )
                            ]
                            * lm.log(
                                lm.where(
                                    (s0 + si != pi)
                                    & (s0 + si < s1)
                                    & (s0 + si >= 0)
                                    & (s0 + si < n_pts_d),
                                    (
                                        tx
                                        - pts_x[
                                            lm.where(
                                                (s0 + si >= 0)
                                                & (s0 + si < n_pts_d),
                                                s0 + si,
                                                0,
                                            )
                                        ]
                                    )
                                    * (
                                        tx
                                        - pts_x[
                                            lm.where(
                                                (s0 + si >= 0)
                                                & (s0 + si < n_pts_d),
                                                s0 + si,
                                                0,
                                            )
                                        ]
                                    )
                                    + (
                                        ty
                                        - pts_y[
                                            lm.where(
                                                (s0 + si >= 0)
                                                & (s0 + si < n_pts_d),
                                                s0 + si,
                                                0,
                                            )
                                        ]
                                    )
                                    * (
                                        ty
                                        - pts_y[
                                            lm.where(
                                                (s0 + si >= 0)
                                                & (s0 + si < n_pts_d),
                                                s0 + si,
                                                0,
                                            )
                                        ]
                                    ),
                                    1.0,
                                )
                            ),
                            0.0,
                        )
                        for si in Fin[max_ppl]
                    )


@kernel(non_polyhedral=True)
def fused_m2p_laplace_3d_kernel(
    target_pts: Arr[Fin[n_query_d], Distinct[Fin[n_pts_d]]],
    pt_leaf_slot: Arr[Fin[n_query_d], Fin[n_leaves_d]],
    far_boxes: Arr[Fin[n_leaves_d], Fin[n_batch_d], np.int32],
    n_far: Arr[Fin[n_leaves_d], np.int32],
    box_centers: Arr[Fin[3], Fin[n_boxes_d], np.float64],
    box_half_widths: Arr[Fin[n_boxes_d], np.float64],
    mp_c: Arr[Fin[n_boxes_d], Fin[n_coeff_d], np.float64],
    mp_s: Arr[Fin[n_boxes_d], Fin[n_coeff_d], np.float64],
    pts_x: Arr[Fin[n_pts_d], np.float64],
    pts_y: Arr[Fin[n_pts_d], np.float64],
    pts_z: Arr[Fin[n_pts_d], np.float64],
    work_st: Arr[Fin[n_query_d], Fin[14], np.float64],
    pot: Arr[Fin[n_pts_d], np.float64],
    order_p: Nat,
):
    """Evaluate 3D scale-invariant real solid-harmonic M2P per target particle."""
    for qi in target_pts.dom:
        pi = target_pts[qi]
        g = pt_leaf_slot[qi]
        nfar = n_far[g]
        if nfar > 0:
            tx = pts_x[pi]
            ty = pts_y[pi]
            tz = pts_z[pi]
            for bi in far_boxes.dom[g]:
                if (bi < nfar) & (far_boxes[g, bi] >= 0) & (
                    far_boxes[g, bi] < n_boxes_d
                ):
                    sb = far_boxes[g, bi]
                    inv_hw = 1.0 / box_half_widths[sb]
                    dx0 = (tx - box_centers[0, sb]) * inv_hw
                    dy0 = (ty - box_centers[1, sb]) * inv_hw
                    dz0 = (tz - box_centers[2, sb]) * inv_hw
                    r2 = dx0 * dx0 + dy0 * dy0 + dz0 * dz0
                    work_st[qi, 0] = work_st[qi, 0] * 0.0 + 1.0 / lm.sqrt(r2)
                    work_st[qi, 1] = work_st[qi, 1] * 0.0
                    work_st[qi, 6] = work_st[qi, 6] * 0.0
                    work_st[qi, 9] = work_st[qi, 9] * 0.0 + dx0
                    work_st[qi, 10] = work_st[qi, 10] * 0.0 + dy0
                    work_st[qi, 11] = work_st[qi, 11] * 0.0 + dz0
                    work_st[qi, 12] = work_st[qi, 12] * 0.0 + 1.0 / r2
                    work_st[qi, 13] = work_st[qi, 13] * 0.0 + inv_hw
                    for m in Fin[order_p + 1]:
                        fm = lm.cast(m, np.float64)
                        fac_m = (2.0 * fm - 1.0) * work_st[qi, 12]
                        work_st[qi, 7] = work_st[qi, 7] * 0.0 + lm.where(
                            m > 0,
                            fac_m
                            * (
                                work_st[qi, 9] * work_st[qi, 0]
                                - work_st[qi, 10] * work_st[qi, 1]
                            ),
                            work_st[qi, 0],
                        )
                        work_st[qi, 8] = work_st[qi, 8] * 0.0 + lm.where(
                            m > 0,
                            fac_m
                            * (
                                work_st[qi, 10] * work_st[qi, 0]
                                + work_st[qi, 9] * work_st[qi, 1]
                            ),
                            work_st[qi, 1],
                        )
                        work_st[qi, 0] = work_st[qi, 0] * 0.0 + work_st[qi, 7]
                        work_st[qi, 1] = work_st[qi, 1] * 0.0 + work_st[qi, 8]
                        work_st[qi, 2] = work_st[qi, 2] * 0.0 + work_st[qi, 0]
                        work_st[qi, 3] = work_st[qi, 3] * 0.0 + work_st[qi, 1]
                        idx_mm = (m * (m + 1)) // 2 + m
                        idx_mm_s = lm.where(
                            (idx_mm < n_coeff_d) & (n_coeff_d > 0), idx_mm, 0
                        )
                        work_st[qi, 6] = work_st[qi, 6] + lm.where(
                            idx_mm < n_coeff_d,
                            mp_c[sb, idx_mm_s] * work_st[qi, 2]
                            + mp_s[sb, idx_mm_s] * work_st[qi, 3],
                            0.0,
                        )
                        fac_sub = (
                            (2.0 * fm + 1.0) * work_st[qi, 12] * work_st[qi, 11]
                        )
                        work_st[qi, 4] = (
                            work_st[qi, 4] * 0.0 + fac_sub * work_st[qi, 2]
                        )
                        work_st[qi, 5] = (
                            work_st[qi, 5] * 0.0 + fac_sub * work_st[qi, 3]
                        )
                        idx_m1 = ((m + 1) * (m + 2)) // 2 + m
                        idx_m1_s = lm.where(
                            (idx_m1 < n_coeff_d) & (n_coeff_d > 0), idx_m1, 0
                        )
                        work_st[qi, 6] = work_st[qi, 6] + lm.where(
                            (m + 1 <= order_p) & (idx_m1 < n_coeff_d),
                            mp_c[sb, idx_m1_s] * work_st[qi, 4]
                            + mp_s[sb, idx_m1_s] * work_st[qi, 5],
                            0.0,
                        )
                        for d_n in Fin[order_p]:
                            n_ord = m + 2 + d_n
                            if n_ord <= order_p:
                                fn = lm.cast(n_ord, np.float64)
                                a_n = (2.0 * fn - 1.0) * work_st[qi, 11]
                                b_n = (fn - 1.0 + fm) * (fn - 1.0 - fm)
                                work_st[qi, 7] = work_st[qi, 7] * 0.0 + work_st[
                                    qi, 12
                                ] * (a_n * work_st[qi, 4] - b_n * work_st[qi, 2])
                                work_st[qi, 8] = work_st[qi, 8] * 0.0 + work_st[
                                    qi, 12
                                ] * (a_n * work_st[qi, 5] - b_n * work_st[qi, 3])
                                work_st[qi, 2] = (
                                    work_st[qi, 2] * 0.0 + work_st[qi, 4]
                                )
                                work_st[qi, 3] = (
                                    work_st[qi, 3] * 0.0 + work_st[qi, 5]
                                )
                                work_st[qi, 4] = (
                                    work_st[qi, 4] * 0.0 + work_st[qi, 7]
                                )
                                work_st[qi, 5] = (
                                    work_st[qi, 5] * 0.0 + work_st[qi, 8]
                                )
                                idx_nm = (n_ord * (n_ord + 1)) // 2 + m
                                idx_nm_s = lm.where(
                                    (idx_nm < n_coeff_d) & (n_coeff_d > 0),
                                    idx_nm,
                                    0,
                                )
                                work_st[qi, 6] = work_st[qi, 6] + lm.where(
                                    idx_nm < n_coeff_d,
                                    mp_c[sb, idx_nm_s] * work_st[qi, 4]
                                    + mp_s[sb, idx_nm_s] * work_st[qi, 5],
                                    0.0,
                                )
                    pot[pi] = pot[pi] + work_st[qi, 6] * work_st[qi, 13]


@kernel(non_polyhedral=True)
def fused_m2p_laplace_2d_kernel(
    target_pts: Arr[Fin[n_query_d], Distinct[Fin[n_pts_d]]],
    pt_leaf_slot: Arr[Fin[n_query_d], Fin[n_leaves_d]],
    far_boxes: Arr[Fin[n_leaves_d], Fin[n_batch_d], np.int32],
    n_far: Arr[Fin[n_leaves_d], np.int32],
    box_centers: Arr[Fin[2], Fin[n_boxes_d], np.float64],
    box_half_widths: Arr[Fin[n_boxes_d], np.float64],
    mp_re: Arr[Fin[n_boxes_d], Fin[n_coeff_d], np.float64],
    mp_im: Arr[Fin[n_boxes_d], Fin[n_coeff_d], np.float64],
    pts_x: Arr[Fin[n_pts_d], np.float64],
    pts_y: Arr[Fin[n_pts_d], np.float64],
    work_st: Arr[Fin[n_query_d], Fin[6], np.float64],
    pot: Arr[Fin[n_pts_d], np.float64],
    order_p: Nat,
):
    """Evaluate 2D scale-invariant complex Laurent M2P per target particle."""
    inv_2pi = -0.5 / math.pi
    for qi in target_pts.dom:
        pi = target_pts[qi]
        g = pt_leaf_slot[qi]
        nfar = n_far[g]
        if nfar > 0:
            tx = pts_x[pi]
            ty = pts_y[pi]
            for bi in far_boxes.dom[g]:
                if (bi < nfar) & (far_boxes[g, bi] >= 0) & (
                    far_boxes[g, bi] < n_boxes_d
                ):
                    sb = far_boxes[g, bi]
                    hw = box_half_widths[sb]
                    dx_raw = tx - box_centers[0, sb]
                    dy_raw = ty - box_centers[1, sb]
                    r2_raw = dx_raw * dx_raw + dy_raw * dy_raw
                    dx = dx_raw / hw
                    dy = dy_raw / hw
                    inv_r2 = 1.0 / (dx * dx + dy * dy)
                    work_st[qi, 0] = work_st[qi, 0] * 0.0
                    work_st[qi, 1] = work_st[qi, 1] * 0.0
                    work_st[qi, 4] = work_st[qi, 4] * 0.0 + dx * inv_r2
                    work_st[qi, 5] = work_st[qi, 5] * 0.0 - dy * inv_r2
                    for step_k in Fin[order_p]:
                        k_ord = order_p - step_k
                        k_safe = lm.where(
                            (k_ord >= 1) & (k_ord < n_coeff_d), k_ord, 0
                        )
                        ar = work_st[qi, 0] + lm.where(
                            (k_ord >= 1) & (k_ord < n_coeff_d),
                            mp_re[sb, k_safe],
                            0.0,
                        )
                        ai = work_st[qi, 1] + lm.where(
                            (k_ord >= 1) & (k_ord < n_coeff_d),
                            mp_im[sb, k_safe],
                            0.0,
                        )
                        work_st[qi, 2] = (
                            work_st[qi, 2] * 0.0
                            + ar * work_st[qi, 4]
                            - ai * work_st[qi, 5]
                        )
                        work_st[qi, 3] = (
                            work_st[qi, 3] * 0.0
                            + ar * work_st[qi, 5]
                            + ai * work_st[qi, 4]
                        )
                        work_st[qi, 0] = work_st[qi, 0] * 0.0 + work_st[qi, 2]
                        work_st[qi, 1] = work_st[qi, 1] * 0.0 + work_st[qi, 3]
                    m0 = lm.where(n_coeff_d > 0, mp_re[sb, 0], 0.0)
                    pot[pi] = pot[pi] + inv_2pi * (
                        0.5 * m0 * lm.log(r2_raw) + work_st[qi, 0]
                    )


# }}}


# {{{ Cached Schedule Builders (Native-C AVX-512 OpenMP & OpenCL CPU/GPU)

_OCL_SCALAR_CTYPE: dict[str, Any] = {
    "int": np.int32,
    "long": np.int64,
    "uint": np.uint32,
    "ulong": np.uint64,
    "unsigned int": np.uint32,
    "unsigned long": np.uint64,
    "double": np.float64,
    "float": np.float32,
    "char": np.int8,
    "uchar": np.uint8,
    "bool": np.int8,
}
_OCL_PROG_CACHE: dict[
    tuple[Any, Any], tuple[Any, str, tuple[tuple[bool, str, str], ...], int]
] = {}


def _parse_ocl_kernel_sig(
    src: str,
) -> tuple[str, tuple[tuple[bool, str, str], ...], int]:
    """Parse ``(fn_name, params, wg_x)`` from Loopty-emitted OpenCL C source."""
    m_wg = re.search(r"reqd_work_group_size\(\s*(\d+)\s*,", src)
    wg_x = int(m_wg.group(1)) if m_wg is not None else 1
    m_sig = re.search(
        r"__kernel\s+void\s+(?:__attribute__\s*\(\(.*?\)\)\s*)?(\w+)\s*\(([^)]*)\)",
        src,
        flags=re.DOTALL,
    )
    if m_sig is None:
        raise RuntimeError("Could not parse __kernel signature from Loopty OpenCL")
    fn_name = m_sig.group(1)
    raw_params = m_sig.group(2)
    params: list[tuple[bool, str, str]] = []
    for chunk in raw_params.split(","):
        tok = chunk.strip()
        if not tok:
            continue
        is_ptr = "*" in tok
        pname = tok.split()[-1].lstrip("*")
        if is_ptr:
            base = (
                tok[: tok.find("*")]
                .replace("__global", "")
                .replace("global", "")
                .replace("const", "")
                .replace("__restrict__", "")
                .strip()
            )
            params.append((True, base, pname))
        else:
            ctype = (
                tok[: tok.rfind(pname)]
                .replace("const", "")
                .replace("__restrict__", "")
                .strip()
            )
            params.append((False, ctype, pname))
    return fn_name, tuple(params), wg_x


def _compile_ocl_schedule(
    sched: Schedule, ctx: Any
) -> tuple[Any, str, tuple[tuple[bool, str, str], ...], int]:
    """Compile and cache Loopty-emitted OpenCL C for *sched* on *ctx*."""
    key = (ctx, sched)
    cached = _OCL_PROG_CACHE.get(key)
    if cached is not None:
        return cached
    ok, reason = sched.buildable
    if not ok:
        raise RuntimeError(f"Unbuildable Loopty OpenCL schedule: {reason}")
    import pyopencl as cl

    src = loopty.emit_code(sched)
    fn_name, params, wg_x = _parse_ocl_kernel_sig(src)
    # Guard against legacy NVIDIA OpenCL 1.2 PTX optimizer miscompiling the
    # binary-search read-after-write loop in octree_link_parents_kernel, and
    # against PoCL 7.0 LLVM InstCombine blowup on nested P2P reduction expressions.
    build_opts: list[str] = []
    if (
        fn_name == "octree_link_parents_kernel"
        and any(
            "nvidia" in str(getattr(d, "vendor", "")).lower() for d in ctx.devices
        )
    ) or (
        fn_name.startswith(("fused_p2p_laplace_", "fused_m2p_laplace_"))
        and any(bool(d.type & cl.device_type.CPU) for d in ctx.devices)
    ):
        build_opts.append("-cl-opt-disable")
    prg = cl.Program(ctx, src).build(options=build_opts)
    kern = cl.Kernel(prg, fn_name)
    if len(_OCL_PROG_CACHE) >= 512:
        _OCL_PROG_CACHE.clear()
    entry = (kern, fn_name, params, wg_x)
    _OCL_PROG_CACHE[key] = entry
    return entry


def _extract_ocl_buffer(val: Any, ctype: str, queue: Any) -> Any:
    """Return a zero-offset, dtype-matched OpenCL ``Buffer`` for an array."""
    arr = val.values if isinstance(val, Rows) else val
    exp_dtype = _OCL_SCALAR_CTYPE.get(ctype)
    if (
        exp_dtype is not None
        and hasattr(arr, "dtype")
        and np.dtype(arr.dtype) != np.dtype(exp_dtype)
    ):
        arr = arr.astype(exp_dtype, queue=queue)
    elif hasattr(arr, "offset") and int(arr.offset) != 0:
        arr = arr.copy()
    return arr.data if hasattr(arr, "data") else arr


def _resolve_ocl_sizes(
    term_params: Sequence[tuple[str, Any]], kwargs: dict[str, Any]
) -> dict[str, int]:
    """Resolve symbolic Loopty dimension sizes from OpenCL launch *kwargs*."""
    sizes: dict[str, int] = {}
    for pname, ptyp in term_params:
        val = kwargs.get(pname)
        if val is None:
            continue
        axes = getattr(ptyp, "axes", None)
        if axes is None:
            if isinstance(val, (int, np.integer)) and not isinstance(val, bool):
                sizes.setdefault(pname, int(val))
            continue
        ragged = getattr(ptyp, "ragged", None) or (False,) * len(axes)
        if isinstance(val, Rows):
            if axes and not ragged[0]:
                ax0_name = getattr(axes[0], "name", None)
                if isinstance(ax0_name, str) and val.offsets is not None:
                    sizes.setdefault(ax0_name, int(val.offsets.shape[0]) - 1)
            continue
        shape = getattr(val, "shape", None)
        if shape is None:
            continue
        for ax_expr, is_rag, ext in zip(axes, ragged, shape, strict=False):
            if is_rag:
                continue
            ax_name = getattr(ax_expr, "name", None)
            if isinstance(ax_name, str):
                sizes.setdefault(ax_name, int(ext))
    return sizes


def _launch_ocl_schedule(
    sched: Schedule,
    queue: Any,
    *,
    n_items: int | None = None,
    n_groups: int | None = None,
    force_direct: bool = False,
    **kwargs: Any,
) -> None:
    """Launch a Loopty OpenCL ``Schedule`` on device buffers with zero host copies.

    Every kernel is first verified by Loopty ISL (``sched.buildable == (True, "")``)
    and lowered via ``loopty.emit_code(sched)``. Kernels without runtime value
    checks can dispatch via ``sched.launch`` directly; data-dependent kernels
    and hot radix passes execute the cached compiled ``cl.Kernel`` directly on
    the OpenCL device without host-side value replay.
    """
    if not force_direct and sched.term.access_check_sizes == ():
        sched.launch(queue, **kwargs)
        return

    kern, _fn_name, params, wg_x = _compile_ocl_schedule(sched, queue.context)
    sizes = _resolve_ocl_sizes(sched.term.params, kwargs)
    if n_groups is not None:
        if n_groups <= 0:
            return
        gsize = (int(n_groups) * wg_x,)
        lsize = (wg_x,)
    else:
        if n_items is None or n_items <= 0:
            return
        gsize = (((int(n_items) + wg_x - 1) // wg_x) * wg_x,)
        lsize = (wg_x,)
    # Map any Rows ragged offsets for ``off_<dim>`` pointer arguments.
    rows_offsets: dict[str, Any] = {}
    for val in kwargs.values():
        if isinstance(val, Rows) and val.offsets is not None:
            rows_offsets["__default__"] = val.offsets
    cl_args: list[Any] = []
    for is_ptr, ctype, pname in params:
        if is_ptr:
            if pname in kwargs:
                cl_args.append(_extract_ocl_buffer(kwargs[pname], ctype, queue))
            elif pname.startswith("off_") and "__default__" in rows_offsets:
                cl_args.append(
                    _extract_ocl_buffer(rows_offsets["__default__"], ctype, queue)
                )
            else:
                raise KeyError(f"Missing OpenCL pointer argument {pname!r}")
        else:
            if pname in kwargs:
                raw = kwargs[pname]
            elif pname in sizes:
                raw = sizes[pname]
            elif "_stride" in pname:
                arr_name, ax_str = pname.rsplit("_stride", 1)
                arr_obj = kwargs[arr_name]
                ax = int(ax_str)
                raw = int(arr_obj.strides[ax] // arr_obj.dtype.itemsize)
            else:
                raise KeyError(f"Missing OpenCL scalar argument {pname!r}")
            cl_args.append(_OCL_SCALAR_CTYPE[ctype](raw))
    kern(queue, gsize, lsize, *cl_args)


def _make_1d_ocl_sched(kern: Any, loop_name: str):
    """Build a cached lazy 1D OpenCL schedule factory for *kern*."""

    @lru_cache(maxsize=16)
    def _sched(transform_kind: str = "auto", wg_size: int = 64) -> Schedule:
        return parallel_1d(
            kern, getattr(kern, loop_name), transform_kind, wg_size
        )

    return _sched


def _make_1d_c_kernel(kern: Any, loop_name: str):
    """Build a cached lazy compiled Native-C OpenMP kernel factory for *kern*."""

    @lru_cache(maxsize=8)
    def _build() -> NativeCKernel:
        sched = Schedule(kern, target="c").parallel(getattr(kern, loop_name))
        return compile_native_c_schedule(sched)

    return _build


_morton_2d_ocl = _make_1d_ocl_sched(device_morton_encode_2d_kernel, "i")
_morton_3d_ocl = _make_1d_ocl_sched(device_morton_encode_3d_kernel, "i")
_morton_2d_c = _make_1d_c_kernel(device_morton_encode_2d_kernel, "i")
_morton_3d_c = _make_1d_c_kernel(device_morton_encode_3d_kernel, "i")


@lru_cache(maxsize=16)
def _radix_hist_ocl(
    block_stride: int, transform_kind: str = "auto", wg_size: int = 64
) -> Schedule:
    k = radix_histogram_8bit_kernel.specialize(block_stride=int(block_stride))
    return parallel_1d(k, k.b, transform_kind, wg_size)


@lru_cache(maxsize=8)
def _radix_hist_c(block_stride: int) -> NativeCKernel:
    k = radix_histogram_8bit_kernel.specialize(block_stride=int(block_stride))
    return compile_native_c_schedule(Schedule(k, target="c").parallel(k.b))


@lru_cache(maxsize=16)
def _scan_blocks_ocl(
    block_stride: int, transform_kind: str = "auto", wg_size: int = 64
) -> Schedule:
    k = blelloch_scan_blocks_i32_kernel.specialize(block_stride=int(block_stride))
    return parallel_1d(k, k.b, transform_kind, wg_size)


@lru_cache(maxsize=8)
def _scan_blocks_c(block_stride: int) -> NativeCKernel:
    k = blelloch_scan_blocks_i32_kernel.specialize(block_stride=int(block_stride))
    return compile_native_c_schedule(Schedule(k, target="c").parallel(k.b))


@lru_cache(maxsize=16)
def _scan_add_ocl(
    block_stride: int, transform_kind: str = "auto", wg_size: int = 64
) -> Schedule:
    k = blelloch_add_offsets_i32_kernel.specialize(block_stride=int(block_stride))
    return parallel_1d(k, k.i, transform_kind, wg_size)


@lru_cache(maxsize=8)
def _scan_add_c(block_stride: int) -> NativeCKernel:
    k = blelloch_add_offsets_i32_kernel.specialize(block_stride=int(block_stride))
    return compile_native_c_schedule(Schedule(k, target="c").parallel(k.i))


@lru_cache(maxsize=16)
def _radix_pos_ocl(
    block_stride: int, transform_kind: str = "auto", wg_size: int = 64
) -> Schedule:
    k = radix_compute_pos_8bit_kernel.specialize(block_stride=int(block_stride))
    return parallel_1d(k, k.b, transform_kind, wg_size)


@lru_cache(maxsize=8)
def _radix_pos_c(block_stride: int) -> NativeCKernel:
    k = radix_compute_pos_8bit_kernel.specialize(block_stride=int(block_stride))
    return compile_native_c_schedule(Schedule(k, target="c").parallel(k.b))


_radix_scatter_ocl = _make_1d_ocl_sched(radix_apply_scatter_kernel, "i")
_radix_scatter_c = _make_1d_c_kernel(radix_apply_scatter_kernel, "i")

_iota_ocl = _make_1d_ocl_sched(iota_i32_kernel, "i")
_iota_c = _make_1d_c_kernel(iota_i32_kernel, "i")
_karras_ocl = _make_1d_ocl_sched(karras_radix_tree_kernel, "i")
_karras_c = _make_1d_c_kernel(karras_radix_tree_kernel, "i")
_karras_parents_ocl = _make_1d_ocl_sched(karras_scatter_parents_side_kernel, "i")
_karras_parents_c = _make_1d_c_kernel(karras_scatter_parents_side_kernel, "i")
_karras_rep_ocl = _make_1d_ocl_sched(karras_resolve_oct_rep_kernel, "i")
_karras_rep_c = _make_1d_c_kernel(karras_resolve_oct_rep_kernel, "i")
_karras_count_ocl = _make_1d_ocl_sched(karras_count_octree_boxes_kernel, "idx")
_karras_count_c = _make_1d_c_kernel(karras_count_octree_boxes_kernel, "idx")
_karras_emit_ocl = _make_1d_ocl_sched(karras_emit_octree_boxes_kernel, "idx")
_karras_emit_c = _make_1d_c_kernel(karras_emit_octree_boxes_kernel, "idx")
_octree_gather_ocl = _make_1d_ocl_sched(octree_gather_and_geom_kernel, "b")
_octree_gather_c = _make_1d_c_kernel(octree_gather_and_geom_kernel, "b")
_octree_link_ocl = _make_1d_ocl_sched(octree_link_parents_kernel, "b")
_octree_link_c = _make_1d_c_kernel(octree_link_parents_kernel, "b")
_scatter_ch_ocl = _make_1d_ocl_sched(scatter_children_unique_kernel, "i")
_scatter_ch_c = _make_1d_c_kernel(scatter_children_unique_kernel, "i")
_reorder_pts_ocl = _make_1d_ocl_sched(reorder_points_kernel, "i")
_reorder_pts_c = _make_1d_c_kernel(reorder_points_kernel, "i")

_colleague_level_ocl = _make_1d_ocl_sched(colleague_build_level_kernel, "i")
_colleague_level_c = _make_1d_c_kernel(colleague_build_level_kernel, "i")
_colleague_l1_case_ocl = _make_1d_ocl_sched(colleague_list1_case_kernel, "i")
_colleague_l1_case_c = _make_1d_c_kernel(colleague_list1_case_kernel, "i")
_colleague_l2_ocl = _make_1d_ocl_sched(colleague_list2_query_kernel, "qi")
_colleague_l2_c = _make_1d_c_kernel(colleague_list2_query_kernel, "qi")


@lru_cache(maxsize=8)
def _coop_ballot_step_ocl(transform_kind: str = "gpu") -> Schedule:
    """Build 32-lane cooperative OpenCL schedule for GPU or PoCL CPU.

    GPU targets use 32-item work-groups with ``__local`` ballot scratchpads
    (640 B < 1 KiB) and automatic ``barrier(CLK_LOCAL_MEM_FENCE)`` fences.
    CPU OpenCL (PoCL) maps one work-group per leaf with private 32-entry
    L1 arrays to avoid PoCL barrier replication overhead.
    """
    k = coop_ballot_mac_step_kernel
    if transform_kind == "cpu":
        return (
            Schedule(k, target="opencl")
            .assume(nat_size_handle(k, "lanes") == _COOP_LANES)
            .assume(nat_size_handle(k, "n_batch_d") == _COOP_LANES)
            .contract(k.cand_p, lambda g, lane: 0, memory="private")
            .contract(k.cand, lambda g, lane: lane, memory="private")
            .contract(k.cls, lambda g, lane: lane, memory="private")
            .contract(k.far_off, lambda g, lane: lane, memory="private")
            .contract(k.p2p_off, lambda g, lane: lane, memory="private")
            .contract(k.push_off, lambda g, lane: lane, memory="private")
            .on_groups(k.g)
        )
    return (
        Schedule(k, target="opencl")
        .assume(nat_size_handle(k, "lanes") == _COOP_LANES)
        .assume(nat_size_handle(k, "n_batch_d") == _COOP_LANES)
        .contract(k.cand_p, lambda g, lane: 0, memory="private")
        .contract(k.cand, lambda g, lane: lane, memory="local")
        .contract(k.cls, lambda g, lane: lane, memory="local")
        .contract(k.far_off, lambda g, lane: lane, memory="local")
        .contract(k.p2p_off, lambda g, lane: lane, memory="local")
        .contract(k.push_off, lambda g, lane: lane, memory="local")
        .split(k.s_i, _COOP_LANES)
        .on_groups(k.g)
        .on_items(k.tid, k.l_i, k.t_out, k.s_i.inner, k.t_stat)
    )


@lru_cache(maxsize=4)
def _coop_ballot_step_c() -> NativeCKernel:
    """Build Native-C OpenMP schedule for the 32-lane cooperative MAC step."""
    k = coop_ballot_mac_step_kernel
    sched = (
        Schedule(k, target="c")
        .assume(nat_size_handle(k, "lanes") == _COOP_LANES)
        .assume(nat_size_handle(k, "n_batch_d") == _COOP_LANES)
        .contract(k.cand_p, lambda g, lane: 0, memory="private")
        .contract(k.cand, lambda g, lane: lane, memory="private")
        .contract(k.cls, lambda g, lane: lane, memory="private")
        .contract(k.far_off, lambda g, lane: lane, memory="private")
        .contract(k.p2p_off, lambda g, lane: lane, memory="private")
        .contract(k.push_off, lambda g, lane: lane, memory="private")
        .parallel(k.g)
    )
    return compile_native_c_schedule(sched)


_fused_p2p_3d_ocl = _make_1d_ocl_sched(fused_p2p_laplace_3d_kernel, "qi")
_fused_p2p_3d_c = _make_1d_c_kernel(fused_p2p_laplace_3d_kernel, "qi")
_fused_p2p_2d_ocl = _make_1d_ocl_sched(fused_p2p_laplace_2d_kernel, "qi")
_fused_p2p_2d_c = _make_1d_c_kernel(fused_p2p_laplace_2d_kernel, "qi")
_fused_m2p_3d_ocl = _make_1d_ocl_sched(fused_m2p_laplace_3d_kernel, "qi")
_fused_m2p_3d_c = _make_1d_c_kernel(fused_m2p_laplace_3d_kernel, "qi")
_fused_m2p_2d_ocl = _make_1d_ocl_sched(fused_m2p_laplace_2d_kernel, "qi")
_fused_m2p_2d_c = _make_1d_c_kernel(fused_m2p_laplace_2d_kernel, "qi")


# }}}


# {{{ Reusable Device Primitives: Blelloch Exclusive Scan & 8-Bit Radix Sort


def _device_exclusive_scan_ocl_buf(
    inp_dev: Any,
    queue: Any,
    *,
    transform: str = "auto",
) -> tuple[Any, int]:
    """Run hierarchical Blelloch exclusive scan on an OpenCL int32 device array."""
    import pyopencl.array as cla

    n = int(inp_dev.shape[0])
    if n == 0:
        return cla.empty(queue, (0,), dtype=np.int32), 0
    kind, wg = resolve_transform_kind(queue, transform)
    bs = _SCAN_BLOCK_SIZE
    n_blocks = (n + bs - 1) // bs
    out_dev = cla.empty(queue, (n,), dtype=np.int32)
    sums_dev = cla.empty(queue, (n_blocks,), dtype=np.int32)
    sched_blk = _scan_blocks_ocl(bs, kind, wg)
    sched_blk.launch(
        queue,
        inp=inp_dev,
        out=out_dev,
        block_sums=sums_dev,
        blk_len=bs,
    )
    if n_blocks == 1:
        total = int(to_host(queue, sums_dev)[0])
        return out_dev, total
    scanned_sums, total = _device_exclusive_scan_ocl_buf(
        sums_dev, queue, transform=transform
    )
    sched_add = _scan_add_ocl(bs, kind, wg)
    sched_add.launch(queue, data=out_dev, block_offsets=scanned_sums)
    return out_dev, total


def _device_exclusive_scan_c(inp: np.ndarray) -> tuple[np.ndarray, int]:
    """Run hierarchical Blelloch exclusive scan on host via Native-C OpenMP."""
    arr = np.ascontiguousarray(inp, dtype=np.int32)
    n = int(arr.shape[0])
    if n == 0:
        return np.empty(0, dtype=np.int32), 0
    bs = _SCAN_BLOCK_SIZE
    n_blocks = (n + bs - 1) // bs
    out = np.empty(n, dtype=np.int32)
    sums = np.empty(n_blocks, dtype=np.int32)
    _scan_blocks_c(bs)(inp=arr, out=out, block_sums=sums, blk_len=bs)
    if n_blocks == 1:
        return out, int(sums[0])
    scanned_sums, total = _device_exclusive_scan_c(sums)
    _scan_add_c(bs)(data=out, block_offsets=scanned_sums)
    return out, total


def device_exclusive_scan(
    values: np.ndarray,
    *,
    backend: DeviceBackend = "auto",
    queue: Any | None = None,
    transform: str = "auto",
) -> tuple[np.ndarray, int]:
    """Compute exclusive prefix sum ``(offsets, total)`` on device (int32).

    Uses ``loopty.exclusive_scan`` if available upstream, otherwise executes
    our verified hierarchical Blelloch exclusive scan Loopty ``@kernel``s on
    Native-C OpenMP (``backend="loopty-c"``) or OpenCL (``backend="opencl"``).
    """
    arr = np.ascontiguousarray(values, dtype=np.int32)
    n = int(arr.shape[0])
    if n == 0:
        return np.empty(0, dtype=np.int32), 0
    resolved = resolve_device_backend(backend, queue=queue)
    if resolved == "opencl":
        assert queue is not None
        out_dev, total = _device_exclusive_scan_ocl_buf(
            to_device(queue, arr), queue, transform=transform
        )
        return to_host(queue, out_dev).astype(np.int32, copy=False), total
    if resolved == "loopty-c":
        return _device_exclusive_scan_c(arr)
    out = np.empty(n, dtype=np.int32)
    out[0] = 0
    if n > 1:
        np.cumsum(arr[:-1], out=out[1:], dtype=np.int64)
    total = int(out[-1]) + int(arr[-1])
    return out, total


def _device_radix_sort_ocl_bufs(
    keys_dev: Any,
    vals_dev: Any,
    queue: Any,
    *,
    n_bits: int = 60,
    transform: str = "auto",
) -> tuple[Any, Any]:
    """Run multi-pass 8-bit LSD radix sort 100% on OpenCL device buffers."""
    import pyopencl.array as cla

    n = int(keys_dev.shape[0])
    if n <= 1:
        return keys_dev, vals_dev
    kind, wg = resolve_transform_kind(queue, transform)
    bs = _RADIX_BLOCK_SIZE_GPU if kind == "gpu" else _RADIX_BLOCK_SIZE_CPU
    n_blocks = (n + bs - 1) // bs
    n_passes = (int(n_bits) + _RADIX_BITS - 1) // _RADIX_BITS

    k_in, v_in = keys_dev, vals_dev
    k_out = cla.empty(queue, (n,), dtype=np.int64)
    v_out = cla.empty(queue, (n,), dtype=np.int32)
    hist_dev = cla.empty(queue, (_RADIX_BINS, n_blocks), dtype=np.int32)
    pos_dev = cla.empty(queue, (n,), dtype=np.int32)

    s_hist = _radix_hist_ocl(bs, kind, wg)
    s_pos = _radix_pos_ocl(bs, kind, wg)
    s_scat = select_1d_schedule(_radix_scatter_ocl, queue, transform)

    for p in range(n_passes):
        shift = p * _RADIX_BITS
        _launch_ocl_schedule(
            s_hist,
            queue,
            n_items=n_blocks,
            keys=k_in,
            hist=hist_dev,
            blk_len=bs,
            shift_bits=shift,
        )
        off_flat, _ = _device_exclusive_scan_ocl_buf(
            hist_dev.reshape(_RADIX_BINS * n_blocks),
            queue,
            transform=transform,
        )
        off_2d = off_flat.reshape((_RADIX_BINS, n_blocks))
        _launch_ocl_schedule(
            s_pos,
            queue,
            n_items=n_blocks,
            in_keys=k_in,
            offsets=off_2d,
            out_pos=pos_dev,
            blk_len=bs,
            shift_bits=shift,
        )
        _launch_ocl_schedule(
            s_scat,
            queue,
            n_items=n,
            force_direct=True,
            in_keys=k_in,
            in_vals=v_in,
            pos=pos_dev,
            out_keys=k_out,
            out_vals=v_out,
        )
        k_in, k_out = k_out, k_in
        v_in, v_out = v_out, v_in
    return k_in, v_in


def _device_radix_sort_c(
    keys: np.ndarray,
    vals: np.ndarray,
    *,
    n_bits: int = 60,
) -> tuple[np.ndarray, np.ndarray]:
    """Run multi-pass 8-bit LSD radix sort on host via Native-C OpenMP."""
    k_in = np.ascontiguousarray(keys, dtype=np.int64)
    v_in = np.ascontiguousarray(vals, dtype=np.int32)
    n = int(k_in.shape[0])
    if n <= 1:
        return k_in.copy(), v_in.copy()
    bs = _RADIX_BLOCK_SIZE_CPU
    n_blocks = (n + bs - 1) // bs
    n_passes = (int(n_bits) + _RADIX_BITS - 1) // _RADIX_BITS

    k_out = np.empty(n, dtype=np.int64)
    v_out = np.empty(n, dtype=np.int32)
    hist = np.empty((_RADIX_BINS, n_blocks), dtype=np.int32)
    pos = np.empty(n, dtype=np.int32)

    fn_hist = _radix_hist_c(bs)
    fn_pos = _radix_pos_c(bs)
    fn_scat = _radix_scatter_c()

    for p in range(n_passes):
        shift = p * _RADIX_BITS
        fn_hist(keys=k_in, hist=hist, blk_len=bs, shift_bits=shift)
        off_flat, _ = _device_exclusive_scan_c(hist.ravel())
        off_2d = off_flat.reshape((_RADIX_BINS, n_blocks))
        fn_pos(
            in_keys=k_in,
            offsets=off_2d,
            out_pos=pos,
            blk_len=bs,
            shift_bits=shift,
        )
        fn_scat(
            in_keys=k_in,
            in_vals=v_in,
            pos=pos,
            out_keys=k_out,
            out_vals=v_out,
        )
        k_in, k_out = k_out, k_in
        v_in, v_out = v_out, v_in
    return k_in, v_in


def device_radix_sort_pairs(
    keys: np.ndarray,
    values: np.ndarray,
    *,
    n_bits: int = 60,
    backend: DeviceBackend = "auto",
    queue: Any | None = None,
    transform: str = "auto",
) -> tuple[np.ndarray, np.ndarray]:
    """Stable 8-bit parallel radix sort of non-negative ``(int64, int32)`` pairs.

    Keys must be non-negative ``int64`` integers (such as 64-bit Morton codes);
    negative keys raise ``ValueError`` so all backends share one exact order.
    """
    k = np.ascontiguousarray(keys, dtype=np.int64)
    v = np.ascontiguousarray(values, dtype=np.int32)
    if k.shape[0] != v.shape[0]:
        raise ValueError(
            f"keys and values length mismatch: {k.shape[0]} vs {v.shape[0]}"
        )
    if k.size > 0 and int(k.min()) < 0:
        raise ValueError(
            "device_radix_sort_pairs requires non-negative int64 keys"
        )
    if k.shape[0] <= 1:
        return k.copy(), v.copy()
    resolved = resolve_device_backend(backend, queue=queue)
    if resolved == "opencl":
        assert queue is not None
        ks_dev, vs_dev = _device_radix_sort_ocl_bufs(
            to_device(queue, k),
            to_device(queue, v),
            queue,
            n_bits=n_bits,
            transform=transform,
        )
        return (
            to_host(queue, ks_dev).astype(np.int64, copy=False),
            to_host(queue, vs_dev).astype(np.int32, copy=False),
        )
    if resolved == "loopty-c":
        return _device_radix_sort_c(k, v, n_bits=n_bits)
    order = np.argsort(k, kind="stable")
    return (
        np.ascontiguousarray(k[order], dtype=np.int64),
        np.ascontiguousarray(v[order], dtype=np.int32),
    )


# }}}


# {{{ Stage 1: DeviceTree & DeviceTreeBuilder (Morton + Radix + Karras -> Octree)


@dataclass
class DeviceTree:
    """Device-built quadtree (2D) or octree (3D) with ``int64`` particle ranges.

    All box arrays follow level-by-level Morton order compatible with
    :class:`~volumential._runtime.traversal.NativeTreeGeometry`.
    """

    dim: int
    n_particles: int
    n_boxes: int
    n_leaves: int
    n_levels: int
    root_origin: np.ndarray
    root_extent: float
    particle_perm: np.ndarray
    sorted_morton: np.ndarray
    sorted_points: np.ndarray
    box_starts: np.ndarray
    box_ends: np.ndarray
    parents: np.ndarray
    children: np.ndarray
    child_octant: np.ndarray
    levels: np.ndarray
    centers: np.ndarray
    coords: np.ndarray
    leaf_box_ids: np.ndarray
    level_start_box_nrs: np.ndarray
    is_leaf_mask: np.ndarray
    backend: ResolvedDeviceBackend
    stage_timings: dict[str, float] = field(default_factory=dict)
    karras_left: np.ndarray | None = None
    karras_right: np.ndarray | None = None
    karras_parent: np.ndarray | None = None
    _geometry_cache: NativeTreeGeometry | None = field(
        default=None, init=False, repr=False
    )

    def to_native_tree_geometry(self) -> NativeTreeGeometry:
        """Convert this ``DeviceTree`` into a Layer-0 ``NativeTreeGeometry``."""
        if self._geometry_cache is None:
            self._geometry_cache = NativeTreeGeometry(
                dim=self.dim,
                box_centers=self.centers,
                box_levels=self.levels,
                level_start_box_nrs=self.level_start_box_nrs,
                root_origin=self.root_origin,
                root_extent=self.root_extent,
                leaf_box_ids=self.leaf_box_ids,
                child_box_ids=self.children,
                parent_box_ids=self.parents,
            )
        return self._geometry_cache


def _compute_bounding_box(
    pts: np.ndarray,
    origin: np.ndarray | Sequence[float] | None,
    extent: float | None,
) -> tuple[np.ndarray, float]:
    """Compute a slightly padded cubic bounding box enclosing *pts*."""
    dim = int(pts.shape[1])
    if origin is not None and extent is not None:
        orig = np.asarray(origin, dtype=np.float64).reshape(dim)
        ext = float(extent)
        if ext <= 0.0:
            raise ValueError(f"extent must be > 0, got {extent!r}")
        return np.ascontiguousarray(orig), ext
    pmin = pts.min(axis=0)
    pmax = pts.max(axis=0)
    if origin is not None:
        orig = np.ascontiguousarray(
            np.asarray(origin, dtype=np.float64).reshape(dim)
        )
        if np.any(pmin < orig):
            raise ValueError(
                f"Supplied origin={orig.tolist()} does not enclose minimum "
                f"point coordinates {pmin.tolist()}"
            )
        span = float(np.max(pmax - orig))
        if span <= 0.0:
            span = 1.0
        ext = float(span * (1.0 + 1e-6))
        return orig, ext
    span = float(np.max(pmax - pmin))
    if span <= 0.0:
        span = 1.0
    pad = 1e-6 * span
    orig = np.ascontiguousarray(pmin - pad, dtype=np.float64)
    if extent is not None:
        ext = float(extent)
        if ext <= 0.0:
            raise ValueError(f"extent must be > 0, got {extent!r}")
        return orig, ext
    return orig, float(span + 2.0 * pad)


def _normalize_points(points: np.ndarray, dim: int) -> np.ndarray:
    """Validate and canonicalize *points* to C-contiguous ``(N, dim)`` float64."""
    d = _check_dim(dim)
    arr = np.asarray(points, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"points must be 2D, got shape {arr.shape!r}")
    if arr.shape[1] != d and arr.shape[0] == d:
        arr = arr.T
    if arr.shape[1] != d:
        raise ValueError(
            f"points shape {arr.shape!r} incompatible with dim={d}"
        )
    if arr.shape[0] < 1:
        raise ValueError("points must contain at least one particle")
    return np.ascontiguousarray(arr, dtype=np.float64)


def _compute_level_starts(levels: np.ndarray) -> tuple[np.ndarray, int]:
    """Compute ``(level_start_box_nrs, n_levels)`` from sorted ``levels``."""
    max_lev = int(levels[-1]) if levels.size > 0 else 0
    n_levels = max_lev + 1
    counts = np.bincount(levels, minlength=n_levels)
    starts = np.zeros(n_levels + 1, dtype=np.int32)
    np.cumsum(counts, out=starts[1:])
    return starts, n_levels


def _build_single_box_tree(
    pts: np.ndarray,
    dim: int,
    orig: np.ndarray,
    ext: float,
    backend: ResolvedDeviceBackend,
    timings: dict[str, float],
) -> DeviceTree:
    """Construct a 1-box root-only tree when ``N <= max_particles_per_leaf``."""
    n_pts = int(pts.shape[0])
    n_ch = 1 << dim
    centers = (orig + 0.5 * ext).reshape(dim, 1)
    return DeviceTree(
        dim=dim,
        n_particles=n_pts,
        n_boxes=1,
        n_leaves=1,
        n_levels=1,
        root_origin=orig,
        root_extent=ext,
        particle_perm=np.arange(n_pts, dtype=np.int32),
        sorted_morton=np.zeros(n_pts, dtype=np.int64),
        sorted_points=pts.copy(),
        box_starts=np.array([0], dtype=np.int64),
        box_ends=np.array([n_pts], dtype=np.int64),
        parents=np.array([0], dtype=np.int32),
        children=np.zeros((n_ch, 1), dtype=np.int32),
        child_octant=np.array([0], dtype=np.int32),
        levels=np.array([0], dtype=np.int32),
        centers=np.ascontiguousarray(centers, dtype=np.float64),
        coords=np.zeros((1, dim), dtype=np.int64),
        leaf_box_ids=np.array([0], dtype=np.int32),
        level_start_box_nrs=np.array([0, 1], dtype=np.int32),
        is_leaf_mask=np.array([1], dtype=np.int32),
        backend=backend,
        stage_timings=timings,
    )


def _karras_radix_tree_numpy(
    keys: np.ndarray,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    """Reference pure-NumPy Karras (2012) binary radix tree implementation."""
    n = int(keys.shape[0])
    n_int = n - 1
    left = np.zeros(n_int, dtype=np.int32)
    right = np.zeros(n_int, dtype=np.int32)
    left_leaf = np.zeros(n_int, dtype=np.int32)
    right_leaf = np.zeros(n_int, dtype=np.int32)
    delta_out = np.zeros(n_int, dtype=np.int32)
    lo_out = np.zeros(n_int, dtype=np.int32)
    hi_out = np.zeros(n_int, dtype=np.int32)
    k_parent = np.zeros(n_int, dtype=np.int32)
    l_parent = np.zeros(n, dtype=np.int32)
    k_list = keys.tolist()

    def _delta(i: int, j: int) -> int:
        if j < 0 or j >= n:
            return -1
        ki, kj = k_list[i], k_list[j]
        if ki == kj:
            xor_ij = i ^ j
            return 64 + (64 - xor_ij.bit_length())
        xor_k = ki ^ kj
        return 64 - xor_k.bit_length()

    for i in range(n_int):
        dp = _delta(i, i + 1)
        dm = _delta(i, i - 1)
        d_dir = 1 if dp > dm else -1
        d_min = dm if dp > dm else dp
        lmax = 2
        while _delta(i, i + lmax * d_dir) > d_min:
            lmax <<= 1
        l_val = 0
        t = lmax >> 1
        while t >= 1:
            if _delta(i, i + (l_val + t) * d_dir) > d_min:
                l_val += t
            t >>= 1
        j = i + l_val * d_dir
        d_node = _delta(i, j)
        s = 0
        t = (l_val + 1) >> 1
        while t >= 1:
            if _delta(i, i + (s + t) * d_dir) > d_node:
                s += t
            t = (t + 1) >> 1 if t > 1 else 0
        gamma = i + s * d_dir + (-1 if d_dir < 0 else 0)
        lo = i if i < j else j
        hi = j if i < j else i
        left[i] = gamma
        right[i] = gamma + 1
        left_leaf[i] = 1 if lo == gamma else 0
        right_leaf[i] = 1 if hi == gamma + 1 else 0
        delta_out[i] = d_node
        lo_out[i] = lo
        hi_out[i] = hi
        if left_leaf[i]:
            l_parent[gamma] = i
        else:
            k_parent[gamma] = i
        if right_leaf[i]:
            l_parent[gamma + 1] = i
        else:
            k_parent[gamma + 1] = i
    return (
        left,
        right,
        left_leaf,
        right_leaf,
        delta_out,
        lo_out,
        hi_out,
        k_parent,
        l_parent,
    )


class DeviceTreeBuilder:
    """Stage-1 100% device-resident FMM quadtree/octree builder.

    Executes 64-bit Morton encoding, multi-pass 8-bit parallel radix sort,
    Karras (2012) parallel binary radix tree construction, and level-compressed
    octree compaction on Native-C AVX-512 OpenMP or OpenCL GPU/CPU.
    """

    def __init__(
        self,
        *,
        backend: DeviceBackend = "auto",
        queue: Any | None = None,
        transform: str = "auto",
    ) -> None:
        """Initialize the tree builder with backend and OpenCL queue options."""
        self.backend = backend
        self.queue = queue
        self.transform = transform

    def build(
        self,
        points: np.ndarray,
        dim: int | None = None,
        max_particles_per_leaf: int = 16,
        *,
        origin: np.ndarray | Sequence[float] | None = None,
        extent: float | None = None,
        max_level: int | None = None,
        keep_karras: bool = False,
    ) -> DeviceTree:
        """Build a level-Morton-ordered :class:`DeviceTree` from *points*."""
        if dim is None:
            arr_raw = np.asarray(points)
            if arr_raw.ndim != 2 or arr_raw.shape[1] not in (2, 3):
                raise ValueError(
                    f"cannot infer dim from points shape {arr_raw.shape!r}"
                )
            d = int(arr_raw.shape[1])
        else:
            d = _check_dim(dim)
        pts = _normalize_points(points, d)
        n_pts = int(pts.shape[0])
        max_ppl = max(1, int(max_particles_per_leaf))
        orig, ext = _compute_bounding_box(pts, origin, extent)
        n_bits_axis = _MORTON_BITS_2D if d == 2 else _MORTON_BITS_3D
        total_bits = d * n_bits_axis
        pad_bits = 64 - total_bits
        max_allowed_lev = _MAX_LEVEL_2D if d == 2 else _MAX_LEVEL_3D
        max_lev = (
            max_allowed_lev
            if max_level is None
            else min(max(1, int(max_level)), max_allowed_lev)
        )
        resolved = resolve_device_backend(self.backend, queue=self.queue)
        timings: dict[str, float] = {}

        if n_pts <= max_ppl:
            return _build_single_box_tree(pts, d, orig, ext, resolved, timings)

        if resolved == "opencl":
            return self._build_opencl(
                pts,
                d,
                orig,
                ext,
                max_ppl,
                max_lev,
                n_bits_axis,
                total_bits,
                pad_bits,
                keep_karras,
                timings,
            )
        if resolved == "loopty-c":
            return self._build_native_c(
                pts,
                d,
                orig,
                ext,
                max_ppl,
                max_lev,
                n_bits_axis,
                total_bits,
                pad_bits,
                keep_karras,
                timings,
            )
        return self._build_numpy(
            pts,
            d,
            orig,
            ext,
            max_ppl,
            max_lev,
            n_bits_axis,
            pad_bits,
            keep_karras,
            timings,
        )

    def _build_native_c(
        self,
        pts: np.ndarray,
        d: int,
        orig: np.ndarray,
        ext: float,
        max_ppl: int,
        max_lev: int,
        n_bits_axis: int,
        total_bits: int,
        pad_bits: int,
        keep_karras: bool,
        timings: dict[str, float],
    ) -> DeviceTree:
        """Execute all 4 Stage-1 sub-stages via compiled Native-C AVX-512 OpenMP."""
        n_pts = int(pts.shape[0])
        n_int = n_pts - 1
        n_ch = 1 << d
        n_log = max(2, n_pts.bit_length() + 1)
        lut = _morton_dilation_lut(d)
        grid_scale = float(1 << n_bits_axis)
        max_coord = (1 << n_bits_axis) - 1

        # Step 1a: Morton encode
        t0 = time.perf_counter()
        keys = np.empty(n_pts, dtype=np.int64)
        vals = np.empty(n_pts, dtype=np.int32)
        px = np.ascontiguousarray(pts[:, 0], dtype=np.float64)
        py = np.ascontiguousarray(pts[:, 1], dtype=np.float64)
        if d == 2:
            _morton_2d_c()(
                px=px,
                py=py,
                lut2=lut,
                out_keys=keys,
                out_vals=vals,
                orig_x=float(orig[0]),
                orig_y=float(orig[1]),
                inv_ext=1.0 / ext,
                grid_scale=grid_scale,
                max_coord=max_coord,
            )
        else:
            pz = np.ascontiguousarray(pts[:, 2], dtype=np.float64)
            _morton_3d_c()(
                px=px,
                py=py,
                pz=pz,
                lut3=lut,
                out_keys=keys,
                out_vals=vals,
                orig_x=float(orig[0]),
                orig_y=float(orig[1]),
                orig_z=float(orig[2]),
                inv_ext=1.0 / ext,
                grid_scale=grid_scale,
                max_coord=max_coord,
            )
        timings["morton_encode"] = time.perf_counter() - t0

        # Step 1b: 8-bit parallel radix sort
        t0 = time.perf_counter()
        sorted_keys, perm = _device_radix_sort_c(keys, vals, n_bits=total_bits)
        timings["radix_sort"] = time.perf_counter() - t0

        # Step 1c: Karras (2012) O(N) parallel binary radix tree
        t0 = time.perf_counter()
        k_left = np.empty(n_int, dtype=np.int32)
        k_right = np.empty(n_int, dtype=np.int32)
        k_lleaf = np.empty(n_int, dtype=np.int32)
        k_rleaf = np.empty(n_int, dtype=np.int32)
        k_delta = np.empty(n_int, dtype=np.int32)
        k_lo = np.empty(n_int, dtype=np.int32)
        k_hi = np.empty(n_int, dtype=np.int32)
        _karras_c()(
            keys=sorted_keys,
            out_left=k_left,
            out_right=k_right,
            out_left_leaf=k_lleaf,
            out_right_leaf=k_rleaf,
            out_delta=k_delta,
            out_lo=k_lo,
            out_hi=k_hi,
            n_log=n_log,
        )
        k_parent = np.zeros(n_int, dtype=np.int32)
        l_parent = np.zeros(n_pts, dtype=np.int32)
        fn_kp = _karras_parents_c()
        fn_kp(
            child_ids=k_left,
            is_leaf=k_lleaf,
            internal_parent=k_parent,
            leaf_parent=l_parent,
        )
        fn_kp(
            child_ids=k_right,
            is_leaf=k_rleaf,
            internal_parent=k_parent,
            leaf_parent=l_parent,
        )
        timings["karras_radix_tree"] = time.perf_counter() - t0

        # Step 1d: Compact Karras binary tree -> level-Morton quadtree/octree
        t0 = time.perf_counter()
        k_lev = np.empty(n_int, dtype=np.int32)
        k_rep = np.empty(n_int, dtype=np.int32)
        _karras_rep_c()(
            k_delta=k_delta,
            k_parent=k_parent,
            out_lev=k_lev,
            out_rep=k_rep,
            dim_val=d,
            pad_bits=pad_bits,
            max_level=max_lev,
        )
        n_nodes = n_int + n_pts
        emit_cnt = np.empty(n_nodes, dtype=np.int32)
        start_lev = np.empty(n_nodes, dtype=np.int32)
        p_lo = np.empty(n_nodes, dtype=np.int32)
        p_hi = np.empty(n_nodes, dtype=np.int32)
        _karras_count_c()(
            k_lev=k_lev,
            k_rep=k_rep,
            k_lo=k_lo,
            k_hi=k_hi,
            k_parent=k_parent,
            leaf_parent=l_parent,
            out_emit_cnt=emit_cnt,
            out_start_lev=start_lev,
            out_p_lo=p_lo,
            out_p_hi=p_hi,
            max_level=max_lev,
            max_ppl=max_ppl,
        )
        emit_off, n_boxes = _device_exclusive_scan_c(emit_cnt)
        emit_offsets = np.empty(n_nodes + 1, dtype=np.int32)
        emit_offsets[:n_nodes] = emit_off
        emit_offsets[n_nodes] = n_boxes
        raw_skeys = np.empty(n_boxes, dtype=np.int64)
        raw_bidx = np.empty(n_boxes, dtype=np.int32)
        raw_lev = np.empty(n_boxes, dtype=np.int32)
        raw_st = np.empty(n_boxes, dtype=np.int64)
        raw_en = np.empty(n_boxes, dtype=np.int64)
        _karras_emit_c()(
            emit_cnt_d=emit_cnt.astype(np.int64, copy=False),
            start_lev=start_lev,
            p_lo=p_lo,
            p_hi=p_hi,
            out_sort_keys=Rows(raw_skeys, offsets=emit_offsets),
            out_levels=Rows(raw_lev, offsets=emit_offsets),
            out_starts=Rows(raw_st, offsets=emit_offsets),
            out_ends=Rows(raw_en, offsets=emit_offsets),
        )
        _iota_c()(out=raw_bidx)
        # Sort boxes by (level << 32) | start_idx (40 bits -> 5 radix passes).
        _, box_order = _device_radix_sort_c(raw_skeys, raw_bidx, n_bits=40)

        levels = np.empty(n_boxes, dtype=np.int32)
        box_starts = np.empty(n_boxes, dtype=np.int64)
        box_ends = np.empty(n_boxes, dtype=np.int64)
        coords = np.empty((n_boxes, d), dtype=np.int64)
        centers = np.empty((d, n_boxes), dtype=np.float64)
        child_octant = np.empty(n_boxes, dtype=np.int32)
        _octree_gather_c()(
            order=box_order,
            raw_levels=raw_lev,
            raw_starts=raw_st,
            raw_ends=raw_en,
            sorted_morton=sorted_keys,
            out_levels=levels,
            out_starts=box_starts,
            out_ends=box_ends,
            out_coords=coords,
            out_centers=centers,
            out_child_octant=child_octant,
            root_origin=orig,
            root_extent=ext,
            n_bits_axis=n_bits_axis,
        )
        level_starts, n_levels = _compute_level_starts(levels)
        parents = np.zeros(n_boxes, dtype=np.int32)
        child_flat_slot = np.zeros(n_boxes, dtype=np.int32)
        children = np.zeros((n_ch, n_boxes), dtype=np.int32)
        lo_tmp = np.empty(n_boxes, dtype=np.int32)
        hi_tmp = np.empty(n_boxes, dtype=np.int32)
        _octree_link_c()(
            box_levels=levels,
            box_starts=box_starts,
            child_octant=child_octant,
            level_starts=level_starts,
            out_parents=parents,
            out_child_flat_slot=child_flat_slot,
            out_lo_tmp=lo_tmp,
            out_hi_tmp=hi_tmp,
            n_log=max(2, n_boxes.bit_length() + 1),
        )
        if n_boxes > 1:
            nr_ids = np.arange(1, n_boxes, dtype=np.int32)
            _scatter_ch_c()(
                flat_slots=np.ascontiguousarray(child_flat_slot[1:]),
                box_ids=nr_ids,
                children_flat=children.ravel(),
            )
        sorted_pts = np.empty((n_pts, d), dtype=np.float64)
        _reorder_pts_c()(pts_in=pts, perm=perm, pts_out=sorted_pts)
        is_leaf_mask = (~np.any(children != 0, axis=0)).astype(np.int32)
        leaf_box_ids = np.flatnonzero(is_leaf_mask).astype(np.int32)
        timings["octree_compact"] = time.perf_counter() - t0

        return DeviceTree(
            dim=d,
            n_particles=n_pts,
            n_boxes=n_boxes,
            n_leaves=int(leaf_box_ids.shape[0]),
            n_levels=n_levels,
            root_origin=orig,
            root_extent=ext,
            particle_perm=perm,
            sorted_morton=sorted_keys,
            sorted_points=sorted_pts,
            box_starts=box_starts,
            box_ends=box_ends,
            parents=parents,
            children=children,
            child_octant=child_octant,
            levels=levels,
            centers=centers,
            coords=coords,
            leaf_box_ids=leaf_box_ids,
            level_start_box_nrs=level_starts,
            is_leaf_mask=is_leaf_mask,
            backend="loopty-c",
            stage_timings=timings,
            karras_left=k_left if keep_karras else None,
            karras_right=k_right if keep_karras else None,
            karras_parent=k_parent if keep_karras else None,
        )

    def _build_opencl(
        self,
        pts: np.ndarray,
        d: int,
        orig: np.ndarray,
        ext: float,
        max_ppl: int,
        max_lev: int,
        n_bits_axis: int,
        total_bits: int,
        pad_bits: int,
        keep_karras: bool,
        timings: dict[str, float],
    ) -> DeviceTree:
        """Execute all 4 Stage-1 compute sub-stages on OpenCL device buffers.

        All Morton encoding, radix sorting, Karras radix-tree construction, and
        octree compaction kernels run on device buffers; two compact metadata
        arrays (``levels`` boundaries and ``children`` leaf masks) are synced to
        host before returning host-accessible NumPy views in :class:`DeviceTree`.
        """
        import pyopencl.array as cla

        q = self.queue
        assert q is not None
        tf = self.transform
        n_pts = int(pts.shape[0])
        n_int = n_pts - 1
        n_ch = 1 << d
        n_log = max(2, n_pts.bit_length() + 1)
        lut_dev = to_device(q, _morton_dilation_lut(d))
        grid_scale = float(1 << n_bits_axis)
        max_coord = (1 << n_bits_axis) - 1

        # Step 1a: Device Morton encode
        q.finish()
        t0 = time.perf_counter()
        keys_dev = cla.empty(q, (n_pts,), dtype=np.int64)
        vals_dev = cla.empty(q, (n_pts,), dtype=np.int32)
        px_dev = to_device(q, np.ascontiguousarray(pts[:, 0], dtype=np.float64))
        py_dev = to_device(q, np.ascontiguousarray(pts[:, 1], dtype=np.float64))
        if d == 2:
            _launch_ocl_schedule(
                select_1d_schedule(_morton_2d_ocl, q, tf),
                q,
                n_items=n_pts,
                px=px_dev,
                py=py_dev,
                lut2=lut_dev,
                out_keys=keys_dev,
                out_vals=vals_dev,
                orig_x=float(orig[0]),
                orig_y=float(orig[1]),
                inv_ext=1.0 / ext,
                grid_scale=grid_scale,
                max_coord=max_coord,
            )
        else:
            pz_dev = to_device(
                q, np.ascontiguousarray(pts[:, 2], dtype=np.float64)
            )
            _launch_ocl_schedule(
                select_1d_schedule(_morton_3d_ocl, q, tf),
                q,
                n_items=n_pts,
                px=px_dev,
                py=py_dev,
                pz=pz_dev,
                lut3=lut_dev,
                out_keys=keys_dev,
                out_vals=vals_dev,
                orig_x=float(orig[0]),
                orig_y=float(orig[1]),
                orig_z=float(orig[2]),
                inv_ext=1.0 / ext,
                grid_scale=grid_scale,
                max_coord=max_coord,
            )
        q.finish()
        timings["morton_encode"] = time.perf_counter() - t0

        # Step 1b: Device 8-bit parallel radix sort
        t0 = time.perf_counter()
        skeys_dev, perm_dev = _device_radix_sort_ocl_bufs(
            keys_dev, vals_dev, q, n_bits=total_bits, transform=tf
        )
        q.finish()
        timings["radix_sort"] = time.perf_counter() - t0

        # Step 1c: Karras (2012) parallel binary radix tree on device
        t0 = time.perf_counter()
        k_left_dev = cla.empty(q, (n_int,), dtype=np.int32)
        k_right_dev = cla.empty(q, (n_int,), dtype=np.int32)
        k_lleaf_dev = cla.empty(q, (n_int,), dtype=np.int32)
        k_rleaf_dev = cla.empty(q, (n_int,), dtype=np.int32)
        k_delta_dev = cla.empty(q, (n_int,), dtype=np.int32)
        k_lo_dev = cla.empty(q, (n_int,), dtype=np.int32)
        k_hi_dev = cla.empty(q, (n_int,), dtype=np.int32)
        _launch_ocl_schedule(
            select_1d_schedule(_karras_ocl, q, tf),
            q,
            n_items=n_int,
            keys=skeys_dev,
            out_left=k_left_dev,
            out_right=k_right_dev,
            out_left_leaf=k_lleaf_dev,
            out_right_leaf=k_rleaf_dev,
            out_delta=k_delta_dev,
            out_lo=k_lo_dev,
            out_hi=k_hi_dev,
            n_log=n_log,
        )
        k_parent_dev = cla.zeros(q, (n_int,), dtype=np.int32)
        l_parent_dev = cla.zeros(q, (n_pts,), dtype=np.int32)
        s_kp = select_1d_schedule(_karras_parents_ocl, q, tf)
        _launch_ocl_schedule(
            s_kp,
            q,
            n_items=n_int,
            child_ids=k_left_dev,
            is_leaf=k_lleaf_dev,
            internal_parent=k_parent_dev,
            leaf_parent=l_parent_dev,
        )
        _launch_ocl_schedule(
            s_kp,
            q,
            n_items=n_int,
            child_ids=k_right_dev,
            is_leaf=k_rleaf_dev,
            internal_parent=k_parent_dev,
            leaf_parent=l_parent_dev,
        )
        q.finish()
        timings["karras_radix_tree"] = time.perf_counter() - t0

        # Step 1d: Compact Karras binary tree -> level-Morton quadtree/octree
        t0 = time.perf_counter()
        k_lev_dev = cla.empty(q, (n_int,), dtype=np.int32)
        k_rep_dev = cla.empty(q, (n_int,), dtype=np.int32)
        _launch_ocl_schedule(
            select_1d_schedule(_karras_rep_ocl, q, tf),
            q,
            n_items=n_int,
            k_delta=k_delta_dev,
            k_parent=k_parent_dev,
            out_lev=k_lev_dev,
            out_rep=k_rep_dev,
            dim_val=d,
            pad_bits=pad_bits,
            max_level=max_lev,
        )
        n_nodes = n_int + n_pts
        emit_cnt_dev = cla.empty(q, (n_nodes,), dtype=np.int32)
        start_lev_dev = cla.empty(q, (n_nodes,), dtype=np.int32)
        p_lo_dev = cla.empty(q, (n_nodes,), dtype=np.int32)
        p_hi_dev = cla.empty(q, (n_nodes,), dtype=np.int32)
        _launch_ocl_schedule(
            select_1d_schedule(_karras_count_ocl, q, tf),
            q,
            n_items=n_nodes,
            k_lev=k_lev_dev,
            k_rep=k_rep_dev,
            k_lo=k_lo_dev,
            k_hi=k_hi_dev,
            k_parent=k_parent_dev,
            leaf_parent=l_parent_dev,
            out_emit_cnt=emit_cnt_dev,
            out_start_lev=start_lev_dev,
            out_p_lo=p_lo_dev,
            out_p_hi=p_hi_dev,
            max_level=max_lev,
            max_ppl=max_ppl,
        )
        emit_off_dev, n_boxes = _device_exclusive_scan_ocl_buf(
            emit_cnt_dev, q, transform=tf
        )
        emit_offsets_dev = cla.empty(q, (n_nodes + 1,), dtype=np.int32)
        emit_offsets_dev[:n_nodes] = emit_off_dev
        emit_offsets_dev[n_nodes] = np.int32(n_boxes)
        raw_skeys_dev = cla.empty(q, (n_boxes,), dtype=np.int64)
        raw_bidx_dev = cla.empty(q, (n_boxes,), dtype=np.int32)
        raw_lev_dev = cla.empty(q, (n_boxes,), dtype=np.int32)
        raw_st_dev = cla.empty(q, (n_boxes,), dtype=np.int64)
        raw_en_dev = cla.empty(q, (n_boxes,), dtype=np.int64)
        _launch_ocl_schedule(
            select_1d_schedule(_karras_emit_ocl, q, tf),
            q,
            n_items=n_nodes,
            force_direct=True,
            emit_cnt_d=emit_cnt_dev.astype(np.int64, queue=q),
            start_lev=start_lev_dev,
            p_lo=p_lo_dev,
            p_hi=p_hi_dev,
            out_sort_keys=Rows(raw_skeys_dev, offsets=emit_offsets_dev),
            out_levels=Rows(raw_lev_dev, offsets=emit_offsets_dev),
            out_starts=Rows(raw_st_dev, offsets=emit_offsets_dev),
            out_ends=Rows(raw_en_dev, offsets=emit_offsets_dev),
        )
        select_1d_schedule(_iota_ocl, q, tf).launch(q, out=raw_bidx_dev)
        _, box_order_dev = _device_radix_sort_ocl_bufs(
            raw_skeys_dev, raw_bidx_dev, q, n_bits=40, transform=tf
        )

        levels_dev = cla.empty(q, (n_boxes,), dtype=np.int32)
        box_starts_dev = cla.empty(q, (n_boxes,), dtype=np.int64)
        box_ends_dev = cla.empty(q, (n_boxes,), dtype=np.int64)
        coords_dev = cla.empty(q, (n_boxes, d), dtype=np.int64)
        centers_dev = cla.empty(q, (d, n_boxes), dtype=np.float64)
        child_oct_dev = cla.empty(q, (n_boxes,), dtype=np.int32)
        _launch_ocl_schedule(
            select_1d_schedule(_octree_gather_ocl, q, tf),
            q,
            n_items=n_boxes,
            order=box_order_dev,
            raw_levels=raw_lev_dev,
            raw_starts=raw_st_dev,
            raw_ends=raw_en_dev,
            sorted_morton=skeys_dev,
            out_levels=levels_dev,
            out_starts=box_starts_dev,
            out_ends=box_ends_dev,
            out_coords=coords_dev,
            out_centers=centers_dev,
            out_child_octant=child_oct_dev,
            root_origin=to_device(q, orig),
            root_extent=ext,
            n_bits_axis=n_bits_axis,
        )
        levels = to_host(q, levels_dev).astype(np.int32, copy=False)
        level_starts, n_levels = _compute_level_starts(levels)
        parents_dev = cla.zeros(q, (n_boxes,), dtype=np.int32)
        child_flat_slot_dev = cla.zeros(q, (n_boxes,), dtype=np.int32)
        children_dev = cla.zeros(q, (n_ch, n_boxes), dtype=np.int32)
        lo_tmp_dev = cla.empty(q, (n_boxes,), dtype=np.int32)
        hi_tmp_dev = cla.empty(q, (n_boxes,), dtype=np.int32)
        _launch_ocl_schedule(
            select_1d_schedule(_octree_link_ocl, q, tf),
            q,
            n_items=n_boxes,
            box_levels=levels_dev,
            box_starts=box_starts_dev,
            child_octant=child_oct_dev,
            level_starts=to_device(
                q, np.ascontiguousarray(level_starts, dtype=np.int32)
            ),
            out_parents=parents_dev,
            out_child_flat_slot=child_flat_slot_dev,
            out_lo_tmp=lo_tmp_dev,
            out_hi_tmp=hi_tmp_dev,
            n_log=max(2, n_boxes.bit_length() + 1),
        )
        if n_boxes > 1:
            nr_ids_dev = to_device(q, np.arange(1, n_boxes, dtype=np.int32))
            select_1d_schedule(_scatter_ch_ocl, q, tf).launch(
                q,
                flat_slots=child_flat_slot_dev[1:].copy(),
                box_ids=nr_ids_dev,
                children_flat=children_dev.reshape(n_ch * n_boxes),
            )
        sorted_pts_dev = cla.empty(q, (n_pts, d), dtype=np.float64)
        select_1d_schedule(_reorder_pts_ocl, q, tf).launch(
            q,
            pts_in=to_device(q, pts),
            perm=perm_dev,
            pts_out=sorted_pts_dev,
        )
        q.finish()
        timings["octree_compact"] = time.perf_counter() - t0

        children = to_host(q, children_dev).astype(np.int32, copy=False)
        is_leaf_mask = (~np.any(children != 0, axis=0)).astype(np.int32)
        leaf_box_ids = np.flatnonzero(is_leaf_mask).astype(np.int32)
        return DeviceTree(
            dim=d,
            n_particles=n_pts,
            n_boxes=n_boxes,
            n_leaves=int(leaf_box_ids.shape[0]),
            n_levels=n_levels,
            root_origin=orig,
            root_extent=ext,
            particle_perm=to_host(q, perm_dev).astype(np.int32, copy=False),
            sorted_morton=to_host(q, skeys_dev).astype(np.int64, copy=False),
            sorted_points=to_host(q, sorted_pts_dev).astype(
                np.float64, copy=False
            ),
            box_starts=to_host(q, box_starts_dev).astype(np.int64, copy=False),
            box_ends=to_host(q, box_ends_dev).astype(np.int64, copy=False),
            parents=to_host(q, parents_dev).astype(np.int32, copy=False),
            children=children,
            child_octant=to_host(q, child_oct_dev).astype(np.int32, copy=False),
            levels=levels,
            centers=to_host(q, centers_dev).astype(np.float64, copy=False),
            coords=to_host(q, coords_dev).astype(np.int64, copy=False),
            leaf_box_ids=leaf_box_ids,
            level_start_box_nrs=level_starts,
            is_leaf_mask=is_leaf_mask,
            backend="opencl",
            stage_timings=timings,
            karras_left=(
                to_host(q, k_left_dev).astype(np.int32, copy=False)
                if keep_karras
                else None
            ),
            karras_right=(
                to_host(q, k_right_dev).astype(np.int32, copy=False)
                if keep_karras
                else None
            ),
            karras_parent=(
                to_host(q, k_parent_dev).astype(np.int32, copy=False)
                if keep_karras
                else None
            ),
        )

    def _build_numpy(
        self,
        pts: np.ndarray,
        d: int,
        orig: np.ndarray,
        ext: float,
        max_ppl: int,
        max_lev: int,
        n_bits_axis: int,
        pad_bits: int,
        keep_karras: bool,
        timings: dict[str, float],
    ) -> DeviceTree:
        """Pure-NumPy reference implementation of Stage 1."""
        n_pts = int(pts.shape[0])
        n_int = n_pts - 1
        n_ch = 1 << d
        grid_scale = float(1 << n_bits_axis)
        max_coord = (1 << n_bits_axis) - 1

        t0 = time.perf_counter()
        coords_p = np.clip(
            np.floor((pts - orig[None, :]) / ext * grid_scale).astype(np.int64),
            0,
            max_coord,
        )
        lut = _morton_dilation_lut(d)
        n_bytes = 4 if d == 2 else 3
        raw_keys = np.zeros(n_pts, dtype=np.int64)
        for b in range(n_bytes):
            sh = np.int64(8 * b)
            chunk = lut[(coords_p[:, 0] >> sh) & 255]
            for ax in range(1, d):
                chunk = chunk | (
                    lut[(coords_p[:, ax] >> sh) & 255] << np.int64(ax)
                )
            raw_keys = raw_keys | (chunk << np.int64(8 * d * b))
        timings["morton_encode"] = time.perf_counter() - t0

        t0 = time.perf_counter()
        perm = np.argsort(raw_keys, kind="stable").astype(np.int32)
        sorted_keys = np.ascontiguousarray(raw_keys[perm], dtype=np.int64)
        timings["radix_sort"] = time.perf_counter() - t0

        t0 = time.perf_counter()
        (
            k_left,
            k_right,
            _,
            _,
            k_delta,
            k_lo,
            k_hi,
            k_parent,
            l_parent,
        ) = _karras_radix_tree_numpy(sorted_keys)
        timings["karras_radix_tree"] = time.perf_counter() - t0

        t0 = time.perf_counter()
        k_lev = np.clip((k_delta - pad_bits) // d, 0, max_lev)
        k_cnt = k_hi - k_lo + 1
        raw_boxes: list[tuple[int, int, int]] = []

        def _oct_rep(node: int) -> int:
            lv = int(k_lev[node])
            cur = node
            for _ in range(d - 1):
                if cur == 0:
                    break
                p = int(k_parent[cur])
                if int(k_lev[p]) != lv:
                    break
                cur = p
            return cur

        for i in range(n_int):
            lev_u = int(k_lev[i])
            cnt_u = int(k_cnt[i])
            lo_i, hi_i = int(k_lo[i]), int(k_hi[i]) + 1
            if i == 0:
                end_l = 0 if cnt_u <= max_ppl else lev_u
                for lv in range(end_l + 1):
                    raw_boxes.append((lv, lo_i, hi_i))
            else:
                p0 = int(k_parent[i])
                p0_lev = int(k_lev[p0])
                if p0_lev < lev_u and p0_lev < max_lev:
                    rep = _oct_rep(p0)
                    if int(k_cnt[rep]) > max_ppl:
                        end_l = p0_lev + 1 if cnt_u <= max_ppl else lev_u
                        for lv in range(p0_lev + 1, end_l + 1):
                            raw_boxes.append((lv, lo_i, hi_i))
        for p_idx in range(n_pts):
            p0 = int(l_parent[p_idx])
            p0_lev = int(k_lev[p0])
            if p0_lev < max_lev:
                rep = _oct_rep(p0)
                if int(k_cnt[rep]) > max_ppl:
                    raw_boxes.append((p0_lev + 1, p_idx, p_idx + 1))

        raw_boxes.sort(key=lambda t: (t[0], t[1]))
        n_boxes = len(raw_boxes)
        levels = np.asarray([b[0] for b in raw_boxes], dtype=np.int32)
        box_starts = np.asarray([b[1] for b in raw_boxes], dtype=np.int64)
        box_ends = np.asarray([b[2] for b in raw_boxes], dtype=np.int64)
        sorted_coords_p = coords_p[perm]
        shifts = (n_bits_axis - levels.astype(np.int64))[:, None]
        coords = np.ascontiguousarray(
            sorted_coords_p[box_starts] >> shifts, dtype=np.int64
        )
        h_arr = ext / (np.int64(1) << levels.astype(np.int64)).astype(np.float64)
        centers = np.ascontiguousarray(
            orig[:, None] + (coords.T.astype(np.float64) + 0.5) * h_arr[None, :],
            dtype=np.float64,
        )
        child_octant = np.zeros(n_boxes, dtype=np.int32)
        for ax in range(d):
            child_octant |= ((coords[:, ax] & 1).astype(np.int32)) << ax
        child_octant[levels == 0] = 0

        level_starts, n_levels = _compute_level_starts(levels)
        parents = np.zeros(n_boxes, dtype=np.int32)
        children = np.zeros((n_ch, n_boxes), dtype=np.int32)
        for lv in range(1, n_levels):
            p0_s, p1_s = int(level_starts[lv - 1]), int(level_starts[lv])
            b0_s, b1_s = int(level_starts[lv]), int(level_starts[lv + 1])
            if b0_s == b1_s:
                continue
            p_starts = box_starts[p0_s:p1_s]
            c_starts = box_starts[b0_s:b1_s]
            p_rel = np.searchsorted(p_starts, c_starts, side="right") - 1
            p_ids = (p0_s + p_rel).astype(np.int32)
            b_ids = np.arange(b0_s, b1_s, dtype=np.int32)
            parents[b_ids] = p_ids
            children[child_octant[b_ids], p_ids] = b_ids

        sorted_pts = np.ascontiguousarray(pts[perm], dtype=np.float64)
        is_leaf_mask = (~np.any(children != 0, axis=0)).astype(np.int32)
        leaf_box_ids = np.flatnonzero(is_leaf_mask).astype(np.int32)
        timings["octree_compact"] = time.perf_counter() - t0
        return DeviceTree(
            dim=d,
            n_particles=n_pts,
            n_boxes=n_boxes,
            n_leaves=int(leaf_box_ids.shape[0]),
            n_levels=n_levels,
            root_origin=orig,
            root_extent=ext,
            particle_perm=perm,
            sorted_morton=sorted_keys,
            sorted_points=sorted_pts,
            box_starts=box_starts,
            box_ends=box_ends,
            parents=parents,
            children=children,
            child_octant=child_octant,
            levels=levels,
            centers=centers,
            coords=coords,
            leaf_box_ids=leaf_box_ids,
            level_start_box_nrs=level_starts,
            is_leaf_mask=is_leaf_mask,
            backend="numpy",
            stage_timings=timings,
            karras_left=k_left if keep_karras else None,
            karras_right=k_right if keep_karras else None,
            karras_parent=k_parent if keep_karras else None,
        )


def build_device_tree(
    points: np.ndarray,
    dim: int | None = None,
    max_particles_per_leaf: int = 16,
    *,
    backend: DeviceBackend = "auto",
    queue: Any | None = None,
    transform: str = "auto",
    origin: np.ndarray | Sequence[float] | None = None,
    extent: float | None = None,
    max_level: int | None = None,
    keep_karras: bool = False,
) -> DeviceTree:
    """Build an FMM quadtree or octree from *points* using device compute kernels.

    Executes 64-bit Morton encoding, multi-pass 8-bit parallel radix sort,
    Karras (2012) parallel binary radix tree construction, and level-Morton
    octree compaction on Native-C AVX-512 OpenMP or OpenCL GPU/CPU. On OpenCL
    devices, all compute kernels operate on device buffers with lightweight
    host metadata syncs for level boundaries and returns host-accessible arrays
    in :class:`DeviceTree`.
    """
    builder = DeviceTreeBuilder(backend=backend, queue=queue, transform=transform)
    return builder.build(
        points,
        dim=dim,
        max_particles_per_leaf=max_particles_per_leaf,
        origin=origin,
        extent=extent,
        max_level=max_level,
        keep_karras=keep_karras,
    )


# }}}


# {{{ Stage 2: Direct Colleague[9] (2D) & Colleague[27] (3D) Top-Down Table


def _extract_tree_arrays(
    tree: DeviceTree | NativeTreeGeometry,
) -> tuple[
    int,
    int,
    int,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    """Extract canonical hierarchy arrays from ``DeviceTree`` or geometry."""
    if isinstance(tree, DeviceTree):
        return (
            tree.dim,
            tree.n_boxes,
            tree.n_levels,
            tree.levels,
            tree.level_start_box_nrs,
            tree.parents,
            tree.children,
            tree.child_octant,
            tree.is_leaf_mask,
            tree.leaf_box_ids,
        )
    tree.ensure_hierarchy()
    assert tree.parent_box_ids is not None
    assert tree.child_box_ids is not None
    assert tree.leaf_box_ids is not None
    coords = tree.box_coords
    child_oct = np.zeros(tree.n_boxes, dtype=np.int32)
    for ax in range(tree.dim):
        child_oct |= ((coords[:, ax] & 1).astype(np.int32)) << ax
    child_oct[tree.box_levels == 0] = 0
    # Canonicalize child slots to bit ``a`` = axis ``a`` parity so external
    # trees (e.g. boxtree.Tree) match _colleague_lut bit-for-bit.
    children = np.zeros((1 << tree.dim, tree.n_boxes), dtype=np.int32)
    nr = np.flatnonzero(tree.box_levels > 0)
    if nr.size > 0:
        children[child_oct[nr], tree.parent_box_ids[nr]] = nr.astype(
            np.int32, copy=False
        )
    return (
        tree.dim,
        tree.n_boxes,
        tree.n_levels,
        tree.box_levels,
        tree.level_start_box_nrs,
        tree.parent_box_ids,
        children,
        child_oct,
        tree.is_leaf_mask,
        tree.leaf_box_ids,
    )


_USE_TABLE_QUEUE: Any = object()


@dataclass
class ColleagueTable:
    """Direct ``colleague[3^d]`` neighbor table with zero hash probing.

    Stores ``colleagues[box, 0..3^d-1]`` as ``int32`` (``36 B/box`` in 2D,
    ``108 B/box`` in 3D, ``-1`` for absent colleagues) and exposes direct
    zero-CSR List-1, List-2, List-3, and List-4 query methods.
    """

    dim: int
    n_boxes: int
    n_levels: int
    colleagues: np.ndarray
    box_levels: np.ndarray
    parents: np.ndarray
    children: np.ndarray
    child_octant: np.ndarray
    is_leaf_mask: np.ndarray
    leaf_box_ids: np.ndarray
    backend: ResolvedDeviceBackend
    build_seconds: float
    queue: Any | None = None
    transform: str = "auto"
    _dev_cache: dict[int, dict[str, Any]] = field(
        default_factory=dict, init=False, repr=False
    )

    @property
    def nbytes(self) -> int:
        """Return total byte footprint of the ``colleagues`` table."""
        return int(self.colleagues.nbytes)

    @property
    def bytes_per_box(self) -> float:
        """Return exact byte footprint per box (``36`` in 2D, ``108`` in 3D)."""
        return float(self.colleagues.nbytes) / float(max(1, self.n_boxes))

    def _device_bufs(self, queue: Any) -> dict[str, Any]:
        """Return cached OpenCL device buffers for zero-CSR colleague queries."""
        cid = id(queue.context)
        cached = self._dev_cache.get(cid)
        if cached is not None:
            return cached
        pcol_l2, coct_l2 = _colleague_list2_lut(self.dim)
        bufs: dict[str, Any] = {
            "colleagues": to_device(queue, self.colleagues),
            "box_levels": to_device(queue, self.box_levels),
            "parents": to_device(queue, self.parents),
            "children": to_device(queue, self.children),
            "child_octant": to_device(queue, self.child_octant),
            "is_leaf": to_device(queue, self.is_leaf_mask),
            "leaf_ids": to_device(queue, self.leaf_box_ids),
            "pcol_l2": to_device(queue, pcol_l2),
            "coct_l2": to_device(queue, coct_l2),
        }
        self._dev_cache[cid] = bufs
        return bufs

    def _resolve_query_backend(
        self,
        backend: DeviceBackend | None,
        queue: Any,
    ) -> tuple[ResolvedDeviceBackend, Any | None]:
        """Resolve ``(backend, queue)``, preserving explicit ``queue=None``."""
        if queue is _USE_TABLE_QUEUE:
            active_q = self.queue
            req_backend: DeviceBackend = (
                self.backend if backend is None else backend
            )
        elif queue is None:
            active_q = None
            if backend is not None:
                req_backend = backend
            elif self.backend == "opencl":
                req_backend = "loopty-c" if native_c_available() else "numpy"
            else:
                req_backend = self.backend
        else:
            active_q = queue
            req_backend = "opencl" if backend is None else backend
        return resolve_device_backend(req_backend, queue=active_q), active_q

    def query_list1_case(
        self,
        case_id: int,
        leaf_ids: np.ndarray | None = None,
        *,
        backend: DeviceBackend | None = None,
        queue: Any = _USE_TABLE_QUEUE,
    ) -> CaseInteractionPairs:
        """Return dense contiguous ``(tbox, sbox)`` pairs for one 2:1 List-1 case."""
        specs = list1_case_specs_for_dim(self.dim)
        if not (0 <= case_id < len(specs)):
            raise IndexError(
                f"case_id={case_id} out of range [0, {len(specs)})"
            )
        dlev, offset = specs[case_id]
        l_ids = (
            self.leaf_box_ids
            if leaf_ids is None
            else np.ascontiguousarray(leaf_ids, dtype=np.int32)
        )
        n_l = int(l_ids.shape[0])
        if n_l == 0:
            empty = np.empty(0, dtype=np.int32)
            return CaseInteractionPairs(case_id, dlev, offset, empty, empty)

        _, same_slot_arr, coarser_arr, finer_arr = _colleague_list1_case_lut(
            self.dim
        )
        same_slot = int(same_slot_arr[case_id])
        coarser_row = np.ascontiguousarray(coarser_arr[case_id], dtype=np.int32)
        fine_col = int(finer_arr[case_id, 0])
        fine_oct = int(finer_arr[case_id, 1])

        eff_backend, active_q = self._resolve_query_backend(backend, queue)

        if eff_backend == "opencl":
            import pyopencl.array as cla

            assert active_q is not None
            bufs = self._device_bufs(active_q)
            l_dev = (
                bufs["leaf_ids"]
                if leaf_ids is None
                else to_device(active_q, l_ids)
            )
            out_dev = cla.empty(active_q, (n_l,), dtype=np.int32)
            _launch_ocl_schedule(
                select_1d_schedule(
                    _colleague_l1_case_ocl, active_q, self.transform
                ),
                active_q,
                n_items=n_l,
                leaf_ids=l_dev,
                box_levels=bufs["box_levels"],
                parents=bufs["parents"],
                child_octant=bufs["child_octant"],
                children=bufs["children"],
                is_leaf=bufs["is_leaf"],
                colleagues=bufs["colleagues"],
                coarser_slot_by_oct=to_device(active_q, coarser_row),
                out_hit_sbox=out_dev,
                case_dlev=dlev,
                same_slot=same_slot,
                fine_col_slot=fine_col,
                fine_child_oct=fine_oct,
            )
            hits = to_host(active_q, out_dev).astype(np.int32, copy=False)
        elif eff_backend == "loopty-c":
            hits = np.empty(n_l, dtype=np.int32)
            _colleague_l1_case_c()(
                leaf_ids=l_ids,
                box_levels=self.box_levels,
                parents=self.parents,
                child_octant=self.child_octant,
                children=self.children,
                is_leaf=self.is_leaf_mask,
                colleagues=self.colleagues,
                coarser_slot_by_oct=coarser_row,
                out_hit_sbox=hits,
                case_dlev=dlev,
                same_slot=same_slot,
                fine_col_slot=fine_col,
                fine_child_oct=fine_oct,
            )
        else:
            hits = np.full(n_l, -1, dtype=np.int32)
            if dlev == 0:
                c = self.colleagues[l_ids, same_slot]
                ok = c >= 0
                if np.any(ok):
                    ok_idx = np.flatnonzero(ok)
                    c_ok = c[ok_idx]
                    lf = self.is_leaf_mask[c_ok] == 1
                    hits[ok_idx[lf]] = c_ok[lf]
            elif dlev == -1:
                ps = coarser_row[self.child_octant[l_ids]]
                ok = (self.box_levels[l_ids] >= 1) & (ps >= 0)
                if np.any(ok):
                    ok_idx = np.flatnonzero(ok)
                    q_box = self.colleagues[
                        self.parents[l_ids[ok_idx]], ps[ok_idx]
                    ]
                    q_ok = q_box >= 0
                    if np.any(q_ok):
                        idx2 = ok_idx[q_ok]
                        qb2 = q_box[q_ok]
                        lf = self.is_leaf_mask[qb2] == 1
                        hits[idx2[lf]] = qb2[lf]
            else:
                c = self.colleagues[l_ids, fine_col]
                ok = c >= 0
                if np.any(ok):
                    ok_idx = np.flatnonzero(ok)
                    ch = self.children[fine_oct, c[ok_idx]]
                    c_ok = ch > 0
                    if np.any(c_ok):
                        idx2 = ok_idx[c_ok]
                        ch2 = ch[c_ok]
                        lf = self.is_leaf_mask[ch2] == 1
                        hits[idx2[lf]] = ch2[lf]

        valid = hits >= 0
        if not np.any(valid):
            empty = np.empty(0, dtype=np.int32)
            return CaseInteractionPairs(case_id, dlev, offset, empty, empty)
        return CaseInteractionPairs(
            case_id=case_id,
            dlev=dlev,
            offset=offset,
            target_boxes=np.ascontiguousarray(l_ids[valid], dtype=np.int32),
            source_boxes=np.ascontiguousarray(hits[valid], dtype=np.int32),
        )

    def iter_list1_cases(
        self,
        *,
        skip_empty: bool = False,
        leaf_ids: np.ndarray | None = None,
        backend: DeviceBackend | None = None,
        queue: Any = _USE_TABLE_QUEUE,
    ) -> Iterator[CaseInteractionPairs]:
        """Yield zero-CSR List-1 ``CaseInteractionPairs`` from ``colleagues``."""
        specs = list1_case_specs_for_dim(self.dim)
        uniform_leaves = (
            self.leaf_box_ids.size > 0
            and int(self.box_levels[self.leaf_box_ids].min())
            == int(self.box_levels[self.leaf_box_ids].max())
        )
        for cid, (dlev, offset) in enumerate(specs):
            if uniform_leaves and dlev != 0:
                if skip_empty:
                    continue
                empty = np.empty(0, dtype=np.int32)
                yield CaseInteractionPairs(
                    case_id=cid,
                    dlev=dlev,
                    offset=offset,
                    target_boxes=empty,
                    source_boxes=empty,
                )
                continue
            cp = self.query_list1_case(
                cid, leaf_ids=leaf_ids, backend=backend, queue=queue
            )
            if skip_empty and cp.n_pairs == 0:
                continue
            yield cp

    def query_list1_pairs(
        self,
        *,
        leaf_ids: np.ndarray | None = None,
        backend: DeviceBackend | None = None,
        queue: Any = _USE_TABLE_QUEUE,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return all 2:1 List-1 near-field pairs directly from ``colleagues``."""
        l_ids = (
            self.leaf_box_ids
            if leaf_ids is None
            else np.ascontiguousarray(leaf_ids, dtype=np.int32)
        )
        if l_ids.size == 0:
            empty = np.empty(0, dtype=np.int32)
            return empty, empty
        # Fast path for uniform trees: every non-negative colleague is a leaf.
        if (
            self.leaf_box_ids.size > 0
            and int(self.box_levels[self.leaf_box_ids].min())
            == int(self.box_levels[self.leaf_box_ids].max())
        ):
            cols = self.colleagues[l_ids]
            valid = cols >= 0
            ri, ci = np.nonzero(valid)
            return (
                np.ascontiguousarray(l_ids[ri], dtype=np.int32),
                np.ascontiguousarray(cols[ri, ci], dtype=np.int32),
            )
        ts: list[np.ndarray] = []
        ss: list[np.ndarray] = []
        for cp in self.iter_list1_cases(
            skip_empty=True, leaf_ids=l_ids, backend=backend, queue=queue
        ):
            ts.append(cp.target_boxes)
            ss.append(cp.source_boxes)
        if not ts:
            empty = np.empty(0, dtype=np.int32)
            return empty, empty
        return np.concatenate(ts), np.concatenate(ss)

    def query_list2_table(
        self,
        query_boxes: np.ndarray | None = None,
        *,
        backend: DeviceBackend | None = None,
        queue: Any = _USE_TABLE_QUEUE,
    ) -> np.ndarray:
        """Return dense ``(n_query, 6^d - 3^d)`` List-2 box IDs (``-1`` absent)."""
        qb = (
            np.arange(self.n_boxes, dtype=np.int32)
            if query_boxes is None
            else np.ascontiguousarray(query_boxes, dtype=np.int32)
        )
        n_q = int(qb.shape[0])
        n_slots = (6**self.dim) - (3**self.dim)
        if n_q == 0:
            return np.empty((0, n_slots), dtype=np.int32)
        pcol_l2, coct_l2 = _colleague_list2_lut(self.dim)
        eff_backend, active_q = self._resolve_query_backend(backend, queue)
        if eff_backend == "opencl":
            import pyopencl.array as cla

            assert active_q is not None
            bufs = self._device_bufs(active_q)
            out_dev = cla.empty(active_q, (n_q, n_slots), dtype=np.int32)
            _launch_ocl_schedule(
                select_1d_schedule(_colleague_l2_ocl, active_q, self.transform),
                active_q,
                n_items=n_q,
                query_boxes=to_device(active_q, qb),
                box_levels=bufs["box_levels"],
                parents=bufs["parents"],
                child_octant=bufs["child_octant"],
                children=bufs["children"],
                colleagues=bufs["colleagues"],
                pcol_lut=bufs["pcol_l2"],
                coct_lut=bufs["coct_l2"],
                out_sboxes=out_dev,
            )
            return to_host(active_q, out_dev).astype(np.int32, copy=False)
        if eff_backend == "loopty-c":
            out = np.empty((n_q, n_slots), dtype=np.int32)
            _colleague_l2_c()(
                query_boxes=qb,
                box_levels=self.box_levels,
                parents=self.parents,
                child_octant=self.child_octant,
                children=self.children,
                colleagues=self.colleagues,
                pcol_lut=pcol_l2,
                coct_lut=coct_l2,
                out_sboxes=out,
            )
            return out
        out = np.full((n_q, n_slots), -1, dtype=np.int32)
        active = self.box_levels[qb] >= 1
        if not np.any(active):
            return out
        idx_a = np.flatnonzero(active)
        ba = qb[idx_a]
        pa = self.parents[ba]
        oa = self.child_octant[ba]
        pslots = pcol_l2[oa]
        cocts = coct_l2[oa]
        pnbr = self.colleagues[pa[:, None], pslots]
        ok = pnbr >= 0
        if np.any(ok):
            rr, cc = np.nonzero(ok)
            ch = self.children[cocts[rr, cc], pnbr[rr, cc]]
            out[idx_a[rr], cc] = np.where(ch > 0, ch, -1)
        return out

    def query_list2_pairs(
        self,
        query_boxes: np.ndarray | None = None,
        *,
        backend: DeviceBackend | None = None,
        queue: Any = _USE_TABLE_QUEUE,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return all same-level List-2 cousin pairs directly from ``colleagues``."""
        qb = (
            np.arange(self.n_boxes, dtype=np.int32)
            if query_boxes is None
            else np.ascontiguousarray(query_boxes, dtype=np.int32)
        )
        tbl = self.query_list2_table(qb, backend=backend, queue=queue)
        qi, si = np.nonzero(tbl >= 0)
        if qi.size == 0:
            empty = np.empty(0, dtype=np.int32)
            return empty, empty
        return (
            np.ascontiguousarray(qb[qi], dtype=np.int32),
            np.ascontiguousarray(tbl[qi, si], dtype=np.int32),
        )

    def query_list3_pairs(
        self,
        leaf_ids: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return all 2:1 List-3 pairs (leaf target, finer well-separated source)."""
        l_ids = (
            self.leaf_box_ids
            if leaf_ids is None
            else np.ascontiguousarray(leaf_ids, dtype=np.int32)
        )
        if l_ids.size == 0:
            empty = np.empty(0, dtype=np.int32)
            return empty, empty
        l3_cols, l3_octs, _ = _colleague_list34_luts(self.dim)
        nbrs = self.colleagues[l_ids[:, None], l3_cols[None, :]]
        ok = nbrs >= 0
        if not np.any(ok):
            empty = np.empty(0, dtype=np.int32)
            return empty, empty
        ri, ci = np.nonzero(ok)
        ch = self.children[l3_octs[ci], nbrs[ri, ci]]
        valid = ch > 0
        if not np.any(valid):
            empty = np.empty(0, dtype=np.int32)
            return empty, empty
        return (
            np.ascontiguousarray(l_ids[ri[valid]], dtype=np.int32),
            np.ascontiguousarray(ch[valid], dtype=np.int32),
        )

    def query_list4_pairs(
        self,
        query_boxes: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return all 2:1 List-4 pairs (finer target, coarser separated leaf)."""
        qb = (
            np.arange(self.n_boxes, dtype=np.int32)
            if query_boxes is None
            else np.ascontiguousarray(query_boxes, dtype=np.int32)
        )
        active = self.box_levels[qb] >= 1
        if not np.any(active):
            empty = np.empty(0, dtype=np.int32)
            return empty, empty
        ba = qb[active]
        _, _, l4_mask = _colleague_list34_luts(self.dim)
        mask = l4_mask[self.child_octant[ba]] == 1
        pnbr = self.colleagues[self.parents[ba]]
        ok = mask & (pnbr >= 0)
        if not np.any(ok):
            empty = np.empty(0, dtype=np.int32)
            return empty, empty
        ri, ci = np.nonzero(ok)
        src = pnbr[ri, ci]
        lf = self.is_leaf_mask[src] == 1
        if not np.any(lf):
            empty = np.empty(0, dtype=np.int32)
            return empty, empty
        return (
            np.ascontiguousarray(ba[ri[lf]], dtype=np.int32),
            np.ascontiguousarray(src[lf], dtype=np.int32),
        )


def build_colleague_table(
    tree: DeviceTree | NativeTreeGeometry,
    *,
    backend: DeviceBackend = "auto",
    queue: Any | None = None,
    transform: str = "auto",
) -> ColleagueTable:
    """Build direct ``colleague[3^d]`` table in one top-down level-by-level pass.

    Executes :func:`colleague_build_level_kernel` top-down for ``lev = 1 .. L-1``
    on Native-C AVX-512 OpenMP or OpenCL GPU/CPU with zero hash probing and
    ``36 B/box`` (2D) / ``108 B/box`` (3D) storage.
    """
    (
        dim,
        n_boxes,
        n_levels,
        box_levels,
        level_starts,
        parents,
        children,
        child_octant,
        is_leaf_mask,
        leaf_box_ids,
    ) = _extract_tree_arrays(tree)
    n_col = 3**dim
    center_slot = n_col // 2
    pcol_lut, coct_lut = _colleague_lut(dim)
    resolved = resolve_device_backend(backend, queue=queue)

    t0 = time.perf_counter()
    if resolved == "opencl":
        import pyopencl.array as cla

        assert queue is not None
        col_host = np.full((n_boxes, n_col), -1, dtype=np.int32)
        col_host[0, center_slot] = 0
        col_dev = to_device(queue, col_host)
        parents_dev = to_device(queue, parents)
        coct_dev = to_device(queue, child_octant)
        children_dev = to_device(queue, children)
        pcol_lut_dev = to_device(queue, pcol_lut)
        coct_lut_dev = to_device(queue, coct_lut)
        sched = select_1d_schedule(_colleague_level_ocl, queue, transform)
        # Level-by-level top-down pass; boxes at level L read strictly level L-1.
        for lev in range(1, n_levels):
            b0, b1 = int(level_starts[lev]), int(level_starts[lev + 1])
            if b1 <= b0:
                continue
            lev_ids = np.arange(b0, b1, dtype=np.int32)
            col_out_dev = cla.empty(queue, (b1 - b0, n_col), dtype=np.int32)
            _launch_ocl_schedule(
                sched,
                queue,
                n_items=b1 - b0,
                level_boxes=to_device(queue, lev_ids),
                parents=parents_dev,
                child_octant=coct_dev,
                children=children_dev,
                parent_col_lut=pcol_lut_dev,
                child_oct_lut=coct_lut_dev,
                colleagues_in=col_dev,
                colleagues_out=col_out_dev,
            )
            col_dev[b0:b1] = col_out_dev
        queue.finish()
        colleagues = to_host(queue, col_dev).astype(np.int32, copy=False)
    elif resolved == "loopty-c":
        colleagues = np.full((n_boxes, n_col), -1, dtype=np.int32)
        colleagues[0, center_slot] = 0
        fn = _colleague_level_c()
        for lev in range(1, n_levels):
            b0, b1 = int(level_starts[lev]), int(level_starts[lev + 1])
            if b1 <= b0:
                continue
            lev_ids = np.arange(b0, b1, dtype=np.int32)
            col_out = np.empty((b1 - b0, n_col), dtype=np.int32)
            fn(
                level_boxes=lev_ids,
                parents=parents,
                child_octant=child_octant,
                children=children,
                parent_col_lut=pcol_lut,
                child_oct_lut=coct_lut,
                colleagues_in=colleagues,
                colleagues_out=col_out,
            )
            colleagues[b0:b1] = col_out
    else:
        colleagues = np.full((n_boxes, n_col), -1, dtype=np.int32)
        colleagues[0, center_slot] = 0
        for lev in range(1, n_levels):
            b0, b1 = int(level_starts[lev]), int(level_starts[lev + 1])
            if b1 <= b0:
                continue
            bids = np.arange(b0, b1, dtype=np.int32)
            p_ids = parents[bids]
            octs = child_octant[bids]
            pslots = pcol_lut[octs]
            cocts = coct_lut[octs]
            p_nbrs = colleagues[p_ids[:, None], pslots]
            ok = p_nbrs >= 0
            out_lev = np.full((b1 - b0, n_col), -1, dtype=np.int32)
            if np.any(ok):
                rr, cc = np.nonzero(ok)
                ch = children[cocts[rr, cc], p_nbrs[rr, cc]]
                out_lev[rr, cc] = np.where(ch > 0, ch, -1)
            colleagues[b0:b1] = out_lev
    elapsed = time.perf_counter() - t0

    return ColleagueTable(
        dim=dim,
        n_boxes=n_boxes,
        n_levels=n_levels,
        colleagues=colleagues,
        box_levels=box_levels,
        parents=parents,
        children=children,
        child_octant=child_octant,
        is_leaf_mask=is_leaf_mask,
        leaf_box_ids=leaf_box_ids,
        backend=resolved,
        build_seconds=elapsed,
        queue=queue,
        transform=transform,
    )


# }}}


# {{{ Stage 3: 32-Lane Cooperative Fused Dual-Tree Walk (Bonsai++)


def _pack_children_from_tree(
    children: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Pack non-zero child IDs contiguously into ``(packed_children, counts)``."""
    n_ch, n_boxes = int(children.shape[0]), int(children.shape[1])
    packed = np.zeros((n_boxes, n_ch), dtype=np.int32)
    counts = np.zeros(n_boxes, dtype=np.int32)
    ch_t = children.T
    for slot in range(n_ch):
        cid = ch_t[:, slot]
        rows = np.flatnonzero(cid > 0)
        if rows.size > 0:
            packed[rows, counts[rows]] = cid[rows]
            counts[rows] += 1
    return packed, counts


def _build_multipoles_3d_solid_harmonics(
    tree: DeviceTree,
    charges_sorted: np.ndarray,
    order_p: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute scale-invariant 3D real solid-harmonic multipoles (P2M + M2M)."""
    n_boxes = tree.n_boxes
    n_coeff = ((order_p + 1) * (order_p + 2)) // 2
    half_widths = (
        0.5
        * tree.root_extent
        / (np.int64(1) << tree.levels.astype(np.int64)).astype(np.float64)
    )
    mp_c = np.zeros((n_boxes, n_coeff), dtype=np.float64)
    mp_s = np.zeros((n_boxes, n_coeff), dtype=np.float64)

    # Vectorized P2M across all leaves (using explicit particle ranges since
    # leaves are in level-Morton order, not strictly increasing box_starts!).
    pts = tree.sorted_points
    leaves = tree.leaf_box_ids
    leaf_starts = tree.box_starts[leaves]
    leaf_counts = (tree.box_ends[leaves] - leaf_starts).astype(np.int64)
    tot_lp = int(leaf_counts.sum())
    if tot_lp > 0:
        cum = np.cumsum(leaf_counts)
        offs = np.arange(tot_lp, dtype=np.int64) - np.repeat(
            cum - leaf_counts, leaf_counts
        )
        pt_ids = np.repeat(leaf_starts, leaf_counts) + offs
        box_of_pt = np.repeat(leaves, leaf_counts)
        c_pts = tree.centers[:, box_of_pt].T
        hw_pts = half_widths[box_of_pt]
        dxyz = (pts[pt_ids] - c_pts) / hw_pts[:, None]
        dx = dxyz[:, 0]
        dy = dxyz[:, 1]
        dz = dxyz[:, 2]
        r2 = dx * dx + dy * dy + dz * dz
        q = charges_sorted[pt_ids]

        n_pts = tot_lp
        # Store R_{n, m} complex for each particle; sum into box_of_pt via bincount!
        rc_diag = np.ones(n_pts, dtype=np.float64)
        rs_diag = np.zeros(n_pts, dtype=np.float64)
        for m in range(order_p + 1):
            if m > 0:
                inv_2m = 0.5 / float(m)
                nc = (dx * rc_diag - dy * rs_diag) * inv_2m
                ns = (dy * rc_diag + dx * rs_diag) * inv_2m
                rc_diag, rs_diag = nc, ns
            w_m = 1.0 if m == 0 else 2.0
            r0c, r0s = rc_diag, rs_diag
            idx_mm = (m * (m + 1)) // 2 + m
            mp_c[:, idx_mm] = np.bincount(
                box_of_pt, weights=w_m * q * r0c, minlength=n_boxes
            )
            if m > 0:
                mp_s[:, idx_mm] = np.bincount(
                    box_of_pt, weights=w_m * q * r0s, minlength=n_boxes
                )
            if m + 1 <= order_p:
                r1c = dz * r0c
                r1s = dz * r0s
                idx_m1 = ((m + 1) * (m + 2)) // 2 + m
                mp_c[:, idx_m1] = np.bincount(
                    box_of_pt, weights=w_m * q * r1c, minlength=n_boxes
                )
                if m > 0:
                    mp_s[:, idx_m1] = np.bincount(
                        box_of_pt, weights=w_m * q * r1s, minlength=n_boxes
                    )
                for n_ord in range(m + 2, order_p + 1):
                    inv_den = 1.0 / float((n_ord + m) * (n_ord - m))
                    a_n = float(2 * n_ord - 1) * dz
                    r2c = (a_n * r1c - r2 * r0c) * inv_den
                    r2s = (a_n * r1s - r2 * r0s) * inv_den
                    r0c, r0s = r1c, r1s
                    r1c, r1s = r2c, r2s
                    idx_nm = (n_ord * (n_ord + 1)) // 2 + m
                    mp_c[:, idx_nm] = np.bincount(
                        box_of_pt, weights=w_m * q * r1c, minlength=n_boxes
                    )
                    if m > 0:
                        mp_s[:, idx_nm] = np.bincount(
                            box_of_pt, weights=w_m * q * r1s, minlength=n_boxes
                        )

    # Bottom-up M2M translation (level by level from n_levels-1 down to 1).
    # Precompute the 8 child-octant shift harmonics R_d for d in {-0.5, +0.5}^3!
    m2m_shifts = _precompute_3d_m2m_shift_harmonics(order_p)
    # Build full complex array M_raw[b, n, m] (without the 2 - delta_m0 factor)
    # for clean M2M convolution, then re-apply (2 - delta_m0).
    idx_n = np.empty(n_coeff, dtype=np.int32)
    idx_m = np.empty(n_coeff, dtype=np.int32)
    pos = 0
    for n_ord in range(order_p + 1):
        for m in range(n_ord + 1):
            idx_n[pos] = n_ord
            idx_m[pos] = m
            pos += 1
    w_arr = np.where(idx_m == 0, 1.0, 2.0)
    mp_raw = (mp_c + 1j * mp_s) / w_arr[None, :]
    scale_half = 0.5 ** idx_n.astype(np.float64)

    # Precompute M2M translation matrices T[oct, out_idx, in_idx] (8, n_c, n_c)
    # separating conj terms: M_p = T_pos @ M_c + T_conj @ conj(M_c).
    t_pos, t_conj = m2m_shifts
    for lev in range(tree.n_levels - 1, 0, -1):
        b0 = int(tree.level_start_box_nrs[lev])
        b1 = int(tree.level_start_box_nrs[lev + 1])
        if b1 <= b0:
            continue
        bids = np.arange(b0, b1, dtype=np.int32)
        octs = tree.child_octant[bids]
        pids = tree.parents[bids]
        for oct_id in range(8):
            mask = octs == oct_id
            if not np.any(mask):
                continue
            c_sub = bids[mask]
            p_sub = pids[mask]
            mc = mp_raw[c_sub] * scale_half[None, :]
            contrib = mc @ t_pos[oct_id].T + np.conj(mc) @ t_conj[oct_id].T
            np.add.at(mp_raw, p_sub, contrib)

    mp_scaled = mp_raw * w_arr[None, :]
    mp_c = np.ascontiguousarray(mp_scaled.real, dtype=np.float64)
    mp_s = np.ascontiguousarray(mp_scaled.imag, dtype=np.float64)
    return mp_c, mp_s, np.ascontiguousarray(half_widths, dtype=np.float64)


@lru_cache(maxsize=8)
def _precompute_3d_m2m_shift_harmonics(
    order_p: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Precompute exact ``(T_pos, T_conj)`` M2M matrices for all 8 3D octants."""
    n_coeff = ((order_p + 1) * (order_p + 2)) // 2
    t_pos = np.zeros((8, n_coeff, n_coeff), dtype=np.complex128)
    t_conj = np.zeros((8, n_coeff, n_coeff), dtype=np.complex128)

    def _idx(n: int, m: int) -> int:
        return (n * (n + 1)) // 2 + m

    for oct_id in range(8):
        sx = 0.5 if (oct_id & 1) else -0.5
        sy = 0.5 if (oct_id & 2) else -0.5
        sz = 0.5 if (oct_id & 4) else -0.5
        r2 = sx * sx + sy * sy + sz * sz
        rd = np.zeros((order_p + 1, order_p + 1), dtype=np.complex128)
        rd[0, 0] = 1.0
        xy = sx + 1j * sy
        for m in range(1, order_p + 1):
            rd[m, m] = (xy / (2.0 * m)) * rd[m - 1, m - 1]
        for m in range(order_p + 1):
            if m + 1 <= order_p:
                rd[m + 1, m] = sz * rd[m, m]
            for n in range(m + 2, order_p + 1):
                rd[n, m] = (
                    (2 * n - 1) * sz * rd[n - 1, m] - r2 * rd[n - 2, m]
                ) / float((n + m) * (n - m))

        def _get_rd(n: int, k: int, _rd: np.ndarray = rd) -> complex:
            if k >= 0:
                return complex(_rd[n, k])
            return ((-1) ** (-k)) * complex(np.conj(_rd[n, -k]))

        for n in range(order_p + 1):
            for m in range(n + 1):
                out_i = _idx(n, m)
                for j in range(n + 1):
                    for k in range(-j, j + 1):
                        if abs(m - k) <= n - j:
                            rd_val = _get_rd(n - j, m - k)
                            if k >= 0:
                                t_pos[oct_id, out_i, _idx(j, k)] += rd_val
                            else:
                                sign = -1.0 if ((-k) & 1) else 1.0
                                t_conj[oct_id, out_i, _idx(j, -k)] += (
                                    sign * rd_val
                                )
    return t_pos, t_conj


def _build_multipoles_2d_laurent(
    tree: DeviceTree,
    charges_sorted: np.ndarray,
    order_p: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute scale-invariant 2D complex Laurent multipoles (P2M + M2M)."""
    n_boxes = tree.n_boxes
    n_coeff = order_p + 1
    half_widths = (
        0.5
        * tree.root_extent
        / (np.int64(1) << tree.levels.astype(np.int64)).astype(np.float64)
    )
    mp = np.zeros((n_boxes, n_coeff), dtype=np.complex128)

    pts = tree.sorted_points
    leaves = tree.leaf_box_ids
    leaf_starts = tree.box_starts[leaves]
    leaf_counts = (tree.box_ends[leaves] - leaf_starts).astype(np.int64)
    tot_lp = int(leaf_counts.sum())
    if tot_lp > 0:
        cum = np.cumsum(leaf_counts)
        offs = np.arange(tot_lp, dtype=np.int64) - np.repeat(
            cum - leaf_counts, leaf_counts
        )
        pt_ids = np.repeat(leaf_starts, leaf_counts) + offs
        box_of_pt = np.repeat(leaves, leaf_counts)
        c_pts = tree.centers[:, box_of_pt].T
        hw_pts = half_widths[box_of_pt]
        pts_sel = pts[pt_ids]
        dz = (
            (pts_sel[:, 0] - c_pts[:, 0]) + 1j * (pts_sel[:, 1] - c_pts[:, 1])
        ) / hw_pts
        q = charges_sorted[pt_ids]
        mp[:, 0] = np.bincount(box_of_pt, weights=q, minlength=n_boxes)
        zk = np.ones_like(dz)
        for k in range(1, order_p + 1):
            zk = zk * dz
            w = -q / float(k)
            mp[:, k] = np.bincount(
                box_of_pt, weights=w * zk.real, minlength=n_boxes
            ) + 1j * np.bincount(
                box_of_pt, weights=w * zk.imag, minlength=n_boxes
            )

    # Precompute 2D M2M matrices for the 4 quadrants (shift s in {+-0.5} + i{+-0.5})
    m2m_2d = _precompute_2d_m2m_matrices(order_p)
    for lev in range(tree.n_levels - 1, 0, -1):
        b0 = int(tree.level_start_box_nrs[lev])
        b1 = int(tree.level_start_box_nrs[lev + 1])
        if b1 <= b0:
            continue
        bids = np.arange(b0, b1, dtype=np.int32)
        octs = tree.child_octant[bids]
        pids = tree.parents[bids]
        for oct_id in range(4):
            mask = octs == oct_id
            if not np.any(mask):
                continue
            c_sub = bids[mask]
            p_sub = pids[mask]
            contrib = mp[c_sub] @ m2m_2d[oct_id].T
            np.add.at(mp, p_sub, contrib)

    return (
        np.ascontiguousarray(mp.real, dtype=np.float64),
        np.ascontiguousarray(mp.imag, dtype=np.float64),
        np.ascontiguousarray(half_widths, dtype=np.float64),
    )


@lru_cache(maxsize=8)
def _precompute_2d_m2m_matrices(order_p: int) -> np.ndarray:
    """Precompute exact 2D Laurent M2M translation matrices for 4 quadrants."""
    n_c = order_p + 1
    mats = np.zeros((4, n_c, n_c), dtype=np.complex128)
    for oct_id in range(4):
        sx = 0.5 if (oct_id & 1) else -0.5
        sy = 0.5 if (oct_id & 2) else -0.5
        z0 = complex(sx, sy)
        mats[oct_id, 0, 0] = 1.0
        for l_ord in range(1, order_p + 1):
            mats[oct_id, l_ord, 0] = -(z0**l_ord) / float(l_ord)
            for k in range(1, l_ord + 1):
                binom = math.comb(l_ord - 1, k - 1)
                mats[oct_id, l_ord, k] = (
                    (0.5**k) * float(binom) * (z0 ** (l_ord - k))
                )
    return mats


@dataclass
class CooperativeEvalResult:
    """Result and diagnostics from Stage-3 32-lane cooperative dual-tree walk."""

    potentials: np.ndarray
    n_waves: int
    total_far_interactions: int
    total_p2p_interactions: int
    peak_stack_depth: int
    stack_capacity: int
    stack_bytes_per_group: int
    order: int
    theta: float
    backend: ResolvedDeviceBackend
    stage_timings: dict[str, float] = field(default_factory=dict)


class DeviceCooperativeDualTree:
    """Stage-3 32-lane cooperative fused dual-tree evaluator (Bonsai++).

    Walks a bounded ``< 1 KiB`` local/L1 stack (``192`` int32 slots = ``768 B``)
    per target leaf box, testing up to 32 candidate source boxes in parallel via
    the multipole acceptance criterion (MAC) with portable 32-lane ballot
    compaction, and firing fused direct P2P and high-order multipole M2P without
    materializing global List-1/2/3/4 CSR arrays.
    """

    def __init__(
        self,
        tree: DeviceTree,
        *,
        order: int | None = None,
        theta: float | None = None,
        backend: DeviceBackend = "auto",
        queue: Any | None = None,
        transform: str = "auto",
    ) -> None:
        """Initialize the cooperative dual-tree evaluator on *tree*."""
        self.tree = tree
        self.dim = tree.dim
        self.order = int(
            (22 if self.dim == 2 else 16) if order is None else order
        )
        self.theta = float(
            (0.24 if self.dim == 2 else 0.22) if theta is None else theta
        )
        if not (0.0 < self.theta < 1.0):
            raise ValueError(f"theta must be in (0, 1), got {self.theta!r}")
        self.backend = backend
        self.queue = queue
        self.transform = transform
        self.packed_children, self.child_counts = _pack_children_from_tree(
            tree.children
        )
        # Bounding sphere radius of each box: sqrt(dim) * half_width.
        half_widths = (
            0.5
            * tree.root_extent
            / (np.int64(1) << tree.levels.astype(np.int64)).astype(np.float64)
        )
        self.box_half_widths = np.ascontiguousarray(half_widths, dtype=np.float64)
        self.box_radii = np.ascontiguousarray(
            math.sqrt(float(self.dim)) * half_widths, dtype=np.float64
        )
        leaf_counts = tree.box_ends[tree.leaf_box_ids] - tree.box_starts[
            tree.leaf_box_ids
        ]
        self.max_leaf_particles = (
            int(leaf_counts.max()) if leaf_counts.size > 0 else 1
        )

    def evaluate(
        self,
        charges: np.ndarray,
        *,
        target_box_ids: np.ndarray | None = None,
        max_waves: int = 2048,
    ) -> CooperativeEvalResult:
        """Evaluate exact-order Laplace potentials for all or brick-local targets.

        Parameters
        ----------
        charges:
            Particle strengths in original (unsorted) particle order.
        target_box_ids:
            Optional subset of leaf box IDs (for Wave-15 OOC brick-local
            evaluation). When ``None``, evaluates all leaf boxes in the tree.
        max_waves:
            Safety upper bound on cooperative walk waves.

        Returns
        -------
        CooperativeEvalResult
            Potentials returned in the original input particle ordering,
            together with wave count, stack bound, and timing metrics.
        """
        q_in = np.ascontiguousarray(charges, dtype=np.float64).reshape(-1)
        if q_in.shape[0] != self.tree.n_particles:
            raise ValueError(
                f"charges length {q_in.shape[0]} != "
                f"n_particles={self.tree.n_particles}"
            )
        q_sorted = np.ascontiguousarray(
            q_in[self.tree.particle_perm], dtype=np.float64
        )
        t_leaves = (
            self.tree.leaf_box_ids
            if target_box_ids is None
            else np.ascontiguousarray(target_box_ids, dtype=np.int32)
        )
        resolved = resolve_device_backend(self.backend, queue=self.queue)
        timings: dict[str, float] = {}

        t0 = time.perf_counter()
        if self.dim == 3:
            mp_a, mp_b, hw = _build_multipoles_3d_solid_harmonics(
                self.tree, q_sorted, self.order
            )
        else:
            mp_a, mp_b, hw = _build_multipoles_2d_laurent(
                self.tree, q_sorted, self.order
            )
        timings["upward_p2m_m2m"] = time.perf_counter() - t0

        t0 = time.perf_counter()
        if resolved == "opencl":
            (
                pot_sorted,
                n_waves,
                tot_far,
                tot_p2p,
                peak_stk,
                used_stack_cap,
            ) = self._eval_opencl(
                t_leaves, q_sorted, mp_a, mp_b, hw, max_waves
            )
        elif resolved == "loopty-c":
            (
                pot_sorted,
                n_waves,
                tot_far,
                tot_p2p,
                peak_stk,
                used_stack_cap,
            ) = self._eval_native_c(
                t_leaves, q_sorted, mp_a, mp_b, hw, max_waves
            )
        else:
            (
                pot_sorted,
                n_waves,
                tot_far,
                tot_p2p,
                peak_stk,
                used_stack_cap,
            ) = self._eval_numpy(t_leaves, q_sorted, mp_a, mp_b, hw, max_waves)
        timings["cooperative_fused_walk"] = time.perf_counter() - t0

        pot_orig = np.zeros(self.tree.n_particles, dtype=np.float64)
        pot_orig[self.tree.particle_perm] = pot_sorted
        return CooperativeEvalResult(
            potentials=pot_orig,
            n_waves=n_waves,
            total_far_interactions=tot_far,
            total_p2p_interactions=tot_p2p,
            peak_stack_depth=peak_stk,
            stack_capacity=used_stack_cap,
            stack_bytes_per_group=used_stack_cap * 4,
            order=self.order,
            theta=self.theta,
            backend=resolved,
            stage_timings=timings,
        )

    def _eval_native_c(
        self,
        t_leaves: np.ndarray,
        q_sorted: np.ndarray,
        mp_a: np.ndarray,
        mp_b: np.ndarray,
        hw: np.ndarray,
        max_waves: int,
    ) -> tuple[np.ndarray, int, int, int, int, int]:
        """Run 32-lane cooperative fused walk on Native-C AVX-512 OpenMP."""
        tree = self.tree
        pot = np.zeros(tree.n_particles, dtype=np.float64)
        n_tot_leaves = int(t_leaves.shape[0])
        init_stack_cap = max(_COOP_STACK_CAP, 7 * tree.n_levels + 64)
        if n_tot_leaves == 0:
            return pot, 0, 0, 0, 0, init_stack_cap

        px = np.ascontiguousarray(tree.sorted_points[:, 0], dtype=np.float64)
        py = np.ascontiguousarray(tree.sorted_points[:, 1], dtype=np.float64)
        pz = (
            np.ascontiguousarray(tree.sorted_points[:, 2], dtype=np.float64)
            if self.dim == 3
            else None
        )
        fn_step = _coop_ballot_step_c()
        fn_p2p = _fused_p2p_3d_c() if self.dim == 3 else _fused_p2p_2d_c()
        fn_m2p = _fused_m2p_3d_c() if self.dim == 3 else _fused_m2p_2d_c()
        inv_theta = 1.0 / self.theta

        max_waves_seen = 0
        tot_far = 0
        tot_p2p = 0
        peak_stk = 1
        used_stack_cap = init_stack_cap

        def _build_pt_map(
            leaves_arr: np.ndarray,
        ) -> tuple[np.ndarray, np.ndarray]:
            l_st = tree.box_starts[leaves_arr]
            l_en = tree.box_ends[leaves_arr]
            cnts = (l_en - l_st).astype(np.int64)
            tot = int(cnts.sum())
            if tot == 0:
                e = np.empty(0, dtype=np.int32)
                return e, e
            cum = np.cumsum(cnts)
            offs = np.arange(tot, dtype=np.int64) - np.repeat(cum - cnts, cnts)
            t_pts = (np.repeat(l_st, cnts) + offs).astype(np.int32)
            t_slots = np.repeat(
                np.arange(leaves_arr.shape[0], dtype=np.int32), cnts
            )
            return np.ascontiguousarray(t_pts), np.ascontiguousarray(t_slots)

        # Process target leaves in cache-resident batches of _C_WALK_LEAF_BATCH
        # so every scratch buffer stays strictly inside L1/L2 cache with 0 VLAs.
        st_cols = 14 if self.dim == 3 else 6
        for b0 in range(0, n_tot_leaves, _C_WALK_LEAF_BATCH):
            orig_batch_leaves = np.ascontiguousarray(
                t_leaves[b0 : b0 + _C_WALK_LEAF_BATCH], dtype=np.int32
            )
            orig_batch_pts, _ = _build_pt_map(orig_batch_leaves)
            batch_stack_cap = init_stack_cap

            while True:
                batch_leaves = orig_batch_leaves
                nb = int(batch_leaves.shape[0])
                stk_a = np.full((nb, batch_stack_cap), -1, dtype=np.int32)
                stk_b = np.full((nb, batch_stack_cap), -1, dtype=np.int32)
                stk_a[:, 0] = 0
                top_a = np.ones(nb, dtype=np.int32)
                top_b = np.zeros(nb, dtype=np.int32)
                out_far = np.full((nb, 32), -1, dtype=np.int32)
                out_n_far = np.zeros(nb, dtype=np.int32)
                out_p2p = np.full((nb, 32), -1, dtype=np.int32)
                out_n_p2p = np.zeros(nb, dtype=np.int32)
                out_overflow = np.zeros(nb, dtype=np.int32)
                batch_pts, batch_pt_slots = _build_pt_map(batch_leaves)
                work_st = np.zeros(
                    (max(1, batch_pts.shape[0]), st_cols), dtype=np.float64
                )

                waves = 0
                batch_far = 0
                batch_p2p = 0
                batch_peak = 1
                overflowed = False
                while waves < max_waves:
                    active = np.flatnonzero(top_a > 0)
                    if active.size == 0:
                        break
                    if active.size < nb:
                        batch_leaves = np.ascontiguousarray(batch_leaves[active])
                        stk_a = np.ascontiguousarray(stk_a[active])
                        stk_b = np.empty_like(stk_a)
                        top_a = np.ascontiguousarray(top_a[active])
                        top_b = np.empty_like(top_a)
                        nb = int(active.size)
                        out_far = np.empty((nb, 32), dtype=np.int32)
                        out_n_far = np.empty(nb, dtype=np.int32)
                        out_p2p = np.empty((nb, 32), dtype=np.int32)
                        out_n_p2p = np.empty(nb, dtype=np.int32)
                        out_overflow = np.empty(nb, dtype=np.int32)
                        batch_pts, batch_pt_slots = _build_pt_map(batch_leaves)
                        work_st = np.zeros(
                            (max(1, batch_pts.shape[0]), st_cols), dtype=np.float64
                        )

                    fn_step(
                        target_leaves=batch_leaves,
                        box_centers=tree.centers,
                        box_radii=self.box_radii,
                        packed_children=self.packed_children,
                        child_counts=self.child_counts,
                        stk_in=stk_a,
                        top_in=top_a,
                        stk_out=stk_b,
                        top_out=top_b,
                        out_far=out_far,
                        out_n_far=out_n_far,
                        out_p2p=out_p2p,
                        out_n_p2p=out_n_p2p,
                        out_overflow=out_overflow,
                        inv_theta=inv_theta,
                        lanes=_COOP_LANES,
                    )
                    if np.any(out_overflow > 0):
                        overflowed = True
                        break
                    n_far_wave = int(out_n_far.sum())
                    n_p2p_wave = int(out_n_p2p.sum())
                    batch_far += n_far_wave
                    batch_p2p += n_p2p_wave
                    cur_peak = int(top_b.max()) if nb > 0 else 0
                    batch_peak = max(batch_peak, cur_peak)

                    if n_p2p_wave > 0 and batch_pts.size > 0:
                        if self.dim == 3:
                            assert pz is not None
                            fn_p2p(
                                target_pts=batch_pts,
                                pt_leaf_slot=batch_pt_slots,
                                p2p_boxes=out_p2p,
                                n_p2p=out_n_p2p,
                                box_starts=tree.box_starts,
                                box_ends=tree.box_ends,
                                pts_x=px,
                                pts_y=py,
                                pts_z=pz,
                                charges=q_sorted,
                                pot=pot,
                                max_ppl=self.max_leaf_particles,
                            )
                        else:
                            fn_p2p(
                                target_pts=batch_pts,
                                pt_leaf_slot=batch_pt_slots,
                                p2p_boxes=out_p2p,
                                n_p2p=out_n_p2p,
                                box_starts=tree.box_starts,
                                box_ends=tree.box_ends,
                                pts_x=px,
                                pts_y=py,
                                charges=q_sorted,
                                pot=pot,
                                max_ppl=self.max_leaf_particles,
                            )
                    if n_far_wave > 0 and batch_pts.size > 0:
                        if self.dim == 3:
                            assert pz is not None
                            fn_m2p(
                                target_pts=batch_pts,
                                pt_leaf_slot=batch_pt_slots,
                                far_boxes=out_far,
                                n_far=out_n_far,
                                box_centers=tree.centers,
                                box_half_widths=hw,
                                mp_c=mp_a,
                                mp_s=mp_b,
                                pts_x=px,
                                pts_y=py,
                                pts_z=pz,
                                work_st=work_st[: batch_pts.shape[0]],
                                pot=pot,
                                order_p=self.order,
                            )
                        else:
                            fn_m2p(
                                target_pts=batch_pts,
                                pt_leaf_slot=batch_pt_slots,
                                far_boxes=out_far,
                                n_far=out_n_far,
                                box_centers=tree.centers,
                                box_half_widths=hw,
                                mp_re=mp_a,
                                mp_im=mp_b,
                                pts_x=px,
                                pts_y=py,
                                work_st=work_st[: batch_pts.shape[0]],
                                pot=pot,
                                order_p=self.order,
                            )

                    stk_a, stk_b = stk_b, stk_a
                    top_a, top_b = top_b, top_a
                    waves += 1

                if overflowed:
                    if orig_batch_pts.size > 0:
                        pot[orig_batch_pts] = 0.0
                    batch_stack_cap *= 2
                    continue
                if np.any(top_a > 0):
                    n_rem = int(np.count_nonzero(top_a > 0))
                    raise RuntimeError(
                        f"Cooperative dual-tree walk did not finish within "
                        f"max_waves={max_waves} ({n_rem} target leaves still "
                        f"have pending source boxes)"
                    )
                tot_far += batch_far
                tot_p2p += batch_p2p
                peak_stk = max(peak_stk, batch_peak)
                max_waves_seen = max(max_waves_seen, waves)
                used_stack_cap = max(used_stack_cap, batch_stack_cap)
                break

        return pot, max_waves_seen, tot_far, tot_p2p, peak_stk, used_stack_cap

    def _eval_opencl(
        self,
        t_leaves: np.ndarray,
        q_sorted: np.ndarray,
        mp_a: np.ndarray,
        mp_b: np.ndarray,
        hw: np.ndarray,
        max_waves: int,
    ) -> tuple[np.ndarray, int, int, int, int, int]:
        """Run 32-lane cooperative fused walk on OpenCL GPU/CPU."""
        import pyopencl.array as cla

        q = self.queue
        assert q is not None
        tree = self.tree
        nb = int(t_leaves.shape[0])
        init_stack_cap = max(_COOP_STACK_CAP, 7 * tree.n_levels + 64)
        if nb == 0:
            return (
                np.zeros(tree.n_particles, dtype=np.float64),
                0,
                0,
                0,
                0,
                init_stack_cap,
            )

        kind, _ = resolve_transform_kind(q, self.transform)
        centers_dev = to_device(q, tree.centers)
        radii_dev = to_device(q, self.box_radii)
        pchild_dev = to_device(q, self.packed_children)
        ccnt_dev = to_device(q, self.child_counts)
        starts_dev = to_device(q, tree.box_starts)
        ends_dev = to_device(q, tree.box_ends)
        px_dev = to_device(
            q, np.ascontiguousarray(tree.sorted_points[:, 0], dtype=np.float64)
        )
        py_dev = to_device(
            q, np.ascontiguousarray(tree.sorted_points[:, 1], dtype=np.float64)
        )
        pz_dev = (
            to_device(
                q,
                np.ascontiguousarray(tree.sorted_points[:, 2], dtype=np.float64),
            )
            if self.dim == 3
            else None
        )
        chg_dev = to_device(q, q_sorted)
        hw_dev = to_device(q, hw)
        mp_a_dev = to_device(q, mp_a)
        mp_b_dev = to_device(q, mp_b)
        tl_dev = to_device(q, t_leaves)

        l_st = tree.box_starts[t_leaves]
        l_en = tree.box_ends[t_leaves]
        cnts = (l_en - l_st).astype(np.int64)
        tot_tpts = int(cnts.sum())
        if tot_tpts == 0:
            return (
                np.zeros(tree.n_particles, dtype=np.float64),
                0,
                0,
                0,
                0,
                init_stack_cap,
            )
        cum = np.cumsum(cnts)
        offs = np.arange(tot_tpts, dtype=np.int64) - np.repeat(cum - cnts, cnts)
        t_pts_h = np.ascontiguousarray(
            (np.repeat(l_st, cnts) + offs).astype(np.int32)
        )
        t_slots_h = np.ascontiguousarray(
            np.repeat(np.arange(nb, dtype=np.int32), cnts)
        )
        t_pts_dev = to_device(q, t_pts_h)
        t_slots_dev = to_device(q, t_slots_h)
        st_cols = 14 if self.dim == 3 else 6
        work_st_dev = cla.zeros(q, (tot_tpts, st_cols), dtype=np.float64)

        out_far = cla.empty(q, (nb, 32), dtype=np.int32)
        out_n_far = cla.empty(q, (nb,), dtype=np.int32)
        out_p2p = cla.empty(q, (nb, 32), dtype=np.int32)
        out_n_p2p = cla.empty(q, (nb,), dtype=np.int32)
        out_overflow = cla.empty(q, (nb,), dtype=np.int32)

        sched_step = _coop_ballot_step_ocl(kind)
        sched_p2p = select_1d_schedule(
            _fused_p2p_3d_ocl if self.dim == 3 else _fused_p2p_2d_ocl,
            q,
            self.transform,
        )
        sched_m2p = select_1d_schedule(
            _fused_m2p_3d_ocl if self.dim == 3 else _fused_m2p_2d_ocl,
            q,
            self.transform,
        )
        inv_theta = 1.0 / self.theta

        cur_stack_cap = init_stack_cap
        while True:
            pot_dev = cla.zeros(q, (tree.n_particles,), dtype=np.float64)
            stk_host = np.full((nb, cur_stack_cap), -1, dtype=np.int32)
            stk_host[:, 0] = 0
            stk_a = to_device(q, stk_host)
            stk_b = cla.empty(q, (nb, cur_stack_cap), dtype=np.int32)
            top_a = to_device(q, np.ones(nb, dtype=np.int32))
            top_b = cla.empty(q, (nb,), dtype=np.int32)

            waves = 0
            tot_far = 0
            tot_p2p = 0
            peak_stk = 1
            cur_peak = 1
            overflowed = False
            while waves < max_waves:
                _launch_ocl_schedule(
                    sched_step,
                    q,
                    n_groups=int(tl_dev.shape[0]),
                    target_leaves=tl_dev,
                    box_centers=centers_dev,
                    box_radii=radii_dev,
                    packed_children=pchild_dev,
                    child_counts=ccnt_dev,
                    stk_in=stk_a,
                    top_in=top_a,
                    stk_out=stk_b,
                    top_out=top_b,
                    out_far=out_far,
                    out_n_far=out_n_far,
                    out_p2p=out_p2p,
                    out_n_p2p=out_n_p2p,
                    out_overflow=out_overflow,
                    inv_theta=inv_theta,
                    lanes=_COOP_LANES,
                )
                ovf_h = to_host(q, out_overflow)
                if int(ovf_h.max()) > 0:
                    overflowed = True
                    break
                nf_h = to_host(q, out_n_far)
                np_h = to_host(q, out_n_p2p)
                tp_h = to_host(q, top_b)
                n_far_w = int(nf_h.sum())
                n_p2p_w = int(np_h.sum())
                tot_far += n_far_w
                tot_p2p += n_p2p_w
                cur_peak = int(tp_h.max())
                peak_stk = max(peak_stk, cur_peak)

                n_tpts = int(t_pts_dev.shape[0])
                if n_p2p_w > 0:
                    if self.dim == 3:
                        assert pz_dev is not None
                        _launch_ocl_schedule(
                            sched_p2p,
                            q,
                            n_items=n_tpts,
                            target_pts=t_pts_dev,
                            pt_leaf_slot=t_slots_dev,
                            p2p_boxes=out_p2p,
                            n_p2p=out_n_p2p,
                            box_starts=starts_dev,
                            box_ends=ends_dev,
                            pts_x=px_dev,
                            pts_y=py_dev,
                            pts_z=pz_dev,
                            charges=chg_dev,
                            pot=pot_dev,
                            max_ppl=self.max_leaf_particles,
                        )
                    else:
                        _launch_ocl_schedule(
                            sched_p2p,
                            q,
                            n_items=n_tpts,
                            target_pts=t_pts_dev,
                            pt_leaf_slot=t_slots_dev,
                            p2p_boxes=out_p2p,
                            n_p2p=out_n_p2p,
                            box_starts=starts_dev,
                            box_ends=ends_dev,
                            pts_x=px_dev,
                            pts_y=py_dev,
                            charges=chg_dev,
                            pot=pot_dev,
                            max_ppl=self.max_leaf_particles,
                        )
                if n_far_w > 0:
                    if self.dim == 3:
                        assert pz_dev is not None
                        _launch_ocl_schedule(
                            sched_m2p,
                            q,
                            n_items=n_tpts,
                            target_pts=t_pts_dev,
                            pt_leaf_slot=t_slots_dev,
                            far_boxes=out_far,
                            n_far=out_n_far,
                            box_centers=centers_dev,
                            box_half_widths=hw_dev,
                            mp_c=mp_a_dev,
                            mp_s=mp_b_dev,
                            pts_x=px_dev,
                            pts_y=py_dev,
                            pts_z=pz_dev,
                            work_st=work_st_dev,
                            pot=pot_dev,
                            order_p=self.order,
                        )
                    else:
                        _launch_ocl_schedule(
                            sched_m2p,
                            q,
                            n_items=n_tpts,
                            target_pts=t_pts_dev,
                            pt_leaf_slot=t_slots_dev,
                            far_boxes=out_far,
                            n_far=out_n_far,
                            box_centers=centers_dev,
                            box_half_widths=hw_dev,
                            mp_re=mp_a_dev,
                            mp_im=mp_b_dev,
                            pts_x=px_dev,
                            pts_y=py_dev,
                            work_st=work_st_dev,
                            pot=pot_dev,
                            order_p=self.order,
                        )

                stk_a, stk_b = stk_b, stk_a
                top_a, top_b = top_b, top_a
                waves += 1
                if cur_peak == 0:
                    break

            if overflowed:
                cur_stack_cap *= 2
                continue
            if cur_peak > 0:
                rem_top = to_host(q, top_a)
                n_rem = int(np.count_nonzero(rem_top > 0))
                raise RuntimeError(
                    f"Cooperative dual-tree walk did not finish within "
                    f"max_waves={max_waves} ({n_rem} target leaves still "
                    f"have pending source boxes)"
                )
            q.finish()
            return (
                to_host(q, pot_dev).astype(np.float64, copy=False),
                waves,
                tot_far,
                tot_p2p,
                peak_stk,
                cur_stack_cap,
            )

    def _eval_numpy(
        self,
        t_leaves: np.ndarray,
        q_sorted: np.ndarray,
        mp_a: np.ndarray,
        mp_b: np.ndarray,
        hw: np.ndarray,
        max_waves: int,
    ) -> tuple[np.ndarray, int, int, int, int, int]:
        """Pure-NumPy reference for the Stage-3 bounded-stack dual-tree walk."""
        tree = self.tree
        pot = np.zeros(tree.n_particles, dtype=np.float64)
        pts = tree.sorted_points
        inv_theta = 1.0 / self.theta
        tot_far = 0
        tot_p2p = 0
        peak_stk = 1
        max_w = 0
        inv_2pi = -0.5 / math.pi
        init_stack_cap = max(_COOP_STACK_CAP, 7 * tree.n_levels + 64)

        for t_raw in t_leaves.tolist():
            t = int(t_raw)
            t0, t1 = int(tree.box_starts[t]), int(tree.box_ends[t])
            if t1 <= t0:
                continue
            ct = tree.centers[:, t]
            rt = float(self.box_radii[t])
            t_pts = pts[t0:t1]
            t_pot = np.zeros(t1 - t0, dtype=np.float64)

            stk = [0]
            waves = 0
            while stk and waves < max_waves:
                peak_stk = max(peak_stk, len(stk))
                pop_cap = 1 if len(stk) > init_stack_cap - 64 else min(4, len(stk))
                parents_pop = [stk.pop() for _ in range(pop_cap)]
                for ps in reversed(parents_pop):
                    nc = int(self.child_counts[ps])
                    cands = (
                        [ps]
                        if nc == 0
                        else [int(self.packed_children[ps, k]) for k in range(nc)]
                    )
                    for sb in cands:
                        diff = ct - tree.centers[:, sb]
                        d2 = float(np.dot(diff, diff))
                        thresh = rt + float(self.box_radii[sb]) * inv_theta
                        if sb != t and d2 >= thresh * thresh:
                            tot_far += 1
                            hw_s = float(hw[sb])
                            if self.dim == 3:
                                t_pot += _eval_3d_m2p_np(
                                    t_pts,
                                    tree.centers[:, sb],
                                    hw_s,
                                    mp_a[sb],
                                    mp_b[sb],
                                    self.order,
                                )
                            else:
                                dz_raw = (t_pts[:, 0] - tree.centers[0, sb]) + 1j * (
                                    t_pts[:, 1] - tree.centers[1, sb]
                                )
                                w = hw_s / dz_raw
                                acc = np.zeros(t1 - t0, dtype=np.complex128)
                                for k in range(self.order, 0, -1):
                                    c_k = mp_a[sb, k] + 1j * mp_b[sb, k]
                                    acc = (acc + c_k) * w
                                t_pot += inv_2pi * (
                                    mp_a[sb, 0] * np.log(np.abs(dz_raw)) + acc.real
                                )
                        elif int(self.child_counts[sb]) == 0:
                            tot_p2p += 1
                            s0, s1 = int(tree.box_starts[sb]), int(tree.box_ends[sb])
                            s_pts = pts[s0:s1]
                            s_q = q_sorted[s0:s1]
                            dd = t_pts[:, None, :] - s_pts[None, :, :]
                            r2 = np.sum(dd * dd, axis=2)
                            if sb == t:
                                np.fill_diagonal(r2, 1.0)
                                mask = ~np.eye(t1 - t0, dtype=bool)
                            else:
                                mask = np.ones((t1 - t0, s1 - s0), dtype=bool)
                            if self.dim == 3:
                                kmat = np.where(mask, 1.0 / np.sqrt(r2), 0.0)
                            else:
                                kmat = np.where(
                                    mask, (-0.25 / math.pi) * np.log(r2), 0.0
                                )
                            t_pot += kmat @ s_q
                        else:
                            stk.append(sb)
                waves += 1
            if stk:
                raise RuntimeError(
                    f"Cooperative dual-tree walk did not finish within "
                    f"max_waves={max_waves} (target leaf {t} still has "
                    f"{len(stk)} pending source boxes)"
                )
            pot[t0:t1] = t_pot
            max_w = max(max_w, waves)

        return (
            pot,
            max_w,
            tot_far,
            tot_p2p,
            peak_stk,
            max(init_stack_cap, peak_stk),
        )


def _eval_3d_m2p_np(
    t_pts: np.ndarray,
    center: np.ndarray,
    hw: float,
    mp_c: np.ndarray,
    mp_s: np.ndarray,
    order_p: int,
) -> np.ndarray:
    """Evaluate 3D real solid-harmonic M2P at *t_pts* from one source box."""
    inv_hw = 1.0 / hw
    dx = (t_pts[:, 0] - center[0]) * inv_hw
    dy = (t_pts[:, 1] - center[1]) * inv_hw
    dz = (t_pts[:, 2] - center[2]) * inv_hw
    r2 = dx * dx + dy * dy + dz * dz
    inv_r = 1.0 / np.sqrt(r2)
    u = 1.0 / r2
    sm_c = inv_r.copy()
    sm_s = np.zeros_like(inv_r)
    acc = np.zeros_like(inv_r)
    for m in range(order_p + 1):
        if m > 0:
            fac_m = float(2 * m - 1) * u
            nc = fac_m * (dx * sm_c - dy * sm_s)
            ns = fac_m * (dy * sm_c + dx * sm_s)
            sm_c, sm_s = nc, ns
        s0c, s0s = sm_c, sm_s
        idx_mm = (m * (m + 1)) // 2 + m
        acc += mp_c[idx_mm] * s0c + mp_s[idx_mm] * s0s
        if m + 1 <= order_p:
            fac_sub = float(2 * m + 1) * u * dz
            s1c = fac_sub * s0c
            s1s = fac_sub * s0s
            idx_m1 = ((m + 1) * (m + 2)) // 2 + m
            acc += mp_c[idx_m1] * s1c + mp_s[idx_m1] * s1s
            for n_ord in range(m + 2, order_p + 1):
                a_n = float(2 * n_ord - 1) * dz
                b_n = float((n_ord - 1 + m) * (n_ord - 1 - m))
                nc = u * (a_n * s1c - b_n * s0c)
                ns = u * (a_n * s1s - b_n * s0s)
                s0c, s0s = s1c, s1s
                s1c, s1s = nc, ns
                idx_nm = (n_ord * (n_ord + 1)) // 2 + m
                acc += mp_c[idx_nm] * nc + mp_s[idx_nm] * ns
    return acc * inv_hw


def cooperative_dual_tree_eval(
    points: np.ndarray,
    charges: np.ndarray,
    *,
    tree: DeviceTree | None = None,
    dim: int | None = None,
    max_particles_per_leaf: int = 16,
    order: int | None = None,
    theta: float | None = None,
    backend: DeviceBackend = "auto",
    queue: Any | None = None,
    transform: str = "auto",
    target_box_ids: np.ndarray | None = None,
) -> CooperativeEvalResult:
    """Evaluate 2D/3D Laplace potentials via Stage-3 32-lane cooperative walk.

    Builds a :class:`DeviceTree` via Stage 1 when *tree* is ``None``, then
    executes the bounded ``< 1 KiB`` stack cooperative walk firing fused P2P
    and high-order M2P directly with zero global CSR interaction lists.
    """
    active_tree = (
        build_device_tree(
            points,
            dim=dim,
            max_particles_per_leaf=max_particles_per_leaf,
            backend=backend,
            queue=queue,
            transform=transform,
        )
        if tree is None
        else tree
    )
    evaluator = DeviceCooperativeDualTree(
        active_tree,
        order=order,
        theta=theta,
        backend=backend,
        queue=queue,
        transform=transform,
    )
    return evaluator.evaluate(charges, target_box_ids=target_box_ids)


# }}}


# {{{ Stage 4: Unified Hybrid Dispatcher & Wave-15 OOC Brick-Local Entry Points


@dataclass(frozen=True)
class BrickLocalTraversal:
    """Brick-local device traversal view compatible with Wave-15 OOC streaming.

    Encapsulates the owned leaf/box slice of one out-of-core brick together
    with its resolved device traversal strategy (``"colleague"`` or
    ``"cooperative_dual_tree"``) and minimal external halo boxes.
    """

    brick_index: int
    owned_boxes: np.ndarray
    owned_leaves: np.ndarray
    list1_halo_boxes: np.ndarray
    list2_halo_boxes: np.ndarray
    resolved_mode: str
    colleague_table: ColleagueTable | None = None
    cooperative_evaluator: DeviceCooperativeDualTree | None = None

    def query_list1_pairs(self) -> tuple[np.ndarray, np.ndarray]:
        """Return List-1 pairs targeting ``owned_leaves`` of this brick."""
        if self.colleague_table is not None:
            return self.colleague_table.query_list1_pairs(
                leaf_ids=self.owned_leaves
            )
        raise RuntimeError(
            "query_list1_pairs on BrickLocalTraversal requires colleague mode; "
            "use evaluate_cooperative() for cooperative_dual_tree bricks"
        )

    def query_list2_pairs(self) -> tuple[np.ndarray, np.ndarray]:
        """Return List-2 pairs targeting ``owned_boxes`` of this brick."""
        if self.colleague_table is not None:
            return self.colleague_table.query_list2_pairs(
                query_boxes=self.owned_boxes
            )
        raise RuntimeError(
            "query_list2_pairs on BrickLocalTraversal requires colleague mode; "
            "use evaluate_cooperative() for cooperative_dual_tree bricks"
        )

    def evaluate_cooperative(
        self, charges: np.ndarray
    ) -> CooperativeEvalResult:
        """Execute Stage-3 cooperative fused walk restricted to this brick."""
        if self.cooperative_evaluator is None:
            raise RuntimeError(
                "BrickLocalTraversal was not configured with a "
                "DeviceCooperativeDualTree evaluator"
            )
        return self.cooperative_evaluator.evaluate(
            charges, target_box_ids=self.owned_leaves
        )


def _check_tree_balance_fast(
    geom: NativeTreeGeometry,
    colleagues: ColleagueTable,
) -> tuple[bool, int]:
    """Detect strict 2:1 balance and exact ``max_level_jump`` via ``colleagues``.

    A tree is strictly 2:1 balanced iff no child of a colleague of any leaf
    box ``t`` is further subdivided (i.e., has children). When any violation
    exists, walks touching descendants to measure the exact ``max_level_jump``.
    """
    assert geom.leaf_box_ids is not None
    min_ll, max_ll = geom._leaf_level_bounds
    if geom.leaf_box_ids.size == 0 or min_ll == max_ll:
        return True, 0
    dim = geom.dim
    leaves = geom.leaf_box_ids
    levs = geom.box_levels
    is_leaf = geom.is_leaf_mask
    children = colleagues.children
    cand = leaves[levs[leaves] < max_ll]
    if cand.size == 0:
        return True, 0

    _, _, _, finer_arr = _colleague_list1_case_lut(dim)
    finer_mask = finer_arr[:, 0] >= 0
    f_cols = finer_arr[finer_mask, 0]
    f_octs = finer_arr[finer_mask, 1]

    nbrs = colleagues.colleagues[cand[:, None], f_cols[None, :]]
    ok = nbrs >= 0
    if not np.any(ok):
        return True, 0
    ri, ci = np.nonzero(ok)
    ch = children[f_octs[ci], nbrs[ri, ci]]
    hit = ch > 0
    if not np.any(hit):
        return True, 0
    hit_t = cand[ri[hit]]
    hit_s = ch[hit]
    max_jump = 1 if np.any(is_leaf[hit_s] == 1) else 0
    nonleaf = is_leaf[hit_s] == 0
    if not np.any(nonleaf):
        return True, max_jump

    packed_ch, ch_counts = geom.ensure_hierarchy()
    coords = geom.box_coords
    stack = list(zip(hit_t[nonleaf].tolist(), hit_s[nonleaf].tolist(), strict=True))
    while stack:
        tb, sb = stack.pop()
        lt, ls = int(levs[tb]), int(levs[sb])
        if is_leaf[sb] == 1:
            max_jump = max(max_jump, ls - lt)
            continue
        ct = coords[tb]
        sh = (ls + 1) - lt
        lo, hi = ct << sh, (ct + 1) << sh
        for k in range(int(ch_counts[sb])):
            c_id = int(packed_ch[sb, k])
            cc = coords[c_id]
            if int(np.max(np.maximum(cc - hi, lo - (cc + 1)))) < 1:
                stack.append((tb, c_id))
    return False, max_jump


def build_device_traversal_plan(
    points_or_tree: np.ndarray | DeviceTree | NativeTreeGeometry,
    *,
    dim: int | None = None,
    max_particles_per_leaf: int = 16,
    traversal_mode: DeviceTraversalMode = "auto",
    backend: DeviceBackend = "auto",
    queue: Any | None = None,
    transform: str = "auto",
    order: int | None = None,
    theta: float | None = None,
    n_rhs_hint: int = 1,
    max_vram_bytes: int | None = None,
) -> Any:
    """Build a unified Stage-4 device-resident :class:`TraversalPlan`.

    Accepts raw particle clouds (invoking Stage 1 :func:`build_device_tree`),
    a pre-built :class:`DeviceTree`, or a :class:`NativeTreeGeometry`.

    Under ``traversal_mode="auto"``:
    - Uniform / 2:1-balanced trees resolve to ``"colleague"`` (Stage 2
      ``colleague[3^d]`` direct lookup, zero hash probing).
    - Deeply unbalanced non-2:1 clustered trees (``max_level_jump >= 2``)
      resolve to ``"cooperative_dual_tree"`` (Stage 3 32-lane cooperative
      fused dual-tree walk).
    """
    from volumential._runtime.traversal import build_traversal_plan

    dev_tree: DeviceTree | None = None
    if isinstance(points_or_tree, DeviceTree):
        dev_tree = points_or_tree
        geom = dev_tree.to_native_tree_geometry()
    elif isinstance(points_or_tree, NativeTreeGeometry):
        geom = points_or_tree
    else:
        dev_tree = build_device_tree(
            points_or_tree,
            dim=dim,
            max_particles_per_leaf=max_particles_per_leaf,
            backend=backend,
            queue=queue,
            transform=transform,
        )
        geom = dev_tree.to_native_tree_geometry()

    plan = build_traversal_plan(
        geom,
        mode=traversal_mode,
        queue=queue,
        transform=transform,
        n_rhs_hint=n_rhs_hint,
        max_vram_bytes=max_vram_bytes,
        prefer_device_traversal=True,
        device_backend=backend,
        device_tree=dev_tree,
        cooperative_order=order,
        cooperative_theta=theta,
    )
    return plan


def extract_brick_local_traversal(
    plan: Any,
    brick_box_ids: np.ndarray,
    *,
    brick_index: int = 0,
) -> BrickLocalTraversal:
    """Create a Wave-15 OOC-compatible :class:`BrickLocalTraversal` for one brick.

    Computes the brick's owned leaves and minimal List-1 / List-2 external
    source halos directly from the plan's Stage-2 ``colleague`` table or
    Stage-3 cooperative evaluator.
    """
    geom = plan.geometry
    owned = np.unique(np.ascontiguousarray(brick_box_ids, dtype=np.int32))
    owned_leaves = np.ascontiguousarray(
        owned[geom.is_leaf_mask[owned] == 1], dtype=np.int32
    )
    owned_mask = np.zeros(geom.n_boxes, dtype=bool)
    owned_mask[owned] = True

    col_tbl = getattr(plan, "colleague_table", None)
    coop_eval = getattr(plan, "cooperative_evaluator", None)
    empty_i32 = np.empty(0, dtype=np.int32)

    if col_tbl is not None:
        _, l1_s = col_tbl.query_list1_pairs(leaf_ids=owned_leaves)
        _, l2_s = col_tbl.query_list2_pairs(query_boxes=owned)
        h1 = (
            np.unique(l1_s[~owned_mask[l1_s]]).astype(np.int32, copy=False)
            if l1_s.size > 0
            else empty_i32
        )
        h2 = (
            np.unique(l2_s[~owned_mask[l2_s]]).astype(np.int32, copy=False)
            if l2_s.size > 0
            else empty_i32
        )
    else:
        l1_t, l1_s = plan.query_list1_pairs()
        l2_t, l2_s = plan.query_list2_pairs()
        sel1 = l1_s[owned_mask[l1_t]] if l1_t.size > 0 else empty_i32
        sel2 = l2_s[owned_mask[l2_t]] if l2_t.size > 0 else empty_i32
        h1 = (
            np.unique(sel1[~owned_mask[sel1]]).astype(np.int32, copy=False)
            if sel1.size > 0
            else empty_i32
        )
        h2 = (
            np.unique(sel2[~owned_mask[sel2]]).astype(np.int32, copy=False)
            if sel2.size > 0
            else empty_i32
        )

    return BrickLocalTraversal(
        brick_index=int(brick_index),
        owned_boxes=owned,
        owned_leaves=owned_leaves,
        list1_halo_boxes=h1,
        list2_halo_boxes=h2,
        resolved_mode=str(plan.resolved_mode),
        colleague_table=col_tbl,
        cooperative_evaluator=coop_eval,
    )


# }}}


__all__ = [
    "BrickLocalTraversal",
    "ColleagueTable",
    "CooperativeEvalResult",
    "DeviceBackend",
    "DeviceCooperativeDualTree",
    "DeviceTraversalMode",
    "DeviceTree",
    "DeviceTreeBuilder",
    "ResolvedDeviceBackend",
    "blelloch_add_offsets_i32_kernel",
    "blelloch_scan_blocks_i32_kernel",
    "build_colleague_table",
    "build_device_traversal_plan",
    "build_device_tree",
    "colleague_build_level_kernel",
    "colleague_list1_case_kernel",
    "colleague_list2_query_kernel",
    "coop_ballot_mac_step_kernel",
    "cooperative_dual_tree_eval",
    "detect_device_primitives",
    "device_exclusive_scan",
    "device_morton_encode_2d_kernel",
    "device_morton_encode_3d_kernel",
    "device_radix_sort_pairs",
    "extract_brick_local_traversal",
    "fused_m2p_laplace_2d_kernel",
    "fused_m2p_laplace_3d_kernel",
    "fused_p2p_laplace_2d_kernel",
    "fused_p2p_laplace_3d_kernel",
    "iota_i32_kernel",
    "karras_count_octree_boxes_kernel",
    "karras_emit_octree_boxes_kernel",
    "karras_radix_tree_kernel",
    "karras_resolve_oct_rep_kernel",
    "karras_scatter_parents_side_kernel",
    "octree_gather_and_geom_kernel",
    "octree_link_parents_kernel",
    "radix_apply_scatter_kernel",
    "radix_compute_pos_8bit_kernel",
    "radix_histogram_8bit_kernel",
    "reorder_points_kernel",
    "resolve_device_backend",
    "scatter_children_unique_kernel",
]
