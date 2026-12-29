# SPDX-License-Identifier: MIT
"""Backend resolution, Loopty intrinsic detection, and colleague LUTs."""

from __future__ import annotations

import itertools
from functools import lru_cache
from typing import (
    Any,
    Literal,
)

import loopty
import numpy as np
from loopty import math as lm

from volumential._runtime.native_c_backend import native_c_available
from volumential._runtime.traversal import (
    _check_dim,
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
